import math
import warnings

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from Physics.constants import ELEMENTARY_CHARGE
from Solver_FVM.Mathematical_functions.Bernoulli import Bernoulli, scharfetter_gummel_balance


# Use the same carrier convergence threshold in the decoupled and coupled drivers.
DEFAULT_CARRIER_TOLERANCE = 1e-9


class ContinuityEngine:
    """Assembles and solves finite-volume carrier transport for the Gummel solver."""

    def __init__(self, physics_engine=None, edge_nodes=None, impact=None):
        self.physics_engine = physics_engine
        self.impact = impact

        # Reuse the prepared edge endpoints when they are supplied by the transport engine.
        self.edge_nodes = edge_nodes

    def solve_electrons(self, state, electron_coefficients, thermal_voltage, generation=None):
        """Return the electron densities at the current potential."""

        mesher = state.mesher

        # Assemble the electron edges at the current potential and solve while holding the hole
        # density fixed.
        electron_matrix = self._assemble_electron_matrix(mesher, state.potential, electron_coefficients, thermal_voltage,
                                                         bandgap_shift=state.bandgap_shift)
        return self._solve_carrier_system(state, electron_matrix, state.n_bc, state.p, state.schottky_n, generation)

    def solve_holes(self, state, hole_coefficients, thermal_voltage, generation=None):
        """Return the hole densities at the current potential."""

        mesher = state.mesher

        # Assemble the hole edges and use the current electron density for the recombination term.
        hole_matrix = self._assemble_hole_matrix(mesher, state.potential, hole_coefficients, thermal_voltage,
                                                 bandgap_shift=state.bandgap_shift)
        return self._solve_carrier_system(state, hole_matrix, state.p_bc, state.n, state.schottky_p, generation)

    def calculate_edge_flows(self, state, coefficients, thermal_voltage, carrier_type):
        """Return the active edges, their endpoints and oriented particle flows per unit depth."""

        active, left, right, transport, argument = self._edge_data(
            state.mesher, state.potential, coefficients, thermal_voltage, carrier_type,
            bandgap_shift=state.bandgap_shift, endpoints=self.edge_nodes
        )

        # Integrate the same two directed SG terms used in the carrier matrix.
        density = state.n if carrier_type == "electron" else state.p
        flow = transport * scharfetter_gummel_balance(
            argument, density[left], density[right], Bernoulli(argument), Bernoulli(-argument)
        )
        return active, left, right, flow

    def calculate_terminal_currents(self, state, electron_coefficients, hole_coefficients, thermal_voltage):
        """Sum contact-crossing SG flows, positive out of the device, in A/cm."""

        mesher = state.mesher
        currents = dict.fromkeys((contact["name"] for contact in mesher.contacts), 0.0)

        # Accumulate the two carrier currents separately because their charges have opposite signs.
        for carrier_type, coefficients, density, charge_sign, exchange in (
            ("electron", electron_coefficients, state.n, -1.0, state.schottky_n),
            ("hole", hole_coefficients, state.p, 1.0, state.schottky_p)
        ):
            _, left, right, flow = self.calculate_edge_flows(
                state, coefficients, thermal_voltage, carrier_type
            )

            for contact in mesher.contacts:
                if contact["type"] == "GATE":
                    continue  # An ideal dielectric gate has zero DC carrier current.

                # A Schottky terminal exchanges carriers through its boundary flux law.
                if contact["type"] == "SCHOTTKY":
                    particle_flow = math.fsum(exchange[node][0] * (density[node] - exchange[node][1])
                                              for node in contact["node_ids"])
                    currents[contact["name"]] += charge_sign * ELEMENTARY_CHARGE * particle_flow
                    continue

                # For an ohmic terminal, identify edges crossing between its prescribed nodes and
                # the device.
                on_contact = np.zeros(state.num_nodes, dtype=bool)
                on_contact[contact["node_ids"]] = True
                # Each crossing edge is counted once. Edges wholly inside the
                # contact cannot contribute to its net external current.
                leaving = on_contact[left] & ~on_contact[right]
                entering = on_contact[right] & ~on_contact[left]
                particle_flow = math.fsum(flow[leaving]) - math.fsum(flow[entering])
                currents[contact["name"]] -= charge_sign * ELEMENTARY_CHARGE * particle_flow

        return currents

    def calculate_carrier_residuals(self, state, electron_coefficients, hole_coefficients, thermal_voltage):
        """Return scaled free-row residuals using the final n, p and edge coefficients."""

        # Evaluate pair loss at the final n and p so both continuity checks use the same source.
        recombination = np.zeros(state.num_nodes)

        if self.physics_engine is not None:
            intrinsic = self.physics_engine.get_intrinsic_density(state)
            factor = self.physics_engine.get_integrated_recombination_factor(state)
            recombination = factor * (state.n * state.p - intrinsic ** 2)

        if self.impact is not None:
            generation, _ = self.impact.evaluate(state, electron_coefficients, hole_coefficients)
            recombination -= generation

        errors = []

        for carrier_type, coefficients, densities, boundary, exchange in (
            ("electron", electron_coefficients, state.n, state.n_bc, state.schottky_n),
            ("hole", hole_coefficients, state.p, state.p_bc, state.schottky_p)
        ):
            _, left, right, transport, argument = self._edge_data(
                state.mesher, state.potential, coefficients, thermal_voltage, carrier_type,
                bandgap_shift=state.bandgap_shift, endpoints=self.edge_nodes
            )

            # Form the oriented SG flows and the corresponding row weights.
            forward, reverse = Bernoulli(argument), Bernoulli(-argument)
            flow = transport * scharfetter_gummel_balance(argument, densities[left], densities[right], forward, reverse)
            residual = self._sum_oriented_flow(state.num_nodes, left, right, flow) + recombination
            matrix = self._assemble_edge_matrix(state.num_nodes, left, right, transport * forward, transport * reverse)

            # Check the free semiconductor equations. Prescribed carrier rows hold boundary values.
            free_nodes = state.semiconductor_area > 0
            free_nodes[list(boundary)] = False

            if exchange:
                contact_matrix, injection = self._thermionic_terms(state.num_nodes, exchange)
                residual += contact_matrix @ densities - injection
                matrix = matrix + contact_matrix
                source = recombination - injection
            else:
                source = recombination

            # Compare each residual to the magnitude of the terms in that same row.
            row_scale = abs(matrix) @ np.abs(densities) + np.abs(source)
            error = np.abs(residual[free_nodes]) / np.maximum(row_scale[free_nodes], np.finfo(float).tiny)
            errors.append(float(np.max(error, initial=0.0)))

        return tuple(errors)

    def _solve_carrier_system(self, state, carrier_matrix, prescribed_densities, opposite_densities, exchange, generation):
        mesher = state.mesher

        # A source-free semiconductor needs a reservoir to set the carrier scale.
        if not (prescribed_densities or exchange) and np.any(state.semiconductor_area > 0):
            raise ValueError("Define at least one carrier contact in the semiconductor before solving.")

        # Start with no carrier injection and add any Schottky contribution to the matrix and
        # right-hand side.
        right_hand_side = np.zeros(state.num_nodes)

        if exchange:
            contact_matrix, right_hand_side = self._thermionic_terms(state.num_nodes, exchange)
            carrier_matrix = carrier_matrix + contact_matrix

        if self.physics_engine is not None:
            # At fixed opposite density, A*R contributes a loss to the diagonal
            # and the ni^2 term to the RHS. Both terms are particle rates per cm.
            factor = self.physics_engine.get_integrated_recombination_factor(state)

            if np.any(factor):
                carrier_matrix = carrier_matrix + diags(factor * opposite_densities, format="csr")
                right_hand_side += factor * self.physics_engine.get_intrinsic_density(state) ** 2

        if generation is not None:
            right_hand_side += generation

        # Stamp the fixed densities after assembling transport and the source terms.
        matrix, rhs = self._apply_carrier_boundary_conditions(mesher, carrier_matrix, right_hand_side, prescribed_densities)

        # Solve for the nodal carrier concentrations
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)

            try:
                carrier_densities = spsolve(matrix, rhs)

                # Scale each residual by the size of the terms in its own row
                residual = rhs - matrix @ carrier_densities
                row_scale = abs(matrix) @ np.abs(carrier_densities) + np.abs(rhs)

                # Correct lost accuracy when carrier densities span many orders of magnitude
                relative_residual_tolerance = 1e-10

                if np.any(np.abs(residual) > relative_residual_tolerance * row_scale):
                    carrier_densities += spsolve(matrix, residual)
            except MatrixRankWarning as error:
                raise RuntimeError("The carrier system is singular. Check carrier contacts and mesh connectivity.") from error

        if not np.all(np.isfinite(carrier_densities)):
            raise FloatingPointError("The carrier solve produced non-finite densities.")

        return carrier_densities

    @staticmethod
    def _thermionic_terms(num_nodes, exchange):
        """Split outward particle flow S*length*(density - reservoir) into matrix and RHS."""

        # Separate the density-dependent loss from the fixed contact injection at each tagged node.
        nodes = list(exchange)
        rates, reference = np.asarray(list(exchange.values())).T
        diagonal, injection = np.zeros(num_nodes), np.zeros(num_nodes)
        diagonal[nodes] = rates
        injection[nodes] = rates * reference
        return diags(diagonal, format="csr"), injection

    def _assemble_electron_matrix(self, mesher, potential, electron_coefficients, thermal_voltage, *, bandgap_shift=None):
        """Assemble the CSR electron transport matrix before boundary conditions."""

        return self._assemble_carrier_matrix(mesher, potential, electron_coefficients, thermal_voltage, "electron",
                                             bandgap_shift=bandgap_shift)

    def _assemble_hole_matrix(self, mesher, potential, hole_coefficients, thermal_voltage, *, bandgap_shift=None):
        """Assemble the CSR hole transport matrix before boundary conditions."""

        return self._assemble_carrier_matrix(mesher, potential, hole_coefficients, thermal_voltage, "hole",
                                             bandgap_shift=bandgap_shift)

    def _assemble_carrier_matrix(self, mesher, potential, edge_coefficients, thermal_voltage, carrier_type, *, bandgap_shift=None):
        """Assemble the integrated Scharfetter-Gummel particle balance."""

        # Get both directed weights before scattering their flux into the two nodal balances.
        node_1, node_2, weight_1, weight_2 = self._edge_weights(
            mesher, potential, edge_coefficients, thermal_voltage, carrier_type, bandgap_shift=bandgap_shift
        )
        return self._assemble_edge_matrix(len(mesher.nodes), node_1, node_2, weight_1, weight_2)

    @staticmethod
    def _sum_oriented_flow(num_nodes, left, right, flow):
        """Apply a positive outward flux at the first endpoint and its negative at the second."""

        return np.bincount(left, flow, minlength=num_nodes) - np.bincount(right, flow, minlength=num_nodes)

    @staticmethod
    def _assemble_edge_matrix(num_nodes, node_1, node_2, weight_1, weight_2):
        """Build a matrix whose oriented edge contribution is w1*u1 - w2*u2."""

        # Add the same edge flow with opposite signs to the two endpoint rows.
        row_indices = np.concatenate((node_1, node_1, node_2, node_2))
        column_indices = np.concatenate((node_1, node_2, node_1, node_2))
        values = np.concatenate((weight_1, -weight_2, -weight_1, weight_2))
        shape = (num_nodes, num_nodes)
        carrier_matrix = coo_matrix((values, (row_indices, column_indices)), shape=shape).tocsr()

        # Remove zeros after sparse assembly adds the contributions to each row and column.
        carrier_matrix.eliminate_zeros()
        return carrier_matrix

    def _edge_weights(self, mesher, potential, edge_coefficients, thermal_voltage, carrier_type, *, bandgap_shift=None):
        """Return endpoints and the two SG weights in cm^2/s for every active edge."""

        _, node_1, node_2, coefficients, argument = self._edge_data(
            mesher, potential, edge_coefficients, thermal_voltage, carrier_type,
            bandgap_shift=bandgap_shift, endpoints=self.edge_nodes
        )
        return node_1, node_2, coefficients * Bernoulli(argument), coefficients * Bernoulli(-argument)

    @staticmethod
    def _edge_data(mesher, potential, edge_coefficients, thermal_voltage, carrier_type, *, bandgap_shift=None, endpoints=None):
        """Return the active edge indices, endpoints and nondimensional voltage drop."""

        if not math.isfinite(thermal_voltage) or thermal_voltage <= 0:
            raise ValueError("Thermal voltage must be finite and positive.")

        if np.shape(potential) != (len(mesher.nodes),):
            raise ValueError("Expected one potential value per node.")

        edge_coefficients = np.asarray(edge_coefficients)

        if edge_coefficients.shape != (len(mesher.edges),):
            raise ValueError(f"Expected one {carrier_type} coefficient per edge.")

        invalid = np.flatnonzero(~np.isfinite(edge_coefficients) | (edge_coefficients < 0))

        if invalid.size:
            edge_id = mesher.edges[invalid[0]]["id"]
            raise ValueError(f"Edge {edge_id} has an invalid {carrier_type} coefficient.")

        # Select explicit neighbours from the mesh, skipping zero conductance.
        active = edge_coefficients > 0

        if endpoints is None:
            endpoints = np.asarray([edge["nodes"] for edge in mesher.edges], dtype=int).reshape(-1, 2)

        node_1, node_2 = endpoints[active].T
        coefficients = edge_coefficients[active]

        # Use opposite electrostatic signs for the two carriers. Apply the local band-edge
        # difference before dividing by VT.
        delta_phi = potential[node_2] - potential[node_1]
        delta_shift = 0.0 if bandgap_shift is None else bandgap_shift[node_2] - bandgap_shift[node_1]

        if carrier_type == "electron":
            argument = (-delta_phi - delta_shift) / thermal_voltage
        elif carrier_type == "hole":
            argument = (delta_phi - delta_shift) / thermal_voltage
        else:
            raise ValueError(f"Unknown carrier type '{carrier_type}'.")

        return active, node_1, node_2, coefficients, argument

    def _apply_carrier_boundary_conditions(self, mesher, carrier_matrix, right_hand_side, prescribed_densities):
        """Return a CSR matrix and RHS with prescribed carrier rows applied.

        Use state.n_bc for electrons or state.p_bc for holes. Free semiconductor
        rows keep their integrated particle balance. Identity rows prescribe
        carrier concentrations in cm^-3, including zero at insulator-only nodes.
        """

        # Check that the carrier system and the boundary targets refer to the same nodal rows.
        number_of_nodes = len(mesher.nodes)

        if carrier_matrix.shape != (number_of_nodes, number_of_nodes):
            raise ValueError("Carrier matrix dimensions must match the mesh nodes.")

        if np.shape(right_hand_side) != (number_of_nodes,):
            raise ValueError("Expected one right-hand-side value per node.")

        for node_id in prescribed_densities:
            if not isinstance(node_id, (int, np.integer)) or not 0 <= node_id < number_of_nodes:
                raise ValueError(f"Invalid carrier boundary node ID {node_id}.")

        # Use LIL for row replacement and copy the original system
        constrained_matrix = carrier_matrix.tolil(copy=True)
        constrained_rhs = np.array(right_hand_side, dtype=float, copy=True)

        # Set the target density on constrained nodes
        for node in mesher.nodes:
            node_id = node["id"]

            if "SEMICONDUCTOR" not in node["categories"]:
                if node_id in prescribed_densities:
                    raise ValueError(f"Cannot prescribe a carrier density at insulator-only node {node_id}.")

                prescribed_density = 0.0

            elif node_id in prescribed_densities:
                prescribed_density = prescribed_densities[node_id]

                if not math.isfinite(prescribed_density) or prescribed_density < 0.0:
                    raise ValueError(f"Invalid prescribed carrier density at node {node_id}.")

            else:
                continue  # Keep the particle balance at free semiconductor nodes

            # Replace only the constrained row so neighbouring rows keep their couplings
            constrained_matrix.rows[node_id] = [node_id]
            constrained_matrix.data[node_id] = [1.0]
            constrained_rhs[node_id] = prescribed_density

        # Return a CSR system ready for the sparse solve.
        return constrained_matrix.tocsr(), constrained_rhs
