import numpy as np

from Solver_FVM.Engines.Gummel.Continuity_Engine import ContinuityEngine
from Solver_FVM.Mathematical_functions.Bernoulli import Bernoulli, dBernoulli, scharfetter_gummel_balance


class ContinuityNewton:
    """Evaluate one carrier equation on the same SG edges as Gummel."""

    def __init__(self, carrier_type, thermal_voltage, edge_nodes=None):

        # Keep the carrier's potential sign and the shared edge endpoints for this equation.
        self.carrier_type = carrier_type
        self.thermal_voltage = thermal_voltage
        self.carrier_sign = -1.0 if carrier_type == "electron" else 1.0
        self.edge_nodes = edge_nodes

    def compute_equation(self, state, coefficients, slopes, source, linearize):

        # Select the nodal unknowns and the thermionic terms for the requested carrier.
        density = state.n if self.carrier_type == "electron" else state.p
        exchange = state.schottky_n if self.carrier_type == "electron" else state.schottky_p
        active, node_1, node_2, edge_coefficients, argument = ContinuityEngine._edge_data(
            state.mesher, state.potential, coefficients, self.thermal_voltage, self.carrier_type,
            bandgap_shift=state.bandgap_shift, endpoints=self.edge_nodes
        )

        # Orient each edge from node 1 to node 2. A positive particle flow
        # leaves the first control volume and enters the second one.
        b_forward = Bernoulli(argument)
        b_reverse = Bernoulli(-argument)
        balance = scharfetter_gummel_balance(argument, density[node_1], density[node_2], b_forward, b_reverse)

        # Assemble the direct derivative with respect to this carrier at fixed potential.
        density_matrix = ContinuityEngine._assemble_edge_matrix(
            state.num_nodes, node_1, node_2, edge_coefficients * b_forward, edge_coefficients * b_reverse
        )

        # Add the net pair loss to the oriented outward flows in each nodal balance.
        residual = ContinuityEngine._sum_oriented_flow(state.num_nodes, node_1, node_2, edge_coefficients * balance) + source

        # Include thermionic exchange on the Schottky boundary rows in both the balance and its
        # derivative.
        if exchange:
            contact_matrix, injection = ContinuityEngine._thermionic_terms(state.num_nodes, exchange)
            residual += contact_matrix @ density - injection
            density_matrix = density_matrix + contact_matrix
            source = source - injection

        # A positive net recombination rate is a loss in each particle balance.
        # Use the transport and source magnitudes to scale the carrier residual.
        row_scale = abs(density_matrix) @ np.abs(density) + np.abs(source)

        if not linearize:
            return residual, row_scale, None, None

        # Differentiate w.r.t. the directed drop phi_2 - phi_1 at fixed n and p.
        # The two Bernoulli derivative terms have the same sign because the
        # second term has both a leading minus and the opposite argument.
        flow_slope = edge_coefficients * self.carrier_sign / self.thermal_voltage * (
            density[node_1] * dBernoulli(argument) + density[node_2] * dBernoulli(-argument)
        )

        # Field-dependent mobility also changes the coefficient of the edge flux.
        if slopes is not None:
            flow_slope += slopes[active] * balance

        # A change at node 1 reduces the drop, while a change at node 2 increases it.
        potential_matrix = ContinuityEngine._assemble_edge_matrix(
            state.num_nodes, node_1, node_2, -flow_slope, -flow_slope
        )

        # Return the residual and both sparse partial derivatives to the coupled assembly.
        return residual, row_scale, potential_matrix, density_matrix
