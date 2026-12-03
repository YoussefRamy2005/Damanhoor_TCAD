import math

import numpy as np
from scipy.sparse.linalg import spsolve

from Physics.constants import thermal_voltage
from Solver_FVM.Poisson_Assembly import assemble_poisson_charge, assemble_poisson_matrix, calculate_edge_transmissibilities
from Solver_FVM.Thermal_Equilibrium import assemble_poisson_jacobian


DEFAULT_CHARGE_TOLERANCE = 1e-23  # C/cm


class PoissonEngine:
    """Updates potential and predicts the carrier response during a Gummel iteration."""

    def __init__(self, mesher, temperature=300.0):
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError("Temperature must be finite and positive.")

        self.mesher = mesher
        self.temperature = temperature
        self.thermal_voltage = thermal_voltage(temperature)

        # Assemble the geometry-dependent matrix once for this mesh
        transmissibilities = calculate_edge_transmissibilities(mesher)
        self.poisson_matrix = assemble_poisson_matrix(mesher, transmissibilities)

    def calculate_residual(self, state):
        """Evaluate Poisson with the densities currently in the state."""

        # Form the integrated displacement-minus-charge balance at each mesh node.
        charge_vector = assemble_poisson_charge(self.mesher, state)
        residual = self.poisson_matrix @ state.potential - charge_vector

        # Use voltage errors on the constraint rows when computing the residual.
        for node_id, prescribed_potential in state.potential_bc.items():
            residual[node_id] = state.potential[node_id] - prescribed_potential

        return residual

    def calculate_terminal_charge(self, state):
        """Return electrostatic charge supplied by each terminal in C/cm."""

        # The unmodified Poisson rows give the displacement flux. Subtract
        # any mobile and dopant charge already inside the contact control volumes.
        contact_charge = self.poisson_matrix @ state.potential - assemble_poisson_charge(self.mesher, state)
        return {contact["name"]: float(np.sum(contact_charge[contact["node_ids"]])) for contact in self.mesher.contacts}

    def solve_gummel_step(self, state, max_iterations=10, potential_tolerance=1e-11,
                          charge_tolerance=DEFAULT_CHARGE_TOLERANCE,
                          *, log=None, iteration=1):
        """Update the working state with a Newton Poisson solve at fixed quasi-Fermi levels."""

        if max_iterations < 1:
            raise ValueError("A Poisson step requires at least one iteration.")

        # Keep separate lists for the fixed contact rows and the free Poisson rows.
        contact_nodes = np.array(list(state.potential_bc), dtype=int)
        free_nodes = np.ones(state.num_nodes, dtype=bool)
        free_nodes[contact_nodes] = False

        # Restore the prescribed voltages before the inner Newton iterations.
        for node_id, prescribed_potential in state.potential_bc.items():
            state.potential[node_id] = prescribed_potential

        for _ in range(max_iterations):
            residual = self.calculate_residual(state)

            # At fixed quasi-Fermi levels, dn/dphi = n/VT and dp/dphi = -p/VT
            jacobian = assemble_poisson_jacobian(self.mesher, state, self.poisson_matrix, self.temperature)

            # Solve the linearized Poisson equations for a change in voltage.
            potential_correction = spsolve(jacobian, -residual)

            if not np.all(np.isfinite(potential_correction)):
                raise FloatingPointError("The Gummel Poisson step produced a non-finite potential correction.")

            # Cap each Newton update at five thermal voltages
            maximum_correction = np.max(np.abs(potential_correction))
            step_limit = 5.0 * self.thermal_voltage
            potential_update = np.clip(potential_correction, -step_limit, step_limit)
            potential_update[contact_nodes] = 0.0
            state.potential += potential_update

            # Predict the charge response using the current densities as the starting point
            scaled_update = potential_update / self.thermal_voltage
            state.n *= np.exp(scaled_update)
            state.p *= np.exp(-scaled_update)

            # Recheck the free-node charge balance after updating potential and its carrier
            # response.
            if log or maximum_correction <= potential_tolerance:
                residual = self.calculate_residual(state)
                charge_error = np.max(np.abs(residual[free_nodes]), initial=0.0)

                if log:
                    log.row(iteration, "G", potential=maximum_correction, charge=charge_error)

                if maximum_correction <= potential_tolerance and charge_error <= charge_tolerance:
                    break
