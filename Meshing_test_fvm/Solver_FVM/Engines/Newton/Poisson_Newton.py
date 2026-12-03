import numpy as np
from scipy.sparse import diags

from Physics.constants import ELEMENTARY_CHARGE
from Solver_FVM.Poisson_Assembly import assemble_poisson_charge


class PoissonNewton:
    """Evaluate the integrated Poisson row and its density derivatives."""

    def __init__(self, state, poisson_engine):

        # Reuse the geometry-only Poisson matrix and cache its magnitude for residual scaling.
        self.matrix = poisson_engine.poisson_matrix
        self.absolute_matrix = abs(self.matrix)
        self.thermal_voltage = poisson_engine.thermal_voltage

        # F_phi = A*phi - q*[A_semi*(p - n) + integrated doping].
        # These are partial derivatives with respect to the physical densities.
        mobile_charge_factor = ELEMENTARY_CHARGE * state.semiconductor_area
        self.electron_derivative = diags(mobile_charge_factor, format="csr")
        self.hole_derivative = diags(-mobile_charge_factor, format="csr")

    def compute_equation(self, state):

        # Evaluate the current charge using both physical carrier densities on semiconductor areas.
        charge = assemble_poisson_charge(state.mesher, state)
        residual = self.matrix @ state.potential - charge

        # Scale the row by its individual charge terms before coupling it to
        # continuity. The thermal voltage keeps the scale finite at flat potential.
        charge_scale = ELEMENTARY_CHARGE * (
            state.semiconductor_area * (state.n + state.p) + np.abs(state.net_doping_integral)
        )
        row_scale = self.absolute_matrix @ (np.abs(state.potential) + self.thermal_voltage) + charge_scale
        return residual, row_scale

    def get_partials(self):

        # Supply the three Poisson Jacobian blocks in potential, electron and hole order.
        return self.matrix, self.electron_derivative, self.hole_derivative
