# state_dependent_models.py

import numpy as np
from Physics import constants

# Import the pure physical model functions
from Physics.physics_engine import PhysicsEngine


class StateDependentModels:
    def __init__(self, state, config, adapter):
        """
        Initializes the state-dependent model updater.
        Extracts base low-field mobilities from the initial diffusivities 
        provided by the mesh generator.
        """
        self.state = state
        self.config = config
        self.physics_engine = PhysicsEngine(config)
        
        # Store per-side FVM weights and unscaled low-field mobilities so Caughey-Thomas
        # is evaluated on each sub-control volume before FVM averaging.
        initial_VT = constants.SimState.VT

        if hasattr(adapter, 'fvm_w1_x'):
            self.w1_x, self.w2_x = adapter.fvm_w1_x, adapter.fvm_w2_x
            self.mu_n1_x, self.mu_n2_x = adapter.fvm_mu_n1_x, adapter.fvm_mu_n2_x
            self.mu_p1_x, self.mu_p2_x = adapter.fvm_mu_p1_x, adapter.fvm_mu_p2_x
        else:
            self.w1_x = np.ones_like(adapter.Dn_x)
            self.w2_x = np.zeros_like(adapter.Dn_x)
            self.mu_n1_x, self.mu_n2_x = adapter.Dn_x / initial_VT, np.zeros_like(adapter.Dn_x)
            self.mu_p1_x, self.mu_p2_x = adapter.Dp_x / initial_VT, np.zeros_like(adapter.Dp_x)

        if adapter.Ny > 1:
            if hasattr(adapter, 'fvm_w1_y'):
                self.w1_y, self.w2_y = adapter.fvm_w1_y, adapter.fvm_w2_y
                self.mu_n1_y, self.mu_n2_y = adapter.fvm_mu_n1_y, adapter.fvm_mu_n2_y
                self.mu_p1_y, self.mu_p2_y = adapter.fvm_mu_p1_y, adapter.fvm_mu_p2_y
            else:
                self.w1_y = np.ones_like(adapter.Dn_y)
                self.w2_y = np.zeros_like(adapter.Dn_y)
                self.mu_n1_y, self.mu_n2_y = adapter.Dn_y / initial_VT, np.zeros_like(adapter.Dn_y)
                self.mu_p1_y, self.mu_p2_y = adapter.Dp_y / initial_VT, np.zeros_like(adapter.Dp_y)
        else:
            self.w1_y = self.w2_y = None
            self.mu_n1_y = self.mu_n2_y = None
            self.mu_p1_y = self.mu_p2_y = None

    def update_all_state_dependent_models(self, phi, n, p, *, linearize=False):
        """Refresh edge diffusivities and optionally return their Newton slopes."""
        linearize = linearize and self.config.field_dependent_mobility
        diffusivities, derivatives = self._evaluate_transport(phi, linearize)
        self.state.Dn_x, self.state.Dn_y, self.state.Dp_x, self.state.Dp_y = diffusivities
        return derivatives

    def update_transport_coefficients(self, phi):
        """Return field-dependent diffusivities in the order Dn_x, Dn_y, Dp_x, Dp_y."""
        diffusivities, _ = self._evaluate_transport(phi, linearize=False)
        return diffusivities

    def _evaluate_transport(self, phi, linearize):
        (Dn_x, Dp_x), (dDn_x, dDp_x) = self._axis_diffusivities(
            np.diff(phi), self.state.dx,
            (self.w1_x, self.w2_x), (self.mu_n1_x, self.mu_n2_x), (self.mu_p1_x, self.mu_p2_x),
            linearize,
        )
        Dn_y = Dp_y = dDn_y = dDp_y = None
        if self.state.Ny > 1:
            nx = self.state.Nx
            (Dn_y, Dp_y), (dDn_y, dDp_y) = self._axis_diffusivities(
                phi[nx:] - phi[:-nx], self.state.dy,
                (self.w1_y, self.w2_y), (self.mu_n1_y, self.mu_n2_y), (self.mu_p1_y, self.mu_p2_y),
                linearize,
            )

        derivatives = ((dDn_x, dDn_y), (dDp_x, dDp_y)) if linearize else None
        return (Dn_x, Dn_y, Dp_x, Dp_y), derivatives

    def _axis_diffusivities(self, delta_phi, spacing, weights, electron_mobility, hole_mobility, linearize):
        """Average each edge's two sub-volumes and differentiate by phi_end - phi_start."""
        valid_edges = spacing > 0
        field = np.divide(np.abs(delta_phi), spacing, out=np.zeros_like(spacing), where=valid_edges)
        thermal_voltage = constants.SimState.VT
        if linearize:
            # At zero drop use the symmetric slope of the absolute field.
            dfield_ddrop = np.divide(np.sign(delta_phi), spacing, out=np.zeros_like(spacing), where=valid_edges)
            # dfield_ddrop = np.divide(1.0, spacing, out=np.zeros_like(spacing), where=valid_edges)

        diffusivities = []
        derivatives = []
        w1, w2 = weights
        for carrier, (mu_low_1, mu_low_2) in (('n', electron_mobility), ('p', hole_mobility)):
            mu1 = self.physics_engine.get_field_dependent_mobility(mu_low_1, field, carrier, linearize=linearize)
            mu2 = self.physics_engine.get_field_dependent_mobility(mu_low_2, field, carrier, linearize=linearize)
            derivative = None
            if linearize:
                mu1, dmu1 = mu1
                mu2, dmu2 = mu2
                derivative = thermal_voltage * (w1 * dmu1 + w2 * dmu2) * dfield_ddrop
            diffusivities.append((w1 * mu1 + w2 * mu2) * thermal_voltage)
            derivatives.append(derivative)
        return diffusivities, derivatives
