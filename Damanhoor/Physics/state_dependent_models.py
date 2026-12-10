# state_dependent_models.py

from dataclasses import dataclass
import numpy as np
from Physics import constants

# Import the pure physical model functions
from Physics.physics_engine import PhysicsEngine


@dataclass
class CarrierTransportDerivatives:
    """Edge diffusivity derivatives w.r.t. endpoint potential drop and carrier densities."""
    dD_dphi_x: np.ndarray
    dD_dphi_y: np.ndarray | None
    dD_dc_start_x: np.ndarray | None = None
    dD_dc_end_x: np.ndarray | None = None
    dD_dc_start_y: np.ndarray | None = None
    dD_dc_end_y: np.ndarray | None = None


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
        linearize = (
            linearize
            and self.config.has_field_dependent_mobility
            and self.config.linearize_field_mobility
        )
        diffusivities, derivatives = self._evaluate_transport(phi, n, p, linearize)
        self.state.Dn_x, self.state.Dn_y, self.state.Dp_x, self.state.Dp_y = diffusivities
        return derivatives

    def update_transport_coefficients(self, phi, n=None, p=None):
        """Return field-dependent diffusivities in the order Dn_x, Dn_y, Dp_x, Dp_y."""
        n_vals = self.state.n if n is None else n
        p_vals = self.state.p if p is None else p
        diffusivities, _ = self._evaluate_transport(phi, n_vals, p_vals, linearize=False)
        return diffusivities

    def _evaluate_transport(self, phi, n, p, linearize):
        if self.config.field_dependent_mobility_zak:
            return self._evaluate_transport_carrier_dependent(
                phi, n, p, linearize, self.physics_engine.get_field_dependent_mobility_zak
            )
        if self.config.field_dependent_mobility_quasi:
            return self._evaluate_transport_carrier_dependent(
                phi, n, p, linearize, self.physics_engine.get_field_dependent_mobility_quasi
            )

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

        if not linearize:
            return (Dn_x, Dn_y, Dp_x, Dp_y), None

        electron_derivs = CarrierTransportDerivatives(dD_dphi_x=dDn_x, dD_dphi_y=dDn_y)
        hole_derivs = CarrierTransportDerivatives(dD_dphi_x=dDp_x, dD_dphi_y=dDp_y)
        return (Dn_x, Dn_y, Dp_x, Dp_y), (electron_derivs, hole_derivs)

    def _evaluate_transport_carrier_dependent(self, phi, n, p, linearize, mobility_fn):
        semi_mask = getattr(self.state, 'semiconductor_mask', None)
        valid_x = (semi_mask[:-1] & semi_mask[1:]) if semi_mask is not None else None
        d_ln_nie_x = getattr(self.state, 'd_ln_nie_x', 0.0)

        (Dn_x, Dp_x), (dDn_x, dDp_x) = self._axis_diffusivities_carrier_dependent(
            np.diff(phi),
            (n[:-1], n[1:]),
            (p[:-1], p[1:]),
            self.state.dx,
            (self.w1_x, self.w2_x),
            (self.mu_n1_x, self.mu_n2_x),
            (self.mu_p1_x, self.mu_p2_x),
            d_ln_nie_x,
            valid_x,
            linearize,
            mobility_fn,
        )

        Dn_y = Dp_y = None
        dDn_y = dDp_y = (None, None, None)
        if self.state.Ny > 1:
            nx = self.state.Nx
            valid_y = (semi_mask[:-nx] & semi_mask[nx:]) if semi_mask is not None else None
            d_ln_nie_y = getattr(self.state, 'd_ln_nie_y', 0.0)
            (Dn_y, Dp_y), (dDn_y, dDp_y) = self._axis_diffusivities_carrier_dependent(
                phi[nx:] - phi[:-nx],
                (n[:-nx], n[nx:]),
                (p[:-nx], p[nx:]),
                self.state.dy,
                (self.w1_y, self.w2_y),
                (self.mu_n1_y, self.mu_n2_y),
                (self.mu_p1_y, self.mu_p2_y),
                d_ln_nie_y,
                valid_y,
                linearize,
                mobility_fn,
            )

        if not linearize:
            return (Dn_x, Dn_y, Dp_x, Dp_y), None

        electron_derivs = CarrierTransportDerivatives(
            dD_dphi_x=dDn_x[0],
            dD_dphi_y=dDn_y[0],
            dD_dc_start_x=dDn_x[1],
            dD_dc_end_x=dDn_x[2],
            dD_dc_start_y=dDn_y[1],
            dD_dc_end_y=dDn_y[2],
        )
        hole_derivs = CarrierTransportDerivatives(
            dD_dphi_x=dDp_x[0],
            dD_dphi_y=dDp_y[0],
            dD_dc_start_x=dDp_x[1],
            dD_dc_end_x=dDp_x[2],
            dD_dc_start_y=dDp_y[1],
            dD_dc_end_y=dDp_y[2],
        )
        return (Dn_x, Dn_y, Dp_x, Dp_y), (electron_derivs, hole_derivs)

    def _axis_diffusivities(self, delta_phi, spacing, weights, electron_mobility, hole_mobility, linearize):
        """Average each edge's two sub-volumes and differentiate by phi_end - phi_start."""
        valid_edges = spacing > 0
        field = np.divide(np.abs(delta_phi), spacing, out=np.zeros_like(spacing), where=valid_edges)
        thermal_voltage = constants.SimState.VT
        if linearize:
            # At zero drop use the symmetric slope of the absolute field.
            dfield_ddrop = np.divide(np.sign(delta_phi), spacing, out=np.zeros_like(spacing), where=valid_edges)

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

    def _axis_diffusivities_carrier_dependent(
        self,
        delta_phi,
        n_endpoints,
        p_endpoints,
        spacing,
        weights,
        electron_mobility,
        hole_mobility,
        d_ln_nie,
        valid_edge_mask,
        linearize,
        mobility_fn,
    ):
        """Evaluate a carrier-dependent field mobility on each edge's two sub-volumes, then FVM-average."""
        thermal_voltage = constants.SimState.VT
        w1, w2 = weights
        diffusivities = []
        derivatives = []

        for carrier, (c_start, c_end), (mu_low_1, mu_low_2) in (
            ('n', n_endpoints, electron_mobility),
            ('p', p_endpoints, hole_mobility),
        ):
            res1 = mobility_fn(
                mu_low_1, delta_phi, c_start, c_end, spacing, carrier,
                d_ln_nie=d_ln_nie, valid_edge_mask=valid_edge_mask, linearize=linearize,
            )
            res2 = mobility_fn(
                mu_low_2, delta_phi, c_start, c_end, spacing, carrier,
                d_ln_nie=d_ln_nie, valid_edge_mask=valid_edge_mask, linearize=linearize,
            )
            if linearize:
                mu1, dmu1_dphi, dmu1_dc_start, dmu1_dc_end = res1
                mu2, dmu2_dphi, dmu2_dc_start, dmu2_dc_end = res2
                dD_dphi = thermal_voltage * (w1 * dmu1_dphi + w2 * dmu2_dphi)
                dD_dc_start = thermal_voltage * (w1 * dmu1_dc_start + w2 * dmu2_dc_start)
                dD_dc_end = thermal_voltage * (w1 * dmu1_dc_end + w2 * dmu2_dc_end)
                derivatives.append((dD_dphi, dD_dc_start, dD_dc_end))
            else:
                mu1, mu2 = res1, res2
                derivatives.append((None, None, None))

            diffusivities.append((w1 * mu1 + w2 * mu2) * thermal_voltage)

        return diffusivities, derivatives