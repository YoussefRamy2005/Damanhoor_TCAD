from dataclasses import dataclass
import numpy as np
from Physics import constants

DEFAULT_TOL_PHI_RHS = -26.0
DEFAULT_TOL_CARRIER_RHS = -17.3
DEFAULT_TOL_RHS_REL = 1e-11
DEFAULT_CLIMIT = 1.0e4
UM_PER_CM_DEPTH = 1e-4


@dataclass(frozen=True)
class RHSToleranceConfig:
    phi_abs: float
    phi_log: float
    n_abs: float
    n_log: float
    p_abs: float
    p_log: float
    rtol: float
    area_um: np.ndarray


@dataclass(frozen=True)
class RHSStatus:
    err_phi: float
    phi_ok: bool
    err_n: float
    n_ok: bool
    err_p: float
    p_ok: bool

    @property
    def all_ok(self):
        return self.phi_ok and self.n_ok and self.p_ok

    @property
    def errors(self):
        return (self.err_phi, self.err_n, self.err_p)


def cv_area_um(state):
    """Return per-node control-volume area scaled to 1 um depth (cm^3 -> cm^2/um)."""
    cv_x = np.where(state.cv_x > 0.0, state.cv_x, UM_PER_CM_DEPTH)
    cv_y = np.where(state.cv_y > 0.0, state.cv_y, UM_PER_CM_DEPTH)
    return cv_x * cv_y * UM_PER_CM_DEPTH


def resolve_rhs_tolerance(tol_rhs):
    """Convert log10-exponent (<= 0) or positive linear RHS tolerance into (linear, log10)."""
    val = float(tol_rhs)
    if val <= 0.0:
        return float(10.0 ** val), val
    return val, float(np.log10(val))


def build_rhs_config(
    state,
    tol_phi_rhs=DEFAULT_TOL_PHI_RHS,
    tol_n_rhs=DEFAULT_TOL_CARRIER_RHS,
    tol_p_rhs=DEFAULT_TOL_CARRIER_RHS,
    tol_rhs_rel=DEFAULT_TOL_RHS_REL,
):
    """Resolve Poisson/electron/hole RHS tolerances and CV area once per solver call."""
    phi_abs, phi_log = resolve_rhs_tolerance(tol_phi_rhs)
    n_abs, n_log = resolve_rhs_tolerance(tol_n_rhs)
    p_abs, p_log = resolve_rhs_tolerance(tol_p_rhs)
    return RHSToleranceConfig(
        phi_abs=phi_abs,
        phi_log=phi_log,
        n_abs=n_abs,
        n_log=n_log,
        p_abs=p_abs,
        p_log=p_log,
        rtol=float(tol_rhs_rel),
        area_um=cv_area_um(state),
    )


def evaluate_rhs_residual(residual, area_um, tol_abs, scale=None, rtol=DEFAULT_TOL_RHS_REL):
    """
    Evaluate max physical RHS norm (C/um or A/um) and hybrid convergence check.

    A node passes when |F_i| * area_um_i <= tol_abs + rtol * |scale_i| * area_um_i,
    so strict absolute tolerances govern low-density nodes while float64 roundoff
    noise on high-doping nodes is bounded by rtol.
    """
    res_arr = np.asarray(residual, dtype=float)
    if not np.isfinite(res_arr).all():
        return float("inf"), False

    rhs_phys = np.abs(res_arr) * area_um
    err_rhs = float(np.max(rhs_phys, initial=0.0))

    if scale is None or rtol <= 0.0:
        converged = err_rhs < tol_abs
    else:
        scale_arr = np.asarray(scale, dtype=float)
        if not np.isfinite(scale_arr).all():
            return err_rhs, False
        node_tol = tol_abs + float(rtol) * np.abs(scale_arr) * area_um
        converged = bool(np.all(rhs_phys <= node_tol))

    return err_rhs, converged


def compute_carrier_floor(state, physics_engine=None, climit=DEFAULT_CLIMIT, clim_dd=None):
    """
    Compute the ATLAS carrier X-norm floor C0 = CLIM.DD (cm^-3) on semiconductor nodes
    (Silvaco ATLAS User's Manual §21.5.7, p. 1088, Eqs. 20-2 & 20-3):

        c* = (Nc * Nv)^(1/4)
        C0 = CLIM.DD = CLIMIT * c*    (default CLIMIT = 1e4)

    If `clim_dd` is provided explicitly (in cm^-3), it overrides `climit * c*`.
    """
    semi = state.non_oxide_idx
    if clim_dd is not None:
        val = float(clim_dd)
        if not np.isfinite(val) or val <= 0.0:
            raise ValueError(f"clim_dd must be a positive finite number, got {clim_dd!r}.")
        return np.full(semi.size, val, dtype=float)

    climit_val = float(climit)
    if not np.isfinite(climit_val) or climit_val <= 0.0:
        raise ValueError(f"climit must be a positive finite number, got {climit!r}.")

    if semi.size == 0:
        return np.empty(0, dtype=float)

    c_star = None
    if getattr(state, "Nc", None) is not None and getattr(state, "Nv", None) is not None:
        nc_semi = np.asarray(state.Nc[semi], dtype=float)
        nv_semi = np.asarray(state.Nv[semi], dtype=float)
        valid = (nc_semi > 0.0) & (nv_semi > 0.0)
        if np.all(valid):
            c_star = (nc_semi * nv_semi) ** 0.25
        elif np.any(valid):
            fallback = (
                (float(physics_engine.Nc) * float(physics_engine.Nv)) ** 0.25
                if physics_engine is not None and physics_engine.Nc > 0.0 and physics_engine.Nv > 0.0
                else float(np.min((nc_semi[valid] * nv_semi[valid]) ** 0.25))
            )
            c_star = np.where(valid, np.maximum(nc_semi * nv_semi, 0.0) ** 0.25, fallback)

    if c_star is None:
        if physics_engine is not None and physics_engine.Nc > 0.0 and physics_engine.Nv > 0.0:
            c_star = np.full(
                semi.size,
                (float(physics_engine.Nc) * float(physics_engine.Nv)) ** 0.25,
                dtype=float,
            )
        else:
            raise ValueError("Cannot compute ATLAS carrier floor: Nc and Nv are unavailable.")

    return climit_val * c_star


def compute_carrier_x_errors(state, n_curr, p_curr, n_new, p_new, carrier_floor):
    """
    Evaluate relative carrier X-norms (Silvaco ATLAS Manual §21.5.7, p. 1088, Eq. 20-1):

        eps_C = max_m |C_m^(K+1) - C_m^K| / max(C0_m, C_m^K)

    over semiconductor nodes, plus exact relative scaling on active Schottky vsurf nodes.
    """
    semi = state.non_oxide_idx
    if semi.size:
        err_n = float(np.max(np.abs(n_new[semi] - n_curr[semi]) / np.maximum(n_curr[semi], carrier_floor)))
        err_p = float(np.max(np.abs(p_new[semi] - p_curr[semi]) / np.maximum(p_curr[semi], carrier_floor)))
    else:
        err_n = 0.0
        err_p = 0.0

    # Active Schottky thermionic-emission nodes govern terminal current directly even
    # when their equilibrium density lies far below the bulk CLIM.DD floor.
    s_idx = state.schottky_vsurf_true_nodes
    if s_idx.size:
        active = state.schottky_vsurf_mask
        n_scale_s = np.maximum(np.maximum(n_curr[s_idx], state.schottky_n_bnd[active]), constants.CARRIER_FLOOR)
        p_scale_s = np.maximum(np.maximum(p_curr[s_idx], state.schottky_p_bnd[active]), constants.CARRIER_FLOOR)
        err_n = max(err_n, float(np.max(np.abs(n_new[s_idx] - n_curr[s_idx]) / n_scale_s)))
        err_p = max(err_p, float(np.max(np.abs(p_new[s_idx] - p_curr[s_idx]) / p_scale_s)))

    return err_n, err_p


def format_silvaco_log(err, tol, converged=None):
    """Format an error norm in Silvaco log10 notation with a trailing '*' when converged."""
    if not np.isfinite(err):
        return "  inf "
    val = np.log10(err) if err > 1e-30 else -30.0
    is_ok = (err < tol) if converged is None else bool(converged)
    mark = "*" if is_ok else " "
    return f"{val:5.1f}{mark}"
