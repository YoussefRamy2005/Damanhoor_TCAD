import numpy as np

# Minimum semiconductor carrier density retained after exponential updates so
# deeply depleted / high-doping Fermi-Dirac minority nodes never underflow to 0.0.
UNDERFLOW_CARRIER_FLOOR = 1e-300


# =============================================================================
# 1. Log-Density Step Extraction
# =============================================================================
def _compute_log_density_steps(dx_phi, dx_var_n, dx_var_p, solving_variable, VT, semi_idx):
    """Return per-node (log_n_step, log_p_step) and their max magnitudes on semiconductor nodes."""
    if solving_variable == 'QUASI_FERMI':
        log_n_step = (dx_phi - dx_var_n) / VT
        log_p_step = (dx_var_p - dx_phi) / VT
    else:
        log_n_step = dx_var_n
        log_p_step = dx_var_p

    max_ln_n = float(np.max(np.abs(log_n_step[semi_idx]), initial=0.0))
    max_ln_p = float(np.max(np.abs(log_p_step[semi_idx]), initial=0.0))
    return log_n_step, log_p_step, max_ln_n, max_ln_p


# =============================================================================
# 2. Modular Damping & Clamping Methods
# =============================================================================
def damp_coupled_direction(
    dx_phi,
    dx_var_n,
    dx_var_p,
    raw_max_dphi,
    max_step,
    max_ln_n,
    max_ln_p,
    max_log_density_step,
):
    """
    Global directional damping for exponential carrier coordinates.
    Scales (dx_phi, dx_var_n, dx_var_p) by one common step_fraction <= 1.0
    so the coupled Newton search direction is preserved everywhere.
    """
    largest_log_step = max(max_ln_n, max_ln_p)
    phi_ratio = raw_max_dphi / max_step
    n_ratio = max_ln_n / max_log_density_step
    p_ratio = max_ln_p / max_log_density_step
    max_ratio = max(1.0, phi_ratio, n_ratio, p_ratio)
    step_fraction = 1.0 / max_ratio

    limit_reason = "-"
    if step_fraction < 1.0:
        if phi_ratio >= n_ratio and phi_ratio >= p_ratio:
            limit_reason = "dphi"
        elif n_ratio >= p_ratio:
            limit_reason = "dln_n"
        else:
            limit_reason = "dln_p"

    return {
        'dx_phi':           dx_phi * step_fraction,
        'dx_var_n':         dx_var_n * step_fraction,
        'dx_var_p':         dx_var_p * step_fraction,
        'step_fraction':    step_fraction,
        'limit_reason':     limit_reason,
        'largest_log_step': largest_log_step,
        'raw_max_dphi':     raw_max_dphi,
    }


def clamp_elementwise_log(
    dx_phi,
    log_n_step,
    log_p_step,
    solving_variable,
    VT,
    raw_max_dphi,
    max_step,
    max_log_elem,
    largest_log_step,
):
    """
    Per-node element-wise potential and log-density clamping.
    Prevents a single depleted node with a large dln jump (e.g. near avalanche
    breakdown) from stalling the entire mesh; uses pre-clip log steps so rigid
    quasi-Fermi shifts stay exact.
    """
    limit_reason = "-"
    if raw_max_dphi > max_step:
        limit_reason = "clip_phi"
    elif largest_log_step > max_log_elem:
        limit_reason = "clip_ln"

    dx_phi_clamped = np.clip(dx_phi, -max_step, max_step)
    log_n_clamped = np.clip(log_n_step, -max_log_elem, max_log_elem)
    log_p_clamped = np.clip(log_p_step, -max_log_elem, max_log_elem)

    if solving_variable == 'QUASI_FERMI':
        dx_var_n = dx_phi_clamped - VT * log_n_clamped
        dx_var_p = dx_phi_clamped + VT * log_p_clamped
    else:
        dx_var_n = log_n_clamped
        dx_var_p = log_p_clamped

    return {
        'dx_phi':           dx_phi_clamped,
        'dx_var_n':         dx_var_n,
        'dx_var_p':         dx_var_p,
        'step_fraction':    1.0,
        'limit_reason':     limit_reason,
        'largest_log_step': largest_log_step,
        'raw_max_dphi':     raw_max_dphi,
    }


def clamp_potential_only(dx_phi, dx_var_n, dx_var_p, raw_max_dphi, max_step):
    """Element-wise potential clamping for LINEAR and SLOTBOOM coordinates."""
    limit_reason = "clip_phi" if raw_max_dphi > max_step else "-"
    return {
        'dx_phi':           np.clip(dx_phi, -max_step, max_step),
        'dx_var_n':         dx_var_n,
        'dx_var_p':         dx_var_p,
        'step_fraction':    1.0,
        'limit_reason':     limit_reason,
        'largest_log_step': 0.0,
        'raw_max_dphi':     raw_max_dphi,
    }


# =============================================================================
# 3. Step-Limiting Router
# =============================================================================
def limit_newton_step(
    dx,
    state,
    solving_variable,
    VT,
    has_field_mobility,
    use_elementwise_clamp=False,
):
    """Select and apply the appropriate damping/clamping method to raw Newton step dx."""
    dx_phi = dx[0::3]
    dx_var_n = dx[1::3]
    dx_var_p = dx[2::3]

    max_step = 5.0 * VT
    raw_max_dphi = float(np.max(np.abs(dx_phi)))

    if solving_variable not in ('LOGARITHMIC', 'QUASI_FERMI'):
        return clamp_potential_only(dx_phi, dx_var_n, dx_var_p, raw_max_dphi, max_step)

    log_n_step, log_p_step, max_ln_n, max_ln_p = _compute_log_density_steps(
        dx_phi, dx_var_n, dx_var_p, solving_variable, VT, state.non_oxide_idx
    )

    if use_elementwise_clamp:
        return clamp_elementwise_log(
            dx_phi,
            log_n_step,
            log_p_step,
            solving_variable,
            VT,
            raw_max_dphi,
            max_step,
            max_log_elem=5.0,
            largest_log_step=max(max_ln_n, max_ln_p),
        )

    max_log_density_step = 2.0 if has_field_mobility else 5.0
    return damp_coupled_direction(
        dx_phi,
        dx_var_n,
        dx_var_p,
        raw_max_dphi,
        max_step,
        max_ln_n,
        max_ln_p,
        max_log_density_step,
    )


# =============================================================================
# 4. Variable-Space State Update
# =============================================================================
def apply_variable_update(
    state,
    solving_variable,
    phi_curr,
    n_curr,
    p_curr,
    dx_phi,
    dx_var_n,
    dx_var_p,
    VT,
):
    """Map limited Newton step (dx_phi, dx_var_n, dx_var_p) back to physical (phi, n, p)."""
    phi_new = phi_curr + dx_phi

    if solving_variable == 'LINEAR':
        n_new = n_curr + dx_var_n
        p_new = p_curr + dx_var_p
    elif solving_variable == 'LOGARITHMIC':
        n_new = np.maximum(n_curr * np.exp(dx_var_n), UNDERFLOW_CARRIER_FLOOR)
        p_new = np.maximum(p_curr * np.exp(dx_var_p), UNDERFLOW_CARRIER_FLOOR)
    elif solving_variable == 'QUASI_FERMI':
        n_new = np.maximum(n_curr * np.exp((dx_phi - dx_var_n) / VT), UNDERFLOW_CARRIER_FLOOR)
        p_new = np.maximum(p_curr * np.exp((dx_var_p - dx_phi) / VT), UNDERFLOW_CARRIER_FLOOR)
    elif solving_variable == 'SLOTBOOM':
        semi = state.non_oxide_idx
        n_new = np.zeros_like(n_curr)
        p_new = np.zeros_like(p_curr)
        n_new[semi] = (
            n_curr[semi] * np.exp(dx_phi[semi] / VT)
            + state.nie[semi] * dx_var_n[semi] * np.exp(phi_new[semi] / VT)
        )
        p_new[semi] = (
            p_curr[semi] * np.exp(-dx_phi[semi] / VT)
            + state.nie[semi] * dx_var_p[semi] * np.exp(-phi_new[semi] / VT)
        )
    else:
        raise ValueError(f"Unsupported solving_variable: {solving_variable!r}")

    n_new[state.oxide_idx] = 0.0
    p_new[state.oxide_idx] = 0.0
    return phi_new, n_new, p_new
