# physical_models/mobility.py

from Physics import constants
from Physics.materials import silicon
import numpy as np
def calculate_node_Low_Field_mobility(total_impurity, carrier_type='n', temperature_dependent=True):
    """
    Calculate the low-field mobility for a given doping concentration using the Arora model.
    When temperature_dependent is False, evaluates Arora at the 300 K reference temperature.
    """
    if carrier_type == 'n':
        params = silicon.arora_n
    elif carrier_type == 'p':
        params = silicon.arora_p
    else:
        raise ValueError("carrier_type must be 'n' or 'p'")
    t_ratio = (constants.SimState.T / 300.0) if temperature_dependent else 1.0
    mu1_T = params['mu1'] * (t_ratio ** params['alpha'])
    mu2_T = params['mu2'] * (t_ratio ** params['beta'])
    N_crit_T = params['N_crit'] * (t_ratio ** params['gamma'])
    mu = mu1_T + mu2_T / (1.0 + (abs(total_impurity) / N_crit_T))
    return mu


def calculate_constant_low_field_mobility(carrier_type='n', temperature_dependent=True):
    """
    Calculate doping-independent low-field mobility (Silvaco ATLAS Eqs. 3-215 and 3-216, Table 3-43).
    When temperature_dependent is False, returns the fixed 300 K MUN/MUP values.
    """
    t_ratio = (constants.SimState.T / 300.0) if temperature_dependent else 1.0
    if carrier_type == 'n':
        return silicon.mun_const * (t_ratio ** (-silicon.tmun))
    elif carrier_type == 'p':
        return silicon.mup_const * (t_ratio ** (-silicon.tmup))
    else:
        raise ValueError("carrier_type must be 'n' or 'p'")


def calculate_node_diffusion_coefficient(mu_node):
    """
    Calculate the diffusion coefficient for a given mobility using the Einstein relation.
    Dynamically fetches the thermal voltage (VT) based on the current simulation temperature.
    """
    current_VT = constants.SimState.VT
    D = mu_node * current_VT  # D = mu * VT
    return D

CARRIER_FLOOR = constants.CARRIER_FLOOR
ZAK_FIELD_EPS = 1.0  # V/cm smoothing floor so sqrt(P) has a finite slope as P -> 0+


def calculate_field_dependent_mobility(mu_low_field, E_field, carrier_type='n', *, linearize=False):
    """
    Calculate the field-dependent mobility using the Caughey-Thomas model.
    When linearizing, also return the derivative with respect to |E_field|.
    """
    use_canali = False  # Set to True to use Canali's temperature-dependent beta model
    # canali tempereture in the lattice temperature and this will be used when we solve the hydrodynamic equations.

    T = constants.SimState.T
    if carrier_type == 'n':
        v_sat = silicon.alpha_fld_n / (1.0 + silicon.theta_fld_n * np.exp(T / silicon.tnom_fld_n))
        beta = (silicon.n_beta0 * (T / 300.0) ** silicon.n_betaexp) if use_canali else silicon.beta_n
    elif carrier_type == 'p':
        v_sat = silicon.alpha_fld_p / (1.0 + silicon.theta_fld_p * np.exp(T / silicon.tnom_fld_p))
        beta = (silicon.p_beta0 * (T / 300.0) ** silicon.p_betaexp) if use_canali else silicon.beta_p
    else:
        raise ValueError("carrier_type must be 'n' or 'p'")


    mu_low = np.asarray(mu_low_field, dtype=float)
    field_mag = np.abs(np.asarray(E_field, dtype=float))
    active = np.isfinite(mu_low) & np.isfinite(field_mag) & (mu_low > 0.0)

    scaled_field = np.zeros_like(mu_low, dtype=float)
    scaled_field[active] = mu_low[active] * field_mag[active] / v_sat
    saturation = 1.0 + scaled_field ** beta
    mu_high_field = np.zeros_like(mu_low, dtype=float)
    mu_high_field[active] = mu_low[active] / (saturation[active] ** (1.0 / beta))
    if not linearize:
        return mu_high_field

    dmu_dfield = np.zeros_like(mu_low, dtype=float)
    positive_field = active & (scaled_field > 0.0)
    if np.any(positive_field):
        dmu_dfield[positive_field] = (
            -mu_high_field[positive_field]
            * (mu_low[positive_field] / v_sat)
            * (scaled_field[positive_field] ** (beta - 1.0))
            / saturation[positive_field]
        )
    if beta == 1.0:
        zero_field = active & (scaled_field == 0.0)
        dmu_dfield[zero_field] = -mu_low[zero_field] * (mu_low[zero_field] / v_sat)
    return mu_high_field, dmu_dfield


def calculate_quasi_fermi_driving_force(
    delta_phi,
    carrier_start,
    carrier_end,
    spacing,
    carrier_type='n',
    *,
    d_ln_nie=0.0,
    valid_edge_mask=None,
    linearize=False,
):
    """
    Calculate the edge-parallel quasi-Fermi driving force |d(phi_q)/dx| (Silvaco VSAT.QFN / VSAT.QFP).
    All geometric, oxide, and carrier-floor guards live here rather than in the solver.
    """
    if carrier_type == 'n':
        # phi_n = phi - VT * ln(n / nie)
        carrier_sign = -1.0
    elif carrier_type == 'p':
        # phi_p = phi + VT * ln(p / nie)
        carrier_sign = 1.0
    else:
        raise ValueError("carrier_type must be 'n' or 'p'")

    VT = constants.SimState.VT
    delta_phi_arr = np.asarray(delta_phi, dtype=float)
    c_start_arr = np.asarray(carrier_start, dtype=float)
    c_end_arr = np.asarray(carrier_end, dtype=float)
    spacing_arr = np.asarray(spacing, dtype=float)
    d_ln_nie_arr = np.broadcast_to(np.asarray(d_ln_nie, dtype=float), spacing_arr.shape)

    active = np.isfinite(spacing_arr) & (spacing_arr > 0.0) & np.isfinite(delta_phi_arr)
    if valid_edge_mask is not None:
        active = active & np.asarray(valid_edge_mask, dtype=bool)

    c_start_safe = np.where(np.isfinite(c_start_arr), np.maximum(c_start_arr, CARRIER_FLOOR), CARRIER_FLOOR)
    c_end_safe = np.where(np.isfinite(c_end_arr), np.maximum(c_end_arr, CARRIER_FLOOR), CARRIER_FLOOR)

    delta_qfp = np.zeros_like(spacing_arr, dtype=float)
    delta_qfp[active] = (
        delta_phi_arr[active]
        - carrier_sign * VT * d_ln_nie_arr[active]
        + carrier_sign * VT * np.log(c_end_safe[active] / c_start_safe[active])
    )
    driving_force = np.divide(np.abs(delta_qfp), spacing_arr, out=np.zeros_like(spacing_arr), where=active)
    if not linearize:
        return driving_force

    # At zero quasi-Fermi drop, use the symmetric zero slope.
    df_dphi_drop = np.divide(np.sign(delta_qfp), spacing_arr, out=np.zeros_like(spacing_arr), where=active)

    active_start = active & np.isfinite(c_start_arr) & (c_start_arr > CARRIER_FLOOR)
    active_end = active & np.isfinite(c_end_arr) & (c_end_arr > CARRIER_FLOOR)

    df_dc_start = np.zeros_like(spacing_arr, dtype=float)
    df_dc_end = np.zeros_like(spacing_arr, dtype=float)
    df_dc_start[active_start] = df_dphi_drop[active_start] * (-carrier_sign * VT / c_start_safe[active_start])
    df_dc_end[active_end] = df_dphi_drop[active_end] * (carrier_sign * VT / c_end_safe[active_end])
    return driving_force, df_dphi_drop, df_dc_start, df_dc_end


def calculate_field_dependent_mobility_quasi(
    mu_low_field,
    delta_phi,
    carrier_start,
    carrier_end,
    spacing,
    carrier_type='n',
    *,
    d_ln_nie=0.0,
    valid_edge_mask=None,
    linearize=False,
):
    """
    Calculate field-dependent mobility using |grad(phi_q)| as the Caughey-Thomas driving force.
    When linearizing, also return dmu/d(phi_end - phi_start), dmu/dc_start, and dmu/dc_end.
    """
    if not linearize:
        driving_force = calculate_quasi_fermi_driving_force(
            delta_phi,
            carrier_start,
            carrier_end,
            spacing,
            carrier_type,
            d_ln_nie=d_ln_nie,
            valid_edge_mask=valid_edge_mask,
            linearize=False,
        )
        return calculate_field_dependent_mobility(mu_low_field, driving_force, carrier_type, linearize=False)

    driving_force, df_dphi_drop, df_dc_start, df_dc_end = calculate_quasi_fermi_driving_force(
        delta_phi,
        carrier_start,
        carrier_end,
        spacing,
        carrier_type,
        d_ln_nie=d_ln_nie,
        valid_edge_mask=valid_edge_mask,
        linearize=True,
    )
    mu_high_field, dmu_df = calculate_field_dependent_mobility(
        mu_low_field, driving_force, carrier_type, linearize=True
    )
    return (
        mu_high_field,
        dmu_df * df_dphi_drop,
        dmu_df * df_dc_start,
        dmu_df * df_dc_end,
    )


def calculate_zak_driving_force(
    delta_phi,
    carrier_start,
    carrier_end,
    spacing,
    carrier_type='n',
    *,
    d_ln_nie=0.0,
    valid_edge_mask=None,
    linearize=False,
):
    """
    Calculate the edge-parallel Zakhleniuk driving force (Silvaco VSAT.ZAKN / VSAT.ZAKP):
        P = grad_edge(phi_q) * grad_edge(psi_eff) = (-grad_edge(phi_q)) * E_eff
        F = sqrt(P + eps^2) - eps   for P > 0, else 0.
    All geometric, oxide, carrier-floor, and zero-product guards live here.
    """
    if carrier_type == 'n':
        # phi_n = phi - VT * ln(n / nie), psi_eff_n = phi + VT * ln(nie)
        carrier_sign = -1.0
    elif carrier_type == 'p':
        # phi_p = phi + VT * ln(p / nie), psi_eff_p = phi - VT * ln(nie)
        carrier_sign = 1.0
    else:
        raise ValueError("carrier_type must be 'n' or 'p'")

    VT = constants.SimState.VT
    delta_phi_arr = np.asarray(delta_phi, dtype=float)
    c_start_arr = np.asarray(carrier_start, dtype=float)
    c_end_arr = np.asarray(carrier_end, dtype=float)
    spacing_arr = np.asarray(spacing, dtype=float)
    d_ln_nie_arr = np.broadcast_to(np.asarray(d_ln_nie, dtype=float), spacing_arr.shape)

    active = np.isfinite(spacing_arr) & (spacing_arr > 0.0) & np.isfinite(delta_phi_arr)
    if valid_edge_mask is not None:
        active = active & np.asarray(valid_edge_mask, dtype=bool)

    c_start_safe = np.where(np.isfinite(c_start_arr), np.maximum(c_start_arr, CARRIER_FLOOR), CARRIER_FLOOR)
    c_end_safe = np.where(np.isfinite(c_end_arr), np.maximum(c_end_arr, CARRIER_FLOOR), CARRIER_FLOOR)

    g_psi = np.zeros_like(spacing_arr, dtype=float)
    g_qfp = np.zeros_like(spacing_arr, dtype=float)
    if np.any(active):
        delta_psi_eff = delta_phi_arr[active] - carrier_sign * VT * d_ln_nie_arr[active]
        delta_qfp = delta_psi_eff + carrier_sign * VT * np.log(c_end_safe[active] / c_start_safe[active])
        g_psi[active] = delta_psi_eff / spacing_arr[active]
        g_qfp[active] = delta_qfp / spacing_arr[active]

    product = g_qfp * g_psi
    drift_mask = active & (product > 0.0)

    driving_force = np.zeros_like(spacing_arr, dtype=float)
    root = np.zeros_like(spacing_arr, dtype=float)
    if np.any(drift_mask):
        root[drift_mask] = np.sqrt(product[drift_mask] + ZAK_FIELD_EPS ** 2)
        driving_force[drift_mask] = root[drift_mask] - ZAK_FIELD_EPS

    if not linearize:
        return driving_force

    df_dphi_drop = np.zeros_like(spacing_arr, dtype=float)
    df_dc_start = np.zeros_like(spacing_arr, dtype=float)
    df_dc_end = np.zeros_like(spacing_arr, dtype=float)

    if np.any(drift_mask):
        dF_dP = 0.5 / root[drift_mask]
        L = spacing_arr[drift_mask]
        df_dphi_drop[drift_mask] = dF_dP * (g_qfp[drift_mask] + g_psi[drift_mask]) / L

        active_start = drift_mask & np.isfinite(c_start_arr) & (c_start_arr > CARRIER_FLOOR)
        active_end = drift_mask & np.isfinite(c_end_arr) & (c_end_arr > CARRIER_FLOOR)

        if np.any(active_start):
            df_dc_start[active_start] = (
                (0.5 / root[active_start])
                * (g_psi[active_start] / spacing_arr[active_start])
                * (-carrier_sign * VT / c_start_safe[active_start])
            )
        if np.any(active_end):
            df_dc_end[active_end] = (
                (0.5 / root[active_end])
                * (g_psi[active_end] / spacing_arr[active_end])
                * (carrier_sign * VT / c_end_safe[active_end])
            )

    return driving_force, df_dphi_drop, df_dc_start, df_dc_end


def calculate_field_dependent_mobility_zak(
    mu_low_field,
    delta_phi,
    carrier_start,
    carrier_end,
    spacing,
    carrier_type='n',
    *,
    d_ln_nie=0.0,
    valid_edge_mask=None,
    linearize=False,
):
    """
    Calculate field-dependent mobility using the Zakhleniuk drift-power driving force.
    When linearizing, also return dmu/d(phi_end - phi_start), dmu/dc_start, and dmu/dc_end.
    """
    if not linearize:
        driving_force = calculate_zak_driving_force(
            delta_phi,
            carrier_start,
            carrier_end,
            spacing,
            carrier_type,
            d_ln_nie=d_ln_nie,
            valid_edge_mask=valid_edge_mask,
            linearize=False,
        )
        return calculate_field_dependent_mobility(mu_low_field, driving_force, carrier_type, linearize=False)

    driving_force, df_dphi_drop, df_dc_start, df_dc_end = calculate_zak_driving_force(
        delta_phi,
        carrier_start,
        carrier_end,
        spacing,
        carrier_type,
        d_ln_nie=d_ln_nie,
        valid_edge_mask=valid_edge_mask,
        linearize=True,
    )
    mu_high_field, dmu_df = calculate_field_dependent_mobility(
        mu_low_field, driving_force, carrier_type, linearize=True
    )
    return (
        mu_high_field,
        dmu_df * df_dphi_drop,
        dmu_df * df_dc_start,
        dmu_df * df_dc_end,
    )
