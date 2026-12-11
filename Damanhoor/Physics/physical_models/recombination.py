# physical_models/recombination.py

import numpy as np
from Physics import constants
from Physics.materials import silicon

def calculate_tau_node(total_impurity, tau_n0, tau_p0):
    """Pure math for concentration-dependent lifetimes using integrated base tau0."""
    N_ref_tau = silicon.N_ref_tau
    abs_dop = abs(total_impurity)
    
    tau_n = tau_n0 / (1.0 + (abs_dop / N_ref_tau))
    tau_p = tau_p0 / (1.0 + (abs_dop / N_ref_tau))
    return tau_n, tau_p

SRH_DENOM_FLOOR = 1e-100


def _compute_srh_denominator(n, p, nie, tau_n, tau_p):
    """Return clamped SRH denominator (>= SRH_DENOM_FLOOR) and clamp mask."""
    VT = constants.SimState.VT
    n1 = nie * np.exp(silicon.E_trap / VT)
    p1 = nie * np.exp(-silicon.E_trap / VT)
    denom_raw = tau_p * (n + n1) + tau_n * (p + p1)
    clamped = denom_raw < SRH_DENOM_FLOOR
    denom = np.maximum(denom_raw, SRH_DENOM_FLOOR)
    return denom, clamped


def calculate_srh_recombination(n, p, nie, tau_n, tau_p, carrier_type='n'):
    """Pure math for unscaled SRH Recombination Gummel components (diag in s^-1, b in cm^-3/s)."""
    main_diag = np.zeros_like(n, dtype=float)
    b_vec = np.zeros_like(n, dtype=float)
    denom, _ = _compute_srh_denominator(n, p, nie, tau_n, tau_p)

    if carrier_type == 'n':
        main_diag += p / denom
    elif carrier_type == 'p':
        main_diag += n / denom
    else:
        raise ValueError("carrier_type must be 'n' or 'p'")

    b_vec += (nie**2) / denom

    return main_diag, b_vec


def calculate_direct_recombination(n, p, nie, carrier_type='n'):
    """Pure math for unscaled Direct Recombination Gummel components (diag in s^-1, b in cm^-3/s)."""
    main_diag = np.zeros_like(n, dtype=float)
    b_vec = np.zeros_like(n, dtype=float)
    C_direct = silicon.C_direct

    if carrier_type == 'n':
        main_diag += C_direct * p
    elif carrier_type == 'p':
        main_diag += C_direct * n
    else:
        raise ValueError("carrier_type must be 'n' or 'p'")

    b_vec += C_direct * (nie**2)

    return main_diag, b_vec


def calculate_auger_recombination(n, p, nie, carrier_type='n'):
    """Pure math for unscaled Auger Recombination Gummel components (diag in s^-1, b in cm^-3/s)."""
    main_diag = np.zeros_like(n, dtype=float)
    b_vec = np.zeros_like(n, dtype=float)
    Cn = silicon.Cn_auger
    Cp = silicon.Cp_auger
    auger_prefactor = Cn * n + Cp * p

    if carrier_type == 'n':
        main_diag += auger_prefactor * p
    elif carrier_type == 'p':
        main_diag += auger_prefactor * n
    else:
        raise ValueError("carrier_type must be 'n' or 'p'")

    b_vec += auger_prefactor * (nie**2)

    return main_diag, b_vec


def calculate_SRH_recombination_newton(n, p, nie, tau_n, tau_p):
    """Calculates SRH recombination rate and its analytical derivatives for Newton solver."""
    np_diff = n * p - nie**2
    denom, clamped = _compute_srh_denominator(n, p, nie, tau_n, tau_p)
    denom_sq = denom**2

    # Rate
    R_srh = np_diff / denom

    # Derivatives (treat clamped denominator as constant when floor is active)
    dR_dn = np.where(clamped, p / denom, (p * denom - np_diff * tau_p) / denom_sq)
    dR_dp = np.where(clamped, n / denom, (n * denom - np_diff * tau_n) / denom_sq)

    return R_srh, dR_dn, dR_dp


def calculate_direct_recombination_newton(n, p, nie):
    """Calculates Direct (radiative) recombination rate and its analytical derivatives."""
    C_direct = silicon.C_direct
    np_diff = n * p - nie**2

    # Rate
    R_dir = C_direct * np_diff

    # Derivatives
    dR_dn = C_direct * p
    dR_dp = C_direct * n

    return R_dir, dR_dn, dR_dp


def calculate_Auger_recombination_newton(n, p, nie):
    """Calculates Auger recombination rate and its analytical derivatives."""
    # Silicon Auger coefficients (in cm^6/s)
    Cn = silicon.Cn_auger 
    Cp = silicon.Cp_auger 
    
    np_diff = n * p - nie**2
    auger_prefactor = (Cn * n + Cp * p)
    
    # Rate
    R_aug = auger_prefactor * np_diff
    
    # Derivatives
    dR_dn = Cn * np_diff + auger_prefactor * p
    dR_dp = Cp * np_diff + auger_prefactor * n
    
    return R_aug, dR_dn, dR_dp