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

def calculate_srh_recombination(n, p, nie, tau_n, tau_p, carrier_type='n'):
    """Pure math for SRH Recombination components."""
    main_diag = np.zeros_like(n)
    b_vec = np.zeros_like(n)
    q = constants.q
    VT = constants.SimState.VT
    n1 = nie * np.exp(silicon.E_trap / VT)
    p1 = nie * np.exp(-silicon.E_trap / VT)
    denom = tau_p * (n + n1) + tau_n * (p + p1)
    denom = np.maximum(denom, 1e-20)
    
    if carrier_type == 'n':
        main_diag += (q * p / denom)
    else:
        main_diag += (q * n / denom)
        
    b_vec += q * (nie**2) / denom
    
    return main_diag, b_vec

def calculate_direct_recombination(n, p, nie, carrier_type='n'):
    """Pure math for Direct Recombination components."""
    main_diag = np.zeros_like(n)
    b_vec = np.zeros_like(n)
    q = constants.q
    C_direct = silicon.C_direct

    if carrier_type == 'n':
        main_diag += q * C_direct * p
    else:
        main_diag += q * C_direct * n
        
    b_vec += q * C_direct * (nie**2)
    
    return main_diag, b_vec


def calculate_SRH_recombination_newton(n, p, nie, tau_n, tau_p):
    """Calculates SRH recombination rate and its analytical derivatives for Newton solver."""
    VT = constants.SimState.VT
    n1 = nie * np.exp(silicon.E_trap / VT)
    p1 = nie * np.exp(-silicon.E_trap / VT)

    np_diff = n * p - nie**2
    denom = tau_p * (n + n1) + tau_n * (p + p1) + 1e-20
    denom_sq = denom**2

    # Rate
    R_srh = np_diff / denom

    # Derivatives
    dR_dn = (p * denom - np_diff * tau_p) / denom_sq
    dR_dp = (n * denom - np_diff * tau_n) / denom_sq

    return R_srh, dR_dn, dR_dp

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

def calculate_Auger_components_newton(n, p, nie):
    """
    Auger recombination split into the electron (Cn n (np - nie^2)) and hole
    (Cp p (np - nie^2)) channels, with derivatives. Needed by the energy-loss
    rates of the hydrodynamic model (ATLAS Eqs. 3-157..3-159: R_n^A, R_p^A).
    Returns (R_n, dRn_dn, dRn_dp, R_p, dRp_dn, dRp_dp).
    """
    Cn = silicon.Cn_auger
    Cp = silicon.Cp_auger
    np_diff = n * p - nie**2
    R_n = Cn * n * np_diff
    R_p = Cp * p * np_diff
    dRn_dn = Cn * (np_diff + n * p)
    dRn_dp = Cn * n * n
    dRp_dn = Cp * p * p
    dRp_dp = Cp * (np_diff + n * p)
    return R_n, dRn_dn, dRn_dp, R_p, dRp_dn, dRp_dp
