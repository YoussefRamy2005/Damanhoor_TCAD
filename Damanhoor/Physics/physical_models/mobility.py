# physical_models/mobility.py

from Physics import constants
from Physics.materials import silicon
import numpy as np
def calculate_node_Low_Field_mobility(total_impurity, mu0=None, carrier_type='n'):
    """
    Calculate the low-field mobility for a given doping concentration using the Arora model.
    Takes 'mu0' (the integrated max/base mobility) as an argument.
    """
    if carrier_type == 'n':
        params = silicon.arora_n
    elif carrier_type == 'p':
        params = silicon.arora_p
    else:
        raise ValueError("carrier_type must be 'n' or 'p'")
    t_ratio = constants.SimState.T / 300.0
    mu1_T = params['mu1'] * (t_ratio ** params['alpha'])
    mu2_T = params['mu2'] * (t_ratio ** params['beta'])
    N_crit_T = params['N_crit'] * (t_ratio ** params['gamma'])
    mu = mu1_T + mu2_T / (1.0 + (abs(total_impurity) / N_crit_T))
    return mu


def calculate_node_diffusion_coefficient(mu_node):
    """
    Calculate the diffusion coefficient for a given mobility using the Einstein relation.
    Dynamically fetches the thermal voltage (VT) based on the current simulation temperature.
    """
    current_VT = constants.SimState.VT
    D = mu_node * current_VT  # D = mu * VT
    return D

def get_saturation_velocity(carrier_type='n', T_lattice=None):
    """
    Temperature-dependent saturation velocity (ATLAS Eqs. 3-339, 3-340),
    evaluated at the lattice temperature.
    """
    T = constants.SimState.T if T_lattice is None else T_lattice
    if carrier_type == 'n':
        return silicon.alpha_fld_n / (1.0 + silicon.theta_fld_n * np.exp(T / silicon.tnom_fld_n))
    elif carrier_type == 'p':
        return silicon.alpha_fld_p / (1.0 + silicon.theta_fld_p * np.exp(T / silicon.tnom_fld_p))
    raise ValueError("carrier_type must be 'n' or 'p'")


def get_caughey_thomas_beta(carrier_type='n', use_canali=False, T_lattice=None):
    """
    BETAN / BETAP of the Caughey-Thomas model. With the Canali modification
    (ATLAS Eq. 3-341) beta depends on the LATTICE temperature.
    """
    T = constants.SimState.T if T_lattice is None else T_lattice
    if carrier_type == 'n':
        return (silicon.n_beta0 * (T / 300.0) ** silicon.n_betaexp) if use_canali else silicon.beta_n
    elif carrier_type == 'p':
        return (silicon.p_beta0 * (T / 300.0) ** silicon.p_betaexp) if use_canali else silicon.beta_p
    raise ValueError("carrier_type must be 'n' or 'p'")


def calculate_field_dependent_mobility(mu_low_field, E_field, carrier_type='n', use_canali=False):
    """
    Calculate the field-dependent mobility using the Caughey-Thomas model
    (ATLAS Eq. 3-337/3-338). Used by the drift-diffusion solvers.
    """
    v_sat = get_saturation_velocity(carrier_type)
    beta = get_caughey_thomas_beta(carrier_type, use_canali)
    abs_E_field = np.abs(E_field)
    mu_high_field = mu_low_field / (1.0 + (mu_low_field * abs_E_field / v_sat) ** beta) ** (1.0 / beta)
    return mu_high_field


def _smooth_positive(x, eps=1e-3):
    """Smooth, complex-step-safe approximation of max(x, 0) (eps in Kelvin)."""
    return 0.5 * (x + np.sqrt(x * x + eps * eps))


def calculate_carrier_temperature_dependent_mobility(mu_low_field, T_carrier, carrier_type='n',
                                                     tau_mob=None, use_canali=False, T_lattice=None):
    """
    Carrier-temperature dependent mobility for the Energy Balance / Hydrodynamic
    model (ATLAS EVSATMOD=0, Eqs. 3-349..3-354).

    The Caughey-Thomas velocity saturation model is driven by the effective
    field that heats a homogeneous sample to the local carrier temperature
    (Eqs. 3-347/3-348). Solving that homogeneous energy balance gives:

        mu = mu0 / (1 + X^beta)^(1/beta)
        X^beta = 1/2 * [ (a*dT)^beta + sqrt( (a*dT)^(2beta) + 4 (a*dT)^beta ) ]
        a = 3/2 * k_B * mu0 / (q * VSAT^2 * TAUMOB),     dT = T_carrier - T_lattice

    (The '-4' printed in Eq. 3-351 of the manual is a typesetting error; '+4'
    is the exact solution of Eq. 3-347 for beta = 1 and beta = 2.)

    The function only uses analytic numpy operations so that it can be
    differentiated with the complex-step method by the hydrodynamic Jacobian.
    """
    TL = constants.SimState.T if T_lattice is None else T_lattice
    if tau_mob is None:
        tau_mob = silicon.taumob_el if carrier_type == 'n' else silicon.taumob_ho
    v_sat = get_saturation_velocity(carrier_type, TL)
    beta = get_caughey_thomas_beta(carrier_type, use_canali, TL)

    # k_B/q in V/K equals constants.K_B (eV/K)
    alpha = 1.5 * constants.K_B * mu_low_field / (v_sat ** 2 * tau_mob)   # 1/K
    a = alpha * _smooth_positive(T_carrier - TL)
    a_b = a ** beta
    X_b = 0.5 * (a_b + np.sqrt(a_b * a_b + 4.0 * a_b))
    return mu_low_field / (1.0 + X_b) ** (1.0 / beta)


def calculate_effective_field_from_temperature(T_carrier, carrier_type='n', lrel=None, T_lattice=None):
    """
    Effective electric field of the Toyabe model (ATLAS Eqs. 3-488, 3-489):
        E_eff = 3/2 * k_B * T_carrier / (q * LREL)
    LREL defaults to VSAT * TAUREL (Eqs. 3-490, 3-491).
    """
    if lrel is None:
        TL = constants.SimState.T if T_lattice is None else T_lattice
        tau = silicon.taurel_el if carrier_type == 'n' else silicon.taurel_ho
        lrel = get_saturation_velocity(carrier_type, TL) * tau
    return 1.5 * constants.K_B * T_carrier / lrel
