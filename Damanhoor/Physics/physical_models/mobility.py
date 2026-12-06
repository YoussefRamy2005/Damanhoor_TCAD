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
    scaled_field = mu_low_field * np.abs(E_field) / v_sat
    saturation = 1.0 + scaled_field ** beta
    mu_high_field = mu_low_field / saturation ** (1.0 / beta)
    if not linearize:
        return mu_high_field

    dmu_dfield = -mu_high_field * (mu_low_field / v_sat) * scaled_field ** (beta - 1.0) / saturation
    return mu_high_field, dmu_dfield
