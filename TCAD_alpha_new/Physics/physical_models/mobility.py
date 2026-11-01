# physical_models/mobility.py

from Physics import constants
from Physics.materials import silicon

def calculate_node_Low_Field_mobility(total_impurity, mu0, carrier_type='n'):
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

    mu_min = params['mu_min']
    N_ref = params['N_ref']
    alpha = params['alpha']

    # Here mu0 acts as the undoped maximum mobility (mu_max)
    mu = mu_min + (mu0 - mu_min) / (1.0 + (abs(total_impurity) / N_ref)**alpha)
    return mu

def calculate_node_diffusion_coefficient(mu_node):
    """
    Calculate the diffusion coefficient for a given mobility using the Einstein relation.
    Dynamically fetches the thermal voltage (VT) based on the current simulation temperature.
    """
    current_VT = constants.SimState.VT
    D = mu_node * current_VT  # D = mu * VT
    return D

def calculate_field_dependent_mobility(mu_low_field, E_field, carrier_type='n'):
    """
    Calculate the field-dependent mobility using the Caughey-Thomas model.
    """
    if carrier_type == 'n':
        v_sat = silicon.v_sat_n
        beta = silicon.beta_n
    elif carrier_type == 'p':
        v_sat = silicon.v_sat_p
        beta = silicon.beta_p
    else:
        raise ValueError("carrier_type must be 'n' or 'p'")
    
    # Use absolute value of E_field to avoid fractional power domain errors
    abs_E_field = E_field
    
    mu_high_field = mu_low_field / (1.0 + (mu_low_field * abs_E_field / v_sat)**beta)**(1.0 / beta)
    return mu_high_field