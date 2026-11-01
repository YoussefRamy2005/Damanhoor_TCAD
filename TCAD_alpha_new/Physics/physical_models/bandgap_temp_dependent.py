# physical_models/bandgap_temp_dependent.py

from Physics import constants
from Physics.materials import silicon

def calculate_temperature_dependent_bandgap_universal(temp=None):
    """
    Calculate Eg(T) using the Universal Energy Bandgap model (Varshni).
    If 'temp' is not provided, it fetches the dynamic temperature from SimState.
    """
    # Fetch the dynamic temperature if not passed as an argument
    if temp is None:
        temp = constants.SimState.T

    # Fetch material properties
    Eg_300 = silicon.Eg_300
    Eg_alpha = silicon.Eg_alpha
    Eg_beta = silicon.Eg_beta

    # Formula: Eg(T) = EG300 + (EGALPHA * 300^2)/(300 + EGBETA) - (EGALPHA * T^2)/(T + EGBETA)
    term1 = (Eg_alpha * (300.0**2)) / (300.0 + Eg_beta)
    term2 = (Eg_alpha * (temp**2)) / (temp + Eg_beta)
    
    return Eg_300 + term1 - term2


def calculate_temperature_dependent_bandgap_Passler(temp=None):
    """
    Calculate Eg(T) using the Passler Energy Bandgap model.
    If 'temp' is not provided, it fetches the dynamic temperature from SimState.
    """
    # Fetch the dynamic temperature if not passed as an argument
    if temp is None:
        temp = constants.SimState.T

    # Fetch material properties
    Eg_300 = silicon.Eg_300
    Eg_alpha = silicon.Eg_alpha

    # Typical values for Silicon (Si):
    Passler_theta = 419.0  # Effective Debye temperature in Kelvin
    Passler_p = 2.33       # Power parameter
    
    # 1. Reverse calculate EG0 (Bandgap at 0 K) to ensure Eg(300) = Eg_300
    term_300_inner = 1.0 + ((2.0 * 300.0) / Passler_theta) ** (1.0 / Passler_p)
    term_300 = (Eg_alpha * Passler_theta / 2.0) * ( (term_300_inner ** Passler_p) - 1.0 )
    EG0 = Eg_300 + term_300
    
    # 2. Calculate Eg at the target simulation temperature T
    term_temp_inner = 1.0 + ((2.0 * temp) / Passler_theta) ** (1.0 / Passler_p)
    term_temp = (Eg_alpha * Passler_theta / 2.0) * ( (term_temp_inner ** Passler_p) - 1.0 )
    Eg_T = EG0 - term_temp
    
    return Eg_T