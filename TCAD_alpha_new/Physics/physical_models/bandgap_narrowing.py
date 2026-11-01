# physical_models/bandgap_narrowing.py
import numpy as np
from Physics import constants
from Physics.materials import silicon 
K_B = constants.K_B

def calculate_nie_node(ni_base, total_impurity, params):
    """
    Pure mathematical implementation of Bandgap Narrowing.
    Receives material parameters directly from the Engine.
    """
    bgn_e = params['BGN_E']
    bgn_n = params['BGN_N']
    bgn_c = params['BGN_C']
    
    abs_dop = abs(total_impurity)
    
    # This 'if' is a mathematical piecewise boundary, not a config flag
    if abs_dop > bgn_n:
        ln_N = np.log(abs_dop / bgn_n)
        delta_Eg = bgn_e * (ln_N + np.sqrt(ln_N**2 + bgn_c)) 
        
        current_T = constants.SimState.T
        return ni_base * np.exp(delta_Eg / (2 * constants.K_B * current_T))
    else:
        return ni_base