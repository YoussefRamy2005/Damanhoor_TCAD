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
    
    is_scalar = np.isscalar(ni_base) and np.isscalar(total_impurity)
    ni_arr = np.asarray(ni_base, dtype=float)
    abs_dop = np.abs(np.asarray(total_impurity, dtype=float))

    ni_b, abs_b = np.broadcast_arrays(ni_arr, abs_dop)
    out = np.array(ni_b, dtype=float, copy=True)

    mask = abs_b > 0.0
    if np.any(mask):
        ln_N = np.log(abs_b[mask] / bgn_n)
        delta_Eg = bgn_e * (ln_N + np.sqrt(ln_N**2 + bgn_c))
        current_T = constants.SimState.T
        out[mask] = ni_b[mask] * np.exp(delta_Eg / (2 * constants.K_B * current_T))

    return float(out.item()) if is_scalar else out