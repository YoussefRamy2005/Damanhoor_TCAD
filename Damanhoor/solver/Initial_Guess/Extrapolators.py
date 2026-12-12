import numpy as np
from Physics import constants

def _zero_oxide_carriers(n_arr, p_arr, oxide_idx):
    if oxide_idx is not None and len(oxide_idx) > 0:
        n_arr[oxide_idx] = 0.0
        p_arr[oxide_idx] = 0.0


def zero_order_predictor(history, oxide_idx=None):
    """Standard fallback: just return the last known state."""
    _, last_sol = history[-1]
    guess_n = np.copy(last_sol['n'])
    guess_p = np.copy(last_sol['p'])
    _zero_oxide_carriers(guess_n, guess_p, oxide_idx)
    return {
        'psi': np.copy(last_sol['psi']),
        'n'  : guess_n,
        'p'  : guess_p
    }

def first_order_predictor(history, target_voltage, oxide_idx=None):
    """Linear extrapolation of potential."""
    VT = constants.SimState.VT
    v_prev_prev, sol_prev_prev = history[-2]
    v_prev, sol_prev = history[-1]

    dv_old = v_prev - v_prev_prev
    dv_new = target_voltage - v_prev

    if abs(dv_old) < 1e-12:
        return zero_order_predictor(history, oxide_idx=oxide_idx)

    slope_psi = (sol_prev['psi'] - sol_prev_prev['psi']) / dv_old
    guess_psi = sol_prev['psi'] + slope_psi * dv_new

    # ADAPTIVE DOWNGRADE: Check for Predictor Overshoot
    # If the linear guess tries to jump too far, we likely hit a physical 
    # boundary (like strong inversion). Slam the brakes to 0th-order.
    max_dphi = np.max(np.abs(guess_psi - sol_prev['psi']))
    if max_dphi > (3 * VT):
        return zero_order_predictor(history, oxide_idx=oxide_idx)
    
    # 3. Predict the carriers exponentially based on the accepted potential shift
    dphi = guess_psi - sol_prev['psi']
    # guess_n = np.maximum(sol_prev['n'] * np.exp(dphi / VT), 1e-60)
    # guess_p = np.maximum(sol_prev['p'] * np.exp(-dphi / VT), 1e-60)

    # Carrier guesses remain frozen for stability
    guess_n = np.copy(sol_prev['n'])
    guess_p = np.copy(sol_prev['p'])
    _zero_oxide_carriers(guess_n, guess_p, oxide_idx)

    return {
        'psi': guess_psi,
        'n'  : guess_n,
        'p'  : guess_p
    }

def second_order_predictor(history, target_voltage, oxide_idx=None):
    """Quadratic Lagrange extrapolation for variable voltage steps."""
    VT = constants.SimState.VT
    v0, sol0 = history[-3]
    v1, sol1 = history[-2]
    v2, sol2 = history[-1]
    vt = target_voltage

    denom0 = (v0 - v1) * (v0 - v2)
    denom1 = (v1 - v0) * (v1 - v2)
    denom2 = (v2 - v0) * (v2 - v1)

    if abs(denom0) < 1e-12 or abs(denom1) < 1e-12 or abs(denom2) < 1e-12:
        return first_order_predictor(history[-2:], target_voltage, oxide_idx=oxide_idx)

    L0 = ((vt - v1) * (vt - v2)) / denom0
    L1 = ((vt - v0) * (vt - v2)) / denom1
    L2 = ((vt - v0) * (vt - v1)) / denom2

    guess_psi = (L0 * sol0['psi']) + (L1 * sol1['psi']) + (L2 * sol2['psi'])

    # ADAPTIVE DOWNGRADE
    max_dphi = np.max(np.abs(guess_psi - sol2['psi']))
    if max_dphi > (3 * VT):
            # Downgrade to 1st order (which will internally downgrade to 0th if it also overshoots)
        return first_order_predictor(history[-2:], target_voltage, oxide_idx=oxide_idx)


    dphi = guess_psi - sol2['psi']
    guess_n = np.maximum(sol2['n'] * np.exp(dphi / VT), constants.CARRIER_FLOOR)
    guess_p = np.maximum(sol2['p'] * np.exp(-dphi / VT), constants.CARRIER_FLOOR)
    _zero_oxide_carriers(guess_n, guess_p, oxide_idx)

    return {
        'psi': guess_psi,
        'n'  : guess_n,
        'p'  : guess_p
        # 'n'  : np.copy(sol2['n']),
        # 'p'  : np.copy(sol2['p'])
    }