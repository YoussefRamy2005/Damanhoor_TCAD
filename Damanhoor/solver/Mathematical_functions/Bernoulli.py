import numpy as np
# ==========================================
# Bernoulli Function
# ==========================================
def Bernoulli(x):
    """
    Computes the Bernoulli function B(x) = x / (exp(x) - 1).
    Uses Taylor expansion for small |x| to avoid numerical instability,
    and asymptotic guards for large |x| to prevent overflow warnings.
    """
    # Normalize scalars, Python lists, and ndarrays so boolean masking works uniformly
    is_scalar = np.isscalar(x)
    x_arr = np.asarray(x, dtype=float)
    tol = 1e-3
    # Pre-fill with NaN so any NaN inputs propagate unchanged
    y = np.full(x_arr.shape, np.nan, dtype=float)

    # 1. Small |x|: Taylor series avoids 0/0 cancellation in x / (exp(x) - 1)
    small_idx = np.abs(x_arr) < tol
    xs = x_arr[small_idx]
    y[small_idx] = (
        1 - xs/2
        + xs**2/12
        - xs**4/720
        + xs**6/30240
        - xs**8/1209600
        + xs**10/47900160
    )

    # 2. Large positive x (> 700): exp(x) overflows float64 (~709.78), B(x) -> 0
    high_idx = x_arr > 700.0
    y[high_idx] = 0.0

    # 3. Large negative x (< -700): exp(x) -> 0 so B(x) -> -x
    low_idx = x_arr < -700.0
    y[low_idx] = -x_arr[low_idx]

    # 4. Intermediate finite x: exact formula using expm1 for accuracy near 0
    mid_idx = (~small_idx) & (~high_idx) & (~low_idx) & np.isfinite(x_arr)
    xm = x_arr[mid_idx]
    y[mid_idx] = xm / np.expm1(xm)

    # Return a plain Python float for scalar inputs, or ndarray matching input shape
    return float(y.item()) if is_scalar else y


def dBernoulli(x):
    """
    Computes the derivative of the Bernoulli function dB/dx.
    Uses Taylor expansion for small |x|, negative-exponential scaling for x > 0
    to prevent overflow/NaN, and asymptotic guards for extreme |x|.
    """
    # Normalize scalars, Python lists, and ndarrays so boolean masking works uniformly
    is_scalar = np.isscalar(x)
    x_arr = np.asarray(x, dtype=float)
    tol = 1e-3
    # Pre-fill with NaN so any NaN inputs propagate unchanged
    y = np.full(x_arr.shape, np.nan, dtype=float)

    # 1. Small |x|: derivative of the Taylor series (last term uses B_12 / 11! = -691 / 108972864000)
    small_idx = np.abs(x_arr) < tol
    xs = x_arr[small_idx]
    y[small_idx] = (
        -0.5
        + xs/6
        - xs**3/180
        + xs**5/5040
        - xs**7/151200
        + xs**9/4790016
        - 691.0 * xs**11 / 108972864000.0
    )

    # 2. Large positive x (> 700): dB/dx decays exponentially to 0
    high_idx = x_arr > 700.0
    y[high_idx] = 0.0

    # 3. Large negative x (< -700): B(x) ~ -x so dB/dx -> -1
    low_idx = x_arr < -700.0
    y[low_idx] = -1.0

    # 4. Intermediate positive x (tol <= x <= 700): divide num/den by exp(2x) so exp(-x) never overflows
    pos_idx = (~small_idx) & (~high_idx) & (x_arr > 0.0) & np.isfinite(x_arr)
    xp = x_arr[pos_idx]
    em = np.exp(-xp)
    denom_pos = np.expm1(-xp)
    y[pos_idx] = (em * (1.0 - xp) - em * em) / (denom_pos * denom_pos)

    # 5. Intermediate negative x (-700 <= x <= -tol): exp(x) < 1 so direct formula is overflow-free
    neg_idx = (~small_idx) & (~low_idx) & (x_arr < 0.0) & np.isfinite(x_arr)
    xn = x_arr[neg_idx]
    ex = np.exp(xn)
    denom_neg = np.expm1(xn)
    y[neg_idx] = (ex * (1.0 - xn) - 1.0) / (denom_neg * denom_neg)

    # Return a plain Python float for scalar inputs, or ndarray matching input shape
    return float(y.item()) if is_scalar else y










