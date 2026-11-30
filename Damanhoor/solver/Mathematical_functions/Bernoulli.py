import numpy as np
# ==========================================
# Bernoulli Function
# ==========================================
def Bernoulli(x):
    """
    Computes the Bernoulli function B(x) = x / (exp(x) - 1).
    Uses Taylor expansion for small |x| to avoid numerical instability.
    """
    tol = 1e-3
    y = np.zeros_like(x, dtype=float)
    
    small_idx = np.abs(x) < tol
    xs = x[small_idx]
    y[small_idx] = (
        1 - xs/2
        + xs**2/12
        - xs**4/720
        + xs**6/30240
        - xs**8/1209600
        + xs**10/47900160
    )
    
    xl = x[~small_idx]
    y[~small_idx] = xl / np.expm1(xl)
    return y


def dBernoulli(x):
    """
    Computes the derivative of the Bernoulli function dB/dx.
    Uses Taylor expansion for small |x| to avoid numerical instability.
    """
    tol = 1e-3
    y = np.zeros_like(x, dtype=float)
    
    small_idx = np.abs(x) < tol
    xs = x[small_idx]
    # Derivative of the Taylor series: -1/2 + x/6 - x^3/180 + x^5/5040
    y[small_idx] = (
        -0.5
        + xs/6
        - xs**3/180
        + xs**5/5040
        - xs**7/151200
        + xs**9/4790016
        - xs**11/239500800
    )
    
    xl = x[~small_idx]
    ex = np.exp(xl)
    y[~small_idx] = (ex * (1.0 - xl) - 1.0) / ((ex - 1.0)**2)
    return y










