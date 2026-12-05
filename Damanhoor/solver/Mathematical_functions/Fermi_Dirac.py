from math import gamma

import numpy as np

from solver.Mathematical_functions.Fermi_rational_func_coeff import (
    error_1e_neg_4_coefficients,
    error_1e_neg_8_coefficients,
    error_1e_neg_12_coefficients
)


def Fermi_Dirac_integral(order, eta, accuracy=1e-4):
    """
    Computes the Fermi-Dirac integral of order
    -1/2, 1/2, 3/2, or 5/2 using Antia (1993).

    Parameters
    ----------
    order : float
        Order of the Fermi-Dirac integral.

    eta : float or array_like
        Fermi-Dirac reduced chemical potential.

    accuracy : float
        Desired approximation accuracy:
        1e-4, 1e-8, or 1e-12.

    Returns
    -------
    float or ndarray
        Unnormalized Fermi-Dirac integral, with the shape of eta.
    """

    # ---------------------------------------------------------
    # Select accuracy
    # ---------------------------------------------------------

    if accuracy == 1e-4:
        All_Orders_coeffs = error_1e_neg_4_coefficients()

    elif accuracy == 1e-8:
        All_Orders_coeffs = error_1e_neg_8_coefficients()

    elif accuracy == 1e-12:
        All_Orders_coeffs = error_1e_neg_12_coefficients()

    else:
        raise ValueError(
            "Accuracy must be one of 1e-4, 1e-8, or 1e-12."
        )

    # ---------------------------------------------------------
    # Select Fermi-Dirac order
    # ---------------------------------------------------------

    if order == 0.5:
        Coeffs = All_Orders_coeffs["F_half"]

    elif order == -0.5:
        Coeffs = All_Orders_coeffs["F_neg_half"]

    elif order == 1.5:
        Coeffs = All_Orders_coeffs["F_three_halves"]

    elif order == 2.5:
        Coeffs = All_Orders_coeffs["F_five_halves"]

    else:
        raise ValueError(
            "Order must be one of -1/2, 1/2, 3/2, or 5/2."
        )

    eta = np.asarray(eta, dtype=float)
    values = np.empty_like(eta)
    low = eta < 2.0

    # Evaluate each approximation on its own domain.
    x = np.exp(eta[low])
    values[low] = x * rational_function(x, Coeffs["a"], Coeffs["b"])

    high_eta = eta[~low]
    x = (1.0 / high_eta) ** 2
    values[~low] = high_eta ** (order + 1.0) * rational_function(
        x, Coeffs["c"], Coeffs["d"]
    )

    return values[()] if eta.ndim == 0 else values


def normalized_fermi_dirac_integral(order, eta):
    """Return the normalized integral used with semiconductor densities of states."""
    return Fermi_Dirac_integral(order, eta, accuracy=1e-12) / gamma(order + 1.0)


def polynomial(coeffs, x):
    """
    Evaluate a polynomial using Horner's method.

    P(x) = c0 + c1*x + c2*x^2 + ... + cn*x^n
    """

    result = 0.0

    for coefficient in reversed(coeffs):
        result = result * x + coefficient

    return result


def rational_function(x, numerator_coeffs, denominator_coeffs):
    """
    Evaluate a rational function:

        R(x) = P(x) / Q(x)
    """

    numerator = polynomial(numerator_coeffs, x)
    denominator = polynomial(denominator_coeffs, x)

    if np.any(denominator == 0.0):
        raise ZeroDivisionError(
            "Rational function denominator is zero."
        )

    return numerator / denominator
