from math import gamma

import numpy as np

from solver.Mathematical_functions.Fermi_rational_func_coeff import (
    error_1e_neg_4_coefficients,
    error_1e_neg_8_coefficients,
    error_1e_neg_12_coefficients,
)


def _freeze_coefficient_table(raw_table):
    return {
        order_key: {
            coeff_key: tuple(values)
            for coeff_key, values in order_coeffs.items()
            if coeff_key in ("a", "b", "c", "d")
        }
        for order_key, order_coeffs in raw_table.items()
    }


_COEFFICIENTS_BY_ACCURACY = {
    1e-4: _freeze_coefficient_table(error_1e_neg_4_coefficients()),
    1e-8: _freeze_coefficient_table(error_1e_neg_8_coefficients()),
    1e-12: _freeze_coefficient_table(error_1e_neg_12_coefficients()),
}

_ORDER_KEYS = {
    -0.5: "F_neg_half",
    0.5: "F_half",
    1.5: "F_three_halves",
    2.5: "F_five_halves",
}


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
    all_orders_coeffs = _COEFFICIENTS_BY_ACCURACY.get(accuracy)
    if all_orders_coeffs is None:
        raise ValueError(
            "Accuracy must be one of 1e-4, 1e-8, or 1e-12."
        )

    order_key = _ORDER_KEYS.get(order)
    if order_key is None:
        raise ValueError(
            "Order must be one of -1/2, 1/2, 3/2, or 5/2."
        )
    coeffs = all_orders_coeffs[order_key]

    eta_arr = np.asarray(eta, dtype=float)
    values = np.empty_like(eta_arr)
    low = eta_arr < 2.0
    high = ~low

    # Evaluate each approximation only on its populated domain.
    if np.any(low):
        x_low = np.exp(eta_arr[low])
        values[low] = x_low * rational_function(x_low, coeffs["a"], coeffs["b"])

    if np.any(high):
        high_eta = eta_arr[high]
        x_high = (1.0 / high_eta) ** 2
        values[high] = high_eta ** (order + 1.0) * rational_function(
            x_high, coeffs["c"], coeffs["d"]
        )

    return float(values[()]) if eta_arr.ndim == 0 else values


def normalized_fermi_dirac_integral(order, eta, accuracy=1e-12):
    """Return the normalized integral used with semiconductor densities of states."""
    return Fermi_Dirac_integral(order, eta, accuracy=accuracy) / gamma(order + 1.0)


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
