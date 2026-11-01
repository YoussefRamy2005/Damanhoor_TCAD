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

    eta : float
        Fermi-Dirac reduced chemical potential.

    accuracy : float
        Desired approximation accuracy:
        1e-4, 1e-8, or 1e-12.

    Returns
    -------
    float
        Fermi-Dirac integral value.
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

    # ---------------------------------------------------------
    # Region 1: eta < 2
    #
    # x = exp(eta)
    # F_j(eta) = x * R(x)
    # ---------------------------------------------------------

    if eta < 2.0:

        x = np.exp(eta)

        R = rational_function(
            x,
            Coeffs["a"],
            Coeffs["b"]
        )

        return x * R

    # ---------------------------------------------------------
    # Region 2: eta >= 2
    #
    # x = 1 / eta^2
    # F_j(eta) = eta^(j+1) * R(x)
    # ---------------------------------------------------------

    else:

        x = 1.0 / (eta ** 2)

        R = rational_function(
            x,
            Coeffs["c"],
            Coeffs["d"]
        )

        return (eta ** (order + 1.0)) * R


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

    if denominator == 0.0:
        raise ZeroDivisionError(
            "Rational function denominator is zero."
        )

    return numerator / denominator