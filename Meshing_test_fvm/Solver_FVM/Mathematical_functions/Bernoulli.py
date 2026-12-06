import numpy as np


def Bernoulli(x):
    """Evaluate B(x) = x / (exp(x) - 1) for a finite scalar or array."""

    x = np.asarray(x, dtype=float)

    if not np.all(np.isfinite(x)):
        raise ValueError("Bernoulli expects finite inputs.")

    result = np.empty_like(x)

    # Separate the small, positive and negative arguments so each uses a numerically stable form.
    near_zero = np.abs(x) < 1e-4
    positive = (x > 0) & ~near_zero
    negative = (x < 0) & ~near_zero

    # The Taylor expansion gives B(0) = 1 and is accurate near zero.
    values = x[near_zero]
    result[near_zero] = 1.0 - values / 2.0 + values**2 / 12.0

    # Rewrite the formula so large positive inputs cannot overflow exp(x).
    values = x[positive]
    result[positive] = values * np.exp(-values) / (-np.expm1(-values))

    # expm1(x) computes exp(x) - 1 directly.
    values = x[negative]
    result[negative] = values / np.expm1(values)

    return result.item() if result.ndim == 0 else result


def dBernoulli(x):
    """Evaluate dB/dx with the same stable branches used for the SG weights."""

    x = np.asarray(x, dtype=float)

    if not np.all(np.isfinite(x)):
        raise ValueError("Bernoulli derivatives require finite inputs.")

    result = np.empty_like(x)

    # Choose the small-argument branch for the derivative before evaluating its quotient forms.
    near_zero = np.abs(x) < 1e-3
    positive = (x > 0) & ~near_zero
    negative = (x < 0) & ~near_zero

    # Differentiate the series at zero, where the quotient is indeterminate.
    values = x[near_zero]
    result[near_zero] = -0.5 + values / 6.0 - values ** 3 / 180.0

    # The positive-argument form uses exp(-x) to avoid overflow at high fields.
    values = x[positive]
    exp_neg = np.exp(-values)
    denominator = -np.expm1(-values)
    result[positive] = exp_neg * (denominator - values) / denominator ** 2

    # For negative arguments, evaluate the denominator with expm1 and use exp(x) directly.
    values = x[negative]
    denominator = np.expm1(values)
    result[negative] = (denominator - values * np.exp(values)) / denominator ** 2

    return result.item() if result.ndim == 0 else result


def scharfetter_gummel_balance(argument, first, second, forward, reverse):
    """Return the net SG edge term, retaining precision when the two fluxes nearly cancel."""

    # Evaluate the two directed carrier terms. Recompute the near-zero cases in a form that reduces
    # cancellation.
    balance = first * forward - second * reverse
    small = np.abs(argument) < 0.5
    positive = small & (argument >= 0)
    negative = small & (argument < 0)

    # B(-x) = exp(x)*B(x). Near zero, keep the density difference separate
    # from the small drift correction instead of rounding both full products.
    difference = first - second
    balance[positive] = reverse[positive] * (
        difference[positive] + first[positive] * np.expm1(-argument[positive])
    )

    # Use the sign of the argument to keep the exponential correction well scaled.
    balance[negative] = forward[negative] * (
        difference[negative] - second[negative] * np.expm1(argument[negative])
    )
    return balance


def sg_voltage_slope(argument, density_i, density_j, coefficient, argument_slope, balance, coefficient_slope=None):
    """Differentiate the integrated SG particle flow with respect to phi_j - phi_i."""
    # Differentiating the reverse term changes both its sign and its argument's sign.
    slope = coefficient * argument_slope * (
        density_i * dBernoulli(argument) + density_j * dBernoulli(-argument)
    )
    if coefficient_slope is not None:
        slope += coefficient_slope * balance
    return slope
