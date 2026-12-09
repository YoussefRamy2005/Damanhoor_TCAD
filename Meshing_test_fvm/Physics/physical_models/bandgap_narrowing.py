import numpy as np
"""SLOTBOOM BGN"""

def calculate_bandgap_narrowing(total_impurity, parameters):
    """Return positive bandgap reduction in eV at each semiconductor node."""

    # A run with no narrowing model has zero band-edge correction at every node.
    if parameters is None:
        return np.zeros_like(total_impurity)

    # Avoid log(0) in undoped silicon or in dielectric control volumes.
    coefficient, reference, curvature = parameters
    active = total_impurity > 0

    # Evaluate the logarithmic impurity ratio only where the concentration is positive.
    log_ratio = np.log(total_impurity[active]) - np.log(reference)
    root = np.hypot(log_ratio, np.sqrt(curvature))

    # The rational form avoids a cancellation for low impurity concentrations.
    low = log_ratio < 0
    reduction = log_ratio + root
    reduction[low] = curvature / (root[low] - log_ratio[low])   # Use the rational form for low impurity concentrations -->
    # This is used if N<<Reference with vectorization.

    # Scatter the local reductions back into the full nodal array, including undoped nodes.
    result = np.zeros_like(total_impurity)
    result[active] = coefficient * reduction
    return result
