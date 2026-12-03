import math

from Physics.materials import silicon


def calculate_srh_lifetimes(total_impurity, doping_dependent):
    """Return the electron and hole lifetimes, in s."""

    # Start with the low-doping lifetimes and shorten them if the impurity-dependent model is
    # enabled.
    lifetime_scale = 1.0

    if doping_dependent:
        lifetime_scale = 1.0 + total_impurity / silicon.N_REF_TAU

    return silicon.TAU_N0 / lifetime_scale, silicon.TAU_P0 / lifetime_scale


def calculate_srh_factor(n, p, intrinsic_concentration, thermal_voltage, tau_n, tau_p):
    """Return the factor multiplying (n*p - ni^2) in the SRH rate, in cm^3/s."""

    # Trap occupation sets the reference densities in the SRH denominator.
    n1 = intrinsic_concentration * math.exp(silicon.TRAP_ENERGY / thermal_voltage)
    p1 = intrinsic_concentration * math.exp(-silicon.TRAP_ENERGY / thermal_voltage)

    # Weight each term by the opposite carrier lifetime. Assembly multiplies this factor by n*p -
    # ni^2.
    return 1.0 / (tau_p * (n + n1) + tau_n * (p + p1))
