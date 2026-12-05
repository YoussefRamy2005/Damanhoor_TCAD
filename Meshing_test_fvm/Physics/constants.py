# Use SI units in kT/q to obtain the thermal voltage in volts.
ELEMENTARY_CHARGE = 1.602176634e-19  # C
BOLTZMANN_CONSTANT = 1.380649e-23   # J/K

# Geometry is supplied in micrometres. Device equations use centimetre units.
UM_TO_CM = 1e-4
UM2_TO_CM2 = 1e-8

# Report current per unit depth for a two-dimensional device.
TERMINAL_CURRENT_UNITS = ("A/um", "A/cm")


def thermal_voltage(temperature):
    """Return kT/q in volts."""

    return BOLTZMANN_CONSTANT * temperature / ELEMENTARY_CHARGE


def current_depth_factor(units):
    """Return the factor that converts terminal current from A/cm."""

    if units not in TERMINAL_CURRENT_UNITS:
        raise ValueError("Terminal current units must be A/um or A/cm.")

    # One micrometre of device depth is 10^-4 cm. Use that factor for an A/um readout.
    return UM_TO_CM if units == "A/um" else 1.0
