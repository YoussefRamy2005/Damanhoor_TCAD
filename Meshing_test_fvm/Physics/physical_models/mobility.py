import math

import numpy as np

from Physics.materials import silicon


def calculate_low_field_mobility(total_impurity, temperature, carrier_type):
    """Evaluate the temperature-dependent Arora model using N_D + N_A."""

    # Select the carrier-specific fit and adjust its parameters relative to 300 K.
    parameters = silicon.ARORA_N if carrier_type == "n" else silicon.ARORA_P
    temperature_ratio = temperature / 300.0
    mu1 = parameters["mu1"] * temperature_ratio ** parameters["alpha"]
    mu2 = parameters["mu2"] * temperature_ratio ** parameters["beta"]
    critical_doping = parameters["N_crit"] * temperature_ratio ** parameters["gamma"]

    # The impurity term reduces mobility as the total donor and acceptor concentration rises.
    return mu1 + mu2 / (1.0 + total_impurity / critical_doping)


def calculate_field_mobility(low_field_mobility, electric_field, temperature, carrier_type):
    """Apply velocity saturation to mobility using the edge field in V/cm."""

    # Reuse the saturation law when the caller only needs the mobility.
    mobility, _ = calculate_field_mobility_and_slope(low_field_mobility, electric_field, temperature, carrier_type)
    return mobility


def calculate_field_mobility_and_slope(low_field_mobility, electric_field, temperature, carrier_type):
    """Return mobility and its derivative with respect to the signed edge field."""

    # Evaluate the saturation law using the magnitude of the edge field.
    saturation_velocity = silicon.VELOCITY_SCALE / (
        1.0 + silicon.VELOCITY_THETA * math.exp(temperature / silicon.VELOCITY_TEMPERATURE)
    )

    # Compare the low-field drift speed with the saturation speed for this carrier.
    beta = silicon.FIELD_BETA_N if carrier_type == "n" else silicon.FIELD_BETA_P
    field_scale = low_field_mobility / saturation_velocity
    velocity_ratio = field_scale * abs(electric_field)
    denominator = 1.0 + velocity_ratio ** beta
    mobility = low_field_mobility / denominator ** (1.0 / beta)

    # Differentiate with respect to the signed field for Newton. Use the symmetric slope at zero
    # field.
    slope = -np.sign(electric_field) * field_scale * mobility * velocity_ratio ** (beta - 1.0) / denominator

    return mobility, slope
