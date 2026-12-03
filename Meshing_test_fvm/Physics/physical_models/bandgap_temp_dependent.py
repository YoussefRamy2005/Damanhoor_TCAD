from Physics.materials import silicon


def calculate_bandgap(temperature, *, varshni=True, passler=False):
    """Return the bulk silicon bandgap in eV, anchored at 300 K."""

    # Evaluate Pässler first so its setting takes precedence over the default Varshni law.
    if passler:
        # Use the Pässler expression from the team/ATLAS model. Subtract the
        # correction at room temperature so EG_300 keeps its stated meaning.
        alpha, theta, exponent = silicon.PASSLER
        reference = (1 + (600.0 / theta) ** (1 / exponent)) ** exponent
        correction = (1 + (2 * temperature / theta) ** (1 / exponent)) ** exponent
        return silicon.EG_300 + alpha * theta * (reference - correction) / 2

    # Measure the Varshni temperature correction relative to 300 K as well.
    if varshni:
        reference = 300.0 ** 2 / (300.0 + silicon.EG_BETA)
        correction = temperature ** 2 / (temperature + silicon.EG_BETA)
        return silicon.EG_300 + silicon.EG_ALPHA * (reference - correction)

    # With both temperature models disabled, use the room-temperature bandgap.
    return silicon.EG_300
