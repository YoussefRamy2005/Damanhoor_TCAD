import math

"""SHDEED PLEASE CHECK THIS --> you can see the gaussian doping defined in the Device_Manager file line 42 :)"""

def gaussian_lengths(peak, char, junc, bulk_conc, ratio_lat, direction, *, plateau=(0.0, 0.0), lat_char=None):
    """Return the Gaussian decay lengths along x and y, in µm."""

    # At the junction depth the implant equals the specified background.
    if char is None and junc is not None:
        if not math.isfinite(junc) or bulk_conc is None or not 0 < bulk_conc < peak:
            raise ValueError("A junction coordinate requires 0 < bulk_conc < peak concentration.")

        # Measure from the nearest plateau edge in the implant direction.
        distance = max(plateau[0] - junc, junc - plateau[1])
        if distance <= 0:
            raise ValueError("The junction must lie outside the Gaussian peak window.")

        char = distance / math.sqrt(math.log(peak) - math.log(bulk_conc))

    if char is None:
        char = 0.05  # Same default decay length as the FDM profile

    # The implant can spread laterally or stop at the edge of the peak window.
    if not math.isfinite(char) or char <= 0 or not math.isfinite(ratio_lat) or ratio_lat < 0:
        raise ValueError("Gaussian decay length must be positive and lateral ratio must be nonnegative.")

    # Assign the main decay length to the implant direction and the scaled length to the lateral
    # direction.
    direction = direction.upper()

    lateral = char * ratio_lat if lat_char is None else lat_char
    if not math.isfinite(lateral) or lateral < 0:
        raise ValueError("The lateral Gaussian length must be finite and nonnegative.")

    if direction == "Y":
        return lateral, char

    if direction == "X":
        return char, lateral

    raise ValueError("Gaussian implant direction must be 'X' or 'Y'.")


def gaussian_concentration(x, y, profile):
    """Evaluate the plateau and its Gaussian tails at one point."""

    # Distance outside the peak window is zero for points inside the plateau.
    dx = max(profile["x_min"] - x, x - profile["x_max"], 0.0)
    dy = max(profile["y_min"] - y, y - profile["y_max"], 0.0)
    x_char, y_char = profile["x_char"], profile["y_char"]

    # A zero lateral length ends the implant at the edge of the window.
    if (dx > 0 and x_char == 0) or (dy > 0 and y_char == 0):
        return 0.0

    # Scale the distances by their decay lengths. Inside the window both distances are zero, giving
    # the peak concentration.
    x_ratio = dx / x_char if dx > 0 else 0.0
    y_ratio = dy / y_char if dy > 0 else 0.0
    return abs(profile["concentration"]) * math.exp(-(x_ratio * x_ratio + y_ratio * y_ratio))
