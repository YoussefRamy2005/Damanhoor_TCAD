import matplotlib.pyplot as plt
import numpy as np

from Physics.constants import current_depth_factor


def plot_iv_curve(voltages, currents, *, xlabel="Applied voltage (V)", log_scale=False, label=None, current_units="A/cm"):
    """Plot signed terminal currents on linear axes or magnitudes on log axes."""

    fig, ax = plt.subplots(layout="constrained")

    # Convert the stored per-centimetre current to the requested display unit.
    currents = current_depth_factor(current_units) * np.asarray(currents)

    # Use magnitudes on the log axis and leave zero-current samples blank.
    if log_scale:
        if np.any(currents != 0):

            # Skip zero values when forming the logarithmic curve.
            magnitudes = np.where(currents != 0, np.abs(currents), np.nan)
            ax.semilogy(voltages, magnitudes, "o-", markersize=3, label=label)
        else:
            ax.plot(voltages, currents, alpha=0)
            ax.text(0.5, 0.5, "Terminal current is zero at every bias.", transform=ax.transAxes, ha="center")
            ax.set_yticks([])
    else:

        # Keep the conventional current sign visible on linear axes.
        ax.plot(voltages, currents, "o-", markersize=3, label=label)
        ax.axhline(0, color="0.5", linewidth=0.7)

    # Put the chosen current unit and sign convention on the axis.
    units = current_units.replace("um", "µm")
    ylabel = f"|Current| ({units})" if log_scale else f"Current into device ({units})"
    ax.set(xlabel=xlabel, ylabel=ylabel, title="Terminal I–V")

    if label and (not log_scale or np.any(currents != 0)):
        ax.legend()

    ax.grid(alpha=0.25)
    return fig


def plot_qv_curve(voltages, charges, *, xlabel="Applied voltage (V)", label="GATE"):
    """Plot integrated displacement charge at an ideal dielectric contact."""

    fig, ax = plt.subplots(layout="constrained")

    # Use the displacement charge from each converged point to form the gate Q-V curve.
    ax.plot(voltages, charges, "o-", markersize=3, label=label)
    ax.set(xlabel=xlabel, ylabel="Terminal charge (C/cm)", title="Gate Q–V")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    ax.legend()
    ax.grid(alpha=0.25)
    return fig
