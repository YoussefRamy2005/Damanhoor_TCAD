# plot/iv_curve.py
import numpy as np
import matplotlib.pyplot as plt


def plot_iv_curve(voltages, currents, title='Device I-V Characteristics',log_scale=True):
    """
    Visualize the current-voltage (I-V) curve extracted from the DC sweep.
    Includes an option for a logarithmic scale, which is useful for
    visualizing leakage currents.
    """

    fig, ax = plt.subplots(figsize=(8, 6), dpi=120)

    # ==========================================
    # Plot according to the selected scale
    # ==========================================
    if log_scale:
        # Plot the absolute current because logarithmic scales
        # cannot represent negative values.
        ax.semilogy(
            voltages,
            np.abs(currents),
            'b-o',
            linewidth=2.5,
            markersize=6,
            label='|I|-V Curve (Log Scale)'
        )

        ax.set_ylabel(
            r'Absolute Terminal Current $|I|$ [A/cm]'
        )

    else:
        ax.plot(voltages,currents,'b-o',linewidth=2.5,markersize=6,label='I-V Curve (Linear Scale)')

        ax.set_ylabel(r'Terminal Current $I$ [A/cm]')

        # Add a horizontal line at zero.
        # This is only used for the linear scale because zero
        # is not defined on a logarithmic scale.
        ax.axhline(
            0,
            color='black',
            linewidth=1.2
        )

        # Use scientific notation for the linear current axis.
        ax.ticklabel_format(
            style='sci',
            axis='y',
            scilimits=(-2, 2)
        )

    ax.set_title(
        title,
        fontweight='bold'
    )

    ax.set_xlabel(
        'Applied Voltage [V]'
    )

    # Add a vertical line at zero voltage.
    ax.axvline(
        0,
        color='black',
        linewidth=1.2
    )

    ax.grid(
        True,
        linestyle='--',
        alpha=0.7
    )

    ax.legend(
        loc='best'
    )

    plt.tight_layout()