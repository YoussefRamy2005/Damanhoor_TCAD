# plot/currents_1d.py
import numpy as np
import matplotlib.pyplot as plt


def plot_currents_1d(mesher, current_data, cut_axis='y', cut_pos=None):
    """
    Visualize the Scharfetter-Gummel current densities in a 1D cross-section.
    Currents are evaluated at the edges (midpoints) between nodes.
    """

    Nx = len(mesher.x_lines)
    Ny = len(mesher.y_lines)

    x_lines = np.array(mesher.x_lines)
    y_lines = np.array(mesher.y_lines)

    # Calculate the edge midpoints.
    x_edges = 0.5 * (x_lines[:-1] + x_lines[1:])
    y_edges = 0.5 * (y_lines[:-1] + y_lines[1:])

    fig, ax = plt.subplots(figsize=(8, 6), dpi=120)

    # ==========================================
    # 1. Determine the slice axis and current direction
    # ==========================================
    if cut_axis == 'y':
        # Horizontal cut: keep Y fixed and plot
        # the current directed along the X-axis.
        idx = (
            Ny // 2
            if cut_pos is None
            else (np.abs(y_lines - cut_pos)).argmin()
        )

        actual_pos = y_lines[idx]

        try:
            Jn = current_data['Jn_x'][idx, :]
            Jp = current_data['Jp_x'][idx, :]
            Jtot = current_data['J_tot_x'][idx, :]

        except KeyError:
            print(
                "[ERROR] X-directed current data is missing "
                "from the current_data dictionary."
            )
            return

        axis_vals = x_edges
        xlabel = r'Width (X) [$\mu$m]'
        cut_title = (
            fr'X-Directed Current Density at Y-Cut = {actual_pos:.3f} $\mu$m'
        )

    elif cut_axis == 'x':
        # Vertical cut: keep X fixed and plot
        # the current directed along the Y-axis.
        idx = (
            Nx // 2
            if cut_pos is None
            else (np.abs(x_lines - cut_pos)).argmin()
        )

        actual_pos = x_lines[idx]

        try:
            Jn = current_data['Jn_y'][:, idx]
            Jp = current_data['Jp_y'][:, idx]
            Jtot = current_data['J_tot_y'][:, idx]

        except KeyError:
            print(
                "[ERROR] Y-directed current data is missing "
                "from the current_data dictionary."
            )
            return

        axis_vals = y_edges
        xlabel = r'Depth (Y) [$\mu$m]'
        cut_title = (
            fr'Y-Directed Current Density at X-Cut = {actual_pos:.3f} $\mu$m'
        )

    else:
        print("[ERROR] cut_axis must be 'x' or 'y'.")
        return

    # ==========================================
    # 2. Plot the current densities
    # ==========================================
    ax.plot(
        axis_vals,
        Jn,
        'b-',
        linewidth=2.5,
        label='Electron Current ($J_n$)'
    )

    ax.plot(
        axis_vals,
        Jp,
        'r-',
        linewidth=2.5,
        label='Hole Current ($J_p$)'
    )

    ax.plot(
        axis_vals,
        Jtot,
        'k--',
        linewidth=2.5,
        label='Total Current ($J_{tot}$)'
    )

    ax.set_title(cut_title, fontweight='bold')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r'Current Density [A/cm$^2$]')

    ax.grid(
        True,
        linestyle='--',
        alpha=0.7
    )

    ax.legend(loc='best')

    # Force scientific notation when current values
    # are very small or very large.
    ax.ticklabel_format(
        style='sci',
        axis='y',
        scilimits=(-2, 2)
    )

    plt.tight_layout()