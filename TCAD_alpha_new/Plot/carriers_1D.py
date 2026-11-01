# plot/carriers_1d.py
import numpy as np
import matplotlib.pyplot as plt


def plot_carriers_1d(mesher, n, p, cut_axis='x', cut_pos=None):
    """
    Visualize the electron (n) and hole (p) concentrations in a 1D cross-section
    using a logarithmic scale (semilogy).
    """

    Nx = len(mesher.x_lines)
    Ny = len(mesher.y_lines)

    x_lines = np.array(mesher.x_lines)
    y_lines = np.array(mesher.y_lines)

    try:
        n_2d = n.reshape((Ny, Nx))
        p_2d = p.reshape((Ny, Nx))
    except ValueError:
        print(
            "[ERROR] Solution vectors (n, p) length does not match mesh grid."
        )
        return

    fig, ax = plt.subplots(figsize=(8, 6), dpi=120)

    # ==========================================
    # 1. Determine the slice axis
    # ==========================================
    if cut_axis == 'y':
        idx = (
            Ny // 2
            if cut_pos is None
            else (np.abs(y_lines - cut_pos)).argmin()
        )

        actual_pos = y_lines[idx]
        axis_vals = x_lines
        n_slice = n_2d[idx, :]
        p_slice = p_2d[idx, :]

        xlabel = r'Width (X) [$\mu$m]'
        cut_title = fr'Y-Cut at {actual_pos:.3f} $\mu$m'

    elif cut_axis == 'x':
        idx = (
            Nx // 2
            if cut_pos is None
            else (np.abs(x_lines - cut_pos)).argmin()
        )

        actual_pos = x_lines[idx]
        axis_vals = y_lines
        n_slice = n_2d[:, idx]
        p_slice = p_2d[:, idx]

        xlabel = r'Depth (Y) [$\mu$m]'
        cut_title = fr'X-Cut at {actual_pos:.3f} $\mu$m'

    else:
        print("[ERROR] cut_axis must be 'x' or 'y'.")
        return

    # ==========================================
    # 2. Numerical protection against log(0)
    # ==========================================
    # Add a small offset to prevent logarithm warnings
    # in regions where the carrier concentration is zero,
    # such as insulating regions.
    # np.abs() also protects against small numerical oscillations.
    n_safe = np.abs(n_slice) + 1e-5
    p_safe = np.abs(p_slice) + 1e-5

    # ==========================================
    # 3. Plot using a logarithmic scale
    # ==========================================
    ax.semilogy(
        axis_vals,
        n_safe,
        'b-',
        linewidth=2.5,
        label='Electrons ($n$)'
    )

    ax.semilogy(
        axis_vals,
        p_safe,
        'r-',
        linewidth=2.5,
        label='Holes ($p$)'
    )

    ax.set_title(
        f'1D Carrier Concentration ({cut_title})',
        fontweight='bold'
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(r'Concentration [cm$^{-3}$]')

    # Use a customized grid to clearly show logarithmic decades.
    ax.grid(
        True,
        which='major',
        linestyle='-',
        alpha=0.7
    )

    ax.grid(
        True,
        which='minor',
        linestyle='--',
        alpha=0.3
    )

    ax.legend(loc='best')

    plt.tight_layout()