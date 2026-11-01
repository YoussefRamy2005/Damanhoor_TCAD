# plot/potential_1d.py
import numpy as np
import matplotlib.pyplot as plt


def plot_potential_1d(mesher,phi, cut_axis='y', cut_pos=None, device_type='Device'):
    """
    Plot a 1D slice of the potential along the specified axis.

    Args:
        mesher: Mesh object containing x_lines and y_lines.
        phi: 1D solution vector containing the potential values.
        cut_axis: 'y' for a horizontal cut across X,
                  'x' for a vertical cut across Y.
        cut_pos: Position in um. If None, the cut is taken at the
                 middle of the corresponding axis.
        device_type: Name of the device used in the plot title.
    """

    Nx = len(mesher.x_lines)
    Ny = len(mesher.y_lines)

    x = np.array(mesher.x_lines)
    y = np.array(mesher.y_lines)

    # Reshape the 1D potential vector into a 2D array
    # according to the mesh dimensions.
    try:
        phi_2d = phi.reshape((Ny, Nx))
    except ValueError:
        print(
            "[ERROR] Solution vector length does not match mesh grid."
        )
        return

    fig, ax = plt.subplots(figsize=(8, 6), dpi=100)

    if cut_axis == 'y':
        # Horizontal cut: keep Y (depth) fixed and
        # move along X (width).
        if cut_pos is None:
            idx = Ny // 2
        else:
            # Find the closest grid point to the requested Y position.
            idx = (np.abs(y - cut_pos)).argmin()

        actual_pos = y[idx]

        ax.plot(
            x,
            phi_2d[idx, :],
            'b-',
            linewidth=2.5,
            label = fr'Y-Cut at {actual_pos:.3f} $\mu$m'
        )

        ax.set_xlabel(r'Width (X) [$\mu$m]')

    elif cut_axis == 'x':
        # Vertical cut: keep X (width) fixed and
        # move along Y (depth).
        if cut_pos is None:
            idx = Nx // 2
        else:
            # Find the closest grid point to the requested X position.
            idx = (np.abs(x - cut_pos)).argmin()

        actual_pos = x[idx]

        ax.plot(
            y,
            phi_2d[:, idx],
            'r-',
            linewidth=2.5,
            label = fr'X-Cut at {actual_pos:.3f} $\mu$m'
        )

        ax.set_xlabel(r'Depth (Y) [$\mu$m]')

    else:
        print("[ERROR] cut_axis must be 'x' or 'y'.")
        return

    ax.set_title(f'1D Potential Profile ({device_type})')
    ax.set_ylabel('Voltage (V)')
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend()

    plt.tight_layout()
