# plot/currents_3d.py
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator


def plot_currents_3d(mesher, current_data, direction='x', log_scale=True):
    """
    Visualize the 3D spatial distribution of current densities.
    Handles the staggered-grid nature of FVM seamlessly.
    """

    x = np.array(mesher.x_lines)
    y = np.array(mesher.y_lines)

    # Calculate the edge midpoints.
    x_edges = 0.5 * (x[:-1] + x[1:])
    y_edges = 0.5 * (y[:-1] + y[1:])

    fig_3d = plt.figure(figsize=(10, 7), dpi=120)
    ax_3d = fig_3d.add_subplot(111, projection='3d')

    # ==========================================
    # 1. Set the coordinate axes according to the current direction
    #    on the FVM staggered grid.
    # ==========================================
    if direction.lower() == 'x':
        try:
            plot_data = current_data['J_tot_x']
        except KeyError:
            print("[ERROR] 'J_tot_x' not found in current_data.")
            return

        # X-directed current is defined at Y nodes and X edges.
        grid_y, grid_x = y, x_edges
        title_dir = "X-Directed"

    elif direction.lower() == 'y':
        try:
            plot_data = current_data['J_tot_y']
        except KeyError:
            print("[ERROR] 'J_tot_y' not found in current_data.")
            return

        # Y-directed current is defined at Y edges and X nodes.
        grid_y, grid_x = y_edges, x
        title_dir = "Y-Directed"

    else:
        print("[ERROR] direction must be 'x' or 'y'.")
        return

    # ==========================================
    # 2. Apply the logarithmic scale to handle
    #    the large dynamic range of current density.
    # ==========================================
    if log_scale:
        # Add a small value to prevent log(0).
        plot_data = np.log10(np.abs(plot_data) + 1e-20)
        z_label = f'Log10 |Total {title_dir} Current Density|'
    else:
        z_label = (
            f'Total {title_dir} Current Density '
            r'(A/cm$^2$)'
        )

    # ==========================================
    # 3. Interpolation and surface plotting
    # ==========================================
    interp_func = RegularGridInterpolator(
        (grid_y, grid_x),
        plot_data,
        bounds_error=False,
        fill_value=None
    )

    # Generate a dense grid for a smooth surface.
    x_dense = np.linspace(
        grid_x.min(),
        grid_x.max(),
        200
    )

    y_dense = np.linspace(
        grid_y.min(),
        grid_y.max(),
        200
    )

    X_dense, Y_dense = np.meshgrid(
        x_dense,
        y_dense
    )

    J_dense = interp_func(
        (Y_dense, X_dense)
    )

    surf = ax_3d.plot_surface(
        X_dense,
        Y_dense,
        J_dense,
        cmap='jet',
        antialiased=False,
        alpha=0.9
    )

    fig_3d.colorbar(
        surf,
        label=z_label,
        ax=ax_3d,
        pad=0.1
    )

    ax_3d.set_title(
        f'3D Current Density Distribution ({title_dir})',
        fontweight='bold'
    )

    ax_3d.set_xlabel(
        r'Width (X) [$\mu$m]'
    )

    ax_3d.set_ylabel(
        r'Depth (Y) [$\mu$m]'
    )

    ax_3d.set_zlabel(z_label)

    # Use the standard TCAD convention where
    # the Y-axis increases downward.
    ax_3d.invert_yaxis()

    # Set the viewing angle for a better perspective.
    ax_3d.view_init(
        elev=30,
        azim=-45
    )

    plt.tight_layout()