# plot/potential_3d.py
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator


def plot_potential_3d(mesher, phi, device_type='Device'):
    """
    Visualize the 3D spatial distribution of the potential
    using interpolation for a smooth, high-quality surface.
    """

    Nx = len(mesher.x_lines)
    Ny = len(mesher.y_lines)

    x = np.array(mesher.x_lines)
    y = np.array(mesher.y_lines)

    try:
        phi_2d = phi.reshape((Ny, Nx))
    except ValueError:
        print(
            "[ERROR] Solution vector length does not match mesh grid."
        )
        return

    fig_3d = plt.figure(figsize=(10, 7), dpi=120)
    ax_3d = fig_3d.add_subplot(111, projection='3d')

    # ==========================================
    # 1. Build the interpolation function
    # ==========================================
    # The function uses coordinates in the order (y, x)
    # because the array dimensions are (rows, columns).
    interp_func = RegularGridInterpolator((y, x), phi_2d)

    # ==========================================
    # 2. Generate a dense and smooth grid
    # ==========================================
    x_dense = np.linspace(x.min(), x.max(), 200)
    y_dense = np.linspace(y.min(), y.max(), 200)

    X_dense, Y_dense = np.meshgrid(x_dense, y_dense)

    # ==========================================
    # 3. Calculate the potential on the new grid
    # ==========================================
    phi_dense = interp_func((Y_dense, X_dense))

    # ==========================================
    # 4. Plot the potential surface
    # ==========================================
    surf = ax_3d.plot_surface(
        X_dense,
        Y_dense,
        phi_dense,
        cmap='jet',
        antialiased=False,
        alpha=0.9
    )

    fig_3d.colorbar(
        surf,
        label='Voltage (V)',
        ax=ax_3d,
        pad=0.1
    )

    ax_3d.set_title(
        f'3D Potential Surface ({device_type})',
        fontweight='bold'
    )

    ax_3d.set_xlabel('Width (X) [um]')
    ax_3d.set_ylabel('Depth (Y) [um]')
    ax_3d.set_zlabel('Voltage (V)')

    # Invert the Y-axis to match the conventional
    # TCAD coordinate system, where depth increases downward.
    ax_3d.invert_yaxis()

    # Set the viewing angle for a better perspective.
    ax_3d.view_init(elev=30, azim=-45)

    plt.tight_layout()