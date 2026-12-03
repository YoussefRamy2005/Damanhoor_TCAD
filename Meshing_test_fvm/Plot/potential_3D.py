import matplotlib.pyplot as plt

from Solver_FVM.Post_Processor import PostProcessor


def plot_potential_3d(mesher, potential):
    """Draw a potential surface over the original 2D triangular mesh."""

    # Use one potential per mesh node and the imported triangle connectivity.
    processor = PostProcessor(mesher)
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"}, layout="constrained")

    # Draw the voltage on the original elements so the surface follows the device outline.
    surface = ax.plot_trisurf(processor.triangulation(), potential, cmap="viridis", linewidth=0)
    ax.set(xlabel="x (µm)", ylabel="y (µm)", zlabel="Potential (V)", title="Electrostatic potential")

    # Label the same voltage scale on the surface and color bar.
    fig.colorbar(surface, ax=ax, shrink=0.65, label="V")
    return fig
