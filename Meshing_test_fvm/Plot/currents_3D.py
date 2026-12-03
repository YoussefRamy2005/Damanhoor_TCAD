import matplotlib.pyplot as plt
import numpy as np

from Solver_FVM.Post_Processor import PostProcessor


def plot_currents_3d(mesher, currents, direction="x", log_scale=False, *, at_nodes=False):
    """Plot the total current-density component over the semiconductor surface."""

    processor = PostProcessor(mesher)

    # Pick the x or y component of the conventional current vector.
    component = ("x", "y").index(direction)

    # Use the same nodal field as the cutline. Older callers can still supply element values.
    density = currents["total"][:, component]

    if not at_nodes:
        density = processor.average_elements_at_nodes(density)

    # For a logarithmic surface, plot the magnitude and set a floor for zero current.
    if log_scale:
        density = np.log10(np.maximum(np.abs(density), np.finfo(float).tiny))

    # Mask dielectric triangles and gaps where an incident face did not define a nodal value.
    surface = processor.triangulation(semiconductor_only=True)
    defined = np.isfinite(density[surface.triangles]).all(axis=1)
    surface.set_mask(surface.mask | ~defined)
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"}, layout="constrained")

    if np.any(~surface.mask):
        ax.plot_trisurf(surface, density, cmap="viridis")

    # Label the vertical axis according to whether it shows a signed component or log magnitude.
    units = "log₁₀ |J| (A/cm²)" if log_scale else "Current density (A/cm²)"
    ax.set(xlabel="x (µm)", ylabel="y (µm)", zlabel=units, title=f"{direction}-directed total current density")
    return fig
