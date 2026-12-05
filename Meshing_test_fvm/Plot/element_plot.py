import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np

from Plot.device_plot import plot_mesh
from Solver_FVM.Post_Processor import PostProcessor


def plot_device_elements(mesher, *, depth_axis=False):
    """Show materials and contacts in one figure and net doping in another."""

    # Make the geometry figure first, then allocate a separate figure for the implant data.
    mesh_plot = plot_mesh(mesher, depth_axis=depth_axis)
    processor = PostProcessor(mesher)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")

    # Form the signed net doping from the element donor and acceptor concentrations.
    net = np.array([element["donor_concentration"] - element["acceptor_concentration"]
                    for element in mesher.elements])
    peak = max(np.max(np.abs(net)), 1.0)

    # Use cell colours so an abrupt implant remains discontinuous at its fitted edge.
    # Use a symmetric logarithmic color scale to show both P-type and N-type regions.
    if np.any(processor.semiconductor):
        image = ax.tripcolor(processor.triangulation(semiconductor_only=True), facecolors=net,
                             cmap="coolwarm", norm=SymLogNorm(linthresh=max(peak * 1e-5, 1), vmin=-peak, vmax=peak))
        fig.colorbar(image, ax=ax, label="Net doping N_D − N_A (cm⁻³)")

    ax.set(xlabel="x (µm)", ylabel="y (µm)", title="Net doping by triangle", aspect="equal")

    # For devices drawn by depth, put the surface toward the top of both figures.
    if depth_axis:
        ax.invert_yaxis()

    return mesh_plot, fig
