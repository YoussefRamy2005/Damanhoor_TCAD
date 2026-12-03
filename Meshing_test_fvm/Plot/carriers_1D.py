import matplotlib.pyplot as plt

from Plot.cuts import label_cut, line_through_mesh
from Solver_FVM.Post_Processor import PostProcessor


def plot_carriers_1d(mesher, n, p, cut_axis="y", cut_pos=None):
    """Plot silicon electron and hole concentrations on a logarithmic axis."""

    # Get one cutline for both carrier populations so they are compared at the same positions.
    processor = PostProcessor(mesher)
    start, end, coordinate = line_through_mesh(processor, cut_axis, cut_pos)
    fig, ax = plt.subplots(layout="constrained")

    # Leave oxide and vacuum gaps out of the carrier profiles.
    for values, name in ((n, "Electrons"), (p, "Holes")):
        points, density = processor.sample_line(values, start, end, num_points=None, semiconductor_only=True)

        # Use a log scale so majority and minority concentrations are both visible.
        ax.semilogy(points[:, coordinate], density, label=name)

    # Label the concentration in cm^-3 and show which carrier each curve represents.
    label_cut(ax, coordinate, start, "Carrier concentrations", "Density (cm⁻³)")
    ax.legend()
    return fig
