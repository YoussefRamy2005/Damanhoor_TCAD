import matplotlib.pyplot as plt

from Plot.cuts import label_cut, line_through_mesh
from Solver_FVM.Post_Processor import PostProcessor


def plot_potential_1d(mesher, potential, cut_axis="y", cut_pos=None):
    """Plot a cut through the nodal electrostatic potential."""

    # Interpolate within each triangle crossed by the cut.
    processor = PostProcessor(mesher)
    start, end, coordinate = line_through_mesh(processor, cut_axis, cut_pos)
    points, values = processor.sample_line(potential, start, end, num_points=None)

    # Draw potential in volts against the coordinate that varies along the cut.
    fig, ax = plt.subplots(layout="constrained")
    ax.plot(points[:, coordinate], values)

    # Label both the plotted axis and the fixed position used to sample it.
    label_cut(ax, coordinate, start, "Potential", "Potential (V)")
    return fig
