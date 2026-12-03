import matplotlib.pyplot as plt

from Plot.cuts import label_cut, line_through_mesh
from Solver_FVM.Post_Processor import PostProcessor


def plot_currents_1d(mesher, currents, cut_axis="y", cut_pos=None, direction=None, *, at_nodes=False):
    """Plot conventional current-density components across a physical cut."""

    processor = PostProcessor(mesher)
    start, end, coordinate = line_through_mesh(processor, cut_axis, cut_pos)

    # Use the component aligned with the cut unless the caller requests the other component.
    component = coordinate if direction is None else ("x", "y").index(direction)

    fig, ax = plt.subplots(layout="constrained")

    # Interpolate the nodal current on the containing silicon triangle for each cut point.
    # A shared edge now has the same current values whichever silicon triangle is sampled.
    for carrier, label in (("n", "Electrons"), ("p", "Holes"), ("total", "Total")):
        density = currents[carrier][:, component]

        if not at_nodes:
            density = processor.average_elements_at_nodes(density)

        points, values = processor.sample_line(density, start, end, num_points=None, semiconductor_only=True)
        ax.plot(points[:, coordinate], values, label=label)

    # Show the current component and the actual fixed coordinate in the title.
    label_cut(ax, coordinate, start, f"{('x', 'y')[component]} current density", "Current density (A/cm²)")
    ax.legend()
    return fig
