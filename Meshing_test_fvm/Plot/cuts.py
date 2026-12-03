import numpy as np


# Use the same MOSFET cut coordinates for a new solve and a standalone replay, in µm.
MOSFET_CUTLINES = {
    "cut_x": (2.5, 0.5),  # The first vertical cut also sets the vertical current profile.
    "cut_y": 0.018,
    "carrier_cut_y": 0.018,
    "band_cut_y": None,  # Use the carrier cut unless a separate depth is given.
    "body_cut_y": 0.5,
}


def line_through_mesh(processor, cut_axis, cut_pos):
    """Return endpoints for a horizontal (fixed y) or vertical (fixed x) cut."""

    # Find the physical bounds of the point cloud so the cut spans the whole device.
    lower = np.min(processor.points, axis=0)
    upper = np.max(processor.points, axis=0)

    # Hold y fixed and return the varying x column for a horizontal cut.
    if cut_axis == "y":
        position = (lower[1] + upper[1]) / 2 if cut_pos is None else cut_pos
        return (lower[0], position), (upper[0], position), 0

    # Hold x fixed and return the varying y column for a depth cut.
    if cut_axis == "x":
        position = (lower[0] + upper[0]) / 2 if cut_pos is None else cut_pos
        return (position, lower[1]), (position, upper[1]), 1

    raise ValueError("A cut fixes either the 'x' or 'y' coordinate.")


def label_cut(ax, coordinate, start, title, ylabel):
    # A cut at fixed y varies x. Units remain those of the mesh, in µm.
    axes = ("x", "y")
    fixed = 1 - coordinate

    # Put the fixed coordinate and its units directly in the plot title.
    ax.set(xlabel=f"{axes[coordinate]} (µm)", ylabel=ylabel,
           title=f"{title} at {axes[fixed]} = {start[fixed]:g} µm")
    ax.grid(alpha=0.25)
