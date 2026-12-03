import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
import numpy as np

from Physics.constants import current_depth_factor
from Solver_FVM.Post_Processor import PostProcessor


def plot_mesh(mesher, *, depth_axis=False):
    """Show material regions, triangle edges and named contact edges."""

    post_processor = PostProcessor(mesher)
    triangulation = post_processor.triangulation()

    # Scale the mesh figure to the device's physical aspect ratio.
    width, height = np.ptp(post_processor.points, axis=0)
    figure_height = min(5.2, max(2.25, 1.4 + 8.8 * height / width))
    fig, ax = plt.subplots(figsize=(9, figure_height), layout="constrained")
    region_colors = {region["id"]: region["color"] for region in mesher.regions}

    # Use the actual triangle polygons, including material boundaries and holes
    colors = [region_colors[element["region_id"]] for element in mesher.elements]
    ax.add_collection(PolyCollection(post_processor.points[post_processor.triangles], facecolors=colors, edgecolors="none"))
    ax.triplot(triangulation, color="0.3", linewidth=0.35, alpha=0.7)
    handles = [Patch(facecolor=region_colors[region["id"]], label=region["name"]) for region in mesher.regions]

    # Overlay each named contact on its tagged mesh edges.
    for index, contact in enumerate(mesher.contacts):
        for edge_index, edge_id in enumerate(contact["edge_ids"]):
            endpoints = post_processor.points[mesher.edges[edge_id]["nodes"]]
            line, = ax.plot(endpoints[:, 0], endpoints[:, 1], color=f"C{index % 10}", linewidth=2.4)

            # Add each contact label once even when the electrode covers many edges.
            if edge_index == 0:
                line.set_label(contact["name"])
                handles.append(line)

    ax.set(xlabel="x (µm)", ylabel="y (µm)", title="Triangular mesh and contacts", aspect="equal")

    # Draw positive depth downward for a cross-section with a surface at the top.
    if depth_axis:
        ax.invert_yaxis()

    fig.legend(handles=handles, loc="outside lower center", ncols=min(4, len(handles)))
    return fig


def plot_sweep(mesher, results, title, *, charge_contact=None, current_contacts=None,
               sweep_contact=None, cut_y=None, depth_axis=False, current_units="A/cm"):
    """Plot the final potential map, spatial cuts, and the requested terminal sweep."""

    post_processor = PostProcessor(mesher)
    points = post_processor.points
    min_x, min_y = np.min(points, axis=0)
    max_x, max_y = np.max(points, axis=0)
    # A MOSFET cut follows the channel near the oxide, rather than mid-depth.
    line_y = (min_y + max_y) / 2.0 if cut_y is None else cut_y
    start, end = (min_x, line_y), (max_x, line_y)
    final_state = results[-1]["state_data"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    fig.suptitle(title)
    map_ax, potential_ax, carrier_ax, sweep_ax = axes.flat

    # Include the dielectric in the potential field and mask it from carriers.
    potential_map = map_ax.tripcolor(post_processor.triangulation(), final_state.potential, shading="gouraud")
    fig.colorbar(potential_map, ax=map_ax, label="V")
    map_ax.set(xlabel="x (µm)", ylabel="y (µm)", title=f"Potential map at {results[-1]['voltage']:.3f} V")

    if depth_axis:
        map_ax.invert_yaxis()

    # Compare the first and final operating points along the same physical cut.
    profiles = [results[0], results[-1]] if len(results) > 1 else results

    for point in profiles:
        state = point["state_data"]
        label = f"{point['voltage']:.3f} V"
        style = "-" if point is results[-1] else "--"
        coordinates, potential = post_processor.sample_line(state.potential, start, end, num_points=None)

        # Sample the carrier densities only where the line crosses semiconductor triangles.
        silicon_line, electrons = post_processor.sample_line(state.n, start, end, num_points=None, semiconductor_only=True)
        _, holes = post_processor.sample_line(state.p, start, end, num_points=None, semiconductor_only=True)
        potential_ax.plot(coordinates[:, 0], potential, style, color="tab:blue", label=label)
        carrier_ax.semilogy(silicon_line[:, 0], electrons, style, color="tab:blue", label=f"Electrons, {label}")
        carrier_ax.semilogy(silicon_line[:, 0], holes, style, color="tab:orange", label=f"Holes, {label}")

    potential_title, carrier_title = "Centreline potential", "Centreline carriers"

    if cut_y is not None:
        potential_title, carrier_title = f"Potential at y = {cut_y:g} µm", f"Carrier densities at y = {cut_y:g} µm"

    potential_ax.set(xlabel="x (µm)", ylabel="Potential (V)", title=potential_title)
    carrier_ax.set(xlabel="x (µm)", ylabel="Concentration (cm⁻³)", title=carrier_title)
    potential_ax.set_xlim(min_x, max_x)
    carrier_ax.set_xlim(min_x, max_x)
    carrier_ax.legend(fontsize=9)
    potential_ax.legend()

    # Use one row per converged voltage for terminal I–V or gate Q–V.
    voltages = [point["voltage"] for point in results]

    # Choose between a terminal I-V curve and a dielectric gate charge curve.
    if charge_contact is None:
        contact_names = current_contacts if current_contacts is not None else [contact["name"] for contact in mesher.contacts]
        scale = current_depth_factor(current_units)

        for name in contact_names:
            currents = [scale * point["terminal_currents"][name] for point in results]
            sweep_ax.plot(voltages, currents, "o-", markersize=4, label=name)

        if sweep_contact == "GATE" and current_contacts == ("DRAIN",):
            drain_voltage = final_state.applied_voltages["DRAIN"]
            sweep_ax.set(title=f"Drain current at $V_D$ = {drain_voltage:g} V")
        else:
            sweep_ax.set_title("Terminal I–V")

        sweep_ax.set_ylabel(f"Current into device ({current_units.replace('um', 'µm')})")
    else:
        charges = [point["terminal_charge"][charge_contact] for point in results]
        sweep_ax.plot(voltages, charges, "o-", label=charge_contact)
        sweep_ax.set(ylabel="Terminal charge (C/cm)", title="Gate Q–V")

    sweep_ax.set_xlabel("Applied sweep voltage (V)" if sweep_contact is None else f"{sweep_contact.title()} voltage (V)")
    sweep_ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    sweep_ax.legend()

    for ax in (potential_ax, carrier_ax, sweep_ax):
        ax.grid(alpha=0.25)

    return fig
