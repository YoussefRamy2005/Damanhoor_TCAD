# plot/element_plot.py
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.collections import PolyCollection


def plot_device_elements(mesher):
    """
    Professional TCAD mesh visualization showing doping profile and materials.
    """
    if getattr(mesher, 'elements', None) is None or len(mesher.elements) == 0:
        print("Warning: No elements to plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 6), dpi=120)

    all_doping = [
        el.doping for el in mesher.elements
        if abs(el.doping) > 0
    ]
    max_dop = max([abs(d) for d in all_doping]) if all_doping else 1e15

    norm = mcolors.SymLogNorm(
        linthresh=1e10,
        linscale=1,
        vmin=-max_dop,
        vmax=max_dop,
        base=10
    )

    colors = ['#0033a0', '#ffffff', '#d2691e']
    cmap = mcolors.LinearSegmentedColormap.from_list(
        'TCAD_Doping',
        colors
    )

    verts = []
    facecolors = []

    for el in mesher.elements:
        n0, n1, n2, n3 = el.nodes

        pts = [
            (mesher.nodes[n0].x, mesher.nodes[n0].y),
            (mesher.nodes[n1].x, mesher.nodes[n1].y),
            (mesher.nodes[n2].x, mesher.nodes[n2].y),
            (mesher.nodes[n3].x, mesher.nodes[n3].y)
        ]

        verts.append(pts)

        region_upper = el.region.upper() if el.region else "UNKNOWN"

        if (
            region_upper in ['OXIDE', 'SIO2', 'INSULATOR']
            or el.epsilon < 4e-14
        ):
            facecolors.append('green')

        elif region_upper == 'VACUUM':
            facecolors.append('white')

        else:
            facecolors.append(cmap(norm(el.doping)))

    mesh_collection = PolyCollection(
        verts,
        facecolors=facecolors,
        edgecolors='black',
        linewidths=0.2,
        alpha=0.9
    )

    ax.add_collection(mesh_collection)

    has_contacts = (
        hasattr(mesher, 'contacts')
        and len(mesher.contacts) > 0
    )

    dev_width = max(mesher.x_lines) - min(mesher.x_lines)
    dev_depth = max(mesher.y_lines) - min(mesher.y_lines)

    if has_contacts:
        thick_x = dev_width * 5
        thick_y = dev_depth * 5

        for c in mesher.contacts:
            # ocation
            x_min = c.get('x_min', 0)
            x_max = c.get('x_max', 0)
            y_min = c.get('y_min', 0)
            y_max = c.get('y_max', 0)

            w = x_max - x_min
            h = y_max - y_min

            # Handle cases where the contact is a line (zero width or height)
            if w < 1e-6:
                w = thick_x
                x_min = x_min - (thick_x / 2)  # Shift left to center the rectangle
            if h < 1e-6:
                h = thick_y
                y_min = y_min - (thick_y / 2)

            # Draw the contact rectangle
            rect = patches.Rectangle(
                (x_min, y_min),
                w,
                h,
                linewidth=1,
                edgecolor='black',
                facecolor='gold',
                zorder=10
            )

            ax.add_patch(rect)

    pad_x = dev_width * 0.05 if dev_width > 0 else 0.5
    pad_y = dev_depth * 0.05 if dev_depth > 0 else 0.5

    ax.set_xlim(
        min(mesher.x_lines) - pad_x,
        max(mesher.x_lines) + pad_x
    )

    ax.set_ylim(
        min(mesher.y_lines) - pad_y,
        max(mesher.y_lines) + pad_y
    )

    ax.invert_yaxis()

    ax.set_title(
        'TCAD Mesh: Net Doping Profile',
        fontsize=14,
        fontweight='bold',
        pad=15
    )

    ax.set_xlabel(r'Width ($\mu$m)', fontsize=12)
    ax.set_ylabel(r'Depth ($\mu$m)', fontsize=12)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    max_power = int(np.ceil(np.log10(max_dop)))

    cbar_ticks = [0.0]

    for p in range(10, max_power + 1):
        cbar_ticks.append(1e1**p)
        cbar_ticks.append(-1e1**p)

    cbar_ticks.sort()

    cbar = fig.colorbar(
        sm,
        ax=ax,
        fraction=0.046,
        pad=0.04,
        ticks=cbar_ticks
    )

    cbar.set_label(
        r'Net Doping Concentration [cm$^{-3}$]'
        + '\n(- P-type | + N-type)',
        fontsize=11
    )

    legend_handles = []

    if has_contacts:
        legend_handles.append(
            patches.Patch(
                color='gold',
                label='Metal Contacts'
            )
        )

    legend_handles.append(
        patches.Patch(
            color='lightgrey',
            label='Insulator / Oxide'
        )
    )

    legend_handles.append(
        patches.Patch(
            facecolor='none',
            edgecolor='black',
            linewidth=0.5,
            label='Silicon'
        )
    )

    ax.legend(
        handles=legend_handles,
        loc='upper center',
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        frameon=True,
        shadow=True
    )

    plt.tight_layout()