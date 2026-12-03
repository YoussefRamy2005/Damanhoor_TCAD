import argparse
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np

# Resolve saved paths relative to the project even when this file is launched from another folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from Physics.physics_engine import PhysicsEngine
from Physics.constants import TERMINAL_CURRENT_UNITS
from Plot.carriers_1D import plot_carriers_1d
from Plot.currents_1D import plot_currents_1d
from Plot.currents_3D import plot_currents_3d
from Plot.cuts import MOSFET_CUTLINES
from Plot.element_plot import plot_device_elements
from Plot.energy_bands import plot_energy_bands
from Plot.iv_curve import plot_iv_curve, plot_qv_curve
from Plot.potential_1D import plot_potential_1d
from Plot.potential_3D import plot_potential_3d
from Plot.save_data import LATEST_RUN, load_simulation
from Solver_FVM.Current_Density_Engine import CurrentDensityEngine


PLOT_GROUPS = ("mesh", "potential", "carriers", "bands", "currents", "iv")

# =========================================================
# Plot control panel for running this file directly
# =========================================================

DATA_FILE = None  # Use the latest run. Set an archive path to open a specific run.
BIAS_INDEX = -1  # Use -1 for the last saved point or 0 for the first.

# Remove a group from this tuple to skip its figures.
ENABLED_PLOTS = ("mesh", "potential", "carriers", "bands", "currents", "iv")

# Override any shared cut setting here when reopening a run from the control panel.
CUTLINES = MOSFET_CUTLINES.copy()


def generate_plots(mesher, results, *, physics=None, bias_index=-1, cut_x=None, cut_y=None,
                   carrier_cut_y=None, band_cut_y=None, body_cut_y=None, contact=None, swept_contact=None,
                   charge_contact=None, depth_axis=False, current_units="A/cm", groups=PLOT_GROUPS):
    """Make the team's separate figures from a converged FVM bias point."""

    # Pick the saved spatial state and recover its material models for the derived plots.
    state = results[bias_index]["state_data"]

    if physics is None and state.physics_config is not None:
        physics = PhysicsEngine(state.physics_config)

    # Accept one or several vertical cuts and let the band cut follow the carrier cut by default.
    x_cuts = [None] if cut_x is None else list(np.atleast_1d(cut_x))
    carrier_cut_y = cut_y if carrier_cut_y is None else carrier_cut_y
    band_cut_y = carrier_cut_y if band_cut_y is None else band_cut_y
    figures = {}

    # Plot the mesh and the doping before creating the final-bias profiles.
    if "mesh" in groups:
        figures["mesh"], figures["doping"] = plot_device_elements(mesher, depth_axis=depth_axis)

    # Plot the potential along the requested lines and across the full device surface.
    if "potential" in groups:
        figures["potential_horizontal"] = plot_potential_1d(mesher, state.potential, "y", cut_y)

        for index, position in enumerate(x_cuts):
            name = "potential_vertical" if index == 0 else f"potential_x_{position:g}"
            figures[name] = plot_potential_1d(mesher, state.potential, "x", position)

        figures["potential_3d"] = plot_potential_3d(mesher, state.potential)

    # Carrier plots need a semiconductor region in the saved mesh.
    has_silicon = state.semiconductor_area.any()

    if "carriers" in groups and has_silicon:
        figures["carriers"] = plot_carriers_1d(mesher, state.n, state.p, "y", carrier_cut_y)

    # These diagnostics depend on the material models used for the original solve.
    if physics is not None and has_silicon:
        if "bands" in groups:
            figures["energy_bands"] = plot_energy_bands(mesher, state, physics, "y", band_cut_y)

        if "currents" in groups:

            # Recover one nodal field from the solved face fluxes for the cutlines and surfaces.
            currents = CurrentDensityEngine(mesher, physics).calculate_currents(state, at_nodes=True)
            figures["current_horizontal"] = plot_currents_1d(mesher, currents, "y", cut_y, at_nodes=True)

            if x_cuts:
                figures["current_vertical"] = plot_currents_1d(mesher, currents, "x", x_cuts[0], at_nodes=True)

            figures["current_3d"] = plot_currents_3d(mesher, currents, at_nodes=True)
            figures["current_3d_y"] = plot_currents_3d(mesher, currents, direction="y", at_nodes=True)

            if body_cut_y is not None:
                figures["current_body_horizontal"] = plot_currents_1d(mesher, currents, "y", body_cut_y, at_nodes=True)

    # Terminal curves are taken from the entire sweep, independent of bias_index.
    if "iv" in groups:
        contacts = results[-1]["terminal_currents"]

        # Use the requested terminal, otherwise prefer the drain when the device has one.
        name = contact or next((name for name in contacts if name == "DRAIN"), next(iter(contacts)))
        voltages = [point["voltage"] for point in results]
        values = [point["terminal_currents"][name] for point in results]
        label = "Applied voltage (V)" if swept_contact is None else f"{swept_contact.title()} voltage (V)"
        figures["iv_linear"] = plot_iv_curve(voltages, values, xlabel=label, label=name, current_units=current_units)
        figures["iv_log"] = plot_iv_curve(voltages, values, xlabel=label, log_scale=True, label=name,
                                          current_units=current_units)

        # Add the gate charge curve for a sweep configured to report it.
        if charge_contact is not None:
            charges = [point["terminal_charge"][charge_contact] for point in results]
            figures["gate_charge"] = plot_qv_curve(voltages, charges, xlabel=label, label=charge_contact)

    return figures


def run_post_processing(argv=None):
    parser = argparse.ArgumentParser(description="Plot a saved FVM simulation without running the solver.")
    parser.add_argument("archive", type=Path, nargs="?", help="Saved run. Omit it to open the latest run or the control panel's file.")
    parser.add_argument("--bias-index", type=int, help="Index of the saved spatial solution.")
    parser.add_argument("--x", type=float, action="append", help="Fixed x coordinate for a vertical cut, in µm. Repeat for more cuts.")
    parser.add_argument("--y", type=float, help="Fixed y coordinate for horizontal cuts, in µm.")
    parser.add_argument("--contact", type=str.upper, help="Contact to use for the I–V figures.")
    parser.add_argument("--current-units", choices=TERMINAL_CURRENT_UNITS, help="Units for terminal current plots.")
    parser.add_argument("--plots", nargs="+", choices=PLOT_GROUPS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args(argv)

    # Use a headless backend when the caller only wants to export the figures.
    import matplotlib.pyplot as plt

    if args.no_show:
        plt.switch_backend("Agg")

    # Open the latest run by default. The control panel and command line can select an older run.
    use_control_panel = args.archive is None
    archive = args.archive

    if use_control_panel:
        archive = LATEST_RUN if DATA_FILE is None else PROJECT_ROOT / DATA_FILE

    if not archive.is_file():
        parser.error(f"Could not find a saved run at {archive}. Run a device example or pass an existing archive path.")

    try:
        simulation = load_simulation(archive)
    except (KeyError, ValueError, OSError, BadZipFile) as error:
        parser.error(f"Could not open {archive}. {error}")
    results = simulation["sweep_results"]
    metadata = simulation["metadata"]
    physics = simulation["physics_engine"]

    # Keep the editable MOSFET cuts in the control panel. Other devices use their saved cuts.
    cutlines = CUTLINES if use_control_panel and metadata.get("depth_axis") else metadata
    bias_index = args.bias_index

    if bias_index is None:
        bias_index = BIAS_INDEX if use_control_panel else -1

    if not -len(results) <= bias_index < len(results):
        parser.error(f"Bias index {bias_index} is outside the saved range for {len(results)} points.")

    groups = args.plots if args.plots is not None else (ENABLED_PLOTS if use_control_panel else PLOT_GROUPS)

    if args.contact is not None and args.contact not in results[-1]["terminal_currents"]:
        choices = ", ".join(results[-1]["terminal_currents"])
        parser.error(f"Unknown contact '{args.contact}' for this run. Contacts are {choices}.")

    # Report the actual contact biases of the plotted state for comparisons between runs.
    voltages = results[bias_index]["state_data"].applied_voltages
    biases = ", ".join(f"{name} = {voltage:g} V" for name, voltage in voltages.items())
    print(f"Plotting {archive} at {biases}")

    target, reached = metadata.get("target_voltage"), metadata.get("reached_voltage")

    if target is not None and reached is not None and reached != target:
        print(f"The sweep reached {reached:g} V of the requested {target:g} V.")

    if physics is None and {"bands", "currents"}.intersection(groups):
        detail = simulation["physics_issue"] or "This archive contains no saved physics settings."
        print(f"{detail} Band and current-density plots were skipped.")

    # Draw the selected figures from the stored mesh and fields.
    figures = generate_plots(
        simulation["mesher"], results, physics=physics, bias_index=bias_index,
        cut_x=cutlines.get("cut_x") if args.x is None else args.x,
        cut_y=cutlines.get("cut_y") if args.y is None else args.y,
        carrier_cut_y=cutlines.get("carrier_cut_y") if args.y is None else args.y,
        band_cut_y=cutlines.get("band_cut_y") if args.y is None else args.y,
        body_cut_y=cutlines.get("body_cut_y"),
        contact=args.contact or metadata.get("current_contact"), swept_contact=metadata.get("swept_contact"),
        charge_contact=metadata.get("charge_contact"), depth_axis=metadata.get("depth_axis", False),
        current_units=args.current_units or metadata.get("current_units", "A/um"), groups=groups
    )

    # Export the same figures that would otherwise be drawn in the interactive windows.
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)

        for name, figure in figures.items():
            figure.savefig(args.output_dir / f"{name}.png", dpi=160)

    if not args.no_show:
        plt.show()

    for figure in figures.values():
        plt.close(figure)


if __name__ == "__main__":
    run_post_processing()
