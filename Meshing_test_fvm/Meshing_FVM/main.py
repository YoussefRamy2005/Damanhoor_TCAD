import argparse
from contextlib import redirect_stdout
from inspect import signature
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Physics.constants import TERMINAL_CURRENT_UNITS, current_depth_factor
from Plot.cuts import MOSFET_CUTLINES
from Plot import save_data
from Plot.save_data import save_latest_run
from Solver_FVM.Solver_Log import ConsoleLogFile


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a triangular finite-volume device example.")
    parser.add_argument("device", choices=("pn", "moscap", "mosfet", "pn-reference", "moscap-reference",
                                           "npn", "mosfet-output"), nargs="?", default="pn")
    parser.add_argument("--structured", action="store_true", default=None,
                        help="Build the small PN or MOSCAP example from grid lines.")

    # Read the measurement settings separately from the fixed-terminal ramp.
    parser.add_argument("--stop-voltage", type=float, help="Final voltage of the measurement sweep, in V.")
    parser.add_argument("--steps", type=int, help="Number of measurement steps.")
    parser.add_argument("--setup-voltage", type=float, help="Fixed terminal voltage after its setup ramp.")
    parser.add_argument("--setup-steps", type=int, help="Number of steps in the fixed-terminal ramp.")
    parser.add_argument("--drain-voltage", type=float, help="Final drain voltage in a MOSFET example.")
    parser.add_argument("--drain-steps", type=int, help="Number of steps in the MOSFET drain sweep.")
    parser.add_argument("--channel-length", type=float, help="MOSFET gate length in micrometres.")
    parser.add_argument("--bulk-voltage", type=float, help="MOSFET substrate bias held during measurement.")
    parser.add_argument("--impact-ionization", action="store_true", help="Enable impact generation in pn-reference or either MOSFET sweep.")
    parser.add_argument("--mesh-scale", type=float, default=1.0, help="Scale the example mesh spacing.")
    parser.add_argument("--current-units", choices=TERMINAL_CURRENT_UNITS, default="A/um",
                        help="Units for the console totals and I–V plots (default A/um).")
    parser.add_argument("--output-dir", type=Path, help="Save plots and sweep data here.")
    parser.add_argument("--log-file", type=Path, help="Write a copy of the live console output to a file.")
    parser.add_argument("--no-show", action="store_true", help="Run without opening plot windows.")
    parser.add_argument("--plot-layout", choices=("team", "summary"), default="team")

    # Choose between live convergence tables and the terminal summary.
    log_options = parser.add_mutually_exclusive_group()
    log_options.add_argument("--verbose", dest="verbose", action="store_true", help="Show live solver tables (default).")
    log_options.add_argument("--quiet", dest="verbose", action="store_false", help="Print the bias summary only.")
    parser.set_defaults(verbose=True)
    args = parser.parse_args(argv)

    if args.impact_ionization and args.device not in ("pn-reference", "mosfet", "mosfet-output"):
        parser.error("--impact-ionization applies to pn-reference, mosfet and mosfet-output.")
    if not args.device.startswith("mosfet") and (args.channel_length is not None or args.bulk_voltage is not None):
        parser.error("--channel-length and --bulk-voltage require a MOSFET example.")

    # Apply the drain options to the drain sweep in either MOSFET example.
    if args.device.startswith("mosfet"):
        voltage_field, steps_field = ("stop_voltage", "steps") if args.device == "mosfet-output" else ("setup_voltage", "setup_steps")

        for drain_field, sweep_field in (("drain_voltage", voltage_field), ("drain_steps", steps_field)):
            drain_value = getattr(args, drain_field)

            if drain_value is None:
                continue

            sweep_value = getattr(args, sweep_field)

            if sweep_value is not None and sweep_value != drain_value:
                drain_option = drain_field.replace("_", "-")
                sweep_option = sweep_field.replace("_", "-")
                parser.error(f"--{drain_option} and --{sweep_option} specify different values for the drain sweep.")

            setattr(args, sweep_field, drain_value)

    elif any(value is not None for value in (args.setup_voltage, args.setup_steps, args.drain_voltage, args.drain_steps)):
        parser.error("Setup and drain options require a MOSFET example. Select 'mosfet' or 'mosfet-output'.")

    # Send output to the console and optionally copy it to a file during the run.
    if args.log_file is None:
        run_example(args)
    else:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)

        with args.log_file.open("w", encoding="utf-8") as log_file:
            with redirect_stdout(ConsoleLogFile(sys.stdout, log_file)):
                run_example(args)


def run_example(args):
    # Build the selected reference deck and set up the terminals for its sweeps.
    setup_points = None
    depth_axis = args.device.startswith("mosfet")
    charge_contact = "GATE" if args.device.startswith("moscap") else None

    if depth_axis:
        from Examples.MOSFET import run_mosfet
        from Examples.Mosfet_test import run_mosfet_output

        # Identify which terminal each example sets first and which one it measures.
        decks = {
            "mosfet": (run_mosfet, "Silicon NMOS", "DRAIN", "GATE"),
            "mosfet-output": (run_mosfet_output, "Thin-oxide NMOS", "GATE", "DRAIN"),
        }
        runner, title, setup_contact, swept_contact = decks[args.device]
        setup_terminal, swept_terminal = setup_contact.lower(), swept_contact.lower()
        overrides = {
            f"{setup_terminal}_voltage": args.setup_voltage,
            f"{setup_terminal}_steps": args.setup_steps,
            f"{swept_terminal}_voltage": args.stop_voltage,
            f"{swept_terminal}_steps": args.steps,
        }

        # The example defines its own defaults. Read them here so the reported plan and run agree.
        defaults = signature(runner).parameters
        settings = {name: defaults[name].default if value is None else value for name, value in overrides.items()}
        setup_voltage = settings[f"{setup_terminal}_voltage"]
        stop_voltage = settings[f"{swept_terminal}_voltage"]
        _print_sweep_plan("Setup", setup_contact, setup_voltage, settings[f"{setup_terminal}_steps"])
        _print_sweep_plan("Measurement", swept_contact, stop_voltage, settings[f"{swept_terminal}_steps"])

        if args.impact_ionization:
            settings["impact_ionization"] = True
        if args.channel_length is not None:
            settings["channel_length"] = args.channel_length
        if args.bulk_voltage is not None:
            settings["bulk_voltage"] = args.bulk_voltage
        # Keep the CSVs beside this run's archive when the caller selects an output directory.
        output_dir = args.output_dir if args.output_dir is not None else save_data.LATEST_RUN.parent
        mesher, setup_points, results = runner(**settings, mesh_scale=args.mesh_scale, verbose=args.verbose,
                                               output_dir=output_dir)
        current_contact = "DRAIN"

    else:
        from Examples.PN import run_biased_pn_junction, run_pn_reference
        from Examples.MOSCAP import run_moscap, run_moscap_reference
        from Examples.NPN import run_npn

        # The single-ramp decks also keep their default sweep inputs in the example files.
        decks = {
            "pn": (run_biased_pn_junction, "Silicon PN junction", "ANODE"),
            "pn-reference": (run_pn_reference, "Reverse-bias silicon PN junction", "ANODE"),
            "moscap": (run_moscap, "Silicon MOS capacitor", "GATE"),
            "moscap-reference": (run_moscap_reference, "Silicon MOS capacitor", "GATE"),
            "npn": (run_npn, "Open-base silicon NPN", "COLLECTOR"),
        }
        runner, title, swept_contact = decks[args.device]
        defaults = signature(runner).parameters
        stop_voltage = defaults["v_stop"].default if args.stop_voltage is None else args.stop_voltage
        steps = defaults["num_steps"].default if args.steps is None else args.steps
        _print_sweep_plan("Measurement", swept_contact, stop_voltage, steps)

        if args.device in ("pn", "moscap"):
            mesher, results = runner(args.structured, stop_voltage, steps, mesh_scale=args.mesh_scale, verbose=args.verbose)

            if args.structured is None and mesher.x_lines:
                print("Using the coordinate grid because the optional irregular example is disabled.")
        else:
            options = {"impact_ionization": True} if args.impact_ionization else {}
            mesher, results = runner(stop_voltage, steps, mesh_scale=args.mesh_scale, verbose=args.verbose, **options)

        current_contact = swept_contact

    # Report the converged operating points before plotting or exporting them.
    print(f"{title} | {len(mesher.nodes)} nodes, {len(mesher.elements)} triangles")
    print(f"Terminal currents are positive into the device, in {args.current_units} of depth.")

    if setup_points is not None:
        _print_sweep(f"{setup_contact.title()} setup sweep", setup_points, args.current_units)

    # If the fixed-terminal ramp stopped early, report the converged setup points.
    if not results:
        reached = setup_points[-1]["voltage"]
        print(f"{setup_contact.title()} setup stopped at {reached:g} V. Target was {setup_voltage:g} V.")
        print(f"The {swept_contact.lower()} measurement sweep requires the completed setup ramp.")
        results, setup_points = setup_points, None
        swept_contact, stop_voltage = setup_contact, setup_voltage
    else:
        _print_sweep(f"{swept_contact.title()} measurement sweep" if setup_points is not None else None,
                     results, args.current_units)
        reached = results[-1]["voltage"]

        if reached != stop_voltage:
            print(f"Sweep stopped at {reached:g} V. Target was {stop_voltage:g} V.")

    if charge_contact is not None:
        charge = results[-1]["terminal_charge"][charge_contact]
        print(f"Final gate charge = {charge:.4e} C/cm of device depth.")

    # Save the plotting settings and bias information alongside the nodal fields.
    metadata = {"title": title, "swept_contact": swept_contact, "current_contact": current_contact,
                "charge_contact": charge_contact, "cut_y": None, "depth_axis": depth_axis,
                "current_units": args.current_units, "target_voltage": stop_voltage, "reached_voltage": reached}

    if depth_axis:
        # The reference deck includes both a channel and a source vertical cut.
        metadata.update(MOSFET_CUTLINES)
        if args.channel_length is not None:
            metadata.update(channel_length_um=args.channel_length, cut_x=(1.0 + args.channel_length / 2, 0.5))

    # Keep the latest converged run available even when no plot or export was requested.
    latest_run = save_latest_run(mesher, results, metadata)
    print(f"Saved latest run to {latest_run}")

    if args.output_dir is None and args.no_show:
        return

    plot_and_save(args, mesher, results, metadata, setup_points)


def plot_and_save(args, mesher, results, metadata, setup_points):
    import matplotlib.pyplot as plt

    if args.no_show:
        plt.switch_backend("Agg")

    from Plot.device_plot import plot_mesh, plot_sweep
    from Plot.main_plot import generate_plots
    from Plot.save_data import save_iv_csv, save_sweep_csv, save_sweep_states

    swept_contact = metadata["swept_contact"]
    current_contact = metadata["current_contact"]
    cut_y = metadata["cut_y"]
    depth_axis = metadata["depth_axis"]
    charge_contact = metadata["charge_contact"]

    # Export the team's separate views and the combined device summary.
    if args.plot_layout == "team":
        figures = generate_plots(mesher, results, cut_x=metadata.get("cut_x"), cut_y=cut_y,
                                 carrier_cut_y=metadata.get("carrier_cut_y"), band_cut_y=metadata.get("band_cut_y"),
                                 body_cut_y=metadata.get("body_cut_y"),
                                 contact=current_contact, swept_contact=swept_contact, charge_contact=charge_contact,
                                 depth_axis=depth_axis, current_units=args.current_units)
    else:
        figures = {"mesh": plot_mesh(mesher, depth_axis=depth_axis)}

    if args.output_dir is not None or args.plot_layout == "summary":
        figures["sweep"] = plot_sweep(mesher, results, metadata["title"], current_contacts=(current_contact,),
                                      sweep_contact=swept_contact, charge_contact=charge_contact,
                                      cut_y=cut_y, depth_axis=depth_axis, current_units=args.current_units)

    # Export the figures, terminal tables and replay archive from the same converged data.
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)

        for name, figure in figures.items():
            figure.savefig(args.output_dir / f"{args.device}_{name}.png", dpi=160)

        save_sweep_csv(args.output_dir / f"{args.device}_sweep.csv", results)
        save_iv_csv(args.output_dir / f"{args.device}_iv.csv", results, swept_contact, current_contact, args.current_units)

        if setup_points is not None:
            setup_contact = "GATE" if swept_contact == "DRAIN" else "DRAIN"
            save_sweep_csv(args.output_dir / f"{args.device}_{setup_contact.lower()}_setup.csv", setup_points)

        # Use a device-specific name for explicitly exported runs.
        archive_name = "mosfet_gate_states.npz" if args.device == "mosfet" and swept_contact == "GATE" else f"{args.device}_states.npz"
        save_sweep_states(args.output_dir / archive_name, mesher, results, metadata)

    if not args.no_show:
        plt.show()

    for figure in figures.values():
        plt.close(figure)


def _print_sweep_plan(stage, contact, voltage, steps):
    """Show the applied sweep settings before solving the device."""

    if voltage == 0.0:
        print(f"{stage} on {contact} stays at 0 V and requests one point.", flush=True)
    else:
        print(f"{stage} on {contact} from 0 to {voltage:g} V in {steps} requested steps.", flush=True)


def _print_sweep(title, results, current_units):
    if title is not None:
        print(title)

    # Convert only the displayed currents. Each result stores its integrated current in A/cm.
    scale = current_depth_factor(current_units)

    for point in results:
        currents = "  ".join(f"I({name})={scale * current:.4e}" for name, current in point["terminal_currents"].items())
        status = "" if point["requested"] else " (cutback)"
        print(f"V={point['voltage']:.3f} V  {point['solver']}  iterations={point['iterations']:2d}  {currents}{status}")


if __name__ == "__main__":
    main()
