import argparse
import csv
from pathlib import Path

import numpy as np

from Physics.constants import TERMINAL_CURRENT_UNITS, current_depth_factor

"""FIX THE IMPORTION ISSUE"""

def read_iv_curve(filename, contact, reference_units, *, sweep_contact=None,
                  electrode_order=("SOURCE", "DRAIN", "GATE", "BULK"), reference_depth_um=None, select=None):
    """Read a named FVM terminal, two-column reference CSV, or TonyPlot data rows."""

    # Read the nonempty records and locate the current column for the selected terminal.
    columns = f"{contact.upper()} current (A/cm)"

    with open(filename, encoding="utf-8-sig", newline="") as stream:
        lines = [line.strip() for line in stream if line.strip()]

    if not lines:
        raise ValueError(f"No curve data in {filename}.")

    # Detect detailed FVM tables before handling the text and two-column reference formats.
    header = next(csv.reader(lines[:1]))

    if "Sweep voltage (V)" in header:
        # The FVM CSV already uses current per centimetre of device depth.
        if columns not in header:
            raise ValueError(f"{filename} does not contain {columns}.")

        voltage_column = "Sweep voltage (V)" if sweep_contact is None else f"{sweep_contact.upper()} voltage (V)"

        if voltage_column not in header:
            raise ValueError(f"{filename} does not contain {voltage_column}.")

        rows = csv.DictReader(lines)
        pairs = [(float(row[voltage_column]), float(row[columns])) for row in rows]

        if not pairs:
            raise ValueError(f"No numeric voltage/current pairs in {filename}.")

        return np.array(pairs).T

    tonyplot_rows = [words[1:] for line in lines if (words := line.split())[0] == "d"]

    if tonyplot_rows:
        # TonyPlot writes one voltage, internal voltage and current triplet per
        # electrode. Select voltage and current independently for I_D–V_G.
        columns_per_row = len(tonyplot_rows[0])

        if not columns_per_row or columns_per_row % 3 or any(len(row) != columns_per_row for row in tonyplot_rows):
            raise ValueError(f"Unexpected electrode columns in {filename}.")

        data = np.array(tonyplot_rows, dtype=float)
        count = columns_per_row // 3
        electrodes = [name.upper() for name in electrode_order[:count]]

        if (len(set(electrodes)) != count or contact.upper() not in electrodes
                or (sweep_contact is not None and sweep_contact.upper() not in electrodes)):
            raise ValueError(f"Check the TonyPlot electrode order for {filename}.")

        voltage_columns = data[:, ::3]
        current_index = electrodes.index(contact.upper())

        # Use the electrode with the largest voltage span when the sweep terminal was omitted.
        if sweep_contact is None:
            voltage_index = int(np.argmax(np.ptp(voltage_columns, axis=0)))
        else:
            voltage_index = electrodes.index(sweep_contact.upper())

        pairs = np.column_stack((voltage_columns[:, voltage_index], data[:, 3 * current_index + 2]))
    elif len(header) > 2:
        # Team length and bias families put fixed parameters before the measured columns.
        current_name = f"{contact.title()} Current"
        voltage_name = f"{sweep_contact.title()} Voltage" if sweep_contact else None
        if current_name not in header or voltage_name not in header:
            raise ValueError(f"Select the sweep and current electrodes for {header}.")

        fixed = [key for key in header if key not in (voltage_name, current_name)]
        selection = select or {}
        if set(selection) - set(fixed):
            raise ValueError(f"Select fixed columns from {fixed}.")

        rows = [row for row in csv.DictReader(lines)
                if all(np.isclose(float(row[key]), value, rtol=1e-10, atol=1e-14) for key, value in selection.items())]
        if any(len({float(row[key]) for row in rows}) > 1 for key in fixed):
            raise ValueError(f"Select one curve with --select for the varying columns in {fixed}.")

        pairs = [(float(row[voltage_name]), float(row[current_name])) for row in rows]
    else:

        # Read a labeled current unit if the two-column file includes one.
        if len(header) > 1:
            # An export with one voltage column cannot supply a different terminal's voltage.
            voltage_label = header[0].split("(", 1)[0].upper().split()
            electrodes = {name.upper() for name in electrode_order} | {contact.upper()}

            if (sweep_contact is not None and len(voltage_label) == 2 and voltage_label[1] == "VOLTAGE"
                    and voltage_label[0] in electrodes and voltage_label[0] != sweep_contact.upper()):
                raise ValueError(f"{filename} contains {voltage_label[0]} voltage. The requested axis is {sweep_contact.upper()}.")

            heading = header[1].lower().replace("µ", "u").replace("μ", "u")

            for units in (*TERMINAL_CURRENT_UNITS, "A"):
                if f"({units.lower()})" in heading:
                    reference_units = units
                    break

        # Treat the first row as an optional header and require numeric values on the remaining
        # rows.
        pairs = []

        for index, row in enumerate(csv.reader(lines)):
            try:
                pairs.append((float(row[0]), float(row[1])))
            except (ValueError, IndexError):
                if index != 0:
                    raise ValueError(f"Invalid voltage or current at data line {index + 1} in {filename}.")

    if len(pairs) == 0:
        raise ValueError(f"No numeric voltage/current pairs in {filename}.")

    # Normalize incoming currents to A/cm before converting them to the requested display unit.
    voltage, current = np.array(pairs).T
    if reference_units == "A":
        if reference_depth_um is None or not np.isfinite(reference_depth_um) or reference_depth_um <= 0:
            raise ValueError("Total current in A requires a positive --reference-depth-um.")
        return voltage, current / (reference_depth_um * 1e-4)

    return voltage, current / current_depth_factor(reference_units)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare terminal curves from FVM and reference files.")
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--labels", nargs="+", help="Legend label for each input file.")
    parser.add_argument("--contact", default="DRAIN")
    parser.add_argument("--sweep-contact", help="Voltage electrode to use or check against the file's label.")
    parser.add_argument("--electrode-order", nargs="+", default=("SOURCE", "DRAIN", "GATE", "BULK"),
                        help="TonyPlot electrode order for a device with a different terminal layout.")
    parser.add_argument("--reference-units", choices=(*TERMINAL_CURRENT_UNITS, "A"), default="A/um",
                        help="Units for reference files without a current-unit label.")
    parser.add_argument("--reference-depth-um", type=float, help="Out-of-plane depth for total-current inputs in A.")
    parser.add_argument("--select", action="append", default=[], metavar="COLUMN=VALUE",
                        help="Select a fixed bias or channel length in a combined FDM CSV.")
    parser.add_argument("--plot-units", choices=TERMINAL_CURRENT_UNITS, default="A/um")
    parser.add_argument("--xlabel", default="Applied voltage (V)")
    parser.add_argument("--log", action="store_true")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args(argv)

    try:
        selection = dict((key, float(value)) for key, value in (item.rsplit("=", 1) for item in args.select))
    except ValueError:
        parser.error("--select requires COLUMN=VALUE with a numeric value.")

    # A headless run needs file paths. An interactive run can ask for them through the file picker.
    if not args.files and args.no_show:
        parser.error("Specify input paths for a headless comparison.")

    if not args.files:
        from tkinter import Tk, filedialog
        window = Tk()
        window.withdraw()

        try:
            args.files = [Path(path) for path in filedialog.askopenfilenames(
                title="Select I–V curves", filetypes=(("Data files", "*.csv *.log *.dat"), ("All files", "*.*"))
            )]
        finally:
            window.destroy()

        if not args.files:
            return

    if args.labels is not None and len(args.labels) != len(args.files):
        parser.error("Provide one legend label per input file.")

    import matplotlib.pyplot as plt

    if args.no_show:
        plt.switch_backend("Agg")

    fig, ax = plt.subplots(layout="constrained")

    # Apply the same display conversion to every curve, whatever units its input file used.
    output_scale = current_depth_factor(args.plot_units)
    output_units = args.plot_units.replace("um", "µm")
    has_positive_points = False
    names = [filename.name for filename in args.files] if args.labels is None else args.labels

    for filename, name in zip(args.files, names):
        try:
            voltage, current = read_iv_curve(filename, args.contact, args.reference_units,
                                            sweep_contact=args.sweep_contact, electrode_order=args.electrode_order,
                                            reference_depth_um=args.reference_depth_um, select=selection)
        except (OSError, ValueError) as error:
            plt.close(fig)
            parser.error(str(error))

        current *= output_scale
        has_positive_points |= np.any(current != 0)

        if args.log:
            current = np.where(current != 0, np.abs(current), np.nan)

        ax.plot(voltage, current, "o-", markersize=3, label=name, picker=5)

    # Use a logarithmic axis only when at least one plotted current has nonzero magnitude.
    if args.log and has_positive_points:
        ax.set_yscale("log")
    elif args.log:
        ax.text(0.5, 0.5, "All selected curves have zero current.", transform=ax.transAxes, ha="center")

    current_label = "|Current|" if args.log else "Current"
    ax.set(xlabel=args.xlabel, ylabel=f"{current_label} ({output_units})", title="I–V comparison")
    ax.grid(alpha=0.25)
    ax.legend()

    # A click displays the exact plotted point and its source.
    def annotate(event):
        line = event.artist
        index = event.ind[0]
        x, y = line.get_xdata()[index], line.get_ydata()[index]
        ax.annotate(f"{line.get_label()}\n{x:.4g} V, {y:.4g} {output_units}", (x, y), xytext=(6, 6),
                    textcoords="offset points", bbox={"facecolor": "white", "alpha": 0.85})
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("pick_event", annotate)

    # Save the comparison figure to a file when an output path was provided.
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=160)

    if not args.no_show:
        plt.show()

    plt.close(fig)


if __name__ == "__main__":
    main()
