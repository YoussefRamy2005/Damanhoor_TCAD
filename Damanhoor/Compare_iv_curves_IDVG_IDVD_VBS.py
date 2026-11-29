import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import tkinter as tk
from tkinter import filedialog
import mplcursors


# Set True to use a logarithmic current axis.
# In logarithmic mode, zero-current points are omitted because log(0) is undefined.
log_plot = False


def select_files(title):
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    file_paths = filedialog.askopenfilenames(
        title=title,
        filetypes=[
            ("Data files", "*.csv *.CSV *.log *.LOG *.dat"),
            ("All files", "*.*")
        ]
    )
    selected = root.tk.splitlist(file_paths)
    root.destroy()
    return selected


def find_column(df, expected_name):
    """Find a column by name, ignoring capitalization and surrounding spaces."""
    expected = expected_name.strip().lower()
    for column in df.columns:
        if str(column).strip().lower() == expected:
            return column
    return None


def prepare_xy(voltage, current):
    """Convert data to numeric arrays, take current magnitude, and sort by voltage."""
    voltage = pd.to_numeric(pd.Series(voltage), errors="coerce").to_numpy()
    current = pd.to_numeric(pd.Series(current), errors="coerce").to_numpy()

    valid = np.isfinite(voltage) & np.isfinite(current)
    voltage = voltage[valid]
    current = np.abs(current[valid])

    order = np.argsort(voltage)
    return voltage[order], current[order]


def add_curve(ax, voltage, current, label, plotted_lines, marker_style="-o"):
    voltage, current = prepare_xy(voltage, current)

    if log_plot:
        # A logarithmic axis cannot display zero or negative values.
        valid = current > 0
        voltage = voltage[valid]
        current = current[valid]

    if len(voltage) == 0:
        print(f"Skipping {label}: no valid points to plot.")
        return

    line, = ax.plot(
        voltage,
        current,
        marker_style,
        label=label,
        linewidth=2,
        markersize=4
    )
    plotted_lines.append(line)


def plot_tonyplot_file(ax, file_path, plotted_lines):
    """Read Silvaco TonyPlot text files using the existing d-record convention."""
    voltage_data = []
    current_data = []

    with open(file_path, "r") as file:
        for line in file:
            if line.lstrip().startswith("d "):
                parts = line.split()
                try:
                    voltage_data.append(float(parts[4]))
                    current_data.append(float(parts[6]))
                except (IndexError, ValueError):
                    continue

    add_curve(
        ax,
        voltage_data,
        current_data,
        os.path.basename(file_path),
        plotted_lines,
        marker_style="--"
    )


def plot_csv_file(ax, file_path, plotted_lines):
    df = pd.read_csv(file_path)
    if df.empty:
        print(f"Skipping {os.path.basename(file_path)}: CSV is empty.")
        return

    filename = os.path.basename(file_path)

    # Four-column TCAD format for ID-VG curves at multiple drain voltages:
    # Channel Length (um), Drain Voltage, Gate Voltage, Drain Current
    length_col = find_column(df, "Channel Length (um)")
    drain_voltage_col = find_column(df, "Drain Voltage")
    gate_voltage_col = find_column(df, "Gate Voltage")
    current_col = find_column(df, "Drain Current")

    if all(col is not None for col in (
        length_col, drain_voltage_col, gate_voltage_col, current_col
    )):
        for col in (length_col, drain_voltage_col, gate_voltage_col, current_col):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        valid = df[
            [length_col, drain_voltage_col, gate_voltage_col, current_col]
        ].notna().all(axis=1)
        df = df.loc[valid]

        # One curve for every (channel length, drain voltage) combination.
        for (channel_length, drain_voltage), group in df.groupby(
            [length_col, drain_voltage_col], sort=True
        ):
            label = (
                f"{filename} (L = {channel_length:g} um, "
                f"V_D = {drain_voltage:g} V)"
            )
            add_curve(
                ax,
                group[gate_voltage_col],
                group[current_col],
                label,
                plotted_lines
            )
        return

    # Four-column TCAD format for ID-VG curves at different substrate biases:
    # Drain Voltage, Substrate Voltage, Gate Voltage, Drain Current
    substrate_voltage_col = find_column(df, "Substrate Voltage")

    if all(col is not None for col in (
        drain_voltage_col, substrate_voltage_col, gate_voltage_col, current_col
    )):
        for col in (drain_voltage_col, substrate_voltage_col,
                    gate_voltage_col, current_col):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        valid = df[
            [drain_voltage_col, substrate_voltage_col,
             gate_voltage_col, current_col]
        ].notna().all(axis=1)
        df = df.loc[valid]

        # Each (V_D, V_B) pair produces one ID-VG curve.
        for (drain_voltage, substrate_voltage), group in df.groupby(
            [drain_voltage_col, substrate_voltage_col], sort=True
        ):
            label = (
                f"{filename} (V_D = {drain_voltage:g} V, "
                f"V_B = {substrate_voltage:g} V)"
            )
            add_curve(
                ax,
                group[gate_voltage_col],
                group[current_col],
                label,
                plotted_lines
            )
        return

    # Previous combined TCAD format for ID-VD curves:
    # Channel Length, Drain Voltage, Drain Current
    length_col = find_column(df, "Channel Length (um)")
    if length_col is None:
        length_col = find_column(df, "Channel Length")
    voltage_col = find_column(df, "Drain Voltage")
    current_col = find_column(df, "Drain Current")

    if length_col is not None and voltage_col is not None and current_col is not None:
        df[length_col] = pd.to_numeric(df[length_col], errors="coerce")

        for channel_length, group in df.groupby(length_col, sort=True):
            label = f"{filename} (L = {channel_length:g} um)"
            add_curve(
                ax,
                group[voltage_col],
                group[current_col],
                label,
                plotted_lines
            )
        return

    # Generic three-column format:
    # first column = curve parameter, second = voltage, third = current.
    if df.shape[1] >= 3:
        parameter_col, voltage_col, current_col = df.columns[:3]

        for parameter_value, group in df.groupby(parameter_col, sort=True):
            label = f"{filename} ({parameter_col} = {parameter_value})"
            add_curve(
                ax,
                group[voltage_col],
                group[current_col],
                label,
                plotted_lines
            )
        return

    # Standard two-column format: voltage, current.
    if df.shape[1] >= 2:
        voltage_col, current_col = df.columns[:2]
        add_curve(
            ax,
            df[voltage_col],
            df[current_col],
            filename,
            plotted_lines
        )
        return

    raise ValueError("CSV must contain at least two columns.")


def plot_iv_comparison(file_paths):
    if not file_paths:
        print("No files were selected.")
        return

    print(f"Selected {len(file_paths)} file(s) to plot.")

    fig, ax = plt.subplots(figsize=(10, 6))
    plotted_lines = []

    for file_path in file_paths:
        filename = os.path.basename(file_path)
        print(f"Processing: {filename}")

        try:
            extension = os.path.splitext(filename)[1].lower()

            if extension in (".log", ".dat"):
                plot_tonyplot_file(ax, file_path, plotted_lines)
            elif extension == ".csv":
                plot_csv_file(ax, file_path, plotted_lines)
            else:
                # Try CSV first for files with an unrecognized extension.
                plot_csv_file(ax, file_path, plotted_lines)

        except Exception as error:
            print(f"Error reading {filename}: {error}")

    ax.set_xlabel("Applied Voltage (V)", fontsize=12, fontweight="bold")

    if log_plot:
        ax.set_yscale("log")
        ax.set_ylabel("|Drain Current| (A/um) - logarithmic scale",
                      fontsize=12, fontweight="bold")
    else:
        ax.set_ylabel("|Drain Current| (A/um)",
                      fontsize=12, fontweight="bold")

    ax.set_title("Multi-Device I-V Curve Comparison (Click on points!)",
                 fontsize=14)
    ax.grid(True, linestyle="--", alpha=0.7)
    if plotted_lines:
        ax.legend(fontsize=9)
        cursor = mplcursors.cursor(plotted_lines, multiple=True)

        @cursor.connect("add")
        def on_add(selection):
            # The plotted y-coordinate is the actual current, including in log mode.
            selection.annotation.set_text(
                f"{selection.artist.get_label()}\n"
                f"V_D: {selection.target[0]:.4g} V\n"
                f"|I_D|: {selection.target[1]:.4e} A/um"
            )
            selection.annotation.get_bbox_patch().set(fc="white", alpha=0.9)
    else:
        print("No valid curves were found.")

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    print("=== Multi-File TCAD IV Curve Plotter ===")
    print("Select one or more CSV, LOG, or DAT files.")
    files_to_plot = select_files(
        "Select files to compare (hold Ctrl to select multiple)"
    )

    if files_to_plot:
        plot_iv_comparison(files_to_plot)
    else:
        print("File selection cancelled.")
