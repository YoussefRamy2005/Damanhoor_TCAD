"""Compare TCAD/Silvaco I-V sweeps. Run directly to select multiple files.

Dependencies: numpy, pandas, matplotlib. Optional: mplcursors (click annotations
also work without it). Run with --help for command-line options.
"""
import argparse
import csv
import io
import re
import sys
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# User settings (also overridable from the command line).
log_plot = False  # log-scale y-axis for current
sweep_mode = "auto"  # auto, idvd, idvg, idvb, generic
current_unit = "A/um"  # assumption for files WITHOUT a declared current unit
# Optional per-file overrides for ambiguous datasets, e.g.:
# FILE_SWEEPS = {"transfer.csv": "idvg", "output.csv": "idvd"}
FILE_SWEEPS = {}
# TonyPlot text d-record positions (zero-based; legacy convention).
TONYPLOT_VOLTAGE_INDEX = 4
TONYPLOT_CURRENT_INDEX = 6

AXES = {"vd": ("ID–VD", "Drain voltage (V)", "V_D"),
        "vg": ("ID–VG", "Gate voltage (V)", "V_G"),
        "vb": ("ID–VB", "Substrate/body voltage (V)", "V_B"),
        "v": ("I–V", "Applied voltage (V)", "V")}
MODES = {"idvd": "vd", "idvg": "vg", "idvb": "vb", "generic": "v"}
ALIASES = {
    "vd": ("drain voltage", "drain bias", "drain external voltage", "vd", "vds", "v drain", "drain source voltage"),
    "vg": ("gate voltage", "gate bias", "gate external voltage", "vg", "vgs", "v gate", "gate source voltage"),
    "vb": ("substrate voltage", "body voltage", "bulk voltage", "back gate voltage", "substrate bias", "body bias", "bulk bias", "vb", "vbs", "vsb", "vsub", "vbody", "vbulk"),
    "vs": ("source voltage", "source bias", "vs"),
    "id": ("drain current", "drain terminal current", "drain current density", "id", "ids", "i drain", "i d"),
    "v": ("voltage", "applied voltage", "bias voltage", "bias", "v", "sweep voltage"),
    "i": ("current", "i", "terminal current", "total current"),
    "length": ("channel length", "gate length", "length", "l", "lg", "lch"),
    "width": ("channel width", "device width", "width", "w"),
    "temperature": ("temperature", "temp", "t"),
}
PARAM_LABEL = {"vd": "V_D", "vg": "V_G", "vb": "V_B", "vs": "V_S", "length": "L", "width": "W", "temperature": "T"}
VOLTAGE_KEYS = ("vd", "vg", "vb")

@dataclass
class Curve:
    axis: str
    x: np.ndarray
    y: np.ndarray
    label: str
    unit: str
    reference: bool = False


def warn(message):
    print(f"Warning: {message}", file=sys.stderr)


def select_files(title):
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
        return tuple(root.tk.splitlist(filedialog.askopenfilenames(
            title=title, filetypes=[("Data files", "*.csv *.CSV *.log *.LOG *.dat *.DAT *.txt *.tsv"), ("All files", "*.*")])) )
    finally:
        root.destroy()


def normalized(text):
    return re.sub(r"[^a-z0-9]", "", str(text).lower().replace("µ", "u").replace("μ", "u"))


def header_parts(header):
    """Separate common unit suffixes without confusing internal terminal fields."""
    h = str(header).strip().replace("µ", "u").replace("μ", "u").replace("−", "-")
    m = re.search(r"\s*[\[(]\s*([^\])]+)\s*[\])]\s*$", h)
    if m:
        return h[:m.start()].strip(), m.group(1).strip()
    m = re.search(r"(?:\s+|_)(mV|uV|kV|V|mA|uA|nA|pA|A)(?:\s*/\s*(?:um|mm|cm|m))?$|(?:\s+|_)(um|nm|mm|cm|K|C)$", h)
    if m:
        return h[:m.start()].strip(), h[m.start():].strip(" _")
    return h, ""


def find_columns(df):
    result = {}
    for role, names in ALIASES.items():
        for name in names:
            candidates = [c for c in df.columns if normalized(header_parts(c)[0]) == normalized(name)]
            if len(candidates) > 1:
                raise ValueError(f"Ambiguous columns for {role}: {candidates}")
            if candidates:
                result[role] = candidates[0]
                break
    # Use internal voltages only if no corresponding applied terminal voltage exists.
    for role, terminal in (("vd", "drain"), ("vg", "gate"), ("vb", "substrate"), ("vs", "source")):
        if role not in result:
            names = {normalized(f"{terminal} {word} voltage") for word in ("int.", "internal")}
            for c in df.columns:
                if normalized(header_parts(c)[0]) in names:
                    result[role] = c
                    warn(f"Using internal voltage column {c!r}; external voltage not found.")
                    break
    return result


def numeric(series):
    # Also accept Fortran-style D exponents in exported scientific data.
    if not pd.api.types.is_numeric_dtype(series):
        series = series.astype(str).str.strip().str.replace(r"(?<=\d)[dD](?=[+-]?\d)", "e", regex=True)
    return pd.to_numeric(series, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)


def voltage_values(series, header):
    unit = header_parts(header)[1].lower()
    factors = {"": 1, "v": 1, "mv": 1e-3, "uv": 1e-6, "kv": 1e3, "volt": 1, "volts": 1}
    if unit not in factors:
        raise ValueError(f"Unsupported voltage unit {unit!r} in {header!r}")
    return numeric(series) * factors[unit]


def current_values(series, header, default_unit):
    unit = header_parts(header)[1] or default_unit
    unit = re.sub(r"\s+", "", unit.replace("µ", "u").replace("μ", "u")).lower()
    m = re.fullmatch(r"([munp]?a)(?:/(um|mm|cm|m))?", unit)
    if not m:
        raise ValueError(f"Unsupported current unit {unit!r} in {header!r}")
    factors = {"a": 1, "ma": 1e-3, "ua": 1e-6, "na": 1e-9, "pa": 1e-12}
    per = m.group(2)
    width_factor = {None: 1, "um": 1, "mm": 1e-3, "cm": 1e-4, "m": 1e-6}
    return numeric(series) * factors[m.group(1)] * width_factor[per], ("A/um" if per else "A")


def filename_hint(path):
    # Recognize IDVD, ID_VDS, ID-VG, ID_VBS, etc.; ignore plain bias names.
    matches = set(re.findall(r"(?<![a-z0-9])i[_ -]?d[_ -]?v[_ -]?([dgb])(?:s)?(?=[^a-z]|$)", path.stem.lower()))
    return {"d": "vd", "g": "vg", "b": "vb"}[next(iter(matches))] if len(matches) == 1 else None


def choose_sweep(data, available, parameters, path, mode):
    if mode != "auto":
        key = MODES[mode]
        if key == "v" and "v" not in available and len(available) == 1:
            return available[0]
        if key not in available:
            # For generic two-column files only, the user can name the voltage axis.
            if available == ["v"]:
                data[key] = data["v"]
                return key
            raise ValueError(f"Requested {mode}, but no corresponding voltage column exists.")
        return key
    if len(available) == 1:
        return available[0]
    candidates = [key for key in available if data[key].nunique() > 1]
    if len(candidates) == 1:
        return candidates[0]
    hint = filename_hint(path)
    if not candidates:
        if hint in available:
            return hint
        raise ValueError("All voltage columns are constant. Specify the sweep using --sweep or FILE_SWEEPS.")
    # Score whether holding the other physical parameters fixed yields real sweeps.
    # Do not decide from column count or simply from the number of distinct values.
    viable = []
    scores = {}
    for key in candidates:
        groups = [p for p in parameters if p != key]
        if groups:
            sizes = data.groupby(groups, dropna=False)[key].transform("nunique")
        else:
            sizes = pd.Series(data[key].nunique(), index=data.index)
        coverage = float((sizes > 1).mean())
        scores[key] = coverage
        if coverage > 0:
            viable.append(key)
    if not viable:
        raise ValueError("No independent voltage sweep found with the other biases fixed. Check the data or set --sweep explicitly.")
    if len(viable) == 1:
        return viable[0]
    if hint in viable:
        return hint
    # For complete nested sweeps, several axes may look valid after grouping.
    # Prefer the axis that actually changes while all other bias parameters stay fixed
    # between consecutive records (the inner sweep); report this inference.
    changes = {}
    for key in viable:
        other = [p for p in parameters if p != key]
        same = np.ones(max(len(data) - 1, 0), dtype=bool)
        for p in other:
            a = data[p].to_numpy()
            same &= a[1:] == a[:-1]
        a = data[key].to_numpy()
        changes[key] = int(np.sum(same & (a[1:] != a[:-1])))
    ranked = sorted(viable, key=lambda k: (changes[k], scores[k]), reverse=True)
    first, second = ranked[:2]
    if changes[first] > 0 and changes[first] >= 2 * max(1, changes[second]):
        warn(f"{path.name}: several sweep axes are possible; inferred {AXES[first][0]} from row order. Override with --sweep or FILE_SWEEPS if needed.")
        return first
    if scores[first] > scores[second] and scores[first] >= 0.9 and scores[second] < 0.5:
        warn(f"{path.name}: inferred {AXES[first][0]} from fixed-bias groups; override if needed.")
        return first
    raise ValueError("Ambiguous sweep axes: " + ", ".join(AXES[k][0] for k in viable) + ". Set --sweep or FILE_SWEEPS explicitly to avoid plotting the wrong axis.")


def read_text(path):
    raw = path.read_bytes()
    if raw.startswith((b'\xff\xfe', b'\xfe\xff')):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252")


def read_table(text):
    lines = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        raise ValueError("Empty data file.")
    # Explicit delimiters avoid pandas' heuristic splitting 'Drain Voltage' on spaces.
    sample = "\n".join(lines[:30])
    try:
        sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        sep = next((d for d in (",", ";", "\t", "|") if d in lines[0]), None)
    if sep is None:
        # Plain numeric whitespace-separated DAT/TXT files.
        sep = r"\s+"
    # Detect a numeric first row, preserving it for headerless exports.
    first = re.split(r"\s+", lines[0].strip()) if sep == r"\s+" else next(csv.reader([lines[0]], delimiter=sep))
    def is_number(s):
        try:
            float(s.strip().replace("D", "E").replace("d", "e"))
            return True
        except ValueError:
            return False
    header = None if len(first) >= 2 and all(is_number(x) for x in first) else 0
    if sep != r"\s+":
        # Reject malformed row widths explicitly: index_col=False can otherwise
        # allow pandas to truncate a surplus field with only a warning.
        records = list(csv.reader(lines, delimiter=sep))
        malformed = sum(len(row) != len(first) for row in records)
        if malformed:
            raise ValueError(f"{malformed} record(s) have a different field count from the first row; check the delimiter or export.")
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, header=header, engine="python", index_col=False, on_bad_lines="error")
    if header is None:
        df.columns = [f"Column {i+1}" for i in range(df.shape[1])]
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed:.*$") | df.notna().any(axis=0).to_numpy()]
    if df.empty or df.shape[1] < 2:
        raise ValueError("Expected a nonempty table with at least two columns.")
    return df


def format_parameter(key, value, original):
    if pd.isna(value):
        return f"{PARAM_LABEL.get(key, original)}=unknown"
    if key in (*VOLTAGE_KEYS, "vs"):
        unit = "V"
    elif key in ("length", "width"):
        unit = header_parts(original)[1] or "um"
    elif key == "temperature":
        unit = header_parts(original)[1] or "K"
    else:
        unit = ""
    text = f"{value:g}" if isinstance(value, (int, float, np.number)) else str(value)
    return f"{PARAM_LABEL.get(key, original)}={text}" + (f" {unit}" if unit else "")


def make_curve(axis, x, y, label, unit, reference=False):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], np.abs(y[valid])
    if not len(x):
        return None
    order = np.argsort(x, kind="stable")
    return Curve(axis, x[order], y[order], label, unit, reference)


def table_curves(df, path, mode, default_unit):
    columns = find_columns(df)
    current = columns.get("id") or columns.get("i")
    voltages = [k for k in VOLTAGE_KEYS if k in columns]
    if not voltages and "v" in columns:
        voltages = ["v"]
    # Preserve the legacy 2- and 3-column formats only when names are insufficient.
    # Never use positional fallback for a wide Silvaco export (source current, etc.).
    if not current or not voltages:
        if df.shape[1] not in (2, 3):
            raise ValueError(f"Cannot identify voltage/drain current columns: {list(df.columns)}")
        if not current:
            current = df.columns[-1]
        if not voltages:
            proposed = df.columns[-2]
            if proposed == current and df.shape[1] == 2:
                proposed = next(c for c in df.columns if c != current)
            if proposed == current:
                raise ValueError("Cannot identify independent voltage column.")
            columns["v"] = proposed
            voltages = ["v"]
        warn(f"{path.name}: using legacy positional fallback; check voltage/current columns.")
    if current in [columns[k] for k in voltages]:
        raise ValueError("Voltage and current resolved to the same column.")
    data = pd.DataFrame(index=df.index)
    data["current"], unit = current_values(df[current], current, default_unit)
    params = []
    for key in (*voltages, "vs", "length", "width", "temperature"):
        if key not in columns or key in params:
            continue
        col = columns[key]
        if key in (*VOLTAGE_KEYS, "v", "vs"):
            data[key] = voltage_values(df[col], col)
        else:
            data[key] = numeric(df[col])
        params.append(key)
    # Generic third-column curve parameter, including text identifiers.
    if df.shape[1] == 3:
        used = {current, *(columns[k] for k in params)}
        remaining = [c for c in df.columns if c not in used]
        if len(remaining) == 1:
            col = remaining[0]
            columns["parameter"] = col
            num = numeric(df[col])
            data["parameter"] = num if num.notna().sum() == df[col].notna().sum() else df[col]
            params.append("parameter")
    valid = data[["current", *voltages]].notna().all(axis=1)
    if not valid.all():
        warn(f"{path.name}: omitted {int((~valid).sum())} rows with invalid voltage/current data.")
    data = data.loc[valid].copy()
    if data.empty:
        raise ValueError("No valid numeric voltage/current pairs.")
    # Round only grouping keys, not the x-data, to suppress floating-point bias noise.
    # Sweep detection uses the same precision for fixed-bias comparisons.
    detection = data.copy()
    for key in params:
        if pd.api.types.is_numeric_dtype(data[key]):
            detection[key] = data[key].round(12)
    axis = choose_sweep(detection, voltages, params, path, mode)
    xkey = axis if axis in data else "v"
    # Generic two-column data can be identified from a clear filename hint.
    if axis == "v" and mode == "auto":
        axis = filename_hint(path) or "v"
    group_keys = [key for key in params if key != xkey]
    for key in group_keys:
        data[key] = detection[key]
        if data[key].isna().any():
            warn(f"{path.name}: {columns[key]} has missing values; those rows are kept in an 'unknown' group.")
    groups = data.groupby(group_keys[0] if len(group_keys) == 1 else group_keys, sort=False, dropna=False) if group_keys else [((), data)]
    curves = []
    for values, group in groups:
        if len(group_keys) == 1:
            values = (values,)
        labels = [format_parameter(k, value, columns[k]) for k, value in zip(group_keys, values)
                  if not (k == "vs" and pd.notna(value) and value == 0 and data[k].nunique() == 1)]
        label = path.stem + (" (" + ", ".join(labels) + ")" if labels else "")
        curve = make_curve(axis, group[xkey], group["current"], label, unit, reference="silvaco" in path.stem.lower())
        if curve is not None:
            curves.append(curve)
    if not curves:
        raise ValueError("No valid curves after grouping.")
    if all(np.unique(c.x).size < 2 for c in curves):
        warn(f"{path.name}: every curve has only one distinct voltage; verify the sweep selection.")
    return curves


def load_curves(file_path, mode="auto", default_unit=current_unit):
    path = Path(file_path)
    mode = FILE_SWEEPS.get(path.name, mode).lower()
    if mode not in ("auto", *MODES):
        raise ValueError(f"Unknown sweep mode {mode!r}")
    text = read_text(path)
    d_records = [line.split() for line in text.splitlines() if re.match(r"^\s*d\s+", line, re.I)]
    if d_records:
        pairs = []
        for fields in d_records:
            try:
                v = float(fields[TONYPLOT_VOLTAGE_INDEX].replace("D", "E").replace("d", "e"))
                i = float(fields[TONYPLOT_CURRENT_INDEX].replace("D", "E").replace("d", "e"))
                pairs.append((v, i))  # atomic: do not append x without y
            except (ValueError, IndexError):
                continue
        if not pairs:
            raise ValueError("No valid TonyPlot d-records at the configured column positions.")
        warn(f"{path.name}: TonyPlot text uses legacy zero-based positions {TONYPLOT_VOLTAGE_INDEX}, {TONYPLOT_CURRENT_INDEX}; verify terminal mapping for this export.")
        axis = MODES.get(mode, filename_hint(path) or "v")
        x, y = zip(*pairs)
        y, unit = current_values(pd.Series(y), "Current", default_unit)
        curve = make_curve(axis, x, y, path.stem, unit, True)
        return [curve] if curve is not None else []
    return table_curves(read_table(text), path, mode, default_unit)


def attach_annotations(fig, ax, lines, axis, unit):
    """Clickable data points, even when optional mplcursors is not installed."""
    try:
        import mplcursors
    except ImportError:
        mplcursors = None
    def annotation_text(line, x, y):
        return f"{line.get_label()}\n{AXES[axis][2]} = {x:.5g} V\n|I_D| = {y:.5e} {unit}"
    if mplcursors is not None:
        cursor = mplcursors.cursor(lines, multiple=True)
        @cursor.connect("add")
        def on_add(selection):
            selection.annotation.set_text(annotation_text(selection.artist, *selection.target))
        fig._iv_cursor = cursor  # keep a strong reference
    else:
        note = ax.annotate("", xy=(0, 0), xytext=(12, 12), textcoords="offset points",
                           bbox=dict(boxstyle="round", fc="white", alpha=.95), zorder=10)
        note.set_visible(False)
        def on_click(event):
            if event.inaxes != ax or event.button != 1:
                return
            # Choose the nearest visible point in screen coordinates (works on log axes).
            nearest = None
            for line in lines:
                if not line.get_visible():
                    continue
                points = line.get_xydata()
                screen = ax.transData.transform(points)
                distance = np.hypot(screen[:, 0] - event.x, screen[:, 1] - event.y)
                idx = int(np.argmin(distance))
                if nearest is None or distance[idx] < nearest[0]:
                    nearest = (distance[idx], line, points[idx])
            if nearest is not None and nearest[0] <= 15:
                _, line, (x, y) = nearest
                note.xy = (x, y)
                note.set_text(annotation_text(line, x, y))
                note.set_visible(True)
            else:
                note.set_visible(False)
            fig.canvas.draw_idle()
        fig.canvas.mpl_connect("button_press_event", on_click)


def plot_iv_comparison(file_paths, mode=sweep_mode, logarithmic=log_plot,
                       default_unit=current_unit, show=True, save=None):
    buckets = {}
    for file_path in dict.fromkeys(map(str, file_paths)):
        try:
            curves = load_curves(file_path, mode, default_unit)
            print(f"{Path(file_path).name}: {len(curves)} curve(s); " + ", ".join(sorted({AXES[c.axis][0] for c in curves})))
            for c in curves:
                buckets.setdefault((c.axis, c.unit), []).append(c)
        except (OSError, ValueError, KeyError, pd.errors.ParserError, TypeError) as error:
            warn(f"Skipping {Path(file_path).name}: {error}")
    figures = []
    for (axis, unit), curves in buckets.items():
        fig, ax = plt.subplots(figsize=(11, 6.5))
        lines = []
        for c in curves:
            valid = c.y > 0 if logarithmic else np.ones(c.y.shape, dtype=bool)
            if not valid.any():
                warn(f"Skipping {c.label}: no positive current values for log plotting.")
                continue
            line, = ax.plot(c.x[valid], c.y[valid], "--s" if c.reference else "-o",
                            label=c.label, linewidth=1.7, markersize=3)
            lines.append(line)
        if not lines:
            plt.close(fig)
            continue
        ax.set_xlabel(AXES[axis][1], fontweight="bold")
        ax.set_ylabel(f"|Drain current| ({unit})", fontweight="bold")
        if logarithmic:
            ax.set_yscale("log")
        ax.set_title(f"{AXES[axis][0]} comparison ({'logarithmic' if logarithmic else 'linear'} scale)")
        ax.grid(True, which="both", linestyle="--", alpha=.35)
        ax.legend(fontsize=8, loc="best")
        attach_annotations(fig, ax, lines, axis, unit)
        fig.tight_layout()
        figures.append(fig)
        if save:
            path = Path(save)
            if len(buckets) > 1:
                path = path.with_name(f"{path.stem}_{axis}_{unit.replace('/', '_per_')}{path.suffix or '.png'}")
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=160)
            print(f"Saved: {path}")
    if not figures:
        warn("No valid curves were found.")
    elif show:
        plt.show()
    return figures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", help="Data files; omit to open the file picker.")
    parser.add_argument("--sweep", choices=("auto", *MODES), default=sweep_mode, help="Force the sweep axis when auto detection is ambiguous.")
    parser.add_argument("--log", action="store_true", default=log_plot, help="Use logarithmic current axis.")
    parser.add_argument("--current-unit", default=current_unit, help="Assumed unit for unlabeled currents, e.g. A/um or A.")
    parser.add_argument("--save", help="Save a plot image (separate suffixes for mixed sweep types/units).")
    parser.add_argument("--no-show", action="store_true", help="Do not open plot windows (use with --save).")
    args = parser.parse_args(argv)
    files = args.files
    if not files:
        try:
            files = select_files("Select files to compare (hold Ctrl to select multiple)")
        except Exception as exc:
            warn(f"File picker unavailable: {exc}. Pass file paths on the command line.")
            return 1
    if not files:
        print("File selection cancelled.")
        return 0
    figures = plot_iv_comparison(files, mode=args.sweep, logarithmic=args.log,
                                 default_unit=args.current_unit, show=not args.no_show, save=args.save)
    return 0 if figures else 1


if __name__ == "__main__":
    raise SystemExit(main())
