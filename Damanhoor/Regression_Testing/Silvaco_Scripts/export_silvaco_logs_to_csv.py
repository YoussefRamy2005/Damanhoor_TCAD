"""Convert Silvaco ATLAS .log files from Silvaco_Scripts/ into Silvaco_References/Silvaco_*.csv."""

import argparse
import os
import sys

import pandas as pd


SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REGRESSION_DIR = os.path.dirname(SCRIPTS_DIR)
DEFAULT_OUT_DIR = os.path.join(REGRESSION_DIR, "Silvaco_References")


# Indices correspond to 0-based tokens in TonyPlot 'd <v1_int> <v1> <i1> ...' lines
# matching the exact electrode declaration order inside Silvaco_Scripts/*.in.
CASE_SPECS = {
    "PN": {
        "v_idx": 2,
        "i_idx": 3,
        "x_col": "Anode Voltage",
        "y_col": "Anode Current",
        "curves": [
            {"log": "Silvaco_PN.log", "params": {}},
        ],
    },
    "MOS_CAP": {
        "v_idx": 2,
        "i_idx": 3,
        "x_col": "Gate Voltage",
        "y_col": "Gate Current",
        "curves": [
            {"log": "Silvaco_MOS_CAP.log", "params": {}},
        ],
    },
    "MOSFET_IDVD": {
        "v_idx": 5,
        "i_idx": 6,
        "x_col": "Drain Voltage",
        "y_col": "Drain Current",
        "curves": [
            {"log": f"Silvaco_MOSFET_IDVD_VG{vg}.log", "params": {"Gate Voltage": vg}}
            for vg in (1.0, 2.0, 3.0, 4.0)
        ],
    },
    "MOSFET_IDVG": {
        "v_idx": 8,
        "i_idx": 6,
        "x_col": "Gate Voltage",
        "y_col": "Drain Current",
        "curves": [
            {"log": f"Silvaco_MOSFET_IDVG_VD{vd}.log", "params": {"Drain Voltage": vd}}
            for vd in (0.1, 1.0, 5.0)
        ],
    },
    "MOSFET_IDVD_L_Sweep": {
        "v_idx": 5,
        "i_idx": 6,
        "x_col": "Drain Voltage",
        "y_col": "Drain Current",
        "curves": [
            {"log": f"Silvaco_MOSFET_IDVD_L{L}.log", "params": {"Channel Length (um)": L}}
            for L in (0.2, 0.7, 2.0)
        ],
    },
    "MOSFET_IDVD_L_Sweep_no_fldmob": {
        "v_idx": 5,
        "i_idx": 6,
        "x_col": "Drain Voltage",
        "y_col": "Drain Current",
        "curves": [
            {
                "log": f"Silvaco_MOSFET_IDVD_L_Sweep_no_fldmob_L{L}.log",
                "params": {"Channel Length (um)": L},
            }
            for L in (0.2, 0.7, 2.0)
        ],
    },
    "MOSFET_IDVG_L_Sweep": {
        "v_idx": 8,
        "i_idx": 6,
        "x_col": "Gate Voltage",
        "y_col": "Drain Current",
        "curves": [
            {
                "log": f"Silvaco_MOSFET_IDVG_L{L}_VD{vd}.log",
                "params": {"Channel Length (um)": L, "Drain Voltage": vd},
            }
            for L in (0.2, 0.7, 2.0)
            for vd in (0.1, 0.5, 1.5)
        ],
    },
    "MOSFET_IDVG_L_Sweep_no_fldmob": {
        "v_idx": 8,
        "i_idx": 6,
        "x_col": "Gate Voltage",
        "y_col": "Drain Current",
        "curves": [
            {
                "log": f"Silvaco_MOSFET_IDVG_L_Sweep_no_fldmob_L{L}_VD{vd}.log",
                "params": {"Channel Length (um)": L, "Drain Voltage": vd},
            }
            for L in (0.2, 0.7, 2.0)
            for vd in (0.1, 0.5, 1.5)
        ],
    },
    "MOSFET_TempSweep": {
        "v_idx": 8,
        "i_idx": 6,
        "x_col": "Gate Voltage",
        "y_col": "Drain Current",
        "curves": [
            {"log": f"Silvaco_MOSFET_TempSweep_T{T}.log", "params": {"Temperature (K)": float(T)}}
            for T in (250, 300, 350, 400)
        ],
    },
}


def find_column(df, expected_name):
    """Find a DataFrame column ignoring case and surrounding spaces."""
    target = expected_name.strip().lower()
    for col in df.columns:
        if str(col).strip().lower() == target:
            return col
    return None


def parse_atlas_log(log_path, v_idx, i_idx, x_col, y_col):
    """Parse TonyPlot 'd ...' records (or fallback CSV) into [x_col, y_col]."""
    voltages, currents = [], []
    is_tonyplot = False

    with open(log_path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.lstrip()
            if stripped.upper().startswith("V TONYPLOT"):
                is_tonyplot = True
                continue
            if stripped.startswith("d "):
                is_tonyplot = True
                parts = stripped.split()
                if len(parts) <= max(v_idx, i_idx):
                    continue
                voltages.append(float(parts[v_idx]))
                currents.append(float(parts[i_idx]))

    if is_tonyplot:
        if not voltages:
            raise ValueError(f"No valid TonyPlot 'd' rows found in '{log_path}'.")
        return pd.DataFrame({x_col: voltages, y_col: currents})

    df = pd.read_csv(log_path)
    matched_x = find_column(df, x_col)
    matched_y = find_column(df, y_col)
    if matched_x is None or matched_y is None:
        raise ValueError(
            f"'{log_path}' is neither TonyPlot format nor a CSV with '{x_col}' and '{y_col}'."
        )
    return pd.DataFrame({
        x_col: pd.to_numeric(df[matched_x], errors="coerce"),
        y_col: pd.to_numeric(df[matched_y], errors="coerce"),
    }).dropna().reset_index(drop=True)


def export_case(case_name, spec, logs_dir, out_dir):
    """Export one benchmark's Silvaco log(s) to Silvaco_References/Silvaco_<CaseName>.csv."""
    missing = [
        c["log"] for c in spec["curves"] if not os.path.isfile(os.path.join(logs_dir, c["log"]))
    ]
    if missing:
        return False, f"Missing {len(missing)}/{len(spec['curves'])} log(s): {', '.join(missing[:3])}"

    frames = []
    for curve in spec["curves"]:
        df = parse_atlas_log(
            os.path.join(logs_dir, curve["log"]),
            spec["v_idx"],
            spec["i_idx"],
            spec["x_col"],
            spec["y_col"],
        )
        for p_col, p_val in curve["params"].items():
            df.insert(len(df.columns) - 2, p_col, p_val)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, f"Silvaco_{case_name}.csv")
    combined.to_csv(out_csv, index=False)
    return True, f"Exported {len(combined)} row(s) -> {out_csv}"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert Silvaco ATLAS .log files into Silvaco_References/Silvaco_*.csv."
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="CASE",
        help="Convert only the specified benchmark case name(s).",
    )
    parser.add_argument(
        "--logs-dir",
        default=SCRIPTS_DIR,
        help="Directory containing ATLAS .log outputs (default: Silvaco_Scripts/).",
    )
    parser.add_argument(
        "--out-dir",
        default=DEFAULT_OUT_DIR,
        help="Destination directory for formatted CSVs (default: Silvaco_References/).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    selected = args.only or list(CASE_SPECS.keys())
    unknown = [name for name in selected if name not in CASE_SPECS]
    if unknown:
        print(f"[ERROR] Unknown case(s): {unknown}. Valid: {list(CASE_SPECS.keys())}")
        return 1

    exported = 0
    for name in selected:
        ok, msg = export_case(name, CASE_SPECS[name], args.logs_dir, args.out_dir)
        tag = "OK  " if ok else "SKIP"
        print(f"[{tag}] {name:22s} | {msg}")
        if ok:
            exported += 1

    print(f"\nDone: exported {exported}/{len(selected)} case(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
