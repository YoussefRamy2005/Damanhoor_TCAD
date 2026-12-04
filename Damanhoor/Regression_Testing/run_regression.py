"""Regression test runner and CSV-only comparator for Damanhoor_TCAD."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BENCHMARKS_PATH = os.path.join(BASE_DIR, "benchmarks.json")
BASELINES_DIR = os.path.join(BASE_DIR, "Baselines")
MANIFEST_PATH = os.path.join(BASELINES_DIR, "manifest.json")
RUNS_DIR = os.path.join(BASE_DIR, "Runs")


def sha256_file(path):
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(path_value):
    """Resolve a benchmark config path relative to Regression_Testing/."""
    if not path_value:
        return None
    if os.path.isabs(path_value):
        return path_value
    return os.path.normpath(os.path.join(BASE_DIR, path_value))


def get_git_info():
    """Return current git HEAD hash and dirty state if inside a git repository."""
    try:
        commit = subprocess.check_output(
            ["git", "-C", BASE_DIR, "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty_out = subprocess.check_output(
            ["git", "-C", BASE_DIR, "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return commit, bool(dirty_out)
    except (subprocess.SubprocessError, OSError):
        return "unknown", False


def load_json(path):
    """Read a JSON file as UTF-8."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, payload):
    """Write a formatted strict RFC-8259 JSON file as UTF-8."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


def find_column(df, expected_name):
    """Match a DataFrame column ignoring case and surrounding whitespace."""
    expected = expected_name.strip().lower()
    for col in df.columns:
        if str(col).strip().lower() == expected:
            return col
    return None


def resolve_columns(df, required_names):
    """Map expected column names to actual DataFrame columns or return missing list."""
    mapping = {}
    missing = []
    for name in required_names:
        matched = find_column(df, name)
        if matched is None:
            missing.append(name)
        else:
            mapping[name] = matched
    return mapping, missing


def is_tonyplot_file(path):
    """Detect Silvaco TonyPlot text format (header 'v TONYPLOT' or .log/.dat extension)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".log", ".dat"):
        return True
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    return stripped.upper().startswith("V TONYPLOT")
    except OSError:
        return False
    return False


def load_curve_dataframe(path, group_cols, x_col, y_col, drop_invalid=False):
    """Load CSV or Silvaco TonyPlot curve data and resolve required numeric columns."""
    if is_tonyplot_file(path):
        if group_cols:
            raise ValueError(
                f"TonyPlot text file '{os.path.basename(path)}' cannot supply group columns {group_cols}; "
                "export as standard CSV with parameter columns."
            )
        xs, ys = [], []
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.lstrip().startswith("d "):
                    parts = line.split()
                    if len(parts) >= 7:
                        try:
                            xs.append(float(parts[4]))
                            ys.append(float(parts[6]))
                        except ValueError:
                            if not drop_invalid:
                                raise
        df = pd.DataFrame({x_col: xs, y_col: ys})
        if df.empty:
            raise ValueError(f"No valid 'd' data records parsed from '{path}'.")
        return df

    raw_df = pd.read_csv(path)
    if raw_df.empty:
        raise ValueError(f"CSV file '{path}' is empty.")

    required = list(group_cols) + [x_col, y_col]
    col_map, missing = resolve_columns(raw_df, required)
    if missing:
        raise ValueError(
            f"Missing required column(s) {missing} in '{os.path.basename(path)}'. "
            f"Found: {list(raw_df.columns)}"
        )

    df = raw_df[[col_map[name] for name in required]].copy()
    df.columns = required

    for name in required:
        df[name] = pd.to_numeric(df[name], errors="coerce")

    if drop_invalid:
        df = df.dropna(subset=required).reset_index(drop=True)
        if df.empty:
            raise ValueError(f"No finite numeric rows found in '{path}'.")
    else:
        arr = df[required].to_numpy(dtype=float)
        if not np.isfinite(arr).all():
            bad_rows = int(np.sum(~np.isfinite(arr).all(axis=1)))
            raise ValueError(f"Found {bad_rows} non-finite row(s) in '{os.path.basename(path)}'.")

    return df


def normalize_key(values):
    """Create a float-tolerant tuple key for grouping sweep parameters."""
    return tuple(round(float(v), 9) for v in values)


def iter_grouped_curves(df, group_cols):
    """Yield (normalized_key, display_values, sub_dataframe) in sorted group order."""
    if not group_cols:
        yield (), (), df.copy()
        return

    grouped = {}
    display_map = {}
    for idx, row in df.iterrows():
        raw_vals = tuple(float(row[col]) for col in group_cols)
        norm = normalize_key(raw_vals)
        if norm not in grouped:
            grouped[norm] = []
            display_map[norm] = raw_vals
        grouped[norm].append(idx)

    for norm in sorted(grouped.keys()):
        yield norm, display_map[norm], df.loc[grouped[norm]].copy()


def format_group_label(group_cols, display_vals):
    """Format a compact curve label from sweep parameter columns."""
    if not group_cols:
        return ""
    parts = [f"{col}={val:g}" for col, val in zip(group_cols, display_vals)]
    return ", ".join(parts)


def compute_error_metrics(y_new, y_ref, rel_tol, abs_tol, log_floor):
    """Compute pointwise absolute, relative, RMSE, and tolerance pass/fail metrics."""
    abs_diff = np.abs(y_new - y_ref)
    tol = abs_tol + rel_tol * np.abs(y_ref)
    failed_mask = (~np.isfinite(y_new)) | (~np.isfinite(y_ref)) | (abs_diff > tol)

    max_abs_diff = float(np.max(abs_diff)) if len(abs_diff) else 0.0
    rmse = float(np.sqrt(np.mean((y_new - y_ref) ** 2))) if len(abs_diff) else 0.0

    above_floor = np.maximum(np.abs(y_new), np.abs(y_ref)) > log_floor
    if np.any(above_floor):
        denom = np.maximum(np.abs(y_ref[above_floor]), log_floor)
        max_rel_diff = float(np.max(abs_diff[above_floor] / denom))
    else:
        max_rel_diff = 0.0

    return {
        "n_points": int(len(abs_diff)),
        "n_failed": int(np.sum(failed_mask)),
        "max_abs_diff": max_abs_diff,
        "rmse": rmse,
        "max_rel_diff": max_rel_diff,
    }


def check_baseline_integrity(case_name, baseline_path, manifest):
    """Verify baseline CSV against Baselines/manifest.json if present."""
    if not manifest:
        return True, "No manifest.json found"
    entry = manifest.get("cases", {}).get(case_name)
    if not entry:
        return True, "Case not listed in manifest.json"
    actual_sha = sha256_file(baseline_path)
    if actual_sha != entry.get("sha256"):
        return False, "Baseline file SHA-256 differs from manifest.json"
    return True, "Manifest verified"


def compare_with_baseline(case_name, new_csv_path, case_cfg, defaults, manifest):
    """Compare a newly produced CSV against the frozen baseline CSV."""
    baseline_path = resolve_path(case_cfg["baseline"])
    rel_tol = float(case_cfg.get("baseline_rel_tol", defaults["baseline_rel_tol"]))
    abs_tol = float(case_cfg.get("baseline_abs_tol", defaults["baseline_abs_tol"]))
    log_floor = float(case_cfg.get("log_floor", defaults["log_floor"]))
    group_cols = case_cfg.get("group_cols", [])
    x_col = case_cfg["x_col"]
    y_col = case_cfg["y_col"]

    if not baseline_path or not os.path.isfile(baseline_path):
        return {
            "status": "FAIL",
            "reason": f"Missing baseline CSV: {baseline_path}",
            "exact_match": False,
            "grid_match": False,
            "integrity_ok": False,
        }

    integrity_ok, integrity_msg = check_baseline_integrity(case_name, baseline_path, manifest)

    try:
        base_df = load_curve_dataframe(baseline_path, group_cols, x_col, y_col, drop_invalid=False)
        new_df = load_curve_dataframe(new_csv_path, group_cols, x_col, y_col, drop_invalid=False)
    except Exception as exc:
        return {
            "status": "FAIL",
            "reason": str(exc),
            "exact_match": False,
            "grid_match": False,
            "integrity_ok": integrity_ok,
            "integrity_msg": integrity_msg,
        }

    new_sha = sha256_file(new_csv_path)
    base_sha = sha256_file(baseline_path)
    exact_match = (new_sha == base_sha)

    grid_match = False
    reason = ""
    if len(new_df) == len(base_df):
        grid_cols = list(group_cols) + [x_col]
        same_grid = np.allclose(
            new_df[grid_cols].to_numpy(dtype=float),
            base_df[grid_cols].to_numpy(dtype=float),
            rtol=1e-6,
            atol=1e-9,
        )
        if same_grid:
            grid_match = True
        else:
            reason = "Sweep parameter / voltage grid differs from baseline"
    else:
        reason = f"Row count changed (new={len(new_df)}, baseline={len(base_df)})"

    if grid_match:
        y_new = new_df[y_col].to_numpy(dtype=float)
        y_base = base_df[y_col].to_numpy(dtype=float)
        metrics = compute_error_metrics(y_new, y_base, rel_tol, abs_tol, log_floor)
        passed = (metrics["n_failed"] == 0)
        if not passed:
            reason = (
                f"{metrics['n_failed']}/{metrics['n_points']} point(s) exceeded "
                f"tol (rtol={rel_tol:g}, atol={abs_tol:g})"
            )
        elif exact_match:
            reason = "Exact byte match"
        else:
            reason = "Within tolerance"
    else:
        # Interpolate matching curves onto baseline x grid for diagnostic error visibility.
        interp_y_new, interp_y_base = [], []
        new_groups = {k: g for k, _, g in iter_grouped_curves(new_df, group_cols)}
        for key, _, base_g in iter_grouped_curves(base_df, group_cols):
            if key not in new_groups:
                continue
            new_g = new_groups[key].groupby(x_col, as_index=False)[y_col].mean().sort_values(x_col)
            x_new_u = new_g[x_col].to_numpy(dtype=float)
            y_new_u = new_g[y_col].to_numpy(dtype=float)
            x_b = base_g[x_col].to_numpy(dtype=float)
            y_b = base_g[y_col].to_numpy(dtype=float)
            if len(x_new_u) >= 2:
                overlap = (x_b >= x_new_u[0] - 1e-12) & (x_b <= x_new_u[-1] + 1e-12)
                if np.any(overlap):
                    interp_y_new.append(np.interp(x_b[overlap], x_new_u, y_new_u))
                    interp_y_base.append(y_b[overlap])
        if interp_y_new:
            metrics = compute_error_metrics(
                np.concatenate(interp_y_new),
                np.concatenate(interp_y_base),
                rel_tol,
                abs_tol,
                log_floor,
            )
        else:
            metrics = {
                "n_points": len(base_df),
                "n_failed": len(base_df),
                "max_abs_diff": None,
                "rmse": None,
                "max_rel_diff": None,
            }
        passed = False

    if not integrity_ok:
        reason = f"{reason}; WARNING: {integrity_msg}"

    return {
        "status": "PASS" if passed else "FAIL",
        "reason": reason,
        "exact_match": exact_match,
        "grid_match": grid_match,
        "integrity_ok": integrity_ok,
        "integrity_msg": integrity_msg,
        "new_rows": int(len(new_df)),
        "base_rows": int(len(base_df)),
        "new_sha256": new_sha,
        "base_sha256": base_sha,
        **metrics,
    }


def compare_with_silvaco(new_csv_path, case_cfg, defaults):
    """Compare simulator CSV against an optional Silvaco CSV/TonyPlot reference via interpolation."""
    silvaco_path = resolve_path(case_cfg.get("silvaco_ref"))
    if not silvaco_path or not os.path.isfile(silvaco_path):
        return {
            "status": "SKIPPED",
            "reason": "No Silvaco reference file yet",
            "path": silvaco_path,
        }

    rel_tol = float(case_cfg.get("silvaco_rel_tol", defaults["silvaco_rel_tol"]))
    abs_tol = float(case_cfg.get("silvaco_abs_tol", defaults["silvaco_abs_tol"]))
    abs_compare = bool(case_cfg.get("silvaco_abs_compare", defaults["silvaco_abs_compare"]))
    log_floor = float(case_cfg.get("log_floor", defaults["log_floor"]))
    group_cols = case_cfg.get("group_cols", [])
    x_col = case_cfg["x_col"]
    y_col = case_cfg["y_col"]

    try:
        new_df = load_curve_dataframe(new_csv_path, group_cols, x_col, y_col, drop_invalid=False)
        sil_df = load_curve_dataframe(silvaco_path, group_cols, x_col, y_col, drop_invalid=True)
    except Exception as exc:
        return {
            "status": "ERROR",
            "reason": str(exc),
            "path": silvaco_path,
        }

    sim_groups = list(iter_grouped_curves(new_df, group_cols))
    sil_groups_map = {k: g for k, _, g in iter_grouped_curves(sil_df, group_cols)}

    y_sim_all, y_sil_all = [], []
    matched_groups = 0

    for key, _, sim_g in sim_groups:
        if key not in sil_groups_map:
            continue
        sil_g = sil_groups_map[key].groupby(x_col, as_index=False)[y_col].mean().sort_values(x_col)
        x_sil = sil_g[x_col].to_numpy(dtype=float)
        y_sil = sil_g[y_col].to_numpy(dtype=float)
        if len(x_sil) < 2:
            continue

        x_sim = sim_g[x_col].to_numpy(dtype=float)
        y_sim = sim_g[y_col].to_numpy(dtype=float)
        overlap = (x_sim >= x_sil[0] - 1e-12) & (x_sim <= x_sil[-1] + 1e-12)
        if not np.any(overlap):
            continue

        matched_groups += 1
        y_interp = np.interp(x_sim[overlap], x_sil, y_sil)
        y_sim_eval = y_sim[overlap]
        if abs_compare:
            y_sim_eval = np.abs(y_sim_eval)
            y_interp = np.abs(y_interp)
        y_sim_all.append(y_sim_eval)
        y_sil_all.append(y_interp)

    if matched_groups == 0 or not y_sim_all:
        return {
            "status": "WARN",
            "reason": "No overlapping sweep groups or voltage range with Silvaco file",
            "path": silvaco_path,
            "matched_groups": 0,
            "total_sim_groups": len(sim_groups),
            "total_sil_groups": len(sil_groups_map),
        }

    y_sim_cat = np.concatenate(y_sim_all)
    y_sil_cat = np.concatenate(y_sil_all)
    metrics = compute_error_metrics(y_sim_cat, y_sil_cat, rel_tol, abs_tol, log_floor)

    log_mask = (np.abs(y_sim_cat) > log_floor) & (np.abs(y_sil_cat) > log_floor)
    if np.any(log_mask):
        log_diff = np.log10(np.abs(y_sim_cat[log_mask])) - np.log10(np.abs(y_sil_cat[log_mask]))
        log10_rmse = float(np.sqrt(np.mean(log_diff ** 2)))
    else:
        log10_rmse = None

    status = "MATCH" if metrics["n_failed"] == 0 else "DIFF"
    return {
        "status": status,
        "reason": f"Matched {matched_groups}/{len(sim_groups)} curve(s) ({metrics['n_points']} pts)",
        "path": silvaco_path,
        "matched_groups": matched_groups,
        "total_sim_groups": len(sim_groups),
        "total_sil_groups": len(sil_groups_map),
        "log10_rmse": log10_rmse,
        **metrics,
    }


def _plot_series(ax, x_vals, y_vals, use_log_y, label, color, linestyle, marker=None, linewidth=1.6, alpha=1.0):
    """Plot a single x/y series, filtering positive values when log y-scale is enabled."""
    order = np.argsort(x_vals)
    xs = x_vals[order]
    ys = np.abs(y_vals[order]) if use_log_y else y_vals[order]
    if use_log_y:
        valid = ys > 0
        xs = xs[valid]
        ys = ys[valid]
    if len(xs) == 0:
        return
    ax.plot(
        xs,
        ys,
        linestyle=linestyle,
        marker=marker,
        markersize=3.5 if marker else 0,
        linewidth=linewidth,
        color=color,
        alpha=alpha,
        label=label,
    )


def generate_case_plot(case_name, new_csv_path, case_cfg, out_png_path):
    """Generate a comparison figure (Current vs Baseline and optional Silvaco) plus delta panel."""
    group_cols = case_cfg.get("group_cols", [])
    x_col = case_cfg["x_col"]
    y_col = case_cfg["y_col"]
    baseline_path = resolve_path(case_cfg["baseline"])
    silvaco_path = resolve_path(case_cfg.get("silvaco_ref"))

    new_df = load_curve_dataframe(new_csv_path, group_cols, x_col, y_col, drop_invalid=False)
    base_df = (
        load_curve_dataframe(baseline_path, group_cols, x_col, y_col, drop_invalid=False)
        if baseline_path and os.path.isfile(baseline_path)
        else None
    )
    sil_df = None
    if silvaco_path and os.path.isfile(silvaco_path):
        try:
            sil_df = load_curve_dataframe(silvaco_path, group_cols, x_col, y_col, drop_invalid=True)
        except Exception:
            sil_df = None

    has_positive = bool(np.any(np.abs(new_df[y_col].to_numpy(dtype=float)) > 0))
    use_log_y = bool(case_cfg.get("plot_log_y", False)) and has_positive

    new_groups = list(iter_grouped_curves(new_df, group_cols))
    base_groups = {k: g for k, _, g in iter_grouped_curves(base_df, group_cols)} if base_df is not None else {}
    sil_groups = {k: g for k, _, g in iter_grouped_curves(sil_df, group_cols)} if sil_df is not None else {}

    show_diff = base_df is not None and any(k in base_groups for k, _, _ in new_groups)
    if show_diff:
        fig, (ax_top, ax_diff) = plt.subplots(
            2,
            1,
            figsize=(9, 6.8),
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1]},
        )
    else:
        fig, ax_top = plt.subplots(figsize=(9, 5))
        ax_diff = None

    cmap = plt.get_cmap("tab10" if len(new_groups) <= 10 else "viridis")

    for idx, (key, disp_vals, new_g) in enumerate(new_groups):
        color = cmap(idx / max(len(new_groups) - 1, 1)) if len(new_groups) > 10 else cmap(idx % 10)
        suffix = format_group_label(group_cols, disp_vals)
        prefix = f"({suffix}) " if suffix else ""

        x_new = new_g[x_col].to_numpy(dtype=float)
        y_new = new_g[y_col].to_numpy(dtype=float)
        _plot_series(
            ax_top,
            x_new,
            y_new,
            use_log_y,
            label=f"Current {prefix}".strip(),
            color=color,
            linestyle="-",
            marker="o" if len(x_new) <= 40 else None,
            linewidth=1.8,
        )

        if key in base_groups:
            base_g = base_groups[key]
            x_base = base_g[x_col].to_numpy(dtype=float)
            y_base = base_g[y_col].to_numpy(dtype=float)
            _plot_series(
                ax_top,
                x_base,
                y_base,
                use_log_y,
                label=f"Baseline {prefix}".strip(),
                color=color,
                linestyle="--",
                linewidth=1.3,
                alpha=0.85,
            )

            if ax_diff is not None and len(x_new) == len(x_base) and np.allclose(x_new, x_base, rtol=1e-6, atol=1e-9):
                order = np.argsort(x_new)
                ax_diff.plot(x_new[order], (y_new - y_base)[order], color=color, linewidth=1.2)

        if key in sil_groups:
            sil_g = sil_groups[key]
            _plot_series(
                ax_top,
                sil_g[x_col].to_numpy(dtype=float),
                sil_g[y_col].to_numpy(dtype=float),
                use_log_y,
                label=f"Silvaco {prefix}".strip(),
                color=color,
                linestyle=":",
                marker="x",
                linewidth=1.5,
                alpha=0.9,
            )

    if use_log_y:
        ax_top.set_yscale("log")
        ax_top.set_ylabel(f"|{y_col}|")
    else:
        ax_top.set_ylabel(y_col)

    ax_top.set_title(f"Regression Check: {case_name}")
    ax_top.grid(True, linestyle="--", alpha=0.5)
    handles, labels = ax_top.get_legend_handles_labels()
    if handles:
        if len(handles) <= 12:
            ax_top.legend(fontsize=8, loc="best")
        else:
            ax_top.legend(handles[:12], labels[:12], fontsize=7, loc="best", ncol=2)

    if ax_diff is not None:
        ax_diff.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
        ax_diff.set_ylabel("Current - Base")
        ax_diff.set_xlabel(x_col)
        ax_diff.grid(True, linestyle="--", alpha=0.5)
    else:
        ax_top.set_xlabel(x_col)

    os.makedirs(os.path.dirname(out_png_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png_path, dpi=150)
    plt.close(fig)


def run_test_script(case_name, script_path, run_csv_dir, log_path):
    """Run a single Test_Cases script in isolation with REGRESSION_RESULTS_DIR set."""
    env = os.environ.copy()
    env["REGRESSION_RESULTS_DIR"] = run_csv_dir
    env["MPLBACKEND"] = "Agg"

    before_files = set(os.listdir(run_csv_dir)) if os.path.isdir(run_csv_dir) else set()
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, script_path],
        env=env,
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - t0

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as handle:
        handle.write(f"Command: {sys.executable} {script_path}\n")
        handle.write(f"Exit code: {proc.returncode}\nElapsed: {elapsed:.2f}s\n\n")
        handle.write("--- STDOUT ---\n")
        handle.write(proc.stdout or "")
        handle.write("\n--- STDERR ---\n")
        handle.write(proc.stderr or "")

    after_files = set(os.listdir(run_csv_dir)) if os.path.isdir(run_csv_dir) else set()
    new_dat = sorted(f for f in (after_files - before_files) if f.lower().endswith(".dat"))
    csv_path = os.path.join(run_csv_dir, f"{case_name}.csv")

    if proc.returncode != 0:
        return False, elapsed, csv_path, f"Script exited with code {proc.returncode} (see {os.path.basename(log_path)})"
    if new_dat:
        return False, elapsed, csv_path, f"Unexpected .dat file(s) created: {new_dat}"
    if not os.path.isfile(csv_path):
        return False, elapsed, csv_path, f"Expected CSV output missing: {csv_path}"
    return True, elapsed, csv_path, "OK"


def resolve_selection(cases_cfg, selectors):
    """Filter enabled cases by case name or tag, validating explicit selectors."""
    if not selectors:
        return [name for name, cfg in cases_cfg.items() if cfg.get("enabled", True)]

    all_tags = {tag for cfg in cases_cfg.values() for tag in cfg.get("tags", [])}
    unknown = [s for s in selectors if s not in cases_cfg and s not in all_tags]
    if unknown:
        valid_names = ", ".join(cases_cfg.keys())
        valid_tags = ", ".join(sorted(all_tags))
        raise ValueError(
            f"Unknown selector(s): {unknown}. Valid cases: [{valid_names}]; tags: [{valid_tags}]"
        )

    selected = []
    selector_set = set(selectors)
    for name, cfg in cases_cfg.items():
        case_tags = set(cfg.get("tags", []))
        if name in selector_set or bool(case_tags & selector_set):
            selected.append(name)
    return selected


def update_baselines(updated_csvs):
    """Copy verified run CSVs into Baselines/ and regenerate Baselines/manifest.json."""
    os.makedirs(BASELINES_DIR, exist_ok=True)
    for case_name, src_csv in updated_csvs.items():
        dst_csv = os.path.join(BASELINES_DIR, f"{case_name}.csv")
        shutil.copy2(src_csv, dst_csv)

    git_commit, dirty = get_git_info()
    cases_manifest = {}
    for fname in sorted(os.listdir(BASELINES_DIR)):
        if not fname.endswith(".csv"):
            continue
        cname = os.path.splitext(fname)[0]
        fpath = os.path.join(BASELINES_DIR, fname)
        df = pd.read_csv(fpath)
        cases_manifest[cname] = {
            "file": fname,
            "sha256": sha256_file(fpath),
            "rows": int(len(df)),
            "columns": list(df.columns),
        }

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": f"{git_commit}{'-dirty' if dirty else ''}",
        "format": "csv",
        "cases": cases_manifest,
    }
    write_json(MANIFEST_PATH, manifest)
    return manifest


def fmt_sci(val):
    """Format float metrics cleanly for markdown and console tables."""
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "N/A"
    return f"{val:.3e}"


def write_markdown_report(report_path, meta, results):
    """Write a readable Markdown summary report for the regression run."""
    lines = [
        f"# Regression Report (`{meta['tag']}`)",
        "",
        f"- **Timestamp (UTC):** {meta['timestamp']}",
        f"- **Mode:** {meta['mode']}",
        f"- **Current Git Commit:** `{meta['git_commit']}`{' (dirty)' if meta['git_dirty'] else ''}",
        f"- **Baseline Commit:** `{meta['baseline_commit']}` ({meta['baseline_created_at']})",
        f"- **Strict Silvaco:** {meta['strict_silvaco']}",
        "",
        "## Summary",
        "",
        "| Case | Baseline | Time (s) | Max Abs Diff | Max Rel Diff | Failed Pts | Silvaco | Notes |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]

    for row in results:
        b = row["baseline"]
        s = row["silvaco"]
        time_str = f"{row['elapsed_s']:.1f}" if row["elapsed_s"] is not None else "-"
        sil_note = s["status"]
        if s["status"] in ("MATCH", "DIFF"):
            sil_note = f"{s['status']} (rel={fmt_sci(s.get('max_rel_diff'))})"
        note = b.get("reason", row.get("error", ""))
        lines.append(
            f"| `{row['case']}` | **{row['overall_status']}** | {time_str} | "
            f"{fmt_sci(b.get('max_abs_diff'))} | {fmt_sci(b.get('max_rel_diff'))} | "
            f"{b.get('n_failed', '-')} | {sil_note} | {note} |"
        )

    lines.extend(["", "## Case Details", ""])
    for row in results:
        b = row["baseline"]
        s = row["silvaco"]
        lines.append(f"### `{row['case']}` — {row['overall_status']}")
        if row.get("error"):
            lines.append(f"- **Execution Error:** {row['error']}")
        else:
            lines.append(
                f"- **Baseline:** {b['status']} — {b.get('reason')} "
                f"(rows: {b.get('new_rows')}/{b.get('base_rows')}, RMSE: {fmt_sci(b.get('rmse'))})"
            )
            if s["status"] in ("MATCH", "DIFF"):
                lines.append(
                    f"- **Silvaco:** {s['status']} — {s.get('reason')}, "
                    f"Max Abs: {fmt_sci(s.get('max_abs_diff'))}, "
                    f"Max Rel: {fmt_sci(s.get('max_rel_diff'))}, "
                    f"Log10 RMSE: {fmt_sci(s.get('log10_rmse'))}"
                )
            else:
                lines.append(f"- **Silvaco:** {s['status']} — {s.get('reason')}")
        if row.get("plot_rel_path"):
            lines.append(f"- **Plot:** `{row['plot_rel_path']}`")
        lines.append("")

    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def list_benchmarks(config):
    """Print registered benchmark cases and reference status."""
    cases = config["cases"]
    print(f"Registered benchmarks ({len(cases)}):")
    for name, cfg in cases.items():
        base_ok = os.path.isfile(resolve_path(cfg["baseline"]) or "")
        sil_path = resolve_path(cfg.get("silvaco_ref"))
        sil_ok = bool(sil_path and os.path.isfile(sil_path))
        tags = ", ".join(cfg.get("tags", []))
        print(
            f"  - {name:22s} | enabled={str(cfg.get('enabled', True)):5s} | "
            f"baseline={'OK' if base_ok else 'MISSING':7s} | "
            f"silvaco={'OK' if sil_ok else 'NONE':4s} | tags=[{tags}]"
        )


def parse_args():
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run and compare Damanhoor_TCAD CSV regression benchmarks."
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_BENCHMARKS_PATH,
        help="Path to benchmarks.json (default: Regression_Testing/benchmarks.json).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="CASE_OR_TAG",
        help="Run/compare only specific benchmark names or tags.",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Run folder tag under Runs/ (default: timestamp).",
    )
    parser.add_argument(
        "--compare-only",
        metavar="DIR",
        default=None,
        help="Skip simulation execution and compare existing CSVs in DIR (or DIR/csv).",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Update Baselines/ and manifest.json using the verified CSVs from this run.",
    )
    parser.add_argument(
        "--strict-silvaco",
        action="store_true",
        help="Fail the run if Silvaco comparison reports DIFF or ERROR.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PNG comparison plots.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all configured benchmarks and exit.",
    )
    return parser.parse_args()


def resolve_compare_dir(raw_dir):
    """Resolve --compare-only directory, supporting Runs/<tag> (via csv/ subdir) or Results."""
    candidates = [raw_dir, os.path.join(BASE_DIR, raw_dir)]
    for cand in candidates:
        if os.path.isdir(cand):
            csv_sub = os.path.join(cand, "csv")
            if os.path.isdir(csv_sub):
                return os.path.abspath(csv_sub)
            return os.path.abspath(cand)
    raise FileNotFoundError(f"Comparison CSV directory not found: '{raw_dir}'")


def main():
    args = parse_args()
    config = load_json(args.config)

    if args.list:
        list_benchmarks(config)
        return 0

    defaults = config["defaults"]
    cases_cfg = config["cases"]
    selected_cases = resolve_selection(cases_cfg, args.only)
    if not selected_cases:
        print("No benchmarks selected.")
        return 0

    manifest = load_json(MANIFEST_PATH) if os.path.isfile(MANIFEST_PATH) else None
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RUNS_DIR, tag)
    plots_dir = os.path.join(run_dir, "plots")
    logs_dir = os.path.join(run_dir, "logs")
    os.makedirs(run_dir, exist_ok=True)

    if args.compare_only:
        csv_source_dir = resolve_compare_dir(args.compare_only)
        mode_desc = f"compare-only ({csv_source_dir})"
    else:
        csv_source_dir = os.path.join(run_dir, "csv")
        os.makedirs(csv_source_dir, exist_ok=True)
        mode_desc = "execute-and-compare"

    git_commit, git_dirty = get_git_info()
    print(f"=== Damanhoor_TCAD Regression Runner [{tag}] ===")
    print(f"Mode: {mode_desc}")
    print(f"Selected ({len(selected_cases)}): {', '.join(selected_cases)}\n")

    results = []
    valid_for_baseline_update = {}
    any_failure = False

    for case_name in selected_cases:
        cfg = cases_cfg[case_name]
        elapsed = None
        exec_error = None
        csv_path = os.path.join(csv_source_dir, f"{case_name}.csv")

        if args.compare_only:
            if not os.path.isfile(csv_path):
                exec_error = f"CSV not found in '{csv_source_dir}': {case_name}.csv"
            else:
                try:
                    load_curve_dataframe(
                        csv_path,
                        cfg.get("group_cols", []),
                        cfg["x_col"],
                        cfg["y_col"],
                        drop_invalid=False,
                    )
                except Exception as exc:
                    exec_error = str(exc)
        else:
            script_path = resolve_path(cfg["script"])
            print(f"[RUN ] {case_name} -> {cfg['script']}")
            ok, elapsed, csv_path, err_msg = run_test_script(
                case_name,
                script_path,
                csv_source_dir,
                os.path.join(logs_dir, f"{case_name}.log"),
            )
            if not ok:
                exec_error = err_msg

        if exec_error:
            any_failure = True
            print(f"[FAIL] {case_name}: {exec_error}")
            results.append({
                "case": case_name,
                "overall_status": "ERROR",
                "elapsed_s": elapsed,
                "error": exec_error,
                "baseline": {"status": "ERROR", "reason": exec_error},
                "silvaco": {"status": "SKIPPED", "reason": "Execution/load error"},
                "plot_rel_path": None,
            })
            continue

        valid_for_baseline_update[case_name] = csv_path
        base_res = compare_with_baseline(case_name, csv_path, cfg, defaults, manifest)
        sil_res = compare_with_silvaco(csv_path, cfg, defaults)

        plot_rel = None
        if not args.no_plots:
            plot_path = os.path.join(plots_dir, f"{case_name}.png")
            generate_case_plot(case_name, csv_path, cfg, plot_path)
            plot_rel = os.path.join("plots", f"{case_name}.png").replace("\\", "/")

        sil_failed = args.strict_silvaco and sil_res["status"] in ("DIFF", "ERROR")
        overall = "PASS" if (base_res["status"] == "PASS" and not sil_failed) else "FAIL"
        if overall != "PASS":
            any_failure = True

        time_note = f" ({elapsed:.1f}s)" if elapsed is not None else ""
        print(
            f"[{overall}] {case_name:22s}{time_note} | "
            f"max_abs={fmt_sci(base_res.get('max_abs_diff'))} | "
            f"max_rel={fmt_sci(base_res.get('max_rel_diff'))} | "
            f"silvaco={sil_res['status']}"
        )

        results.append({
            "case": case_name,
            "overall_status": overall,
            "elapsed_s": elapsed,
            "error": None,
            "baseline": base_res,
            "silvaco": sil_res,
            "plot_rel_path": plot_rel,
        })

    if args.update_baseline:
        if any(r["overall_status"] == "ERROR" for r in results):
            print("\n[ABORT] --update-baseline skipped because one or more selected cases errored.")
            any_failure = True
        elif valid_for_baseline_update:
            manifest = update_baselines(valid_for_baseline_update)
            print(
                f"\n[UPDATED] Baselines refreshed for {len(valid_for_baseline_update)} case(s) "
                f"in '{BASELINES_DIR}'."
            )
            if not args.strict_silvaco:
                any_failure = False

    meta = {
        "tag": tag,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": mode_desc,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "baseline_commit": manifest.get("git_commit", "unknown") if manifest else "none",
        "baseline_created_at": manifest.get("created_at", "unknown") if manifest else "none",
        "strict_silvaco": bool(args.strict_silvaco),
    }

    report_path = os.path.join(run_dir, "report.md")
    summary_path = os.path.join(run_dir, "summary.json")
    write_markdown_report(report_path, meta, results)
    write_json(summary_path, {"meta": meta, "results": results})

    print(f"\nReport saved to: {report_path}")
    return 1 if any_failure else 0


if __name__ == "__main__":
    sys.exit(main())
