# Damanhoor_TCAD Regression Suite (`Regression_Testing/`)

CSV-only regression benchmarking suite for verifying simulator accuracy against frozen `Baselines/` snapshots and optional `Silvaco_References/` exports.

## Directory Structure

- `Test_Cases/` — Benchmark simulation scripts (all MOSFET benchmarks reuse `MOSFET_DrWael`).
- `benchmark_utils.py` — Shared builder and CSV-only saver (`REGRESSION_RESULTS_DIR` override; never saves `.dat` files).
- `benchmarks.json` — Registry of benchmark scripts, curve schemas (`group_cols`, `x_col`, `y_col`), tags, and tolerances.
- `run_regression.py` — Runner, CSV comparator, Silvaco interpolator/comparator, plot generator, and Markdown report writer.
- `Baselines/` — Frozen reference `.csv` outputs and `manifest.json` (`git_commit`, `sha256`, `rows`, `columns`).
- `Silvaco_References/` — Optional Silvaco ATLAS exports (`Silvaco_<CaseName>.csv`), automatically compared when present and skipped otherwise.
- `Results/` — Default output directory when running scripts directly outside `run_regression.py`.
- `Runs/<tag>/` — Isolated per-run outputs (`csv/`, `plots/`, `logs/`, `report.md`, `summary.json`), ignored by Git.

## Common Commands

Run from `Damanhoor/Regression_Testing`:

```powershell
# 1. List registered benchmarks and baseline / Silvaco status
python run_regression.py --list

# 2. Run all benchmarks, compare CSVs vs Baselines/, and generate plots + report.md
python run_regression.py

# 3. Run specific test(s) or tag(s) with a custom tag name
python run_regression.py --only MOS_CAP PN --tag quick_check
python run_regression.py --only l_sweep

# 4. Compare already-generated CSVs in Results/ without re-running simulations
python run_regression.py --compare-only Results

# 5. Update Baselines/ and manifest.json after an intentional physics/solver change
python run_regression.py --only MOSFET_IDVG --update-baseline

# 6. Enforce Silvaco tolerance check on exit code when Silvaco files exist
python run_regression.py --strict-silvaco
```

## Adding a New Benchmark Test Case

1. Create `Test_Cases/<NewCase>.py` and call `save_test_outputs("<NewCase>", iv_df, ...)`.
2. Add an entry for `<NewCase>` inside `cases` in `benchmarks.json`.
3. Run `python run_regression.py --only <NewCase> --update-baseline` to generate and freeze `Baselines/<NewCase>.csv` and update `Baselines/manifest.json`.
4. *(Optional)* Drop Silvaco's export as `Silvaco_References/Silvaco_<NewCase>.csv` whenever ready.
