# Silvaco ATLAS Benchmark Decks (`Silvaco_Scripts/`)

These 9 Silvaco ATLAS `.in` decks match the geometry, mesh, doping, default ohmic/neutral contacts, physical models, and bias sweeps of `../Test_Cases/*.py` and `../benchmark_utils.py`, using ATLAS Silicon/Oxide defaults directly. All Silvaco output files (`.log`, `.str`, and exported CSVs) are prefixed with `Silvaco_`.

## Decks Included

| Deck | Matching Test Case | Models | Logs Written |
| :--- | :--- | :--- | :--- |
| `PN.in` | `PN.py` | `arora`, `consrh`, `bgn.klaassen`, `impact selb`, `newton` | `Silvaco_PN.log` |
| `MOS_CAP.in` | `MOS_CAP.py` | `arora`, `consrh`, `bgn.klaassen`, `gummel` | `Silvaco_MOS_CAP.log` |
| `MOSFET_IDVD.in` | `MOSFET_IDVD.py` | `arora`, `fldmob`, `consrh`, `newton` | `Silvaco_MOSFET_IDVD_VG*.log` |
| `MOSFET_IDVG.in` | `MOSFET_IDVG.py` | Same as above | `Silvaco_MOSFET_IDVG_VD*.log` |
| `MOSFET_IDVD_L_Sweep.in` | `MOSFET_IDVD_L_Sweep.py` | `arora`, `fldmob`, `consrh`, `newton`, `L = 0.2, 0.7, 2.0 um` | `Silvaco_MOSFET_IDVD_L*.log` |
| `MOSFET_IDVD_L_Sweep_no_fldmob.in` | `MOSFET_IDVD_L_Sweep_no_fldmob.py` | `arora`, `consrh`, `newton` (no `fldmob`), `L = 0.2, 0.7, 2.0 um` | `Silvaco_MOSFET_IDVD_L_Sweep_no_fldmob_L*.log` |
| `MOSFET_IDVG_L_Sweep.in` | `MOSFET_IDVG_L_Sweep.py` | `arora`, `fldmob`, `consrh`, `newton`, `L = 0.2, 0.7, 2.0 um` x `VD = 0.1, 0.5, 1.5 V` | `Silvaco_MOSFET_IDVG_L*_VD*.log` |
| `MOSFET_IDVG_L_Sweep_no_fldmob.in` | `MOSFET_IDVG_L_Sweep_no_fldmob.py` | `arora`, `consrh`, `newton` (no `fldmob`), `L = 0.2, 0.7, 2.0 um` x `VD = 0.1, 0.5, 1.5 V` | `Silvaco_MOSFET_IDVG_L_Sweep_no_fldmob_L*_VD*.log` |
| `MOSFET_TempSweep.in` | `MOSFET_TempSweep.py` | Same as `MOSFET_IDVG`, `T = 250, 300, 350, 400 K` | `Silvaco_MOSFET_TempSweep_T*.log` |

> **Defaults Note:** ATLAS electrodes without `CONTACT WORKFUN` default to `NEUTRAL` (Ohmic), matching `Damanhoor_TCAD`'s `type='ohmic'` (`workfunction=None`). Standard ATLAS Silicon/Oxide material parameters and `FLDMOB` (`betan=2`, `betap=1`) defaults match `Damanhoor/Physics/materials/silicon.py`. Only `bgn.klaassen` is passed explicitly in `PN.in` and `MOS_CAP.in` so ATLAS uses Klaassen rather than Slotboom.

## How to Run & Import Into `Silvaco_References/`

1. **Run the `.in` files in Silvaco** (via DeckBuild GUI with working directory set to `Silvaco_Scripts/`, or CLI such as `deckbuild -as -run PN.in`):
   - Running a deck produces `.log` (and temporary `.str`) files inside `Silvaco_Scripts/`.
2. **Convert the generated `.log` files into CSVs inside `../Silvaco_References/`:**
   ```powershell
   cd D:\Baraa\Damanhoor\Damanhoor_TCAD\Damanhoor\Regression_Testing\Silvaco_Scripts
   python export_silvaco_logs_to_csv.py
   ```
   *(You can also convert a subset with `--only PN MOS_CAP`, or pass `--logs-dir <path>` if you ran the `.in` files from another folder.)*
3. **Compare against your frozen baselines and simulator runs:**
   ```powershell
   cd ..
   python run_regression.py --compare-only Results
   ```
