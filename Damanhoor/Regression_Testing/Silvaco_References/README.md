# Silvaco Reference Files (`Silvaco_References/`)

Place Silvaco ATLAS CSV exports here whenever they are ready for the benchmark cases in `Test_Cases/`.
If a file is not present yet, the regression runner (`Step 3`) will skip Silvaco validation for that test case without failing the baseline regression check.

## Recommended Naming & CSV Schema

Use the same case filename (`<CaseName>.csv`) and column headers as `Baselines/`:

| Case Name | Expected File | Required Columns |
| :--- | :--- | :--- |
| `PN` | `PN.csv` | `Anode Voltage`, `Anode Current` |
| `MOS_CAP` | `MOS_CAP.csv` | `Gate Voltage`, `Gate Current` |
| `MOSFET_IDVD` | `MOSFET_IDVD.csv` | `Gate Voltage`, `Drain Voltage`, `Drain Current` |
| `MOSFET_IDVG` | `MOSFET_IDVG.csv` | `Drain Voltage`, `Gate Voltage`, `Drain Current` |
| `MOSFET_IDVD_L_Sweep` | `MOSFET_IDVD_L_Sweep.csv` | `Channel Length (um)`, `Drain Voltage`, `Drain Current` |
| `MOSFET_IDVG_L_Sweep` | `MOSFET_IDVG_L_Sweep.csv` | `Channel Length (um)`, `Drain Voltage`, `Gate Voltage`, `Drain Current` |
| `MOSFET_TempSweep` | `MOSFET_TempSweep.csv` | `Temperature (K)`, `Gate Voltage`, `Drain Current` |

> **Tip:** Match the CSV format used in `Damanhoor/Examples/Simulation_results/Basetest/MOSFET_Silvaco_ID_VDS_all_VG.csv` (standard comma-separated headers + numeric rows).
> Voltage points do not need to match the simulator step-by-step — the comparison logic will group by sweep parameter(s) and interpolate current along the voltage sweep axis.
