"""
Hydrodynamic (Energy Balance) MOSFET example.

Runs the same 0.5 um n-MOSFET ID-VD sweep with
  1) drift-diffusion (Newton, field-dependent mobility)
  2) hydrodynamic electrons, fully coupled NEWTON
  3) hydrodynamic electrons, GUMMEL (Meinerzhagen block relaxation)
and plots the ID-VD curves and the electron temperature map at the last bias.

Equivalent ATLAS deck:
    MODELS  CONMOB FLDMOB SRH HCTE.EL
    METHOD  NEWTON            (or GUMMEL / GUMMEL NEWTON)
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'test'))

import numpy as np
import matplotlib.pyplot as plt

from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from DC_Suite.DC_Sweep import DCSweep
from hd_test_device import build_short_nmos


def run_idvd(method, hydrodynamic, vg=1.5, vd=1.5, steps=15, solving_variable='quasi_fermi'):
    config = PhysicsConfig(
        doping_dependent_mobility=True,
        field_dependent_mobility=True,      # with HCTE: carrier-temperature mobility (EVSATMOD=0)
        con_srh_recombination=True,
        bgn_KLAASSEN=False,
        linear_impact_ionization=False,     # with HCTE: Toyabe model (set True to enable)
        hydrodynamic_electrons=hydrodynamic,  # ATLAS HCTE.EL
        hydrodynamic_holes=False,             # ATLAS HCTE.HO
        ksn=-1.0,                             # -1 energy balance, 0 hydrodynamic
        energy_relaxation_model='CONSTANT',   # or 'GONZALEZ'
    )
    physics_engine = PhysicsEngine(config)
    mesher, adapter = build_short_nmos(physics_engine)
    sweeper = DCSweep(adapter=adapter, solving_method=method, physics_engine=physics_engine,
                      hd_gummel_decoupling='MEINERZHAGEN')
    gate = sweeper.run_sweep("Gate", 0, vg, 6, guess_strategy='ZERO_ORDER', solving_variable=solving_variable)
    drain = sweeper.run_sweep("Drain", 0, vd, steps, guess_strategy='ZERO_ORDER',
                              solving_variable=solving_variable, ext_initial_guess=gate[-1]['state_data'])
    v, i = sweeper.extract_iv_data(drain, 'Drain')
    return np.array(v), np.array(i), drain[-1]['state_data']


if __name__ == "__main__":
    results = {
        'Drift-Diffusion (Newton)': run_idvd('newton', False),
        'Hydrodynamic (Newton)': run_idvd('newton', True),
        'Hydrodynamic (Gummel, Meinerzhagen)': run_idvd('gummel', True),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for label, (v, i, _) in results.items():
        ax1.plot(v, i * 1e6, 'o-' if 'Newton' in label else 'x--', label=label)
    ax1.set_xlabel('V_D (V)'); ax1.set_ylabel('I_D (uA/um)'); ax1.set_title('ID-VD, V_G = 1.5 V')
    ax1.grid(True); ax1.legend()

    st = results['Hydrodynamic (Newton)'][2]
    Tn = st.Tn.reshape(st.Ny, st.Nx)
    pc = ax2.pcolormesh(st.x * 1e4, st.y * 1e4, Tn, shading='auto', cmap='inferno')
    ax2.invert_yaxis(); ax2.set_xlabel('x (um)'); ax2.set_ylabel('y (um)')
    ax2.set_title('Electron temperature Tn (K)')
    fig.colorbar(pc, ax=ax2)
    plt.tight_layout()

    # Save the figure and the ID-VD data
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Hydrodynamic_Results")
    os.makedirs(results_dir, exist_ok=True)
    fig.savefig(os.path.join(results_dir, "MOSFET_HD_vs_DD.png"), dpi=150)
    import pandas as pd
    pd.DataFrame({f"{label} V_D": pd.Series(v) for label, (v, i, _) in results.items()} |
                 {f"{label} I_D": pd.Series(i) for label, (v, i, _) in results.items()}
                 ).to_csv(os.path.join(results_dir, "MOSFET_HD_vs_DD_IDVD.csv"), index=False)
    print(f"Saved plot and data to {results_dir}")

    if plt.get_backend().lower() != 'agg':
        plt.show()
