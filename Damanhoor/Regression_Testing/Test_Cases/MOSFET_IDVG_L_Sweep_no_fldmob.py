import os
import sys
import pandas as pd

REGRESSION_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REGRESSION_DIR not in sys.path:
    sys.path.insert(0, REGRESSION_DIR)

from benchmark_utils import (
    BASE_DIR,
    build_dr_wael_mosfet,
    create_dr_wael_physics_config,
    ramp_contact_states,
    run_dr_wael_gate_sweep,
    save_test_outputs,
)

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from DC_Suite.DC_Sweep import DCSweep
from Physics import constants


def run_mosfet_idvg_l_sweep_no_fldmob_regression():
    constants.SimState.update_temperature(300.0)

    channel_lengths = [0.2, 0.7, 2.0]
    vd_list = [0.1, 0.5, 1.5]

    all_iv_dfs = []
    last_mesher = None
    last_sweep = None
    last_voltages = None
    last_currents = None

    for L in channel_lengths:
        print(f"\n=== Running MOSFET_IDVG_L_Sweep_no_fldmob for L = {L} um (field_dependent_mobility=False) ===")
        cfg = create_dr_wael_physics_config()
        cfg.field_dependent_mobility = False
        mesher, physics_engine, adapter = build_dr_wael_mosfet(
            channel_length=L,
            temperature=300.0,
            physics_config=cfg,
            mesh_mode='silvaco',
        )
        sweeper = DCSweep(adapter=adapter, solving_method='newton', physics_engine=physics_engine)

        drain_states = ramp_contact_states(
            sweeper=sweeper,
            contact_name="drain",
            target_voltages=vd_list,
            num_steps=10,
            max_steps=201,
            cutback_ratio=2,
            max_cutback=8,
        )

        for vd, drain_state in zip(vd_list, drain_states):
            gate_bias = run_dr_wael_gate_sweep(
                sweeper=sweeper,
                drain_voltage=vd,
                gate_start=-0.5,
                gate_stop=3.0,
                pre_steps=15,
                sweep_steps=40,
                drain_guess=drain_state,
                max_steps=201,
                max_cutback=6,
            )

            voltages, currents = sweeper.extract_iv_data(gate_bias, 'Drain')
            all_iv_dfs.append(pd.DataFrame({
                'Channel Length (um)': L,
                'Drain Voltage': vd,
                'Gate Voltage': voltages,
                'Drain Current': currents,
            }))

            last_mesher = mesher
            last_sweep = gate_bias
            last_voltages = voltages
            last_currents = currents

    combined_df = pd.concat(all_iv_dfs, ignore_index=True)
    save_test_outputs("MOSFET_IDVG_L_Sweep_no_fldmob", combined_df, last_mesher, last_sweep, last_voltages, last_currents)


if __name__ == "__main__":
    run_mosfet_idvg_l_sweep_no_fldmob_regression()
