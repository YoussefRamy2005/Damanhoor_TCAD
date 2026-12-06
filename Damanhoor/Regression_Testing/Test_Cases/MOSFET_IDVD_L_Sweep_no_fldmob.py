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
    require_converged,
    save_test_outputs,
)

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from DC_Suite.DC_Sweep import DCSweep
from Physics import constants


def run_mosfet_idvd_l_sweep_no_fldmob_regression():
    constants.SimState.update_temperature(300.0)

    channel_lengths = [0.2, 0.7, 2.0]
    gate_voltage = 2.0

    all_iv_dfs = []
    last_mesher = None
    last_sweep = None
    last_voltages = None
    last_currents = None

    for L in channel_lengths:
        print(f"\n=== Running MOSFET_IDVD_L_Sweep_no_fldmob for L = {L} um (field_dependent_mobility=False) ===")
        cfg = create_dr_wael_physics_config()
        cfg.field_dependent_mobility = False
        mesher, physics_engine, adapter = build_dr_wael_mosfet(
            channel_length=L,
            temperature=300.0,
            physics_config=cfg,
            mesh_mode='silvaco',
        )
        sweeper = DCSweep(adapter=adapter, solving_method='newton', physics_engine=physics_engine)

        gate_states = ramp_contact_states(
            sweeper=sweeper,
            contact_name="gate",
            target_voltages=[gate_voltage],
            num_steps=20,
            max_steps=201,
            cutback_ratio=2,
            max_cutback=8,
        )

        sweeper.adapter.contacts['GATE']['voltage'] = gate_voltage
        sweeper.adapter.contacts['DRAIN']['voltage'] = 0.0

        drain_bias = require_converged(
            sweeper.run_sweep(
                contact_name="drain",
                v_start=0.0,
                v_stop=4.0,
                num_steps=40,
                max_steps=201,
                cutback_config=True,
                cutback_ratio=2,
                max_cutback=8,
                guess_strategy='ZERO_ORDER',
                solving_variable='quasi_fermi',
                ext_initial_guess=gate_states[0],
            ),
            f"MOSFET_IDVD_L_Sweep_no_fldmob drain sweep at L={L} um",
            expected_stop=4.0,
        )

        voltages, currents = sweeper.extract_iv_data(drain_bias, 'Drain')
        all_iv_dfs.append(pd.DataFrame({
            'Channel Length (um)': L,
            'Drain Voltage': voltages,
            'Drain Current': currents,
        }))

        last_mesher = mesher
        last_sweep = drain_bias
        last_voltages = voltages
        last_currents = currents

    combined_df = pd.concat(all_iv_dfs, ignore_index=True)
    save_test_outputs("MOSFET_IDVD_L_Sweep_no_fldmob", combined_df, last_mesher, last_sweep, last_voltages, last_currents)


if __name__ == "__main__":
    run_mosfet_idvd_l_sweep_no_fldmob_regression()
