import os
import sys
import pandas as pd

REGRESSION_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REGRESSION_DIR not in sys.path:
    sys.path.insert(0, REGRESSION_DIR)

from benchmark_utils import (
    BASE_DIR,
    build_dr_wael_mosfet,
    ramp_contact_states,
    require_converged,
    save_test_outputs,
)

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from DC_Suite.DC_Sweep import DCSweep
from Physics import constants


def run_mosfet_idvd_regression():
    constants.SimState.update_temperature(300.0)
    mesher, physics_engine, adapter = build_dr_wael_mosfet(channel_length=10.0, temperature=300.0)
    sweeper = DCSweep(adapter=adapter, solving_method='newton', physics_engine=physics_engine)

    vg_list = [1.0, 2.0, 3.0, 4.0]
    gate_states = ramp_contact_states(
        sweeper=sweeper,
        contact_name="gate",
        target_voltages=vg_list,
        num_steps=20,
        max_steps=201,
        cutback_ratio=2,
        max_cutback=8,
    )

    all_iv_dfs = []
    last_sweep = None
    last_voltages = None
    last_currents = None

    for vg, gate_state in zip(vg_list, gate_states):
        sweeper.adapter.contacts['GATE']['voltage'] = float(vg)
        sweeper.adapter.contacts['DRAIN']['voltage'] = 0.0

        drain_bias = require_converged(
            sweeper.run_sweep(
                contact_name="drain",
                v_start=0.0,
                v_stop=5.0,
                num_steps=50,
                max_steps=201,
                cutback_config=True,
                cutback_ratio=2,
                max_cutback=6,
                guess_strategy='ZERO_ORDER',
                solving_variable='quasi_fermi',
                ext_initial_guess=gate_state,
            ),
            f"MOSFET_IDVD drain sweep 0 -> 5 V at VG={vg}",
            expected_stop=5.0,
        )

        voltages, currents = sweeper.extract_iv_data(drain_bias, 'Drain')
        all_iv_dfs.append(pd.DataFrame({
            'Gate Voltage': vg,
            'Drain Voltage': voltages,
            'Drain Current': currents,
        }))

        last_sweep = drain_bias
        last_voltages = voltages
        last_currents = currents

    combined_df = pd.concat(all_iv_dfs, ignore_index=True)
    save_test_outputs("MOSFET_IDVD", combined_df, mesher, last_sweep, last_voltages, last_currents)


if __name__ == "__main__":
    run_mosfet_idvd_regression()
