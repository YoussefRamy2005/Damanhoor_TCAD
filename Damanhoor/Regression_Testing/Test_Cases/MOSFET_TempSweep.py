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
    run_dr_wael_gate_sweep,
    save_test_outputs,
)

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from DC_Suite.DC_Sweep import DCSweep
from Physics import constants


def run_mosfet_temp_sweep_regression():
    temperatures_k = [250.0, 300.0, 350.0, 400.0]
    drain_voltage = 1.0

    all_iv_dfs = []
    last_mesher = None
    last_sweep = None
    last_voltages = None
    last_currents = None

    try:
        for temp_k in temperatures_k:
            print(f"\n=== Running MOSFET_TempSweep at T = {temp_k} K ===")
            # Rebuild PhysicsEngine, PropertyAssigner, InterfaceHandler, and Adapter at each T
            # so Eg(T), Nc(T), Nv(T), nie(T), mu_low(T), and VT(T) all update consistently.
            mesher, physics_engine, adapter = build_dr_wael_mosfet(channel_length=10.0, temperature=temp_k)
            sweeper = DCSweep(adapter=adapter, solving_method='newton', physics_engine=physics_engine)

            drain_states = ramp_contact_states(
                sweeper=sweeper,
                contact_name="drain",
                target_voltages=[drain_voltage],
                num_steps=20,
                max_steps=201,
                cutback_ratio=2,
                max_cutback=8,
            )

            gate_bias = run_dr_wael_gate_sweep(
                sweeper=sweeper,
                drain_voltage=drain_voltage,
                gate_start=-2.0,
                gate_stop=4.0,
                pre_steps=30,
                sweep_steps=50,
                drain_guess=drain_states[0],
                max_steps=201,
                max_cutback=6,
            )

            voltages, currents = sweeper.extract_iv_data(gate_bias, 'Drain')
            all_iv_dfs.append(pd.DataFrame({
                'Temperature (K)': temp_k,
                'Gate Voltage': voltages,
                'Drain Current': currents,
            }))

            last_mesher = mesher
            last_sweep = gate_bias
            last_voltages = voltages
            last_currents = currents

        combined_df = pd.concat(all_iv_dfs, ignore_index=True)
        save_test_outputs("MOSFET_TempSweep", combined_df, last_mesher, last_sweep, last_voltages, last_currents)
    finally:
        constants.SimState.update_temperature(300.0)


if __name__ == "__main__":
    run_mosfet_temp_sweep_regression()
