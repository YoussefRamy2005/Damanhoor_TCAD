#################################### test baraa - Double-Gate MOSFET

import os
import sys
import pandas as pd
# Add parent directory to path so imports work when running from Examples folder
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Mesh.Property_Assigner import PropertyAssigner
from Mesh.mesher import DeviceMesher
import matplotlib.pyplot as plt

from DC_Suite.DC_Sweep import DCSweep
from solver.tcad_adapter import TCADDataAdapter
from solver.Post_Processor import PostProcessor

from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
import numpy as np
from Physics import constants
from Mesh.Verifying_results import (verify_mesh_results, verify_payload_results)
from Mesh.Interface_handling import InterfaceHandler
from Plot.save_data import save_simulation
from Plot.element_plot import plot_device_elements

plt.ion()
if __name__ == "__main__":

    # Define what physics you want for this run
    Enabled_Models = PhysicsConfig(
        doping_dependent_mobility=True,
        field_dependent_mobility=False,

        # Recombination Models
        srh_recombination=True,
        con_srh_recombination=True,
        auger_recombination=False,
        direct_recombination=False,
        surface_recombination=False,

        # Bandgap Temperature Dependence
        Eg_universal_model_temperature_dependence=True,
        Eg_Passler_model_temperature_dependence=False,

        # Density of States Temperature Dependence
        DOS_temperature_dependence=True,

        # Bandgap Narrowing Models
        bgn_KLAASSEN=False,
        bgn_SLOOTBOOM=False,
    )

    physics_engine = PhysicsEngine(Enabled_Models)
    mesher = DeviceMesher()

    # =========================================================
    # 1. Spatial Grid (L = 10 um, Tox1 = Tox2 = 250 A = 0.025 um, Tsi = 0.05 um)
    # =========================================================
    # 1. Source region (0.0 to 1.0 um): Pulls mesh towards junction at x = 1.0
    mesher.add_x_region(start=0.0, end=1.0, h1=0.005, method='erfc', center=1.0, h_max=0.1, encroach=2.0)

    # 2. Channel Left Half (1.0 to 6.0 um): Pulls mesh towards junction at x = 1.0
    mesher.add_x_region(start=1.0, end=6.0, h1=0.005, method='erfc', center=1.0, h_max=0.1, encroach=2.0)

    # 3. Channel Right Half (6.0 to 11.0 um): Pulls mesh towards junction at x = 11.0
    mesher.add_x_region(start=6.0, end=11.0, h1=0.005, method='erfc', center=11.0, h_max=0.1, encroach=2.0)
    
    # 4. Drain region (11.0 to 12.0 um): Pulls mesh towards junction at x = 11.0
    mesher.add_x_region(start=11.0, end=12.0, h1=0.005, method='erfc', center=11.0, h_max=0.1, encroach=2.0)

    # --- Y-Axis Meshing ---
    # Top Oxide layer: Tox1 = 250 A = 0.025 um
    mesher.add_y_region(start=-0.025, end=0.0, h1=0.001, ratio=1.0)

    # Silicon Film Top Half: Dense at Top Oxide-Silicon interface (center=0.0)
    mesher.add_y_region(start=0.0, end=0.025, h1=0.001, method='erfc', center=0.0, h_max=0.005, encroach=2.0)

    # Silicon Film Bottom Half: Dense at Bottom Oxide-Silicon interface (center=0.05)
    mesher.add_y_region(start=0.025, end=0.05, h1=0.001, method='erfc', center=0.05, h_max=0.00, encroach=2.0)

    # Bottom Oxide layer: Tox2 = 250 A = 0.025 um
    mesher.add_y_region(start=0.05, end=0.075, h1=0.001, ratio=1.0)

    # =========================================================
    # 2. Add Material Regions
    # =========================================================
    # Top Oxide isolates Gate_Top from the 10 um channel
    mesher.add_device_region(name="Oxide", x_min=1.0, x_max=11.0, y_min=-0.025, y_max=0.0, color="lightblue")
    # Thin Silicon Film (50 nm)
    mesher.add_device_region(name="Silicon", x_min=0.0, x_max=12.0, y_min=0.0, y_max=0.05, color="lightcoral")
    # Bottom Oxide isolates Gate_Bot from the 10 um channel
    mesher.add_device_region(name="Oxide", x_min=1.0, x_max=11.0, y_min=0.05, y_max=0.075, color="lightblue")

    # =========================================================
    # 3. Add Doping Profiles (N-Channel: Na = 1e16, Nd = 1e22)
    # =========================================================
    # P-Type Thin Body
    mesher.add_doping_region(doping_type='P', conc=1e16, profile='UNIFORM', x_min=0.0, x_max=12.0, y_min=0.0, y_max=0.05)

    # Source: N+ heavily doped across full film thickness
    mesher.add_doping_region(doping_type='N', conc=1e21, profile='UNIFORM', x_min=0.0, x_max=1.0, y_min=0.0, y_max=0.05)

    # Drain: N+ heavily doped across full film thickness
    mesher.add_doping_region(doping_type='N', conc=1e21, profile='UNIFORM', x_min=11.0, x_max=12.0, y_min=0.0, y_max=0.05)

    # =========================================================
    # 4. Add Contacts (4-Terminal Double-Gate Device)
    # =========================================================
    mesher.add_contact("Source", x_min=0.0, x_max=0.0, y_min=0.0, y_max=0.05, type='ohmic')
    mesher.add_contact("Drain", x_min=12.0, x_max=12.0, y_min=0.0, y_max=0.05, type='ohmic')
    mesher.add_contact("Gate_Bot", x_min=1.0, x_max=11.0, y_min=-0.025, y_max=-0.025, type='ohmic')
    mesher.add_contact("Gate_Bot", x_min=1.0, x_max=11.0, y_min=0.075, y_max=0.075, type='ohmic')

    # =========================================================
    # 5. Generate Mesh Data
    # =========================================================
    mesher.generate_nodes()
    mesher.generate_elements()
    mesher.generate_edges()

    assigner = PropertyAssigner(mesh=mesher, physics_engine=physics_engine)
    assigner.assign_properties()
    print("--- Processing Interfaces & Effective Properties ---")
    interface_handler = InterfaceHandler(mesh=mesher)
    interface_handler.process_interfaces()


    # plot_device_elements(mesher)
    # plt.show(block=False)




    adapter = TCADDataAdapter(mesher_obj=mesher)

    # Instantiate the Sweep class and pass the Adapter and solver class
    sweeper = DCSweep(adapter=adapter, solving_method='newton', physics_engine=physics_engine)

    # Stage 1: Ramp Drain to 0.1 V
    Drain_bias = sweeper.run_sweep(
        contact_name="drain",
        v_start=0,
        v_stop=0.1,
        num_steps=8,
        max_steps=201,
        cutback_config=True,
        cutback_ratio=2,
        max_cutback=8,
        guess_strategy='ZERO_ORDER',
        solving_variable='quasi_fermi',
        ext_initial_guess=None
    )

    final_state_drain_bias = Drain_bias[-1]['state_data']

    # # Stage 2A: Ramp Gate_Top from 0 V to -2 V
    # Gate_top_neg = sweeper.run_sweep(
    #     contact_name="gate_top",
    #     v_start=0,
    #     v_stop=-2,
    #     num_steps=90,
    #     max_steps=201,
    #     cutback_config=True,
    #     cutback_ratio=2,
    #     max_cutback=4,
    #     guess_strategy='ZERO_ORDER',
    #     solving_variable='quasi_fermi',
    #     ext_initial_guess=final_state_drain_bias
    # )
    # final_state_gate_top_neg = Gate_top_neg[-1]['state_data']

    # Stage 2B: Ramp Gate_Bot from 0 V to -2 V
    Gate_bot_neg = sweeper.run_sweep(
        contact_name="gate_bot",
        v_start=0,
        v_stop=-2,
        num_steps=90,
        max_steps=201,
        cutback_config=True,
        cutback_ratio=2,
        max_cutback=4,
        guess_strategy='ZERO_ORDER',
        solving_variable='quasi_fermi',
        # ext_initial_guess=final_state_gate_top_neg
        ext_initial_guess=final_state_drain_bias
    )
    final_state_gate_bot_neg = Gate_bot_neg[-1]['state_data']

    # Stage 3A: Sweep Gate_Top from -2 V to 4 V (while Gate_Bot = -2 V)
    # Gate_top_bias = sweeper.run_sweep(
    #     contact_name="gate_top",
    #     v_start=-2,
    #     v_stop=4,
    #     num_steps=300,
    #     max_steps=201,
    #     cutback_config=True,
    #     cutback_ratio=2,
    #     max_cutback=4,
    #     guess_strategy='ZERO_ORDER',
    #     solving_variable='quasi_fermi',
    #     ext_initial_guess=final_state_gate_bot_neg
    # )
    # final_state_gate_top_bias = Gate_top_bias[-1]['state_data']

    # Stage 3B: Sweep Gate_Bot from -2 V to 4 V (while Gate_Top = 4 V)
    Gate_bot_bias = sweeper.run_sweep(
        contact_name="gate_bot",
        v_start=-2,
        v_stop=4,
        num_steps=300,
        max_steps=201,
        cutback_config=True,
        cutback_ratio=2,
        max_cutback=4,
        guess_strategy='ZERO_ORDER',
        solving_variable='quasi_fermi',
        # ext_initial_guess=final_state_gate_top_bias
        ext_initial_guess=final_state_gate_bot_neg
    )

    # Extract I-V Data for plotting
    voltages, currents = sweeper.extract_iv_data(Gate_bot_bias, 'Drain')
    script_dir = os.path.dirname(os.path.abspath(__file__))

    results_dir = os.path.join(script_dir, "Dr_Wael_results")
    os.makedirs(results_dir, exist_ok=True)

    csv_path = os.path.join(results_dir, "DG_MOSFET_Vd01.csv")
    pd.DataFrame({'Gate Voltage': voltages, 'Drain Current': currents}).to_csv(csv_path, index=False)

    final_state_gate_bias = Gate_bot_bias[-1]['state_data']
    sweep_results = Gate_bot_bias

    # Calculate final spatial currents for heatmap plotting
    pp = PostProcessor()
    final_current_data = pp.calculate_currents(final_state_gate_bias)

    # Save the simulation data for future use
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_file = os.path.join(base_dir, "Dr_Wael/DG_MOSFET_Vd01.dat")

    save_simulation(
        data_file,
        mesher,
        sweep_results,
        voltages,
        currents
    )

plt.ioff()
plt.show()