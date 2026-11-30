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
    # 1. Spatial Grid
    # =========================================================
    # 1. Source region: Pulls the mesh towards the junction at x = 1.0
    mesher.add_x_region(start=0.0, end=1.0, h1=0.005, method='erfc', center=1.0, h_max=0.1, encroach=2.0)

    # 2. Channel (Left Half): Pulls the mesh towards the junction at x = 1.0
    mesher.add_x_region(start=1.0, end=2.5, h1=0.005, method='erfc', center=1.0, h_max=0.1, encroach=2.0)

    # 3. Channel (Right Half): Pulls the mesh towards the junction at x = 4.0
    mesher.add_x_region(start=2.5, end=4.0, h1=0.005, method='erfc', center=4.0, h_max=0.1, encroach=2.0)

    # 4. Drain region: Pulls the mesh towards the junction at x = 4.0
    mesher.add_x_region(start=4.0, end=5.0, h1=0.005, method='erfc', center=4.0, h_max=0.1, encroach=2.0)

    # --- Y-Axis Meshing ---
    # Negative Y region for the Oxide (Ultra-fine uniform mesh is usually sufficient here)
    mesher.add_y_region(start=-0.05, end=0.0, h1=0.001, ratio=1.0)

    # Silicon Substrate: Dense at the Oxide-Silicon interface (center=0.0)
    mesher.add_y_region(start=0.0, end=1.5, h1=0.001, method='erfc', center=0.0, h_max=0.2, encroach=3.0)

    # =========================================================
    # 2. Add Material Regions
    # =========================================================
    mesher.add_device_region(name="Oxide", x_min=1.0, x_max=4.0, y_min=-0.05, y_max=0.0, color="lightblue")
    mesher.add_device_region(name="Silicon", x_min=0.0, x_max=5.0, y_min=0.0, y_max=1.5, color="lightcoral")

    # =========================================================
    # 3. Add Doping Profiles (N-Channel)
    # =========================================================
    # P-Type Substrate (Body)
    mesher.add_doping_region(doping_type='P', conc=1e15, profile='UNIFORM', x_min=0.0, x_max=5.0, y_min=0.0, y_max=1.5)

    # Source: N+ heavily doped, top-left surface
    mesher.add_doping_region(doping_type='N', conc=1e19, profile='UNIFORM', x_min=0.0, x_max=1.0, y_min=0.0, y_max=0.2)

    # Drain: N+ heavily doped, top-right surface
    mesher.add_doping_region(doping_type='N', conc=1e19, profile='UNIFORM', x_min=4.0, x_max=5.0, y_min=0.0, y_max=0.2)

    # =========================================================
    # 4. Add Contacts (4-Terminal Device)
    # =========================================================
    mesher.add_contact("Source", x_min=0.0, x_max=1.0, y_min=0.0, y_max=0.0, type='ohmic')
    mesher.add_contact("Drain", x_min=4.0, x_max=5.0, y_min=0.0, y_max=0.0, type='ohmic')
    mesher.add_contact("Gate", x_min=1.0, x_max=4.0, y_min=-0.05, y_max=-0.05, type='ohmic')
    mesher.add_contact("Bulk", x_min=0.0, x_max=5.0, y_min=1.5, y_max=1.5, type='ohmic')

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

    adapter = TCADDataAdapter(mesher_obj=mesher)

    # Instantiate the Sweep class and pass the Adapter and solver class
    sweeper = DCSweep(adapter=adapter, solving_method='newton', physics_engine=physics_engine)

    # =========================================================
    # 6. Temperature Sweep — ID vs VGS  (VD = 0.5 V)
    # =========================================================
    temperatures = [300, 350, 400]

    temp_results_idvg = sweeper.run_temperature_sweep(
        temperatures=temperatures,
        assigner=assigner,
        interface_handler=interface_handler,

        # Main sweep: Gate voltage
        contact_name="gate",
        v_start=0,
        v_stop=3,
        num_steps=40,

        # Solver settings
        max_steps=201,
        cutback_config=True,
        cutback_ratio=2,
        max_cutback=4,
        guess_strategy='ZERO_ORDER',
        solving_variable='quasi_fermi',

        # Pre-bias the drain to VD = 0.1 V before sweeping VGS
        pre_biases=[
            {
                "contact_name": "drain",
                "v_start": 0,
                "v_stop": 0.5,
                "num_steps": 10,
            }
        ],

        # Measure drain current automatically
        measure_contact="Drain",

        # After each temperature, reset all contacts to 0 V
        initial_contacts=None,
    )

    # --- Collect I-V data into a combined DataFrame ---
    all_iv_dfs = []
    for temp, entry in temp_results_idvg.items():
        all_iv_dfs.append(pd.DataFrame({
            'Temperature': temp,
            'Gate Voltage': entry["voltages"],
            'Drain Current': entry["currents"]
        }))

    # --- Save CSV ---
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "Simulation_results")
    os.makedirs(results_dir, exist_ok=True)

    combined_df = pd.concat(all_iv_dfs, ignore_index=True)
    csv_path = os.path.join(results_dir, "MOSFET_TempSweep_ID_VGS.csv")
    combined_df.to_csv(csv_path, index=False)

    # --- Extract the last temperature's final state for PostProcessor / save_simulation ---
    last_temp = temperatures[-1]
    last_entry = temp_results_idvg[last_temp]
    sweep_results = last_entry["sweep_results"]
    voltages = last_entry["voltages"]
    currents = last_entry["currents"]
    final_state = sweep_results[-1]['state_data']

    # 5. Calculate final spatial currents for heatmap plotting
    pp = PostProcessor()
    final_current_data = pp.calculate_currents(final_state)

    # 6. Save the simulation data for future use
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_file = os.path.join(base_dir, "baraa_tests/MOSFET_TempSweep_IDVG.dat")

    save_simulation(
        data_file,
        mesher,
        sweep_results,
        voltages,
        currents
    )

plt.ioff()
plt.show()
