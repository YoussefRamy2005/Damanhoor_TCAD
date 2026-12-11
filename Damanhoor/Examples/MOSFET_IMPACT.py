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


    #Define what physics you want for this run
    Enabled_Models = PhysicsConfig(
        doping_dependent_mobility =  True,
        field_dependent_mobility = False,
        
        # Recombination Models
        srh_recombination = False,
        con_srh_recombination = False,
        auger_recombination = False,
        direct_recombination = False,
        surface_recombination = False,

        # Generation Models
        linear_impact_ionization = True,
        
        # Bandgap Temperature Dependence
        Eg_universal_model_temperature_dependence = True, 
        Eg_Passler_model_temperature_dependence = False, 

        # Density of States Temperature Dependence
        DOS_temperature_dependence = True,
        
        # Bandgap Narrowing Models
        bgn_KLAASSEN = False,
        bgn_SLOOTBOOM = False,
    )

    physics_engine = PhysicsEngine(Enabled_Models)



    mesher = DeviceMesher()




    # =========================================================
    # 1. Spatial Grid (Silvaco-Matched Geometric Grading)
    # =========================================================
    def add_silvaco_segment(axis_fn, start, end, h_start, h_end):
        width = end - start
        if abs(h_start - h_end) < 1e-12:
            axis_fn(start=start, end=end, h1=h_start, ratio=1.0)
        else:
            ratio = (width - h_start) / (width - h_end)
            axis_fn(start=start, end=end, h1=h_start, ratio=ratio)

    # --- X-Axis Meshing (Drain junction x=4.0 refined to 0.001 um) ---
    add_silvaco_segment(mesher.add_x_region, 0.0, 0.8, 0.1,   0.05)
    add_silvaco_segment(mesher.add_x_region, 0.8, 1.0, 0.05,  0.005)
    add_silvaco_segment(mesher.add_x_region, 1.0, 1.2, 0.005, 0.05)
    add_silvaco_segment(mesher.add_x_region, 1.2, 2.5, 0.05,  0.1)
    add_silvaco_segment(mesher.add_x_region, 2.5, 3.8, 0.1,   0.05)
    add_silvaco_segment(mesher.add_x_region, 3.8, 4.0, 0.05,  0.005)
    add_silvaco_segment(mesher.add_x_region, 4.0, 4.2, 0.005, 0.05)
    add_silvaco_segment(mesher.add_x_region, 4.2, 5.0, 0.05,  0.1)

    # --- Y-Axis Meshing (Active region y in [0.0, 0.2] refined to 0.008 um at y=0.2) ---
    add_silvaco_segment(mesher.add_y_region, -0.05, 0.0, 0.002, 0.001)
    add_silvaco_segment(mesher.add_y_region,  0.0,  0.2, 0.001, 0.008)
    add_silvaco_segment(mesher.add_y_region,  0.2,  0.5, 0.008, 0.05)
    add_silvaco_segment(mesher.add_y_region,  0.5,  1.5, 0.05,  0.15)

    # =========================================================
    # 2. Add Material Regions
    # =========================================================
    # Oxide layer isolates the gate from the channel
    mesher.add_device_region(name="Oxide", x_min=1.0, x_max=4.0, y_min=-0.05, y_max=0.0, color="lightblue")
    # Bulk silicon
    mesher.add_device_region(name="Silicon", x_min=0.0, x_max=5.0, y_min=0.0, y_max=1.5, color="lightcoral")

    # =========================================================
    # 3. Add Doping Profiles (N-Channel)
    # =========================================================
    # P-Type Substrate (Body)
    mesher.add_doping_region(doping_type = 'P', conc = 1e15, profile='UNIFORM', x_min=0.0, x_max=5.0, y_min=0.0, y_max=1.5)
    
    # Source: N+ heavily doped, top-left surface
    mesher.add_doping_region(doping_type = 'N', conc = 1e19, profile='UNIFORM', x_min=0.0, x_max=1.0, y_min=0.0, y_max=0.2)
    
    # Drain: N+ heavily doped, top-right surface
    mesher.add_doping_region(doping_type = 'N', conc = 1e19, profile='UNIFORM', x_min=4.0, x_max=5.0, y_min=0.0, y_max=0.2)

    # =========================================================
    # 4. Add Contacts (4-Terminal Device)
    # =========================================================
    mesher.add_contact("Source", x_min=0.0, x_max=1.0, y_min=0.0, y_max=0.0, type='ohmic')
    mesher.add_contact("Drain", x_min=4.0, x_max=5.0, y_min=0.0, y_max=0.0, type='ohmic')
    mesher.add_contact("Gate", x_min=1.0, x_max=4.0, y_min=-0.05, y_max=-0.05, type='schottky')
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

    # Instantiate the Sweep class and pass the Adapter and solver class (make sure DCSweep is imported above)
    sweeper = DCSweep(adapter=adapter, solving_method='newton', physics_engine = physics_engine)


    Drain_bias = sweeper.run_sweep(
        contact_name="Drain",
        v_start=0,    # Accumulation regime for P-type substrate.
        v_stop=6,      # Strong inversion regime.
        num_steps=60,     # Increase the number of steps for smoother convergence.
        max_steps = 201,
        cutback_config = True,
        cutback_ratio = 2, 
        max_cutback = 4,
        guess_strategy = 'ZERO_ORDER',
        solving_variable = 'quasi_fermi',
        ext_initial_guess = None
    )


    # 3. Extract the final solver to plot the Heatmaps and spatial distribution
    final_state_gate_bias = Drain_bias[-1]['state_data']


    Gate_bias = sweeper.run_sweep(
        contact_name="Gate",
        v_start=0,    # Accumulation regime for P-type substrate.
        v_stop=6,      # Strong inversion regime.
        num_steps=120,     # Increase the number of steps for smoother convergence.
        max_steps = 201,
        cutback_config = True,
        cutback_ratio = 2, 
        max_cutback = 4,
        guess_strategy = 'ZERO_ORDER',
        solving_variable = 'quasi_fermi',
        ext_initial_guess = final_state_gate_bias
    )

    # 2. Extract I-V Data for plotting
    voltages, currents = sweeper.extract_iv_data(Gate_bias, 'Bulk')
    # 3. Extract the final solver to plot the Heatmaps and spatial distribution
    final_state_drain_bias = Gate_bias[-1]['state_data']
    

    sweep_results = Gate_bias


    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "Impact_Results")
    os.makedirs(results_dir, exist_ok=True)

    combined_df = pd.concat([pd.DataFrame({'Voltage': voltages, 'Current': currents})] , ignore_index=True)
    csv_path = os.path.join(results_dir, "MOSFET_basetest_ID_VDS_vd6_vg0-6_fixedImpact_8(ratio_mesh_same_silvaco).csv")
    combined_df.to_csv(csv_path, index=False)


    # # 5. Calculate final spatial currents for heatmap plotting
    # pp = PostProcessor()
    # final_current_data = pp.calculate_currents(final_state_drain_bias)

    # # 6. Save the simulation data for future use
    # # 1. Determine the project root directory.
    # # Go up one directory level from Examples folder to reach project root.
    # base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # # Go up one directory level from Examples folder to reach project root.
    # base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # # 2. Build the complete path to the simulation data file.
    # data_file = os.path.join(base_dir, "MOSFET_impact_bgd_fixedImpact_bgd_bgd.dat")

    # # 3. Pass the complete file path to the save function.
    # save_simulation(
    #     data_file,
    #     mesher,
    #     sweep_results,
    #     voltages,
    #     currents
    # )

plt.ioff()
plt.show()