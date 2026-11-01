import os
import sys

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
        con_srh_recombination = True,
        auger_recombination = False,
        direct_recombination = False,
        surface_recombination = False,
        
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
    # 1. Spatial Grid
    # =========================================================

    # Source
    mesher.add_x_region(
        start=0.0,
        end=1.0,
        h1=0.01,
        method='erfc',
        center=1.0,
        h_max=0.1,
        encroach=2.0
    )

    # Left half of channel
    mesher.add_x_region(
        start=1.0,
        end=2.5,
        h1=0.01,
        method='erfc',
        center=1.0,
        h_max=0.1,
        encroach=2.0
    )

    # Right half of channel
    mesher.add_x_region(
        start=2.5,
        end=4.0,
        h1=0.01,
        method='erfc',
        center=4.0,
        h_max=0.1,
        encroach=2.0
    )

    # Drain
    mesher.add_x_region(
        start=4.0,
        end=5.0,
        h1=0.01,
        method='erfc',
        center=4.0,
        h_max=0.1,
        encroach=2.0
    )


    # Oxide
    mesher.add_y_region(
        start=-0.01,
        end=0.0,
        h1=0.002,
        ratio=1.0
    )

    # Silicon
    mesher.add_y_region(
        start=0.0,
        end=1.5,
        h1=0.005,
        method='erfc',
        center=0.0,
        h_max=0.15,
        encroach=3.0
    )

    # =========================================================
    # 2. Material Regions
    # =========================================================

    # Gate oxide
    mesher.add_device_region(
        name="Oxide",
        x_min=1.0,
        x_max=4.0,
        y_min=-0.01,
        y_max=0.0,
        color="lightblue"
    )

    # Entire silicon body
    mesher.add_device_region(
        name="Silicon",
        x_min=0.0,
        x_max=5.0,
        y_min=0.0,
        y_max=1.5,
        color="lightcoral"
    )

    # =========================================================
    # 3. Doping Profiles
    # =========================================================

    # P-type body
    mesher.add_doping_region(
        doping_type='P',
        conc=1e17,
        profile='UNIFORM',
        x_min=0.0,
        x_max=5.0,
        y_min=0.0,
        y_max=1.5
    )

    # N+ Source
    mesher.add_doping_region(
        doping_type='N',
        conc=1e19,
        profile='UNIFORM',
        x_min=0.0,
        x_max=1.0,
        y_min=0.0,
        y_max=0.2
    )

    # N+ Drain
    mesher.add_doping_region(
        doping_type='N',
        conc=1e19,
        profile='UNIFORM',
        x_min=4.0,
        x_max=5.0,
        y_min=0.0,
        y_max=0.2
    )

    # =========================================================
    # 4. Contacts
    # =========================================================

    mesher.add_contact(
        "Source",
        x_min=0.0,
        x_max=1.0,
        y_min=0.0,
        y_max=0.0,
        type='ohmic'
    )

    mesher.add_contact(
        "Drain",
        x_min=4.0,
        x_max=5.0,
        y_min=0.0,
        y_max=0.0,
        type='ohmic'
    )

    mesher.add_contact(
        "Gate",
        x_min=1.0,
        x_max=4.0,
        y_min=-0.01,
        y_max=-0.01,
        type='schottky'
    )

    mesher.add_contact(
        "Bulk",
        x_min=0.0,
        x_max=5.0,
        y_min=1.5,
        y_max=1.5,
        type='ohmic'
    )
    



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
    sweeper = DCSweep(adapter=adapter, solving_method='GUMMEL_NEWTON', physics_engine = physics_engine)


    Gate_bias = sweeper.run_sweep(
        contact_name="Gate",
        v_start=0.0,
        v_stop=2.5,
        num_steps=10,
        max_steps=201,
        cutback_config=True,
        cutback_ratio=2,
        max_cutback=4,
        guess_strategy='ZERO_ORDER',
        solving_variable='quasi_fermi',
        ext_initial_guess=None
    )


    # 3. Extract the final solver to plot the Heatmaps and spatial distribution
    final_state_gate_bias = Gate_bias[-1]['state_data']


    Drain_bias = sweeper.run_sweep(
        contact_name="Drain",
        v_start=0.0,
        v_stop=2.0,
        num_steps=20,
        max_steps=201,
        cutback_config=True,
        cutback_ratio=2,
        max_cutback=4,
        guess_strategy='ZERO_ORDER',
        solving_variable='quasi_fermi',
        ext_initial_guess=final_state_gate_bias
    )

    # 2. Extract I-V Data for plotting
    voltages, currents = sweeper.extract_iv_data(Drain_bias, 'Drain')

    _, source_currents = sweeper.extract_iv_data(
        Drain_bias,
        "Source"
    )

    _, bulk_currents = sweeper.extract_iv_data(
        Drain_bias,
        "Bulk"
    )

    _, gate_currents = sweeper.extract_iv_data(
        Drain_bias,
        "Gate"
    )
    print("\n===== FINAL CURRENT CHECK =====")

    print(
        "Drain current:",
        currents[-1]
    )

    print(
        "Source current:",
        source_currents[-1]
    )

    print(
        "Bulk current:",
        bulk_currents[-1]
    )

    print(
        "Gate current:",
        gate_currents[-1]
    )

    print(
        "Current conservation:",
        currents[-1]
        + source_currents[-1]
        + bulk_currents[-1]
        + gate_currents[-1]
    )
    # 3. Extract the final solver to plot the Heatmaps and spatial distribution
    final_state_drain_bias = Drain_bias[-1]['state_data']
    

    sweep_results = Drain_bias



    # 5. Calculate final spatial currents for heatmap plotting
    pp = PostProcessor()
    final_current_data = pp.calculate_currents(final_state_drain_bias)

    # 6. Save the simulation data for future use
    # 1. Determine the project root directory.
    # Go up one directory level from Examples folder to reach project root.
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 2. Build the complete path to the simulation data file.
    data_file = os.path.join(base_dir, "MOSFET_simulation.dat")

    # 3. Pass the complete file path to the save function.
    save_simulation(
        data_file,
        mesher,
        sweep_results,
        voltages,
        currents
    )

plt.ioff()
plt.show()