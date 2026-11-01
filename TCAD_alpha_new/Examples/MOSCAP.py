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


    class Tee:
        def __init__(self, *files):
            self.files = files

        def write(self, text):
            for file in self.files:
                file.write(text)
                file.flush()

        def flush(self):
            for file in self.files:
                file.flush()

    log_file = open("MOSCAP_LOG_test_2.txt", "w")

    sys.stdout = Tee(sys.__stdout__, log_file)



    #Define what physics you want for this run
    Enabled_Models = PhysicsConfig(
        doping_dependent_mobility =  True,
        field_dependent_mobility = False,
        
        # Recombination Models
        srh_recombination = True,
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
        bgn_KLAASSEN = True,
        bgn_SLOOTBOOM = False,
    )

    physics_engine = PhysicsEngine(Enabled_Models)



    mesher = DeviceMesher()




    # mesher.add_x_region(start=0.0, end=1.0, h1=0.01, ratio=1.0)
    mesher.add_x_region(start=0.0, end=1.0, h1=0.005, method='erfc', center=0.1, h_max=0.01, encroach=5.0)

    mesher.add_y_region(start=0.0, end=1.0, h1=0.1, ratio=1.0) 

    # =========================================================
    # 2. Add Material Regions
    # =========================================================
    # The entire device is a single Silicon block
    mesher.add_device_region(name="Oxide", x_min=0.0, x_max=0.1, y_min=0.0, y_max=1.0, color="lightcoral")
    mesher.add_device_region(name="Silicon", x_min=0.1, x_max=1.0, y_min=0.0, y_max=1.0, color="lightcoral")

    # =========================================================
    # 3. Add Doping Profile
    # =========================================================
    # Emitter: N+ heavily doped
    mesher.add_doping_region(doping_type = 'P', conc = 1e16, profile='UNIFORM', x_min=0.1, x_max=1.0, y_min=0.0, y_max=1.0)

    # =========================================================
    # 4. Add Contacts (NO BASE CONTACT)
    # =========================================================
    # Emitter contact at the left
    mesher.add_contact("Gate", x_min=0, x_max=0, y_min=0.0, y_max=1.0, type='ohmic')
    # Collector contact at the right
    mesher.add_contact("Base",x_min=1, x_max=1, y_min=0.0, y_max=1.0, type='ohmic')

    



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
    sweeper = DCSweep(adapter=adapter, solving_method='Gummel', physics_engine = physics_engine)


    Gate_bias = sweeper.run_sweep(
        contact_name="Gate",
        v_start=0,    # Accumulation regime for P-type substrate.
        v_stop=3,      # Strong inversion regime.
        num_steps=30,     # Increase the number of steps for smoother convergence.
        max_steps = 100,
        cutback_config = True,
        cutback_ratio = 2, 
        max_cutback = 4,
        guess_strategy = 'ZERO_ORDER',
        solving_variable = 'logarithmic',
        ext_initial_guess = None
    )


    # 3. Extract the final solver to plot the Heatmaps and spatial distribution
    final_state_Gate_bias = Gate_bias[-1]['state_data']

    # 2. Extract I-V Data for plotting
    voltages, currents = sweeper.extract_iv_data(Gate_bias, 'Gate')
    
    sweep_results = Gate_bias


    # 5. Calculate final spatial currents for heatmap plotting
    pp = PostProcessor()
    final_current_data = pp.calculate_currents(final_state_Gate_bias)

    # 6. Save the simulation data for future use
    # 1. Determine the project root directory.
    # Go up one directory level from Examples folder to reach project root.
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 2. Build the complete path to the simulation data file.
    data_file = os.path.join(base_dir, "MOSCAP_simulation.dat")

    # 3. Pass the complete file path to the save function.
    save_simulation(
        data_file,
        mesher,
        sweep_results,
        voltages,
        currents
    )

    log_file.close()

plt.ioff()
plt.show()