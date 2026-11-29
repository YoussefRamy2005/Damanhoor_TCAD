# import os
# import sys
# import pandas as pd
# # Add parent directory to path so imports work when running from Examples folder
# sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# from Mesh.Property_Assigner import PropertyAssigner
# from Mesh.mesher import DeviceMesher
# import matplotlib.pyplot as plt

# from DC_Suite.DC_Sweep import DCSweep
# from solver.tcad_adapter import TCADDataAdapter
# from solver.Post_Processor import PostProcessor

# from Physics.models_config import PhysicsConfig
# from Physics.physics_engine import PhysicsEngine
# import numpy as np
# from Physics import constants
# from Mesh.Verifying_results import (verify_mesh_results, verify_payload_results)
# from Mesh.Interface_handling import InterfaceHandler
# from Plot.save_data import save_simulation

# plt.ion()
# if __name__ == "__main__":


#     #Define what physics you want for this run
#     Enabled_Models = PhysicsConfig(
#         doping_dependent_mobility =  True,
#         field_dependent_mobility = True,
        
#         # Recombination Models
#         srh_recombination = True,
#         con_srh_recombination = True,
#         auger_recombination = False,
#         direct_recombination = False,
#         surface_recombination = False,

#         # # Generation Models
#         # linear_impact_ionization = False,
        
#         # Bandgap Temperature Dependence
#         Eg_universal_model_temperature_dependence = True, 
#         Eg_Passler_model_temperature_dependence = False, 

#         # Density of States Temperature Dependence
#         DOS_temperature_dependence = True,
        
#         # Bandgap Narrowing Models
#         bgn_KLAASSEN = True,
#         bgn_SLOOTBOOM = False,
#     )

#     physics_engine = PhysicsEngine(Enabled_Models)



#     mesher = DeviceMesher()



#     # =========================================================
#     # 1. Spatial Grid
#     # =========================================================
#     # mesher.add_x_region(start=0.0, end=5.0, h1=0.01, ratio=1.0)
#     # mesher.add_x_region(start=0.0, end=5.0, h1=0.01, ratio=1.0)
    
#     # # Negative Y region for the Oxide, positive Y for Silicon
#     # mesher.add_y_region(start=-0.01, end=0.0, h1=0.001, ratio=1.0) # Ultra-fine oxide mesh
#     # mesher.add_y_region(start=0.0, end=1.5, h1=0.01, ratio=1.3)    # Substrate
#     # # mesher.add_y_region(start=0.0, end=1.5, h1=0.005, ratio=1.0, method='erfc', center=0, h_max=0.5, encroach=3.0)
#     # 1. Source region: Pulls the mesh towards the junction at x = 1.0
#     mesher.add_x_region(start=0.0, end=1.0, h1=0.005, method='erfc', center=1.0, h_max=0.1, encroach=2.0)
    
#     # 2. Channel (Left Half): Pulls the mesh towards the junction at x = 1.0
#     mesher.add_x_region(start=1.0, end=2.5, h1=0.005, method='erfc', center=1.0, h_max=0.1, encroach=2.0)
    
#     # 3. Channel (Right Half): Pulls the mesh towards the junction at x = 4.0
#     mesher.add_x_region(start=2.5, end=4.0, h1=0.005, method='erfc', center=4.0, h_max=0.1, encroach=2.0)
    
#     # 4. Drain region: Pulls the mesh towards the junction at x = 4.0
#     mesher.add_x_region(start=4.0, end=5.0, h1=0.005, method='erfc', center=4.0, h_max=0.1, encroach=2.0)
    
#     # --- Y-Axis Meshing ---
#     # Negative Y region for the Oxide (Ultra-fine uniform mesh is usually sufficient here)
#     mesher.add_y_region(start=-0.05, end=0.0, h1=0.001, ratio=1.0) 
    
#     # Silicon Substrate: Dense at the Oxide-Silicon interface (center=0.0)
#     # h1 is extremely small (0.001) to resolve the quantum/inversion layer, relaxing to h_max=0.2 in deep bulk.
#     mesher.add_y_region(start=0.0, end=1.5, h1=0.001, method='erfc', center=0.0, h_max=0.2, encroach=3.0)

#     # =========================================================
#     # 2. Add Material Regions
#     # =========================================================
#     # Oxide layer isolates the gate from the channel
#     mesher.add_device_region(name="Oxide", x_min=1.0, x_max=4.0, y_min=-0.05, y_max=0.0, color="lightblue")
#     # Bulk silicon
#     mesher.add_device_region(name="Silicon", x_min=0.0, x_max=5.0, y_min=0.0, y_max=1.5, color="lightcoral")

#     # =========================================================
#     # 3. Add Doping Profiles (N-Channel)
#     # =========================================================
#     # P-Type Substrate (Body)
#     mesher.add_doping_region(doping_type = 'P', conc = 1e15, profile='UNIFORM', x_min=0.0, x_max=5.0, y_min=0.0, y_max=1.5)
    
#     # Source: N+ heavily doped, top-left surface
#     mesher.add_doping_region(doping_type = 'N', conc = 1e19, profile='UNIFORM', x_min=0.0, x_max=1.0, y_min=0.0, y_max=0.2)
    
#     # Drain: N+ heavily doped, top-right surface
#     mesher.add_doping_region(doping_type = 'N', conc = 1e19, profile='UNIFORM', x_min=4.0, x_max=5.0, y_min=0.0, y_max=0.2)

#     # =========================================================
#     # 4. Add Contacts (4-Terminal Device)
#     # =========================================================
#     mesher.add_contact("Source", x_min=0.0, x_max=1.0, y_min=0.0, y_max=0.0, type='ohmic')
#     mesher.add_contact("Drain", x_min=4.0, x_max=5.0, y_min=0.0, y_max=0.0, type='ohmic')
#     mesher.add_contact("Gate", x_min=1.0, x_max=4.0, y_min=-0.05, y_max=-0.05, type='ohmic')
#     mesher.add_contact("Bulk", x_min=0.0, x_max=5.0, y_min=1.5, y_max=1.5, type='ohmic')
    



      



#      # =========================================================
#     # 5. Generate Mesh Data
#     # =========================================================
#     mesher.generate_nodes()
#     mesher.generate_elements()
#     mesher.generate_edges()

#     assigner = PropertyAssigner(mesh=mesher, physics_engine=physics_engine)
#     assigner.assign_properties()
#     print("--- Processing Interfaces & Effective Properties ---")
#     interface_handler = InterfaceHandler(mesh=mesher)
#     interface_handler.process_interfaces()





#     adapter = TCADDataAdapter(mesher_obj=mesher)

#     # Instantiate the Sweep class and pass the Adapter and solver class (make sure DCSweep is imported above)
#     sweeper = DCSweep(adapter=adapter, solving_method='newton', physics_engine = physics_engine)


#     Gate_bias = sweeper.run_sweep(
#         contact_name="Gate",
#         v_start=0,    # Accumulation regime for P-type substrate.
#         v_stop=2,      # Strong inversion regime.
#         num_steps=20,     # Increase the number of steps for smoother convergence.
#         max_steps = 201,
#         cutback_config = True,
#         cutback_ratio = 2, 
#         max_cutback = 4,
#         guess_strategy = 'ZERO_ORDER',
#         solving_variable = 'quasi_fermi',
#         ext_initial_guess = None
#     )


#     # 3. Extract the final solver to plot the Heatmaps and spatial distribution
#     final_state_gate_bias = Gate_bias[-1]['state_data']


#     Drain_bias = sweeper.run_sweep(
#         contact_name="drain",
#         v_start=0,    # Accumulation regime for P-type substrate.
#         v_stop=4,      # Strong inversion regime.
#         num_steps=60,     # Increase the number of steps for smoother convergence.
#         max_steps = 201,
#         cutback_config = True,
#         cutback_ratio = 2, 
#         max_cutback = 8,
#         guess_strategy = 'ZERO_ORDER',
#         solving_variable = 'quasi_fermi',
#         ext_initial_guess = final_state_gate_bias
#     )

#     # 2. Extract I-V Data for plotting
#     voltages, currents = sweeper.extract_iv_data(Drain_bias, 'Drain')
#     # 1. Get the exact directory where MOSFET.py is located
#     script_dir = os.path.dirname(os.path.abspath(__file__))

#     # 2. Build the absolute path to the Simulation_results folder and ensure it exists
#     results_dir = os.path.join(script_dir, "Simulation_results")
#     os.makedirs(results_dir, exist_ok=True)

#     # 3. Save the CSV using the absolute path
#     csv_path = os.path.join(results_dir, "MOSFET_vsat_silvaco_precise_fvm_carriers_regeneration.csv")
#     pd.DataFrame({'Drain Voltage': voltages, 'Drain Current': currents}).to_csv(csv_path, index=False)
#     # 3. Extract the final solver to plot the Heatmaps and spatial distribution
#     final_state_drain_bias = Drain_bias[-1]['state_data']
    

#     sweep_results = Drain_bias



#     # 5. Calculate final spatial currents for heatmap plotting
#     pp = PostProcessor()
#     final_current_data = pp.calculate_currents(final_state_drain_bias)

#     # 6. Save the simulation data for future use
#     # 1. Determine the project root directory.

#     # Go up one directory level from Examples folder to reach project root.
#     base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#     # Go up one directory level from Examples folder to reach project root.

#     # 2. Build the complete path to the simulation data file.
#     data_file = os.path.join(base_dir, "baraa_tests/MOSFET_vsat_silvaco_precise_fvm_carriers_regeneration.dat")

#     # 3. Pass the complete file path to the save function.
#     save_simulation(
#         data_file,
#         mesher,
#         sweep_results,
#         voltages,
#         currents
#     )

# plt.ioff()
# plt.show()









#################################### test baraa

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
        srh_recombination = True,
        con_srh_recombination = True,
        auger_recombination = False,
        direct_recombination = False,
        surface_recombination = False,

        # # Generation Models
        # linear_impact_ionization = False,
        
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
    # mesher.add_x_region(start=0.0, end=5.0, h1=0.01, ratio=1.0)
    # mesher.add_x_region(start=0.0, end=5.0, h1=0.01, ratio=1.0)
    
    # # Negative Y region for the Oxide, positive Y for Silicon
    # mesher.add_y_region(start=-0.01, end=0.0, h1=0.001, ratio=1.0) # Ultra-fine oxide mesh
    # mesher.add_y_region(start=0.0, end=1.5, h1=0.01, ratio=1.3)    # Substrate
    # # mesher.add_y_region(start=0.0, end=1.5, h1=0.005, ratio=1.0, method='erfc', center=0, h_max=0.5, encroach=3.0)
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
    # h1 is extremely small (0.001) to resolve the quantum/inversion layer, relaxing to h_max=0.2 in deep bulk.
    mesher.add_y_region(start=0.0, end=1.5, h1=0.001, method='erfc', center=0.0, h_max=0.2, encroach=3.0)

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

    # Instantiate the Sweep class and pass the Adapter and solver class (make sure DCSweep is imported above)
    sweeper = DCSweep(adapter=adapter, solving_method='gummel_newton', physics_engine = physics_engine)
    sweeper = DCSweep(adapter=adapter, solving_method='gummel_newton', physics_engine = physics_engine)


    # Gate_bias = sweeper.run_sweep(
    #     contact_name="Gate",
    #     v_start=0,    # Accumulation regime for P-type substrate.
    #     v_stop=2,      # Strong inversion regime.
    #     num_steps=20,     # Increase the number of steps for smoother convergence.
    #     max_steps = 201,
    #     cutback_config = True,
    #     cutback_ratio = 2, 
    #     max_cutback = 4,
    #     guess_strategy = 'ZERO_ORDER',
    #     solving_variable = 'quasi_fermi',
    #     ext_initial_guess = None
    # )


    # # 3. Extract the final solver to plot the Heatmaps and spatial distribution
    # final_state_gate_bias = Gate_bias[-1]['state_data']


    # Drain_bias = sweeper.run_sweep(
    #     contact_name="drain",
    #     v_start=0,    # Accumulation regime for P-type substrate.
    #     v_stop=4,      # Strong inversion regime.
    #     num_steps=60,     # Increase the number of steps for smoother convergence.
    #     max_steps = 201,
    #     cutback_config = True,
    #     cutback_ratio = 2, 
    #     max_cutback = 8,
    #     guess_strategy = 'ZERO_ORDER',
    #     solving_variable = 'quasi_fermi',
    #     ext_initial_guess = final_state_gate_bias
    # )

    # # 2. Extract I-V Data for plotting
    # voltages, currents = sweeper.extract_iv_data(Drain_bias, 'Drain')
    # # 1. Get the exact directory where MOSFET.py is located
    # script_dir = os.path.dirname(os.path.abspath(__file__))

    # # 2. Build the absolute path to the Simulation_results folder and ensure it exists
    # results_dir = os.path.join(script_dir, "Simulation_results")
    # os.makedirs(results_dir, exist_ok=True)

    # # 3. Save the CSV using the absolute path
    # csv_path = os.path.join(results_dir, "MOSFET_basetest_fvm_trial_1_ID_VDS.csv")
    # pd.DataFrame({'Drain Voltage': voltages, 'Drain Current': currents}).to_csv(csv_path, index=False)
    # # 3. Extract the final solver to plot the Heatmaps and spatial distribution
    # final_state_drain_bias = Drain_bias[-1]['state_data']
    

    # sweep_results = Drain_bias



    # # 5. Calculate final spatial currents for heatmap plotting
    # pp = PostProcessor()
    # final_current_data = pp.calculate_currents(final_state_drain_bias)








    Drain_bias = sweeper.run_sweep(
        contact_name="drain",
        v_start=0,    # Accumulation regime for P-type substrate.
        v_stop=0.4,      # Strong inversion regime.
        num_steps=8,     # Increase the number of steps for smoother convergence.
        max_steps = 201,
        cutback_config = True,
        cutback_ratio = 2, 
        max_cutback = 8,
        max_cutback = 8,
        guess_strategy = 'ZERO_ORDER',
        solving_variable = 'quasi_fermi',
        ext_initial_guess = None
    )

    
    # 3. Extract the final solver to plot the Heatmaps and spatial distribution
    final_state_drain_bias = Drain_bias[-1]['state_data']

    Gate_bias = sweeper.run_sweep(
        contact_name="gate",
        v_start=0,    # Accumulation regime for P-type substrate.
        v_stop=4,      # Strong inversion regime.
        num_steps=60,     # Increase the number of steps for smoother convergence.
        max_steps = 201,
        cutback_config = True,
        cutback_ratio = 2, 
        max_cutback = 4,
        guess_strategy = 'ZERO_ORDER',
        solving_variable = 'quasi_fermi',
        ext_initial_guess = final_state_drain_bias
        ext_initial_guess = final_state_drain_bias
    )


    # 3. Extract the final solver to plot the Heatmaps and spatial distribution
    


    # 2. Extract I-V Data for plotting
    voltages, currents = sweeper.extract_iv_data(Gate_bias, 'Drain')
    voltages, currents = sweeper.extract_iv_data(Gate_bias, 'Drain')
    # 1. Get the exact directory where MOSFET.py is located
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # 2. Build the absolute path to the Simulation_results folder and ensure it exists
    results_dir = os.path.join(script_dir, "Simulation_results")
    os.makedirs(results_dir, exist_ok=True)

    # 3. Save the CSV using the absolute path
    csv_path = os.path.join(results_dir, "MOSFET_basetest_fvm_trial_1_ID_VGS.csv")
    pd.DataFrame({'Gate Voltage': voltages, 'Drain Current': currents}).to_csv(csv_path, index=False)
    # 3. Extract the final solver to plot the Heatmaps and spatial distribution
    final_state_gate_bias = Gate_bias[-1]['state_data']
    

    sweep_results = Gate_bias



    # 5. Calculate final spatial currents for heatmap plotting
    pp = PostProcessor()
    final_current_data = pp.calculate_currents(final_state_gate_bias)

    # 6. Save the simulation data for future use
    # 1. Determine the project root directory.

    # Go up one directory level from Examples folder to reach project root.
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Go up one directory level from Examples folder to reach project root.

    # 2. Build the complete path to the simulation data file.
    data_file = os.path.join(base_dir, "baraa_tests/MOSFET_basetest_carrier_fvm.dat")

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