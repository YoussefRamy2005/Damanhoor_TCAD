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


    all_iv_dfs = []
    for L in [0.7,1.5,7]:  # Sweep over channel lengths (in microns)
        print(f"Running simulation for channel length: {L} um")

        mesher = DeviceMesher()







        # # =========================================================
        # # 1. Spatial Grid
        # # =========================================================
        # # mesher.add_x_region(start=0.0, end=5.0, h1=0.01, ratio=1.0)
        # # mesher.add_x_region(start=0.0, end=5.0, h1=0.01, ratio=1.0)
        
        # # # Negative Y region for the Oxide, positive Y for Silicon
        # # mesher.add_y_region(start=-0.01, end=0.0, h1=0.001, ratio=1.0) # Ultra-fine oxide mesh
        # # mesher.add_y_region(start=0.0, end=1.5, h1=0.01, ratio=1.3)    # Substrate
        # # # mesher.add_y_region(start=0.0, end=1.5, h1=0.005, ratio=1.0, method='erfc', center=0, h_max=0.5, encroach=3.0)
        # # 1. Source region: Pulls the mesh towards the junction at x = 1.0
        # mesher.add_x_region(start=0.0, end=1.0, h1=0.005, method='erfc', center=1.0, h_max=0.1, encroach=2.0)
        
        # # 2. Channel (Left Half): Pulls the mesh towards the junction at x = 1.0
        # mesher.add_x_region(start=1.0, end=2.5, h1=0.005, method='erfc', center=1.0, h_max=0.1, encroach=2.0)
        
        # # 3. Channel (Right Half): Pulls the mesh towards the junction at x = 4.0
        # mesher.add_x_region(start=2.5, end=4.0, h1=0.005, method='erfc', center=4.0, h_max=0.1, encroach=2.0)
        
        # # 4. Drain region: Pulls the mesh towards the junction at x = 4.0
        # mesher.add_x_region(start=4.0, end=5.0, h1=0.005, method='erfc', center=4.0, h_max=0.1, encroach=2.0)
        
        # # --- Y-Axis Meshing ---
        # # Negative Y region for the Oxide (Ultra-fine uniform mesh is usually sufficient here)
        # mesher.add_y_region(start=-0.05, end=0.0, h1=0.001, ratio=1.0) 
        
        # # Silicon Substrate: Dense at the Oxide-Silicon interface (center=0.0)
        # # h1 is extremely small (0.001) to resolve the quantum/inversion layer, relaxing to h_max=0.2 in deep bulk.
        # mesher.add_y_region(start=0.0, end=1.5, h1=0.001, method='erfc', center=0.0, h_max=0.2, encroach=3.0)

        # # =========================================================
        # # 2. Add Material Regions
        # # =========================================================
        # # Oxide layer isolates the gate from the channel
        # mesher.add_device_region(name="Oxide", x_min=1.0, x_max=4.0, y_min=-0.05, y_max=0.0, color="lightblue")
        # # Bulk silicon
        # mesher.add_device_region(name="Silicon", x_min=0.0, x_max=5.0, y_min=0.0, y_max=1.5, color="lightcoral")

        # # =========================================================
        # # 3. Add Doping Profiles (N-Channel)
        # # =========================================================
        # # P-Type Substrate (Body)
        # mesher.add_doping_region(doping_type = 'P', conc = 1e15, profile='UNIFORM', x_min=0.0, x_max=5.0, y_min=0.0, y_max=1.5)
        
        # # Source: N+ heavily doped, top-left surface
        # mesher.add_doping_region(doping_type = 'N', conc = 1e19, profile='UNIFORM', x_min=0.0, x_max=1.0, y_min=0.0, y_max=0.2)
        
        # # Drain: N+ heavily doped, top-right surface
        # mesher.add_doping_region(doping_type = 'N', conc = 1e19, profile='UNIFORM', x_min=4.0, x_max=5.0, y_min=0.0, y_max=0.2)

        # # =========================================================
        # # 4. Add Contacts (4-Terminal Device)
        # # =========================================================
        # mesher.add_contact("Source", x_min=0.0, x_max=1.0, y_min=0.0, y_max=0.0, type='ohmic')
        # mesher.add_contact("Drain", x_min=4.0, x_max=5.0, y_min=0.0, y_max=0.0, type='ohmic')
        # mesher.add_contact("Gate", x_min=1.0, x_max=4.0, y_min=-0.05, y_max=-0.05, type='ohmic')
        # mesher.add_contact("Bulk", x_min=0.0, x_max=5.0, y_min=1.5, y_max=1.5, type='ohmic')







        # =========================================================
        # 1. Spatial Grid (L = 10 um, Tox = 250 A = 0.025 um)
        # =========================================================
        # 1. Source region (0.0 to 1.0 um): Pulls mesh towards junction at x = 1.0
        mesher.add_x_region(start=0.0, end=1.0, h1=0.005, method='erfc', center=1.0, h_max=0.1, encroach=2.0)

        # 2. Channel Left Half (1.0 to 6.0 um): Pulls mesh towards junction at x = 1.0
        mesher.add_x_region(start=1.0, end=L/2 + 1.0, h1=0.005, method='erfc', center=1.0, h_max=0.1, encroach=2.0)

        # 3. Channel Right Half (6.0 to 11.0 um): Pulls mesh towards junction at x = 11.0
        mesher.add_x_region(start=L/2 + 1.0, end=L+1.0, h1=0.005, method='erfc', center=L+1.0, h_max=0.1, encroach=2.0)

        # 4. Drain region (11.0 to 12.0 um): Pulls mesh towards junction at x = 11.0
        mesher.add_x_region(start=L+1.0, end=L+2.0, h1=0.005, method='erfc', center=L+1.0, h_max=0.1, encroach=2.0)

        # --- Y-Axis Meshing ---
        # Oxide layer: Tox = 250 A = 0.025 um
        mesher.add_y_region(start=-0.025, end=0.0, h1=0.001, ratio=1.0)

        # Silicon Substrate: Dense at the Oxide-Silicon interface (center=0.0)
        mesher.add_y_region(start=0.0, end=1.5, h1=0.001, method='erfc', center=0.0, h_max=0.2, encroach=3.0)

        # =========================================================
        # 2. Add Material Regions
        # =========================================================
        # Oxide layer isolates the gate from the 10 um channel
        mesher.add_device_region(name="Oxide", x_min=1.0, x_max=L+1.0, y_min=-0.025, y_max=0.0, color="lightblue")
        # Bulk silicon
        mesher.add_device_region(name="Silicon", x_min=0.0, x_max=L+2.0, y_min=0.0, y_max=1.5, color="lightcoral")

        # =========================================================
        # 3. Add Doping Profiles (N-Channel: Na = 1e16, Nd = 1e21)
        # =========================================================
        # P-Type Substrate (Body)
        mesher.add_doping_region(doping_type='P', conc=1e16, profile='UNIFORM', x_min=0.0, x_max=L+2.0, y_min=0.0, y_max=1.5)

        # Source: N+ heavily doped, top-left surface
        mesher.add_doping_region(doping_type='N', conc=1e22, profile='UNIFORM', x_min=0.0, x_max=1.0, y_min=0.0, y_max=0.2)

        # Drain: N+ heavily doped, top-right surface
        mesher.add_doping_region(doping_type='N', conc=1e22, profile='UNIFORM', x_min=L+1.0, x_max=L+2.0, y_min=0.0, y_max=0.2)

        # =========================================================
        # 4. Add Contacts (4-Terminal Device)
        # =========================================================
        mesher.add_contact("Source", x_min=0.0, x_max=1.0, y_min=0.0, y_max=0.0, type='ohmic')
        mesher.add_contact("Drain", x_min=L+1.0, x_max=L+2.0, y_min=0.0, y_max=0.0, type='ohmic')
        mesher.add_contact("Gate", x_min=1.0, x_max=L+1.0, y_min=-0.025, y_max=-0.025, type='ohmic')
        mesher.add_contact("Bulk", x_min=0.0, x_max=L+2.0, y_min=1.5, y_max=1.5, type='ohmic')
        



        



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

        index = -1
        V_last = 0
        final_state_drain_bias = []
        for VD in [0.5,1,2]:
            index += 1
            Drain_bias = sweeper.run_sweep(
                contact_name="drain",
                v_start=V_last,    # Accumulation regime for P-type substrate.
                v_stop=VD,      # Strong inversion regime.
                num_steps=10,     # Increase the number of steps for smoother convergence.
                max_steps = 201,
                cutback_config = True,
                cutback_ratio = 2, 
                max_cutback = 8,
                guess_strategy = 'ZERO_ORDER',
                solving_variable = 'quasi_fermi',
                ext_initial_guess = final_state_drain_bias[-1] if index > 0 else None
            )

            V_last = VD  # Update V_last for the next iteration
            # 3. Extract the final solver to plot the Heatmaps and spatial distribution
            final_state_drain_bias.append(Drain_bias[-1]['state_data'])


        # Gate_bias_1 = sweeper.run_sweep(
        #     contact_name="gate",
        #     v_start=0,    # Accumulation regime for P-type substrate.
        #     v_stop=-2,      # Strong inversion regime.
        #     num_steps=30,     # Increase the number of steps for smoother convergence.
        #     max_steps = 201,
        #     cutback_config = True,
        #     cutback_ratio = 2, 
        #     max_cutback = 4,
        #     guess_strategy = 'ZERO_ORDER',
        #     solving_variable = 'quasi_fermi',
        #     ext_initial_guess = final_state_drain_bias[-1]
        # )

        # final_state_gate_bias_1 = Gate_bias_1[-1]['state_data']




        index = 0
        for VD in [0.5,1,2]:

            sweeper.adapter.contacts['DRAIN']['voltage'] = VD

            Gate_bias = sweeper.run_sweep(
                contact_name="gate",
                v_start=-1,    # Accumulation regime for P-type substrate.
                v_stop=1,      # Strong inversion regime.
                num_steps=20,     # Increase the number of steps for smoother convergence.
                max_steps = 201,
                cutback_config = True,
                cutback_ratio = 2, 
                max_cutback = 4,
                guess_strategy = 'ZERO_ORDER',
                solving_variable = 'quasi_fermi',
                ext_initial_guess = final_state_drain_bias[index]
                # ext_initial_guess = final_state_gate_bias_1
            )

            index += 1


            # 3. Extract the final solver to plot the Heatmaps and spatial distribution
            voltages, currents = sweeper.extract_iv_data(Gate_bias, 'Drain')

            all_iv_dfs.append(pd.DataFrame({
                'Channel Length (um)': L,
                'Drain Voltage': VD,
                'Gate Voltage': voltages,
                'Drain Current': currents
            }))

            # final_state_drain_bias = Drain_bias[-1]['state_data']
            # sweep_results = Drain_bias


            # # 2. Extract I-V Data for plotting
            # voltages, currents = sweeper.extract_iv_data(Drain_bias, 'Drain')
            # # 1. Get the exact directory where MOSFET.py is located
            # script_dir = os.path.dirname(os.path.abspath(__file__))

            # # 2. Build the absolute path to the Simulation_results folder and ensure it exists
            # results_dir = os.path.join(script_dir, "Simulation_results")
            # os.makedirs(results_dir, exist_ok=True)

            # # 3. Save the CSV using the absolute path
            # csv_path = os.path.join(results_dir, f"MOSFET_basetest_ID_VDS_latest_VG={VG}.csv")
            # pd.DataFrame({'Gate Voltage': voltages, 'Drain Current': currents}).to_csv(csv_path, index=False)
            # # 3. Extract the final solver to plot the Heatmaps and spatial distribution
            # final_state_drain_bias = Drain_bias[-1]['state_data']
            

            # sweep_results = Drain_bias


    # 3. Combine all sweeps into one CSV
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "Simulation_results")
    os.makedirs(results_dir, exist_ok=True)

    combined_df = pd.concat(all_iv_dfs, ignore_index=True)
    csv_path = os.path.join(results_dir, "MOSFET_basetest_ID_VDS_VG2_Length_sweep_Native_Device.csv")
    combined_df.to_csv(csv_path, index=False)



    # # 5. Calculate final spatial currents for heatmap plotting
    # pp = PostProcessor()
    # final_current_data = pp.calculate_currents(final_state_drain_bias)

    # # 6. Save the simulation data for future use
    # # 1. Determine the project root directory.

    # # Go up one directory level from Examples folder to reach project root.
    # base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # # Go up one directory level from Examples folder to reach project root.

    # # 2. Build the complete path to the simulation data file.
    # data_file = os.path.join(base_dir, "baraa_tests/MOSFET_basetest_carrier_fvm.dat")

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






############################################

#Slide 5 plot 2 code:

########################################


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
#         field_dependent_mobility = False,
        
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
#         bgn_KLAASSEN = False,
#         bgn_SLOOTBOOM = False,
#     )

#     physics_engine = PhysicsEngine(Enabled_Models)


#     all_iv_dfs = []
#     for L in [0.3,0.5,0.8,2]:  # Sweep over channel lengths (in microns)
#         print(f"Running simulation for channel length: {L} um")

#         mesher = DeviceMesher()







#         # # =========================================================
#         # # 1. Spatial Grid
#         # # =========================================================
#         # # mesher.add_x_region(start=0.0, end=5.0, h1=0.01, ratio=1.0)
#         # # mesher.add_x_region(start=0.0, end=5.0, h1=0.01, ratio=1.0)
        
#         # # # Negative Y region for the Oxide, positive Y for Silicon
#         # # mesher.add_y_region(start=-0.01, end=0.0, h1=0.001, ratio=1.0) # Ultra-fine oxide mesh
#         # # mesher.add_y_region(start=0.0, end=1.5, h1=0.01, ratio=1.3)    # Substrate
#         # # # mesher.add_y_region(start=0.0, end=1.5, h1=0.005, ratio=1.0, method='erfc', center=0, h_max=0.5, encroach=3.0)
#         # # 1. Source region: Pulls the mesh towards the junction at x = 1.0
#         # mesher.add_x_region(start=0.0, end=1.0, h1=0.005, method='erfc', center=1.0, h_max=0.1, encroach=2.0)
        
#         # # 2. Channel (Left Half): Pulls the mesh towards the junction at x = 1.0
#         # mesher.add_x_region(start=1.0, end=2.5, h1=0.005, method='erfc', center=1.0, h_max=0.1, encroach=2.0)
        
#         # # 3. Channel (Right Half): Pulls the mesh towards the junction at x = 4.0
#         # mesher.add_x_region(start=2.5, end=4.0, h1=0.005, method='erfc', center=4.0, h_max=0.1, encroach=2.0)
        
#         # # 4. Drain region: Pulls the mesh towards the junction at x = 4.0
#         # mesher.add_x_region(start=4.0, end=5.0, h1=0.005, method='erfc', center=4.0, h_max=0.1, encroach=2.0)
        
#         # # --- Y-Axis Meshing ---
#         # # Negative Y region for the Oxide (Ultra-fine uniform mesh is usually sufficient here)
#         # mesher.add_y_region(start=-0.05, end=0.0, h1=0.001, ratio=1.0) 
        
#         # # Silicon Substrate: Dense at the Oxide-Silicon interface (center=0.0)
#         # # h1 is extremely small (0.001) to resolve the quantum/inversion layer, relaxing to h_max=0.2 in deep bulk.
#         # mesher.add_y_region(start=0.0, end=1.5, h1=0.001, method='erfc', center=0.0, h_max=0.2, encroach=3.0)

#         # # =========================================================
#         # # 2. Add Material Regions
#         # # =========================================================
#         # # Oxide layer isolates the gate from the channel
#         # mesher.add_device_region(name="Oxide", x_min=1.0, x_max=4.0, y_min=-0.05, y_max=0.0, color="lightblue")
#         # # Bulk silicon
#         # mesher.add_device_region(name="Silicon", x_min=0.0, x_max=5.0, y_min=0.0, y_max=1.5, color="lightcoral")

#         # # =========================================================
#         # # 3. Add Doping Profiles (N-Channel)
#         # # =========================================================
#         # # P-Type Substrate (Body)
#         # mesher.add_doping_region(doping_type = 'P', conc = 1e15, profile='UNIFORM', x_min=0.0, x_max=5.0, y_min=0.0, y_max=1.5)
        
#         # # Source: N+ heavily doped, top-left surface
#         # mesher.add_doping_region(doping_type = 'N', conc = 1e19, profile='UNIFORM', x_min=0.0, x_max=1.0, y_min=0.0, y_max=0.2)
        
#         # # Drain: N+ heavily doped, top-right surface
#         # mesher.add_doping_region(doping_type = 'N', conc = 1e19, profile='UNIFORM', x_min=4.0, x_max=5.0, y_min=0.0, y_max=0.2)

#         # # =========================================================
#         # # 4. Add Contacts (4-Terminal Device)
#         # # =========================================================
#         # mesher.add_contact("Source", x_min=0.0, x_max=1.0, y_min=0.0, y_max=0.0, type='ohmic')
#         # mesher.add_contact("Drain", x_min=4.0, x_max=5.0, y_min=0.0, y_max=0.0, type='ohmic')
#         # mesher.add_contact("Gate", x_min=1.0, x_max=4.0, y_min=-0.05, y_max=-0.05, type='ohmic')
#         # mesher.add_contact("Bulk", x_min=0.0, x_max=5.0, y_min=1.5, y_max=1.5, type='ohmic')







#         # =========================================================
#         # 1. Spatial Grid (L = 10 um, Tox = 250 A = 0.025 um)
#         # =========================================================
#         # 1. Source region (0.0 to 1.0 um): Pulls mesh towards junction at x = 1.0
#         mesher.add_x_region(start=0.0, end=1.0, h1=0.005, method='erfc', center=1.0, h_max=0.1, encroach=2.0)

#         # 2. Channel Left Half (1.0 to 6.0 um): Pulls mesh towards junction at x = 1.0
#         mesher.add_x_region(start=1.0, end=L/2 + 1.0, h1=L/50, method='erfc', center=1.0, h_max=L/10, encroach=2.0)

#         # 3. Channel Right Half (6.0 to 11.0 um): Pulls mesh towards junction at x = 11.0
#         mesher.add_x_region(start=L/2 + 1.0, end=L+1.0, h1=L/50, method='erfc', center=L+1.0, h_max=L/10, encroach=2.0)

#         # 4. Drain region (11.0 to 12.0 um): Pulls mesh towards junction at x = 11.0
#         mesher.add_x_region(start=L+1.0, end=L+2.0, h1=0.005, method='erfc', center=L+1.0, h_max=0.1, encroach=2.0)

#         # --- Y-Axis Meshing ---
#         # Oxide layer: Tox = 250 A = 0.025 um
#         mesher.add_y_region(start=-0.025, end=0.0, h1=0.001, ratio=1.0)

#         # Silicon Substrate: Dense at the Oxide-Silicon interface (center=0.0)
#         mesher.add_y_region(start=0.0, end=1.5, h1=0.001, method='erfc', center=0.0, h_max=0.2, encroach=3.0)

#         # =========================================================
#         # 2. Add Material Regions
#         # =========================================================
#         # Oxide layer isolates the gate from the 10 um channel
#         mesher.add_device_region(name="Oxide", x_min=1.0, x_max=L+1.0, y_min=-0.025, y_max=0.0, color="lightblue")
#         # Bulk silicon
#         mesher.add_device_region(name="Silicon", x_min=0.0, x_max=L+2.0, y_min=0.0, y_max=1.5, color="lightcoral")

#         # =========================================================
#         # 3. Add Doping Profiles (N-Channel: Na = 1e16, Nd = 1e21)
#         # =========================================================
#         # P-Type Substrate (Body)
#         mesher.add_doping_region(doping_type='P', conc=1e14, profile='UNIFORM', x_min=0.0, x_max=L+2.0, y_min=0.0, y_max=1.5)

#         # Source: N+ heavily doped, top-left surface
#         mesher.add_doping_region(doping_type='N', conc=1e21, profile='UNIFORM', x_min=0.0, x_max=1.0, y_min=0.0, y_max=0.2)

#         # Drain: N+ heavily doped, top-right surface
#         mesher.add_doping_region(doping_type='N', conc=1e21, profile='UNIFORM', x_min=L+1.0, x_max=L+2.0, y_min=0.0, y_max=0.2)

#         # =========================================================
#         # 4. Add Contacts (4-Terminal Device)
#         # =========================================================
#         mesher.add_contact("Source", x_min=0.0, x_max=1.0, y_min=0.0, y_max=0.0, type='ohmic')
#         mesher.add_contact("Drain", x_min=L+1.0, x_max=L+2.0, y_min=0.0, y_max=0.0, type='ohmic')
#         mesher.add_contact("Gate", x_min=1.0, x_max=L+1.0, y_min=-0.025, y_max=-0.025, type='ohmic')
#         mesher.add_contact("Bulk", x_min=0.0, x_max=L+2.0, y_min=1.5, y_max=1.5, type='ohmic')
        



        



#         # =========================================================
#         # 5. Generate Mesh Data
#         # =========================================================
#         mesher.generate_nodes()
#         mesher.generate_elements()
#         mesher.generate_edges()

#         assigner = PropertyAssigner(mesh=mesher, physics_engine=physics_engine)
#         assigner.assign_properties()
#         print("--- Processing Interfaces & Effective Properties ---")
#         interface_handler = InterfaceHandler(mesh=mesher)
#         interface_handler.process_interfaces()





#         adapter = TCADDataAdapter(mesher_obj=mesher)

#         # Instantiate the Sweep class and pass the Adapter and solver class (make sure DCSweep is imported above)
#         sweeper = DCSweep(adapter=adapter, solving_method='newton', physics_engine = physics_engine)

#         index = -1
#         V_last = 0
#         final_state_gate_bias = []
#         for VG in np.linspace(0.5,1,2):
#             index += 1
#             Gate_bias = sweeper.run_sweep(
#                 contact_name="gate",
#                 v_start=V_last,    # Accumulation regime for P-type substrate.
#                 v_stop=VG,      # Strong inversion regime.
#                 num_steps=20,     # Increase the number of steps for smoother convergence.
#                 max_steps = 201,
#                 cutback_config = True,
#                 cutback_ratio = 2, 
#                 max_cutback = 8,
#                 guess_strategy = 'ZERO_ORDER',
#                 solving_variable = 'quasi_fermi',
#                 ext_initial_guess = final_state_gate_bias[-1] if index > 0 else None
#             )

#             V_last = VG  # Update V_last for the next iteration
#             # 3. Extract the final solver to plot the Heatmaps and spatial distribution
#             final_state_gate_bias.append(Gate_bias[-1]['state_data'])



        
#         index = 0
#         for VG in np.linspace(0.5,1,2):

#             sweeper.adapter.contacts['GATE']['voltage'] = VG

#             Drain_bias = sweeper.run_sweep(
#                 contact_name="drain",
#                 v_start=-1,    # Accumulation regime for P-type substrate.
#                 v_stop=1,      # Strong inversion regime.
#                 num_steps=40,     # Increase the number of steps for smoother convergence.
#                 max_steps = 201,
#                 cutback_config = True,
#                 cutback_ratio = 2, 
#                 max_cutback = 4,
#                 guess_strategy = 'ZERO_ORDER',
#                 solving_variable = 'quasi_fermi',
#                 ext_initial_guess = final_state_gate_bias[index]
#             )

#             index += 1


#             # 3. Extract the final solver to plot the Heatmaps and spatial distribution
#             voltages, currents = sweeper.extract_iv_data(Drain_bias, 'Drain')

#             all_iv_dfs.append(pd.DataFrame({
#                 'Channel Length': L,
#                 'Gate Voltage': VG,
#                 'Drain Voltage': voltages,
#                 'Drain Current': currents
#             }))

#             final_state_drain_bias = Drain_bias[-1]['state_data']
#             sweep_results = Drain_bias


#             # # 2. Extract I-V Data for plotting
#             # voltages, currents = sweeper.extract_iv_data(Drain_bias, 'Drain')
#             # # 1. Get the exact directory where MOSFET.py is located
#             # script_dir = os.path.dirname(os.path.abspath(__file__))

#             # # 2. Build the absolute path to the Simulation_results folder and ensure it exists
#             # results_dir = os.path.join(script_dir, "Simulation_results")
#             # os.makedirs(results_dir, exist_ok=True)

#             # # 3. Save the CSV using the absolute path
#             # csv_path = os.path.join(results_dir, f"MOSFET_basetest_ID_VDS_latest_VG={VG}.csv")
#             # pd.DataFrame({'Gate Voltage': voltages, 'Drain Current': currents}).to_csv(csv_path, index=False)
#             # # 3. Extract the final solver to plot the Heatmaps and spatial distribution
#             # final_state_drain_bias = Drain_bias[-1]['state_data']
            

#             # sweep_results = Drain_bias


#     # 3. Combine all sweeps into one CSV
#     script_dir = os.path.dirname(os.path.abspath(__file__))
#     results_dir = os.path.join(script_dir, "Simulation_results")
#     os.makedirs(results_dir, exist_ok=True)

#     combined_df = pd.concat(all_iv_dfs, ignore_index=True)
#     csv_path = os.path.join(results_dir, "MOSFET_basetest_ID_VDS_VG2_Length_sweep_Native_Device.csv")
#     combined_df.to_csv(csv_path, index=False)



#     # 5. Calculate final spatial currents for heatmap plotting
#     pp = PostProcessor()
#     final_current_data = pp.calculate_currents(final_state_drain_bias)

#     # 6. Save the simulation data for future use
#     # 1. Determine the project root directory.

#     # Go up one directory level from Examples folder to reach project root.
#     base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#     # Go up one directory level from Examples folder to reach project root.

#     # 2. Build the complete path to the simulation data file.
#     data_file = os.path.join(base_dir, "")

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