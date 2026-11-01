import os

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
    # Make sure to import the remaining classes such as TCADDataAdapter,
    # DCSweep, and FDM_2D_Solver.



#     #Define what physics you want for this run
#     Enabled_Models = PhysicsConfig(
#         doping_dependent_mobility =  True,
#         field_dependent_mobility = False,
        
#         # Recombination Models
#         srh_recombination = False,
#         con_srh_recombination = True,
#         auger_recombination = False,
#         direct_recombination = False,
#         surface_recombination = False,
        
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
#     # 1. Define Grid (Mesh Density)
#     # =========================================================
#     # X-direction (Width): No significant variation is expected horizontally,
#     # so a relatively coarse grid is sufficient.
#     # mesher.add_x_region(start=0.0, end=0.1, h1=0.005, ratio=1.0, method='ratio')
#     mesher.add_x_region(start=0.0, end= 0.1, h1=0.005, ratio=1.0, method='ratio')
#     mesher.add_x_region(start=0.1, end= 1, h1=0.01, ratio=1.0, method='ratio')
#     # Y-direction (Depth): Extremely important for MOSCAP simulation.
#     # Layer 1: Oxide (Thickness = 0.05 um) - Good resolution is required.
#     mesher.add_y_region(start=0.0, end=1, h1=0.25, ratio=1.0, method='ratio')


#     # =========================================================
#     # 2. Add Material Regions
#     # =========================================================
#     # Top layer: Oxide (SiO2)
#     mesher.add_device_region(
#         name="Oxide",
#         x_min=0.0,
#         x_max=0.1,
#         y_min=0.0,
#         y_max=1.0,
#         color="lightgrey"
#     )

#     # Bottom layer: Silicon substrate
#     mesher.add_device_region(
#         name="Silicon",
#         x_min=0.1,
#         x_max=1.0,
#         y_min=0.0,
#         y_max=1.0,
#         color="lightcoral"
#     )

#     # =========================================================
#     # 3. Add Doping Profiles (The PN Junction)
#     # =========================================================
#     # Uniform P-type doping in the Silicon substrate (PMOS-like capacitor).
#     # mesher.add_doping_region(
#     #     'N',
#     #     1e15,
#     #     x_min=0.0,
#     #     x_max=5.0,
#     #     y_min=0.0,
#     #     y_max=3.0,
#     # )
#     # mesher.add_doping_region(
#     #     'P',
#     #     1e15,
#     #     x_min=5.0,
#     #     x_max=10.0,
#     #     y_min=0.0,
#     #     y_max=3.0,
#     # )   
   
#     mesher.add_doping_region(
#         'P',
#         1e16,
#         x_min=0.1,
#         x_max=1.0,
#         y_min=0.0,
#         y_max=1.0,
#     )


#     # =========================================================
#     # 4. Add Contacts (Boundary Conditions)
#     # =========================================================
#     # Gate contact: On top of the oxide (y=0).
#     # The contact type depends on the solver implementation and may be
#     # interpreted as 'gate' or 'schottky'.
#     mesher.add_contact(
#         "Gate",
#         location="Left",
#         start_pos=0.0,
#         end_pos=1.0,
#         type='schottky'
#     )

#     mesher.set_contact_voltage("Gate", voltage=0.0)

#     # Bulk/Body contact: At the bottom of the Silicon (y=1.0).
#     mesher.add_contact(
#         "Bulk",
#         location="Right",
#         start_pos=0.0,
#         end_pos=1.0,
#         type='ohmic'
#     )
#         # Ground the substrate.
#     mesher.set_contact_voltage("Bulk", voltage=0.0)

#     # mesher.add_contact(
#     #     "Base",
#     #     location="Bottom",
#     #     start_pos=2.0,
#     #     end_pos=3.0,
#     #     type='ohmic'
#     # )
#     #mesher.set_contact_voltage("Base", voltage=0.0)



#     # =========================================================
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
    
#     # 6. Visualize Initial Mesh and Doping
#     print(mesher.interface_nodes)
#     print("\n" + "="*70)
#     mesher.plot_elements()
#     verify_mesh_results(mesher.nodes, mesher.edges, mesher.interface_nodes)
 




#     # =========================================================
#     # 7. NEW INTEGRATION: DC Sweep Execution
#     # =========================================================


#     adapter = TCADDataAdapter(mesher)
#     # 4. Data Adapter
#     adapter = TCADDataAdapter(mesher_obj=mesher)
#     payload = adapter.get_solver_payload()
#     verify_payload_results(payload)

#     # Instantiate the Sweep class and pass the Adapter and solver class (make sure DCSweep is imported above)
#     sweeper = DCSweep(adapter=adapter, solver_class=GummelOrchestrator, physics_engine = physics_engine)

#     sweep_results = sweeper.run_sweep(
#         contact_name="Gate",
#         v_start=0,    # Accumulation regime for P-type substrate.
#         v_stop=1.5,      # Strong inversion regime.
#         num_steps=5,     # Increase the number of steps for smoother convergence.
#         max_steps = 201,
#         cutback_config = True,
#         cutback_ratio = 2, 
#         max_cutback = 4,
#         guess_strategy = 'ZERO_ORDER',
#         solving_variable = 'linear'
#     )
#     # mesher.set_contact_voltage("Drain", voltage=0.0+(i+1)*0.1)

#     # 2. Extract I-V Data for plotting
#     voltages, currents = sweeper.extract_iv_data(sweep_results)


#     # 3. Extract the final solver to plot the Heatmaps and spatial distribution
#     final_state = sweep_results[-1]['state_data']
    


#     # 5. Calculate final spatial currents for heatmap plotting
#     pp = PostProcessor()
#     final_current_data = pp.calculate_currents(final_state)

#     # 6. Save the simulation data for future use
#     # 1. Determine the project root directory.
#     # Since main.py is located in the project root, use its directory directly.
#     base_dir = os.path.dirname(os.path.abspath(__file__))

#     # 2. Build the complete path to the simulation data file.
#     data_file = os.path.join(base_dir, "PN_simulation.dat")

#     # 3. Pass the complete file path to the save function.
#     save_simulation(
#         data_file,
#         mesher,
#         sweep_results,
#         voltages,
#         currents
#     )
# #     mesher.plot_currents(final_current_data)
# #     mesher.plot_currents_3d(final_current_data, log_scale = False)
#     # mesher.plot_potential(final_state.phi, device_type='MosCap')
#     # mesher.plot_carriers(final_state.n, final_state.p)
#     # mesher.plot_iv_curve(voltages, currents)

# plt.ioff()
# plt.show()








    #Define what physics you want for this run
    Enabled_Models = PhysicsConfig(
        doping_dependent_mobility =  True,
        field_dependent_mobility = True,
        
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
        bgn_KLAASSEN = True,
        bgn_SLOOTBOOM = False,
    )

    physics_engine = PhysicsEngine(Enabled_Models)



    mesher = DeviceMesher()




    mesher.add_x_region(start=0.0, end=10.0, h1=0.01, ratio=1.0)

    mesher.add_y_region(start=0.0, end=1.0, h1=0.1, ratio=1.0) 

    # =========================================================
    # 2. Add Material Regions
    # =========================================================
    # The entire device is a single Silicon block
    mesher.add_device_region(name="Silicon", x_min=0.0, x_max=10.0, y_min=0.0, y_max=1.0, color="lightcoral")

    # =========================================================
    # 3. Add Doping Profiles (N - P - N)
    # =========================================================
    # Emitter: N+ heavily doped
    mesher.add_doping_region(doping_type = 'P', conc = 1e16, profile='UNIFORM', x_min=0.0, x_max=5.0, y_min=0.0, y_max=1.0)
    
    # Base: P-type (Thin 0.5um, moderate doping to allow Punch-Through)
    mesher.add_doping_region(doping_type = 'N', conc = 1e15, profile='UNIFORM', x_min=5.0, x_max=10.0, y_min=0.0, y_max=1.0)


    # =========================================================
    # 4. Add Contacts (NO BASE CONTACT)
    # =========================================================
    # Emitter contact at the left
    mesher.add_contact("Anode", x_min=0, x_max=0, y_min=0.0, y_max=1.0, type='ohmic')
    # Collector contact at the right
    mesher.add_contact("Cathode",x_min=10, x_max=10, y_min=0.0, y_max=1.0, type='ohmic')

    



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


    Anode_bias = sweeper.run_sweep(
        contact_name="Anode",
        v_start=0,    # Accumulation regime for P-type substrate.
        v_stop=0.5,      # Strong inversion regime.
        num_steps=20,     # Increase the number of steps for smoother convergence.
        max_steps = 201,
        cutback_config = True,
        cutback_ratio = 2, 
        max_cutback = 4,
        guess_strategy = 'ZERO_ORDER',
        solving_variable = 'logarithmic',
        ext_initial_guess = None
    )


    # 3. Extract the final solver to plot the Heatmaps and spatial distribution
    final_state_anode_bias = Anode_bias[-1]['state_data']

    # 2. Extract I-V Data for plotting
    voltages, currents = sweeper.extract_iv_data(Anode_bias, 'Anode')
    
    sweep_results = Anode_bias


    # 5. Calculate final spatial currents for heatmap plotting
    pp = PostProcessor()
    final_current_data = pp.calculate_currents(final_state_anode_bias)

    # 6. Save the simulation data for future use
    # 1. Determine the project root directory.
    # Since main.py is located in the project root, use its directory directly.
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # 2. Build the complete path to the simulation data file.
    data_file = os.path.join(base_dir, "PN_simulation.dat")

    # 3. Pass the complete file path to the save function.
    save_simulation(
        data_file,
        mesher,
        sweep_results,
        voltages,
        currents
    )

#     mesher.plot_currents(final_current_data)
#     mesher.plot_currents_3d(final_current_data, log_scale = False)
    # mesher.plot_potential(final_state.phi, device_type='MosCap')
    # mesher.plot_carriers(final_state.n, final_state.p)
    # mesher.plot_iv_curve(voltages, currents)

plt.ioff()
plt.show()

















































#     # Define what physics you want for this run
#     Enabled_Models = PhysicsConfig (
#         doping_dependent_mobility =  True,
#         field_dependent_mobility = False,
        
#         # Recombination Models
#         srh_recombination = False,
#         con_srh_recombination = True,
#         auger_recombination = False,
#         direct_recombination = False,
#         surface_recombination = False,
        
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
#     # 1. Define Grid (Mesh Density) - NPN Structure
#     # =========================================================
#     # Emitter Region (0 to 2)
#     # mesher.add_x_region(start=0.0, end=2.0, h1=0.05, ratio=1.0)
#     # mesher.add_x_region(start=0.0, end=2.0, h1=0.01, method = 'erfc', center=1.0, h_max=0.1, encroach=0.8)
#     # Base Region (2 to 2.5) - VERY HIGH RESOLUTION needed here because it's thin and floating
#     # mesher.add_x_region(start=2.0, end=2.5, h1=0.005, ratio=1.0)
#     # mesher.add_x_region(start=0.0, end=3.5, h1=0.01, method = 'erfc', center=2, h_max=0.2, encroach=0.8)
#     # mesher.add_x_region(start=3.5, end=10.0, h1=0.01, method = 'erfc', center=5, h_max=0.2, encroach=0.8)
#     mesher.add_x_region(start=0.0, end=10.0, h1=0.05, ratio=1.0)
#     # Collector Region (2.5 to 10)
#     # mesher.add_x_region(start=2.5, end=10.0, h1=0.1, ratio=1.0)
#     # mesher.add_x_region(start=2.5, end=10.0, h1=0.01, method = 'erfc', center=6.25, h_max=0.1, encroach=0.8)
    
#     # Y-direction (Direction of NO Change)
#     mesher.add_y_region(start=0.0, end=1.0, h1=0.2, ratio=1.0) 

#     # =========================================================
#     # 2. Add Material Regions
#     # =========================================================
#     # The entire device is a single Silicon block
#     mesher.add_device_region(name="Silicon", x_min=0.0, x_max=10.0, y_min=0.0, y_max=1.0, color="lightcoral")

#     # =========================================================
#     # 3. Add Doping Profiles (N - P - N)
#     # =========================================================
#     # Emitter: N+ heavily doped
#     mesher.add_doping_region('N', 1e19, x_min=0.0, x_max=2.0, y_min=0.0, y_max=1.0)
    
#     # Base: P-type (Thin 0.5um, moderate doping to allow Punch-Through)
#     mesher.add_doping_region('P', 5e15, x_min=2.0, x_max=5.0, y_min=0.0, y_max=1.0)
    
#     # Collector: N-type lightly doped
#     mesher.add_doping_region('N', 1e15, x_min=5.0, x_max=10.0, y_min=0.0, y_max=1.0)

#     # =========================================================
#     # 4. Add Contacts (NO BASE CONTACT)
#     # =========================================================
#     # Emitter contact at the left
#     mesher.add_contact("Emitter", location="left", start_pos=0.0, end_pos=1.0, type='ohmic')
#     mesher.set_contact_voltage("Emitter", voltage=0.0)  # Grounded
    
#     # Collector contact at the right
#     mesher.add_contact("Collector", location="right", start_pos=0.0, end_pos=1.0, type='ohmic')
#     mesher.set_contact_voltage("Collector", voltage=0.0) 

#     # =========================================================
#     # 5. Generate Mesh Data
#     # =========================================================
#     mesher.generate_nodes()
#     mesher.generate_elements()
#     mesher.generate_edges()

#     mesher.add_node_physical_properties(physics_engine)
    
#     # 6. Visualize Initial Mesh and Doping
#     mesher.plot_elements()

#     # =========================================================
#     # 7. DC Sweep Execution (Sweeping Collector Voltage)
#     # =========================================================
#     adapter = TCADDataAdapter(mesher)
    
#     sweeper = DCSweep(adapter=adapter, solver_class=GummelOrchestrator, physics_engine=physics_engine)
    
#     # We sweep the Collector up to 15V to observe the amplified leakage and Punch-Through
#     sweep_results = sweeper.run_sweep(
#         contact_name="Collector", 
#         v_start=0, 
#         v_stop= 0.15, 
#         num_steps=30,  # 0.5V per step to help Newton/Gummel converge
#         max_steps=150,
#         cutback_ratio=2, 
#         cutback_config=True,
#         max_cutback=4,
#         guess_strategy='SECOND_ORDER'
#     )
    
#     # 2. Extract I-V Data for plotting
#     voltages, currents = sweeper.extract_iv_data(sweep_results)
    
#     # Make sure your plot_iv_curve function uses a Log scale for the Y-axis to see the leakage properly!
#     mesher.plot_iv_curve(voltages, currents)
    
#     # 3. Extract the final solver to plot the Heatmaps (at 15V)
#     final_state = sweep_results[-1]['state_data']
    
#     # Observe how the potential and depletion region (carriers) look at Punch-Through!
#     mesher.plot_potential(final_state.phi, device_type='NPN')
#     mesher.plot_carriers(final_state.n, final_state.p)

#     # 5. Calculate final spatial currents for heatmap plotting
#     pp = PostProcessor()
#     final_current_data = pp.calculate_currents(final_state)

#     mesher.plot_currents(final_current_data)
#     mesher.plot_currents_3d(final_current_data, log_scale=False)

# plt.ioff()
# plt.show()

















    
    #  #### MOSFET Script #########


    
    #  #### MOSFET Script #########


    # # 1. Define Grid (Mesh Density) along X and Y axes
    # mesher.add_x_region(start=0.0, end =.5, h1=0.05, ratio=1.1)
    # mesher.add_x_region(start=0.5, end=1.5, h1=0.05, ratio=1)
    # mesher.add_x_region(start=1.5, end=2.0, h1=0.05, ratio=1.1)

    # mesher.add_y_region(start=0.0, end=0.1, h1=0.05, ratio=1.0) # Gate Oxide layer
    # mesher.add_y_region(start=0.1, end=0.3, h1=0.01, ratio=1.0) # Gate Oxide layer
    # mesher.add_y_region(start=0.3, end=1.0, h1=0.1, ratio=1.2) # Silicon Substrate layer


    # # 2. Add Material Regions with Custom Colors (Colors overridden by doping for silicon)
    # mesher.add_device_region(name="Silicon", x_min=0.0, x_max=2.0, y_min=0.0, y_max=1.0, color="lightblue")
    # mesher.add_device_region(name="Oxide", x_min=0.5, x_max=1.5, y_min=0.0, y_max=0.1, color="lightcoral")

    # # 3. Add Doping Profiles
    # # Bulk P-type Substrate
    # mesher.add_doping_region('P', 1e15, x_min=0.0, x_max=2.0, y_min=0.0, y_max=1.0)
    
    # # N-type Source & Drain pockets
    # mesher.add_doping_region('N', 1e19, x_min=0.0, x_max=0.5, y_min=0.0, y_max=0.3) 
    # mesher.add_doping_region('N', 1e19, x_min=1.5, x_max=2.0, y_min=0.0, y_max=0.3) 

    # # 4. Add Contacts 
    # mesher.add_contact("Gate", location="top", start_pos=0.8, end_pos=1.2)
    # mesher.add_contact("Source", location="top", start_pos=0.0, end_pos=0.5)
    # mesher.add_contact("Drain", location="top", start_pos=1.5, end_pos=2.0)
    # mesher.add_contact("Body", location="bottom", start_pos=0.0, end_pos=2.0)

    # mesher.set_contact_voltage("Gate", voltage=2.5)  
    # mesher.set_contact_voltage("Source", voltage=0.0)  
    # mesher.set_contact_voltage("Drain", voltage=2.5)  
    # mesher.set_contact_voltage("Body", voltage=0.0)

    # # 5. Generate Mesh Data (Nodes, Elements, Edges)
    # mesher.generate_nodes()
    # mesher.generate_elements()
    # mesher.generate_edges()
    
    # # 6. Visualize
    # mesher.plot_elements()