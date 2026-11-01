import os
from Mesh.Property_Assigner import PropertyAssigner
from Mesh.mesher import DeviceMesher
import matplotlib.pyplot as plt
from DC_SWEEP.DC_Sweep import DCSweep
from solver.tcad_adapter import TCADDataAdapter
# from solver.tcad_solver import FDM_2D_Solver
from solver.Engines.Gummel.Gummel_Orchestrator import GummelOrchestrator
from solver.Engines.Newton.Newton_Orchestrator import NewtonOrchestrator
from solver.Post_Processor import PostProcessor

from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
import numpy as np
from Physics import constants
from Mesh.Verifying_results import (verify_mesh_results, verify_payload_results)
from Mesh.Interface_handling import InterfaceHandler
from Plot.save_data import save_simulation

# plt.ion()
if __name__ == "__main__":

    #Define what physics you want for this run
    Enabled_Models = PhysicsConfig(
        doping_dependent_mobility =  False,
        field_dependent_mobility = False,
        
        # Recombination Models
        srh_recombination = False,
        con_srh_recombination = False,
        auger_recombination = False,
        direct_recombination = False,
        surface_recombination = False,
        
        # Bandgap Temperature Dependence
        Eg_universal_model_temperature_dependence = False, 
        Eg_Passler_model_temperature_dependence = False, 

        # Density of States Temperature Dependence
        DOS_temperature_dependence = False,
        
        # Bandgap Narrowing Models
        bgn_KLAASSEN = False,
        bgn_SLOOTBOOM = False,
    )
    # send models to physics engine
    physics_engine = PhysicsEngine(Enabled_Models)

    mesher = DeviceMesher()

    # =========================================================
    # 1. Define Grid (Mesh Density)
    # =========================================================
    # X-direction (Width): No significant variation is expected horizontally,
    # so a relatively coarse grid is sufficient.
    mesher.add_x_region(start=0.0, end=10, h1=0.2, ratio=1.0, method='ratio')
    #mesher.add_x_region(start=0.1, end=1, h1=0.005, ratio=1.0, method='erfc', center=0.5, h_max=0.2, encroach=3.0)

    # Y-direction (Depth): Extremely important for MOSCAP simulation.
    # Layer 1: Oxide (Thickness = 0.05 um) - Good resolution is required.
    mesher.add_y_region(start=0.0, end=10, h1=0.2, ratio=1.0, method='ratio')


    # =========================================================
    # 2. Add Material Regions
    # =========================================================
    # Top layer: Oxide (SiO2)
    mesher.add_device_region(
        name="silicon",
        x_min=0.0,
        x_max=5.0,
        y_min=0.0,
        y_max=10,
        color="lightgrey"
    )

    # Bottom layer: Silicon substrate
    mesher.add_device_region(
        name="Silicon",
        x_min=5.0,
        x_max=10,
        y_min=0.0,
        y_max=10,
        color="lightcoral"
    )

    # =========================================================
    # 3. Add Doping Profiles (The PN Junction)
    # =========================================================
    # Uniform P-type doping in the Silicon substrate (PMOS-like capacitor).
    mesher.add_doping_region(
        doping_type = 'P', 
        conc = 1e16, 
        profile='UNIFORM', 
        x_min=0.0, 
        x_max=5.0, 
        y_min=0.0, 
        y_max=1.0)

    mesher.add_doping_region(
        doping_type='N', 
        conc=1e16, 
        profile='GAUSSIAN',
        x_min=5.0, x_max=10.0,   # Implant window
        y_min=0.0, y_max=1.0,   # Surface implant
        direction='Y',          # Principal diffusion downward
        ratio_lat=0.7,          # Lateral spread ratio
        junc=0.5,               # Target junction depth (um)
        bulk_conc=1e15          # Background to calculate decay
    )
    # =========================================================
    # 4. Add Contacts (Boundary Conditions)
    # =========================================================
    mesher.add_contact(
        "Anode", 
        x_min=0,
        x_max=0, 
        y_min=0.0, 
        y_max=1.0, 
        type='ohmic'
        )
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

    # =========================================================
    # 6. Assign Material Properties to Mesh Nodes and Edges
    # =========================================================
    assigner = PropertyAssigner(mesh=mesher, physics_engine=physics_engine)
    assigner.assign_properties()

    # =========================================================
    # 7. Process Interfaces and Effective Properties
    # =========================================================
    print("--- Processing Interfaces & Effective Properties ---")
    interface_handler = InterfaceHandler(mesh=mesher)
    interface_handler.process_interfaces()
    
    # =========================================================
    # 8. Verify Mesh and Payload Results
    # =========================================================
    print(mesher.interface_nodes)
    print("\n" + "="*70)
    # verify_mesh_results(mesher.nodes, mesher.edges, mesher.interface_nodes)
 

    # =========================================================
    # 9. Prepare Solver Payload and Verify
    # =========================================================
    adapter = TCADDataAdapter(mesher_obj=mesher)
    payload = adapter.get_solver_payload()
    verify_payload_results(payload)

    # =========================================================
    # 10. DC Sweep Execution
    # =========================================================
    # Instantiate the Sweep class and pass the Adapter and solver class (make sure DCSweep is imported above)
    # Solving_method can be 'GUMMEL_NEWTON' or 'NEWTON' or 'GUMMEL'
    sweeper = DCSweep(adapter=adapter, solving_method='GUMMEL_NEWTON', physics_engine = physics_engine)


    Anode_bias = sweeper.run_sweep(
        contact_name="Anode",
        v_start=0,    
        v_stop=0.5,      
        num_steps=20,  
        max_steps = 201,
        cutback_config = True,
        cutback_ratio = 2, 
        max_cutback = 4,
        guess_strategy = 'ZERO_ORDER',
        solving_variable = 'logarithmic',
        ext_initial_guess = None
    )

    # =========================================================
    # 11. Post-Processing and Visualization
    # =========================================================
    # Extract I-V Data for plotting
    voltages, currents = sweeper.extract_iv_data(Anode_bias)
    final_state = Anode_bias[-1]['state_data']
    
    # Calculate final spatial currents for heatmap plotting
    pp = PostProcessor()
    final_current_data = pp.calculate_currents(final_state)

    # =========================================================
    # 12. Save the simulation data for future use
    # =========================================================
    # 1. Determine the project root directory.
    base_dir = os.path.dirname(os.path.abspath(__file__))
    # 2. Build the complete path to the simulation data file.
    data_file = os.path.join(base_dir, "PN_simulation.dat")
    # 3. Pass the complete file path to the save function.
    save_simulation(data_file, mesher, Anode_bias, voltages, currents)