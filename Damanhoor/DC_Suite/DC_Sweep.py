import numpy as np
from Physics import constants
from solver.Device_State import DeviceState
from solver.Boundaries.Boundary_Manager import BoundaryManager
from solver.Initial_Guess.Guess_Manager import GuessManager
from solver.Engines.Solver_Director import SolverDirector
from solver.Post_Processor import PostProcessor

class DCSweep:
    def __init__(self, adapter, solving_method, physics_engine):
        self.adapter = adapter
        self.solving_method = solving_method.upper()
        self.physics_engine = physics_engine
        
    def run_sweep(self, contact_name=None, v_start=0.0, v_stop=0.0, num_steps=0, 
                  max_steps=100, cutback_config=True, cutback_ratio=2, 
                  max_cutback=4, guess_strategy="ZERO_ORDER", solving_variable='LINEAR',
                  ext_initial_guess=None, initial_guess_only=False
        ):

        solving_variable = solving_variable.upper()

        # 1. Instantiate the Guess Manager
        guess_manager = GuessManager(guess_strategy, self.physics_engine)
        sweep_results = []

        if initial_guess_only:
            print(f"\n{'='*40}")
            print(" Solving Initial Guess (Thermal Equilibrium Only) ")
            print(f"{'='*40}")

            current_payload = self.adapter.get_solver_payload()
            current_state = DeviceState(current_payload)
            boundary_manager = BoundaryManager(current_payload, self.physics_engine)
            boundary_manager.initialize_device_boundaries(current_state)

            converged = guess_manager.prepare_initial_state(current_state, 0.0)
            if converged:
                print("Initial guess converged. Storing state and exiting.")
                sweep_results.append({
                    'voltage'    : 0.0,
                    'state_data' : current_state
                })
            else:
                print("Initial guess failed to converge. Exiting without storing state.")

            return sweep_results

        if contact_name is None:
            raise ValueError("Error: 'contact_name' is required unless initial_guess_only=True.")


        contact_name = contact_name.upper()
        solver_director = SolverDirector(self.solving_method, self.physics_engine, solving_variable, self.adapter)

        voltages = list(np.linspace(v_start, v_stop, num_steps + 1))
        idx = 0
        consecutive_cutbacks = 0
        
        print(f"Starting DC Sweep on '{contact_name}' from {v_start}V to {v_stop}V ({num_steps} steps)")
        
        while idx < len(voltages):
            if idx >= max_steps:
                print(f"DC Sweep Stopped: Max DC sweep points exceeded ! ! !\n\n")
                break
            
            current_voltage = voltages[idx]

            print(f"\n{'='*40}")
            print(f" Step: {contact_name} = {current_voltage:.4f} V ")
            for c in self.adapter.contacts.values():
                if c['voltage'] != 0.0:
                    print(f"  Contact '{c['name']}': Voltage = {c['voltage']:.4f} V")
            print(f"{'='*40}")
            
            # 2. Update the contact voltage in the adapter
            if contact_name in self.adapter.contacts:
                self.adapter.contacts[contact_name]['voltage'] = current_voltage
            else:
                raise ValueError(f"Error: Contact '{contact_name}' not found!")

            current_payload = self.adapter.get_solver_payload()
            
            # 3. Instantiate the Local State & Boundary Manager for this specific step
            current_state = DeviceState(current_payload)
            boundary_manager = BoundaryManager(current_payload, self.physics_engine)
            
            # 4. The Physics & Execution Pipeline
            boundary_manager.initialize_device_boundaries(current_state)

            # external initial guess 
            if ext_initial_guess is not None and idx == 0:
                current_state.load_initial_guess(ext_initial_guess)
            else:
                guess_manager.prepare_initial_state(current_state, current_voltage)

            boundary_manager.apply_bias(current_state)
            
            # 5. Execute Pure Math (Stateless)
            has_failed = solver_director.solve(current_state)

            # --- 1. Check for Failure (Cutback Logic) ---
            if has_failed:
                if not cutback_config:
                    print(f"Non-convergence at {current_voltage:.4f} V. Stopping sweep.")
                    break
                if consecutive_cutbacks < max_cutback:
                    consecutive_cutbacks += 1
                    
                    v_prev = voltages[idx - 1] if idx > 0 else 0
                    intermediate_v = v_prev + (current_voltage - v_prev) / cutback_ratio
                    
                    print(f"Non-convergence at {current_voltage:.4f}V.")
                    print(f"Inserting intermediate voltage: {intermediate_v:.4f}V (Cutback {consecutive_cutbacks}/{max_cutback})")
                    voltages.insert(idx, intermediate_v)
                    continue 
                else:
                    print(f"Max cutbacks ({max_cutback}) reached at {current_voltage:.4f} V. Aborting sweep.")
                    break

            # --- 2. Success Path ---
            consecutive_cutbacks = 0
            
            # Save the results using the local state object
            sweep_results.append({
                'voltage'    : current_voltage,
                'state_data':  current_state 
            })

            # Update history safely decoupled from the current memory block
            guess_manager.update_history(current_voltage, {
                'psi': np.copy(current_state.phi),
                'n': np.copy(current_state.n),
                'p': np.copy(current_state.p)
            })

            idx += 1
                        
        return sweep_results

    def set_temperature(self, temp, assigner, interface_handler, initial_contacts=None):
        """
        Updates the simulation temperature globally and refreshes all cached
        temperature-dependent parameters across PhysicsEngine, mesh properties,
        and the TCADDataAdapter without regenerating the mesh.
        """
        constants.SimState.update_temperature(float(temp))
        self.physics_engine.update_temperature_dependent_parameters()
        assigner.assign_properties()
        interface_handler.process_interfaces()
        self.adapter.refresh_physics()
        self.adapter.reset_contacts(initial_contacts)

    def run_temperature_sweep(
        self,
        temperatures,
        assigner,
        interface_handler,
        contact_name=None,
        v_start=0.0,
        v_stop=0.0,
        num_steps=0,
        max_steps=100,
        cutback_config=True,
        cutback_ratio=2,
        max_cutback=4,
        guess_strategy="ZERO_ORDER",
        solving_variable="LINEAR",
        pre_biases=None,
        measure_contact=None,
        initial_contacts=None,
        initial_guess_only=False,
    ):
        """
        Executes a full DC sweep at each temperature in `temperatures`.

        For each temperature:
        1. Updates `SimState.T`/`VT`, `PhysicsEngine`, mesh node/edge properties,
           and adapter physics arrays, and resets contact voltages.
        2. Optionally runs one or more `pre_biases` sweeps (chaining each
           stage's final converged state as `ext_initial_guess`).
        3. Runs `run_sweep(...)` at constant temperature and stores the results
           keyed by temperature.
        """
        temp_results = {}
        original_temp = constants.SimState.T

        try:
            for temp in temperatures:
                temp = float(temp)
                print(f"\n{'#' * 50}")
                print(f" Temperature Sweep Step: T = {temp:.2f} K ")
                print(f"{'#' * 50}")

                self.set_temperature(
                    temp,
                    assigner,
                    interface_handler,
                    initial_contacts=initial_contacts,
                )

                current_guess = None
                for stage in pre_biases or ():
                    stage_results = self.run_sweep(
                        contact_name=stage["contact_name"],
                        v_start=stage["v_start"],
                        v_stop=stage["v_stop"],
                        num_steps=stage["num_steps"],
                        max_steps=stage.get("max_steps", max_steps),
                        cutback_config=stage.get("cutback_config", cutback_config),
                        cutback_ratio=stage.get("cutback_ratio", cutback_ratio),
                        max_cutback=stage.get("max_cutback", max_cutback),
                        guess_strategy=stage.get("guess_strategy", guess_strategy),
                        solving_variable=stage.get("solving_variable", solving_variable),
                        ext_initial_guess=current_guess,
                    )
                    if not stage_results:
                        raise RuntimeError(
                            f"Pre-bias sweep on '{stage['contact_name']}' at T={temp} K "
                            "produced no converged points."
                        )
                    current_guess = stage_results[-1]["state_data"]

                sweep_results = self.run_sweep(
                    contact_name=contact_name,
                    v_start=v_start,
                    v_stop=v_stop,
                    num_steps=num_steps,
                    max_steps=max_steps,
                    cutback_config=cutback_config,
                    cutback_ratio=cutback_ratio,
                    max_cutback=max_cutback,
                    guess_strategy=guess_strategy,
                    solving_variable=solving_variable,
                    ext_initial_guess=current_guess,
                    initial_guess_only=initial_guess_only,
                )

                entry = {"sweep_results": sweep_results}
                if measure_contact is not None:
                    voltages, currents = self.extract_iv_data(sweep_results, measure_contact)
                    entry["voltages"] = voltages
                    entry["currents"] = currents

                temp_results[temp] = entry
        finally:
            constants.SimState.update_temperature(original_temp)
            self.physics_engine.update_temperature_dependent_parameters()

        return temp_results



    # def extract_iv_data(self, sweep_results, contact_name):
    #     """
    #     Extracts voltages and calculates total terminal currents from DC sweep results
    #     passing specifically through the requested contact.
    #     """
    #     voltages = []
    #     currents = []
    #     z_width_um = 1
    #     z_width_cm = z_width_um * 1e-4  # Convert micrometers to centimeters
        
    #     # Retrieve the contact's geometry from the adapter
    #     contact_name = contact_name.upper()
    #     if contact_name not in self.adapter.contacts:
    #         raise ValueError(f"Contact '{contact_name}' not found in adapter.")
            
    #     contact_info = self.adapter.contacts[contact_name]
    #     location = contact_info['location'].upper()
    #     start_pos = contact_info['min_pos']
    #     end_pos = contact_info['max_pos']

    #     print(f"Calculating Post-Solution Physics for '{contact_name}' contact...")

    #     post_processor = PostProcessor()
        
    #     for res in sweep_results:
    #         v = res['voltage']  
    #         converged_state = res['state_data']

    #         # Extract the physical currents matrix
    #         current_data = post_processor.calculate_currents(converged_state)
            
    #         # Determine the integration axis and extract the boundary current slice
    #         # Normal directions dictate the sign (current entering the device is positive)
    #         if location == 'LEFT':
    #             J_slice = current_data['J_tot_x'][:, 0]  # First column of horizontal edges
    #             axis_coords = converged_state.y
    #         elif location == 'RIGHT':
    #             J_slice = -current_data['J_tot_x'][:, -1] # Last column of horizontal edges
    #             axis_coords = converged_state.y
    #         elif location == 'TOP':
    #             J_slice = current_data['J_tot_y'][0, :]  # First row of vertical edges
    #             axis_coords = converged_state.x
    #         elif location == 'BOTTOM':
    #             J_slice = -current_data['J_tot_y'][-1, :] # Last row of vertical edges
    #             axis_coords = converged_state.x
    #         else:
    #             raise ValueError(f"Unknown contact location: {location}")

    #         # Mask the slice to only integrate over the contact's exact physical boundaries
    #         mask = (axis_coords >= start_pos) & (axis_coords <= end_pos)
    #         J_contact = J_slice[mask]
    #         coords_contact = axis_coords[mask]

    #         # Integrate J_normal over the contact's geometry using np.trapezoid
    #         total_current_at_v = np.trapezoid(J_contact, x=coords_contact) 
    #         total_current_at_v *= z_width_cm  

    #         voltages.append(v)
    #         currents.append(total_current_at_v)
            
    #     return voltages, currents




    # def extract_iv_data(self, sweep_results, contact_name):
    #     """
    #     Extracts voltages and calculates total terminal currents from DC sweep results
    #     by integrating the 2D current fluxes leaving the contact's bounding box.
    #     """
    #     voltages = []
    #     currents = []
    #     z_width_um = 1
    #     z_width_cm = z_width_um * 1e-4  # Convert micrometers to centimeters
        
    #     # Retrieve the contact's data from the adapter
    #     contact_name = contact_name.upper()
    #     if contact_name not in self.adapter.contacts:
    #         raise ValueError(f"Contact '{contact_name}' not found in adapter.")
            
    #     contact_info = self.adapter.contacts[contact_name]
    #     contact_nodes = contact_info['nodes']

    #     if not contact_nodes:
    #         raise ValueError(f"Contact '{contact_name}' has no assigned nodes.")

    #     print(f"Calculating Post-Solution Physics for '{contact_name}' contact...")

    #     post_processor = PostProcessor()
        
    #     for res in sweep_results:
    #         v = res['voltage']  
    #         converged_state = res['state_data']

    #         # Extract the physical currents matrix
    #         current_data = post_processor.calculate_currents(converged_state)
            
    #         # --- 1. Map Exact Contact Nodes to 2D Grid Indices ---
    #         Nx = converged_state.Nx
            
    #         # Convert 1D flattened node indices to 2D (iy, ix) indices
    #         ix_array = [idx % Nx for idx in contact_nodes]
    #         iy_array = [idx // Nx for idx in contact_nodes]
            
    #         ix_min, ix_max = min(ix_array), max(ix_array)
    #         iy_min, iy_max = min(iy_array), max(iy_array)

    #         x_coords = converged_state.x
    #         y_coords = converged_state.y

    #         # Arrays for integration
    #         J_x = current_data['J_tot_x']  # Horizontal current edges (shape: Ny, Nx-1)
    #         J_y = current_data['J_tot_y']  # Vertical current edges   (shape: Ny-1, Nx)
            
    #         total_current_at_v = 0.0

    #         # --- 2. Integrate Outward Normal Flux on All 4 Faces ---
            
    #         # Face 1: RIGHT Edge (Current flows +x into the device)
    #         if ix_max < len(x_coords) - 1:
    #             J_right = J_x[iy_min:iy_max+1, ix_max]
    #             y_slice = y_coords[iy_min:iy_max+1]
    #             if len(y_slice) > 1: # Requires at least 2 points to form a 1D surface
    #                 total_current_at_v += np.trapezoid(J_right, x=y_slice)
                    
    #         # Face 2: LEFT Edge (Current flows -x into the device)
    #         if ix_min > 0:
    #             J_left = -J_x[iy_min:iy_max+1, ix_min - 1]
    #             y_slice = y_coords[iy_min:iy_max+1]
    #             if len(y_slice) > 1:
    #                 total_current_at_v += np.trapezoid(J_left, x=y_slice)
                    
    #         # Face 3: BOTTOM Edge (Current flows +y into the device)
    #         if iy_max < len(y_coords) - 1:
    #             J_bottom = J_y[iy_max, ix_min:ix_max+1]
    #             x_slice = x_coords[ix_min:ix_max+1]
    #             if len(x_slice) > 1:
    #                 total_current_at_v += np.trapezoid(J_bottom, x=x_slice)
                    
    #         # Face 4: TOP Edge (Current flows -y into the device)
    #         if iy_min > 0:
    #             J_top = -J_y[iy_min - 1, ix_min:ix_max+1]
    #             x_slice = x_coords[ix_min:ix_max+1]
    #             if len(x_slice) > 1:
    #                 total_current_at_v += np.trapezoid(J_top, x=x_slice)

    #         # Scale by device depth
    #         total_current_at_v *= z_width_cm  

    #         voltages.append(v)
    #         currents.append(total_current_at_v)
            
    #     return voltages, currents
    def extract_iv_data(self, sweep_results, contact_name):
        """
        Extracts terminal current by summing the Scharfetter-Gummel
        current crossing from the requested contact nodes into the device.
        """

        voltages = []
        currents = []

        # Assumed device width in the out-of-plane direction
        z_width_um = 1.0                   #############CHANGED from 1.0
        z_width_cm = z_width_um * 1e-4

        # Get the requested contact
        contact_name = contact_name.upper()

        if contact_name not in self.adapter.contacts:
            raise ValueError(
                f"Contact '{contact_name}' not found in adapter."
            )

        contact_nodes = set(
            self.adapter.contacts[contact_name]["nodes"]
        )

        if not contact_nodes:
            raise ValueError(
                f"Contact '{contact_name}' has no assigned nodes."
            )

        print(
            f"Calculating terminal current for "
            f"'{contact_name}' contact..."
        )

        post_processor = PostProcessor()

        # Loop through every solved bias point
        for res in sweep_results:

            voltage = res["voltage"]
            state = res["state_data"]

            # Calculate Scharfetter-Gummel current densities
            current_data = post_processor.calculate_currents(
                state
            )

            J_x = current_data["J_tot_x"]
            J_y = current_data["J_tot_y"]

            Nx = state.Nx
            Ny = state.Ny

            total_current = 0.0


            # -------------------------------------------------
            # Helper: Control-volume width in the X direction
            # -------------------------------------------------
            def cv_width_x(ix):

                left = (
                    state.x[ix] - state.x[ix - 1]
                    if ix > 0
                    else 0.0
                )

                right = (
                    state.x[ix + 1] - state.x[ix]
                    if ix < Nx - 1
                    else 0.0
                )

                return (left + right) / 2.0


            # -------------------------------------------------
            # Helper: Control-volume width in the Y direction
            # -------------------------------------------------
            def cv_width_y(iy):

                top = (
                    state.y[iy] - state.y[iy - 1]
                    if iy > 0
                    else 0.0
                )

                bottom = (
                    state.y[iy + 1] - state.y[iy]
                    if iy < Ny - 1
                    else 0.0
                )

                return (top + bottom) / 2.0


            # -------------------------------------------------
            # Sum every edge that crosses the contact boundary
            # -------------------------------------------------
            for node_id in contact_nodes:

                iy = node_id // Nx
                ix = node_id % Nx


                # =============================================
                # RIGHT neighbour
                # =============================================

                if ix < Nx - 1:

                    neighbour = node_id + 1

                    # Only count edges leaving the contact set
                    if neighbour not in contact_nodes:

                        face_length = cv_width_y(iy)

                        # J_x is positive in the +X direction
                        total_current += (
                            J_x[iy, ix]
                            * face_length
                        )


                # =============================================
                # LEFT neighbour
                # =============================================

                if ix > 0:

                    neighbour = node_id - 1

                    if neighbour not in contact_nodes:

                        face_length = cv_width_y(iy)

                        # Current from the contact toward -X
                        total_current -= (
                            J_x[iy, ix - 1]
                            * face_length
                        )


                # =============================================
                # BOTTOM neighbour
                # =============================================

                if iy < Ny - 1:

                    neighbour = node_id + Nx

                    if neighbour not in contact_nodes:

                        face_length = cv_width_x(ix)

                        # J_y is positive in the +Y direction
                        total_current += (
                            J_y[iy, ix]
                            * face_length
                        )


                # =============================================
                # TOP neighbour
                # =============================================

                if iy > 0:

                    neighbour = node_id - Nx

                    if neighbour not in contact_nodes:

                        face_length = cv_width_x(ix)

                        # Current from the contact toward -Y
                        total_current -= (
                            J_y[iy - 1, ix]
                            * face_length
                        )


            # Current density [A/cm^2]
            # × face length [cm]
            # × device width [cm]
            # = terminal current [A]
            total_current *= z_width_cm

            voltages.append(
                voltage
            )

            currents.append(
                total_current
            )

        return voltages, currents





#             # --- 1. Map Exact Contact Nodes to 2D Grid Indices ---
#             contact_nodes = contact_info['nodes']
#             Nx = converged_state.Nx
            
#             # Convert 1D flattened node indices to 2D (iy, ix) indices
#             ix_array = [idx % Nx for idx in contact_nodes]
#             iy_array = [idx // Nx for idx in contact_nodes]
            
#             ix_min, ix_max = min(ix_array), max(ix_array)
#             iy_min, iy_max = min(iy_array), max(iy_array)

#             x_coords = converged_state.x
#             y_coords = converged_state.y

#             # Arrays for integration
#             J_x = current_data['J_tot_x']  # Horizontal current edges (shape: Ny, Nx-1)
#             J_y = current_data['J_tot_y']  # Vertical current edges   (shape: Ny-1, Nx)
            
#             total_current_at_v = 0.0

#             # --- 2. Integrate Outward Normal Flux on All 4 Faces ---
            
#             # Face 1: RIGHT Edge (Current flows +x into the device)
#             if ix_max < len(x_coords) - 1:
#                 J_right = J_x[iy_min:iy_max+1, ix_max]
#                 y_slice = y_coords[iy_min:iy_max+1]
#                 if len(y_slice) > 1: # Requires at least 2 points to form a 1D surface
#                     total_current_at_v += np.trapezoid(J_right, x=y_slice)
                    
#             # Face 2: LEFT Edge (Current flows -x into the device)
#             if ix_min > 0:
#                 J_left = -J_x[iy_min:iy_max+1, ix_min - 1]
#                 y_slice = y_coords[iy_min:iy_max+1]
#                 if len(y_slice) > 1:
#                     total_current_at_v += np.trapezoid(J_left, x=y_slice)
                    
#             # Face 3: BOTTOM Edge (Current flows +y into the device)
#             if iy_max < len(y_coords) - 1:
#                 J_bottom = J_y[iy_max, ix_min:ix_max+1]
#                 x_slice = x_coords[ix_min:ix_max+1]
#                 if len(x_slice) > 1:
#                     total_current_at_v += np.trapezoid(J_bottom, x=x_slice)
                    
#             # Face 4: TOP Edge (Current flows -y into the device)
#             if iy_min > 0:
#                 J_top = -J_y[iy_min - 1, ix_min:ix_max+1]
#                 x_slice = x_coords[ix_min:ix_max+1]
#                 if len(x_slice) > 1:
#                     total_current_at_v += np.trapezoid(J_top, x=x_slice)

#             # Scale by device depth
#             total_current_at_v *= z_width_cm  

#             voltages.append(v)
#             currents.append(total_current_at_v)
