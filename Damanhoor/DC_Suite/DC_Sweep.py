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
            current_state.contact_voltages = {
                name: 0.0 for name in current_state.contact_voltages
            }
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
        if num_steps < 0:
            raise ValueError(f"Error: 'num_steps' must be >= 0, got {num_steps}.")
        if cutback_config and cutback_ratio <= 1:
            raise ValueError(
                f"Error: 'cutback_ratio' must be > 1 when cutback_config is True, got {cutback_ratio}."
            )

        contact_name = contact_name.upper()
        if contact_name not in self.adapter.contacts:
            raise ValueError(f"Error: Contact '{contact_name}' not found!")

        initial_contact_voltage = self.adapter.contacts[contact_name]['voltage']
        last_valid_voltage = initial_contact_voltage
        if ext_initial_guess is not None:
            guess_voltages = getattr(ext_initial_guess, 'contact_voltages', None)
            if isinstance(guess_voltages, dict) and contact_name in guess_voltages:
                initial_v_prev = float(guess_voltages[contact_name])
            else:
                initial_v_prev = float(initial_contact_voltage)
        else:
            initial_v_prev = 0.0

        solver_director = SolverDirector(self.solving_method, self.physics_engine, solving_variable, self.adapter)

        voltages = list(np.linspace(v_start, v_stop, num_steps + 1))
        is_intermediate = [False] * len(voltages)
        idx = 0
        consecutive_cutbacks = 0
        
        print(f"Starting DC Sweep on '{contact_name}' from {v_start}V to {v_stop}V ({num_steps} steps)")
        
        try:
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
                self.adapter.contacts[contact_name]['voltage'] = current_voltage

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
                    guess_converged = guess_manager.prepare_initial_state(current_state, current_voltage)
                    if not guess_converged:
                        self.adapter.contacts[contact_name]['voltage'] = last_valid_voltage
                        print(
                            f"Initial guess failed to converge at {current_voltage:.4f} V. "
                            "Aborting sweep."
                        )
                        break

                boundary_manager.apply_bias(current_state)
                
                # 5. Execute Pure Math (Stateless)
                has_failed = solver_director.solve(current_state)

                # --- 1. Check for Failure (Cutback Logic) ---
                if has_failed:
                    self.adapter.contacts[contact_name]['voltage'] = last_valid_voltage
                    if not cutback_config:
                        print(f"Non-convergence at {current_voltage:.4f} V. Stopping sweep.")
                        break
                    if consecutive_cutbacks < max_cutback:
                        v_prev = voltages[idx - 1] if idx > 0 else initial_v_prev
                        intermediate_v = v_prev + (current_voltage - v_prev) / cutback_ratio

                        if (
                            abs(current_voltage - v_prev) <= 1e-15
                            or intermediate_v == current_voltage
                            or intermediate_v == v_prev
                        ):
                            print(
                                f"Non-convergence at {current_voltage:.4f} V with no remaining "
                                f"voltage interval to cut back from {v_prev:.4f} V. Aborting sweep."
                            )
                            break

                        consecutive_cutbacks += 1
                        print(f"Non-convergence at {current_voltage:.4f}V.")
                        print(f"Inserting intermediate voltage: {intermediate_v:.4f}V (Cutback {consecutive_cutbacks}/{max_cutback})")
                        voltages.insert(idx, intermediate_v)
                        is_intermediate.insert(idx, True)
                        continue 
                    else:
                        print(f"Max cutbacks ({max_cutback}) reached at {current_voltage:.4f} V. Aborting sweep.")
                        break

                # --- 2. Success Path ---
                last_valid_voltage = current_voltage
                if not is_intermediate[idx]:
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
        except BaseException:
            self.adapter.contacts[contact_name]['voltage'] = initial_contact_voltage
            raise
                        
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
