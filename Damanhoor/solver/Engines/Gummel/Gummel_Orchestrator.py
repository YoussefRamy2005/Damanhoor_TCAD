import numpy as np
from Physics import constants
from Physics.state_dependent_models import StateDependentModels

# Import our new modular engines
from solver.Device_State import DeviceState
from solver.Engines.Gummel.Poisson_Engine import PoissonEngine
from solver.Engines.Gummel.Continuity_Engine import ContinuityEngine

class GummelOrchestrator:
    """
    The high-level controller for the 2D Drift-Diffusion solver.
    Orchestrates the DeviceState, PoissonEngine, and ContinuityEngine to 
    execute the decoupled Newton-Gummel loop.
    """
    def __init__(self, device_state, physics_engine, solving_variable, adapter):
        self.iterations_lim_reached = False
        self.physics_engine = physics_engine
        self.solving_variable = solving_variable.upper()
        self.adapter = adapter
        
        # 1. Initialize the memory bank
        self.state = device_state
        
        # 2. Instantiate the mathematical engines
        self.poisson_engine = PoissonEngine(self.physics_engine)
        self.continuity_engine = ContinuityEngine(self.physics_engine)
        
        # 3. Initialize state dependent physics 
        # Note: You will need to slightly update StateDependentModels to accept 
        # `self.state` instead of `self` so it updates the arrays in the new memory bank.
        self.state_dependent_physics = StateDependentModels(self.state, self.physics_engine.config, self.adapter)


    # ==========================================
    # Main Solver Routines
    # ==========================================
    def solve_gummel_loop(self, max_iter=1000, tol_phi=1e-5, tol_n=1e-4, tol_p=1e-4, tol_phi_rhs=-26, tol_n_rhs=-17.3, tol_p_rhs=-17.3):
        """Executes the coupled Drift-Diffusion Newton-Gummel loop."""

        # --- SILVACO-STYLE HEADER ---
        print("\nprev            psi     n      p     psi     n      p  ")
        print("direct          x      x      x     rhs    rhs    rhs ")
        
        # Convert absolute tolerances to log10 for the header row
        t_phi_log = np.log10(tol_phi) if tol_phi > 0 else -30.0
        t_n_log   = np.log10(tol_n) if tol_n > 0 else -30.0
        t_p_log   = np.log10(tol_p) if tol_p > 0 else -30.0
        t_phi_rhs_log = (tol_phi_rhs) 
        t_n_rhs_log   = (tol_n_rhs) 
        t_p_rhs_log   = (tol_p_rhs) 
        print(f"   i    j  m {t_phi_log:6.2f}* {t_n_log:6.2f}* {t_p_log:6.2f}* {t_phi_rhs_log:6.2f}* {t_n_rhs_log:6.2f}* {t_p_rhs_log:6.2f}*")
        print("-" * 55)

        print_counter = 1


        constants.SimState.T = constants.SimState.T
        constants.SimState.VT = constants.SimState.VT

        # 1. Extract the initial state to local variables
        phi_curr = np.copy(self.state.phi)
        n_curr   = np.copy(self.state.n)
        p_curr   = np.copy(self.state.p)
        
        for gummel in range(1, max_iter + 1):
            
            # 2. Solve Poisson (returns phi_new, does not overwrite state yet)
            self.poisson_engine.current_gummel_iter = gummel
            self.poisson_engine.print_counter = print_counter
            phi_new, n_inter, p_inter, err_phi = self.poisson_engine.solve_gummel_step(
                self.state, 
                phi_curr, n_curr, p_curr, 
                max_iter=7, 
                tol_x=tol_phi, tol_rhs=tol_phi_rhs)

            print_counter = self.poisson_engine.print_counter # update print_counter for next iterations

            # p_inter = p_curr
            # n_inter = n_curr
            
            # 3. Update Physics (Prevents the Ping-Pong Freeze bug)
            self.state_dependent_physics.update_all_state_dependent_models(phi_new, n_inter, p_inter)
            
            # 4. Solve Continuity (Returns new arrays, does not overwrite state yet)
            n_new = self.continuity_engine.solve_electrons(self.state, phi_new, n_inter, p_inter)
            p_new = self.continuity_engine.solve_holes(self.state, phi_new, n_inter, p_inter)
            n_new[self.state.oxide_idx] = 0.0
            p_new[self.state.oxide_idx] = 0.0
            
            # 5. Calculate Errors
            # err_phi = np.max(np.abs(phi_new - phi_curr) / np.maximum(np.abs(phi_new) , 1.0))
            # err_phi = np.max(np.abs(phi_new - phi_curr))
            err_n =   np.max(np.abs(n_new - n_inter) / np.maximum(n_inter, 4.5e13))
            err_p =   np.max(np.abs(p_new - p_inter) / np.maximum(p_inter, 4.5e13))



            # --- SILVACO-STYLE ROW LOGGING ---
            def format_silvaco_log(err, tol):
                # Clamp at 1e-30 to prevent log10(0) runtime warnings
                val = np.log10(err) if err > 1e-30 else -30.0
                # Add asterisk if convergence limit is met
                mark = "*" if err < tol else " "
                return f"{val:5.1f}{mark}"

            # log_phi = format_silvaco_log(err_phi, tol_phi)
            log_n   = format_silvaco_log(err_n, tol_n)
            log_p   = format_silvaco_log(err_p, tol_p)

            # Print updates sequentially diagonally (j=1 Poisson, j=2 Electrons, j=3 Holes)
            print(f"{gummel:4d}    {print_counter}  G         {log_n:<7}")
            print_counter += 1
            print(f"{gummel:4d}    {print_counter}  G                {log_p:<7}")
            print_counter += 1


            # 6. Cycle the local variables for the next iteration
            phi_curr = phi_new
            n_curr =   n_new
            p_curr =   p_new
            
            # 7. Check Convergence
            if err_phi < tol_phi and err_n < tol_n and err_p < tol_p:
                print("-" * 55)
                break
                
            if gummel == max_iter:
                self.iterations_lim_reached = True


            self.state.phi = phi_curr
            self.state.n = n_curr
            self.state.p = p_curr


        # 8. Loop Finished! Commit the final converged arrays to the actual memory bank
        self.state.phi = phi_curr
        self.state.n = n_curr
        self.state.p = p_curr

        # Final physics update for post-processing accuracy
        self.state_dependent_physics.update_all_state_dependent_models(
            self.state.phi, self.state.n, self.state.p
        )






# import numpy as np
# from Physics import constants
# from Physics.state_dependent_models import StateDependentModels

# # Import our new modular engines
# from solver.Device_State import DeviceState
# from solver.Engines.Gummel.Poisson_Engine import PoissonEngine
# from solver.Engines.Gummel.Continuity_Engine import ContinuityEngine

# class GummelOrchestrator:
#     """
#     The high-level controller for the 2D Drift-Diffusion solver.
#     Orchestrates the DeviceState, PoissonEngine, and ContinuityEngine to 
#     execute the decoupled Newton-Gummel loop.
#     """
#     def __init__(self, device_state, physics_engine, solving_variable, adapter):
#         self.iterations_lim_reached = False
#         self.physics_engine = physics_engine
#         self.solving_variable = solving_variable.upper()
#         self.adapter = adapter
        
#         # 1. Initialize the memory bank
#         self.state = device_state
        
#         # 2. Instantiate the mathematical engines
#         self.poisson_engine = PoissonEngine(self.physics_engine)
#         self.continuity_engine = ContinuityEngine(self.physics_engine)
        
#         # 3. Initialize state dependent physics 
#         # Note: You will need to slightly update StateDependentModels to accept 
#         # `self.state` instead of `self` so it updates the arrays in the new memory bank.
#         self.state_dependent_physics = StateDependentModels(self.state, self.physics_engine.config, self.adapter)


#     # ==========================================
#     # Main Solver Routines
#     # ==========================================
#     def solve_gummel_loop(self, max_iter=40, tol_phi=1e-5, tol_n=1e-4, tol_p=1e-4):
#         """Executes the coupled Drift-Diffusion Newton-Gummel loop."""

#         # --- SILVACO-STYLE HEADER ---
#         print("\nprev            psi     n      p     psi     n      p  ")
#         print("direct          x      x      x     rhs    rhs    rhs ")
        
#         # Convert absolute tolerances to log10 for the header row
#         t_phi_log = np.log10(tol_phi) if tol_phi > 0 else -30.0
#         t_n_log   = np.log10(tol_n) if tol_n > 0 else -30.0
#         t_p_log   = np.log10(tol_p) if tol_p > 0 else -30.0
#         print(f"   i    j  m {t_phi_log:6.2f}* {t_n_log:6.2f}* {t_p_log:6.2f}*")
#         print("-" * 55)

#         print_counter = 1


#         constants.SimState.T = constants.SimState.T
#         constants.SimState.VT = constants.SimState.VT

#         # 1. Extract the initial state to local variables
#         phi_curr = np.copy(self.state.phi)
#         n_curr   = np.copy(self.state.n)
#         p_curr   = np.copy(self.state.p)
        
#         for gummel in range(1, max_iter + 1):
            
#             # 2. Solve Poisson (returns phi_new, does not overwrite state yet)
#             self.poisson_engine.current_gummel_iter = gummel
#             self.poisson_engine.print_counter = print_counter
#             phi_new,skip, skip2, err_phi = self.poisson_engine.solve_gummel_step(self.state, phi_curr, n_curr, p_curr, max_iter=7, tol_x=tol_phi)

#             print_counter = self.poisson_engine.print_counter # update print_counter for next iterations

            
            
#             # 3. Update Physics (Prevents the Ping-Pong Freeze bug)
#             self.state_dependent_physics.update_all_state_dependent_models(phi_new, n_curr, p_curr)
            
#             # 4. Solve Continuity (Returns new arrays, does not overwrite state yet)
#             n_new = self.continuity_engine.solve_electrons(self.state, phi_new, n_curr, p_curr)
#             p_new = self.continuity_engine.solve_holes(self.state, phi_new, n_curr, p_curr)
            
#             # 5. Calculate Errors
#             err_phi = np.max(np.abs(phi_new - phi_curr) / np.maximum(np.abs(phi_new) , 1.0))
#             err_n =   np.max(np.abs(n_new - n_curr) / np.maximum(n_curr, 4.5e13))
#             err_p =   np.max(np.abs(p_new - p_curr) / np.maximum(p_curr, 4.5e13))



#             # --- SILVACO-STYLE ROW LOGGING ---
#             def format_silvaco_log(err, tol):
#                 # Clamp at 1e-30 to prevent log10(0) runtime warnings
#                 val = np.log10(err) if err > 1e-30 else -30.0
#                 # Add asterisk if convergence limit is met
#                 mark = "*" if err < tol else " "
#                 return f"{val:5.1f}{mark}"

#             # log_phi = format_silvaco_log(err_phi, tol_phi)
#             log_n   = format_silvaco_log(err_n, tol_n)
#             log_p   = format_silvaco_log(err_p, tol_p)

#             # Print updates sequentially diagonally (j=1 Poisson, j=2 Electrons, j=3 Holes)
#             print(f"{gummel:4d}    {print_counter}  G         {log_n:<7}")
#             print_counter += 1
#             print(f"{gummel:4d}    {print_counter}  G                {log_p:<7}")
#             print_counter += 1


#             # 6. Cycle the local variables for the next iteration
#             phi_curr = phi_new
#             n_curr =   n_new
#             p_curr =   p_new
            
#             # 7. Check Convergence
#             if err_phi < tol_phi and err_n < tol_n and err_p < tol_p:
#                 print("-" * 55)
#                 break
                
#             if gummel == max_iter:
#                 self.iterations_lim_reached = True


#         # 8. Loop Finished! Commit the final converged arrays to the actual memory bank
#         self.state.phi = phi_curr
#         self.state.n = n_curr
#         self.state.p = p_curr

#         # Final physics update for post-processing accuracy
#         self.state_dependent_physics.update_all_state_dependent_models(
#             self.state.phi, self.state.n, self.state.p
#         )