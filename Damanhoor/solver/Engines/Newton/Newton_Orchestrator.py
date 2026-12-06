import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from Physics import constants
from Physics.state_dependent_models import StateDependentModels

# Import our high-performance modular Newton engines
from solver.Engines.Newton.Poisson_Newton import PoissonNewton
from solver.Engines.Newton.Electron_Newton import ElectronNewton
from solver.Engines.Newton.Hole_Newton import HoleNewton

class NewtonOrchestrator:
    """
    The high-level controller for the 2D Drift-Diffusion solver using Fully Coupled Newton-Raphson.
    Orchestrates the DeviceState, Physics Engines, and Static Blueprint Assembly.
    """
    def __init__(self, device_state, physics_engine, solving_variable, adapter):
        self.iterations_lim_reached = False
        self.physics_engine = physics_engine
        self.config = physics_engine.config
        self.solving_variable = solving_variable.upper()
        self.adapter = adapter
        
        # 1. Initialize the memory bank
        self.state = device_state
        
        # 2. Instantiate the mathematical engines
        self.poisson_engine = PoissonNewton(self.physics_engine, self.solving_variable, self.state)
        self.electron_engine = ElectronNewton(self.physics_engine, self.solving_variable, self.state)
        self.hole_engine = HoleNewton(self.physics_engine, self.solving_variable, self.state)
        
        # 3. Initialize state dependent physics 
        self.state_dependent_physics = StateDependentModels(self.state, self.config, self.adapter)

        # 4. STATIC TOPOLOGY HANDOFF
        # The orchestrator reaches into the engines ONCE to stitch together the global matrix blueprint.
        self.I_global = np.concatenate([
            self.poisson_engine.I_cached, 
            self.electron_engine.I_cached, 
            self.hole_engine.I_cached
        ])
        
        self.J_global = np.concatenate([
            self.poisson_engine.J_cached, 
            self.electron_engine.J_cached, 
            self.hole_engine.J_cached
        ])

    # ==========================================
    # Main Solver Routines
    # ==========================================
    def solve_newton_loop(self, max_iter=25, tol_phi=1e-5, tol_n_var=1e-5, tol_p_var=1e-5):
        """Executes the Fully Coupled Drift-Diffusion Newton-Raphson loop."""
        constants.SimState.T = constants.SimState.T
        VT = constants.SimState.VT
        N = self.state.N_unk

        # 1. Extract the initial state to local variables
        phi_curr = self.state.phi
        n_curr   = self.state.n
        p_curr   = self.state.p


        print("\nprev            psi     n      p     psi     n      p  ")
        print("direct          x      x      x     rhs    rhs    rhs ")

        # Convert absolute tolerances to log10 for the header row
        t_phi_log = np.log10(tol_phi) if tol_phi > 0 else -30.0
        t_n_log   = np.log10(tol_n_var) if tol_n_var > 0 else -30.0
        t_p_log   = np.log10(tol_p_var) if tol_p_var > 0 else -30.0
        print(f"   i      m {t_phi_log:6.2f}* {t_n_log:6.2f}* {t_p_log:6.2f}*")
        print("-" * 55)

      


        # var_n_curr , var_p_curr = self.update_solving_variable(phi_curr , n_curr, p_curr)

        
        for newton in range(1, max_iter + 1):
            
            # 2. Update Physics first using current variables
            transport_slopes = self.state_dependent_physics.update_all_state_dependent_models(
                phi_curr, n_curr, p_curr, linearize=True
            )
            electron_slopes, hole_slopes = transport_slopes if transport_slopes is not None else (None, None)
            
            # Sync local variables into state so the engines read the correct values
            self.state.phi = phi_curr
            self.state.n = n_curr
            self.state.p = p_curr

            # 3. Ask Engines for Physics (Calculates residuals and derivatives)
            F_psi, V_psi = self.poisson_engine.compute_equation(self.state)
            F_n, V_n = self.electron_engine.compute_equation(self.state, electron_slopes)
            F_p, V_p = self.hole_engine.compute_equation(self.state, hole_slopes)
            
            # 4. Assemble the Global System
            F_sys = np.zeros(3 * N)
            F_sys[0::3] = F_psi
            F_sys[1::3] = F_n
            F_sys[2::3] = F_p
            
            V_sys = np.concatenate([V_psi, V_n, V_p])
            if not (np.isfinite(F_sys).all() and np.isfinite(V_sys).all()):
                print("Newton failed: nonfinite residual or Jacobian.")
                self.iterations_lim_reached = True
                break

            J_sys = coo_matrix((V_sys, (self.I_global, self.J_global)), shape=(3*N, 3*N)).tocsr()
            
            # 5. Solve the Linear System
            # dx = spsolve(J_sys, -F_sys)

            try:
                dx = spsolve(J_sys, -F_sys)
            except (RuntimeError, MatrixRankWarning) as e:
                print(f"Newton failed: Jacobian factorization error: {e}")
                self.iterations_lim_reached = True
                break
            
            if not np.isfinite(dx).all():
                print("Newton failed: nonfinite linear solve.")
                self.iterations_lim_reached = True
                break

            dx_phi = dx[0::3]
            dx_var_n = dx[1::3]
            dx_var_p = dx[2::3]

            # # Clamp the potential update to prevent exponential explosions
            # max_step = 5.0 * constants.SimState.VT
            # dx_phi = np.clip(dx_phi, -max_step, max_step)




            ############## test damping factor for the coupled direction




            # In exponential carrier coordinates a large step can overflow or
            # deplete a node so far that the next Jacobian becomes singular.
            # Limit the coupled direction before applying the variable transform.
            max_step = 5.0 * VT
            step_fraction = 1.0
            if transport_slopes is not None and self.solving_variable in ('LOGARITHMIC', 'QUASI_FERMI'):
                if self.solving_variable == 'QUASI_FERMI':
                    log_n_step = (dx_phi - dx_var_n) / VT
                    log_p_step = (dx_var_p - dx_phi) / VT
                else:
                    log_n_step, log_p_step = dx_var_n, dx_var_p
                semi = self.state.non_oxide_idx
                largest_log_step = max(np.max(np.abs(log_n_step[semi]), initial=0.0),
                                       np.max(np.abs(log_p_step[semi]), initial=0.0))
                max_log_density_step = 2.0  # at most a factor of exp(2) in either density
                step_fraction = 1.0 / max(1.0, np.max(np.abs(dx_phi)) / max_step,
                                          largest_log_step / max_log_density_step)
                dx_phi = dx_phi * step_fraction
                dx_var_n = dx_var_n * step_fraction
                dx_var_p = dx_var_p * step_fraction
            else:
                dx_phi = np.clip(dx_phi, -max_step, max_step)








            
            phi_new = phi_curr + dx_phi

            # 7. Calculate Potential Error (Always absolute error in Volts)
            err_phi = np.max(np.abs(dx_phi))

            # ====================================================
            # VARIABLE TRANSFORMATIONS & DOMAIN-AWARE ERROR METRICS
            # ====================================================
            if self.solving_variable == 'LINEAR':
                n_new = n_curr + dx_var_n
                p_new = p_curr + dx_var_p
                
            elif self.solving_variable == 'LOGARITHMIC':
                n_new = n_curr * np.exp(dx_var_n)
                p_new = p_curr * np.exp(dx_var_p)
                
            elif self.solving_variable == 'QUASI_FERMI':
                # dx_var_n and dx_var_p represent Delta phi_n and Delta phi_p in Volts
                # dx_phi represents Delta psi in Volts
                
                # Direct exponential update bypassing logarithmic back-calculation
                n_new = n_curr * np.exp((dx_phi - dx_var_n) / VT)
                p_new = p_curr * np.exp((dx_var_p - dx_phi) / VT)
                
            elif self.solving_variable == 'SLOTBOOM':
                # dx_var_n and dx_var_p represent the additive linear steps Delta Phi_n and Delta Phi_p
                
                # Direct update bypassing explicit Slotboom back-calculation
                n_new = n_curr * np.exp(dx_phi / VT)  + self.state.nie * dx_var_n * np.exp(phi_new / VT)
                p_new = p_curr * np.exp(-dx_phi / VT) + self.state.nie * dx_var_p * np.exp(-phi_new / VT)
            




            # err_n = np.max(np.abs(n_new - n_curr) / np.maximum(n_curr, 4.5e13))
            # err_p = np.max(np.abs(p_new - p_curr) / np.maximum(p_curr, 4.5e13))

            if not (np.isfinite(phi_new).all() and np.isfinite(n_new).all() and np.isfinite(p_new).all()):
                print("Newton failed: nonfinite trial state.")
                self.iterations_lim_reached = True
                break

            err_n = np.max(np.abs(n_new - n_curr) / np.maximum(n_curr, 4.5e13))
            err_p = np.max(np.abs(p_new - p_curr) / np.maximum(p_curr, 4.5e13))


            # if newton == 5:
            #     p_rel = np.abs(p_new - p_curr) / np.maximum(p_curr, 4.5e13)
            #     idx = np.argmax(p_rel)
            #     print(f"Worst p node: idx={idx}, (ix={idx % self.state.Nx}, iy={idx // self.state.Nx}), "
            #         f"p={p_curr[idx]:.3e}, dphi={dx_phi[idx]:.3e}, dphip={dx_var_p[idx]:.3e}")

    
            # ... (Proceed with print statements and tolerance checks)

            # print(f"Iter {newton}: Error Phi = {err_phi:.2e}, Error n = {err_n:.2e}, Error p = {err_p:.2e}")

            # 8. Cycle the local variables for the next iteration
            phi_curr = phi_new
            n_curr =   n_new
            p_curr =   p_new




            # --- SILVACO-STYLE ROW LOGGING ---
            def format_silvaco_log(err, tol):
                # Clamp at 1e-30 to prevent log10(0) runtime warnings
                val = np.log10(err) if err > 1e-30 else -30.0
                # Add asterisk if convergence limit is met
                mark = "*" if err < tol else " "
                return f"{val:5.1f}{mark}"

            # log_phi = format_silvaco_log(err_phi, tol_phi)
            log_phi = format_silvaco_log(err_phi, tol_phi)
            log_n   = format_silvaco_log(err_n, tol_n_var)
            log_p   = format_silvaco_log(err_p, tol_p_var)

            # Print updates sequentially diagonally (j=1 Poisson, j=2 Electrons, j=3 Holes)
            print(f"{newton:4d}      N  {log_phi:<7}  {log_n:<7}  {log_p:<7}")





        
            # 9. Check Convergence
            if step_fraction == 1.0 and err_phi < tol_phi and err_n < tol_n_var and err_p < tol_p_var:
                print("-" * 55)
                break

                
            if newton == max_iter:
                self.iterations_lim_reached = True

        # 10. Loop Finished! Commit the final converged arrays to the actual memory bank
        self.state.phi = phi_curr
        self.state.n = n_curr
        self.state.p = p_curr

        # Final physics update for post-processing accuracy
        self.state_dependent_physics.update_all_state_dependent_models(
            self.state.phi, self.state.n, self.state.p
        )





    def update_solving_variable(self, phi_curr, n_curr, p_curr):

        VT = constants.SimState.VT

        n_oxide_mask = np.maximum( np.maximum (n_curr , 1e-10) , 1)
        p_oxide_mask = np.maximum( np.maximum (p_curr , 1e-10) , 1)

        nie_oxide_mask = np.maximum( self.state.nie , 1)

        if self.solving_variable == 'LINEAR':
            var_n_curr = n_curr
            var_p_curr = p_curr
        elif self.solving_variable == 'LOGARITHMIC':
            var_n_curr = np.log(n_oxide_mask)
            var_p_curr = np.log(p_oxide_mask)
        elif self.solving_variable == 'QUASI_FERMI':
            var_n_curr = phi_curr - VT*np.log(n_oxide_mask / nie_oxide_mask)
            var_p_curr = phi_curr + VT*np.log(p_oxide_mask / nie_oxide_mask)
        elif self.solving_variable == 'SLOTBOOM':
            var_n_curr = n_curr * (np.exp(-phi_curr / VT))
            var_p_curr = p_curr * (np.exp(phi_curr / VT))

        return var_n_curr , var_p_curr
