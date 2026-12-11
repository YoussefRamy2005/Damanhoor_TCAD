import warnings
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
        self.iterations_lim_reached = False
        constants.SimState.T = constants.SimState.T
        VT = constants.SimState.VT
        N = self.state.N_unk

        # 1. Snapshot initial state (for clean rollback on failure) and copy into trial variables
        phi_init = np.copy(self.state.phi)
        n_init   = np.copy(self.state.n)
        p_init   = np.copy(self.state.p)

        phi_curr = np.copy(phi_init)
        n_curr   = np.copy(n_init)
        p_curr   = np.copy(p_init)


        has_field_mobility = self.config.has_field_dependent_mobility
        allow_mob_derivs = has_field_mobility and self.config.linearize_field_mobility
        skip_deriv_iters = self.config.field_mobility_skip_derivative_iters
        adaptive_derivs = allow_mob_derivs and self.config.use_adaptive_field_mobility_derivatives

        orig_impact_enabled = bool(self.config.linear_impact_ionization)
        impact_warmup_iters = int(getattr(self.config, 'impact_ionization_warmup_iters', 3))
        impact_active = orig_impact_enabled and (impact_warmup_iters == 0)

        if self.config.field_dependent_mobility_zak:
            mob_name = "zak"
        elif self.config.field_dependent_mobility_quasi:
            mob_name = "quasi"
        elif self.config.field_dependent_mobility:
            mob_name = "efld"
        else:
            mob_name = "none"

        # Convert absolute tolerances to log10 for the header row
        t_phi_log = np.log10(tol_phi) if tol_phi > 0 else -30.0
        t_n_log   = np.log10(tol_n_var) if tol_n_var > 0 else -30.0
        t_p_log   = np.log10(tol_p_var) if tol_p_var > 0 else -30.0

        print(
            f"\nNewton settings: mob={mob_name} | lin={'ON' if self.config.linearize_field_mobility else 'OFF'} "
            f"| skip={skip_deriv_iters} | adaptive={'ON' if adaptive_derivs else 'OFF'} "
            f"| ii={'ON' if orig_impact_enabled else 'OFF'}(warm={impact_warmup_iters}) | var={self.solving_variable}"
        )
        print("prev            psi      n        p       sf        limit     raw|dln|  mob_d     ii")
        print(f"   i      m {t_phi_log:6.2f}*  {t_n_log:6.2f}*  {t_p_log:6.2f}*")
        print("-" * 92)

        def format_sf(val):
            return f"{val:.3f}" if val >= 0.01 else f"{val:.2e}"

        def format_raw_log(val):
            return f"{val:.2f}" if val < 100.0 else f"{val:.2e}"

        # If adaptive gating is enabled, wait for a calm step before turning derivatives on.
        adaptive_ready = not adaptive_derivs
        derivs_disabled_after_overshoot = False

        try:
            for newton in range(1, max_iter + 1):
                linearize_transport = (
                    allow_mob_derivs
                    and (newton > skip_deriv_iters)
                    and adaptive_ready
                    and not derivs_disabled_after_overshoot
                )
                if linearize_transport:
                    mob_d_status = "ON"
                elif not has_field_mobility:
                    mob_d_status = "OFF"
                elif not self.config.linearize_field_mobility:
                    mob_d_status = "OFF(cfg)"
                elif derivs_disabled_after_overshoot:
                    mob_d_status = "OFF(fb)"
                elif newton <= skip_deriv_iters:
                    mob_d_status = "OFF(skip)"
                else:
                    mob_d_status = "OFF(wait)"

                # Keep impact ionization disabled during initial warmup iterations
                # until abrupt contact voltage steps have diffused into the device.
                impact_active_this_iter = orig_impact_enabled and impact_active
                self.config.linear_impact_ionization = impact_active_this_iter
                if not orig_impact_enabled:
                    ii_status = "OFF"
                elif impact_active_this_iter:
                    ii_status = "ON"
                else:
                    ii_status = "OFF(warm)"

                # 2. Update Physics first using current variables
                transport_slopes = self.state_dependent_physics.update_all_state_dependent_models(
                    phi_curr, n_curr, p_curr, linearize=linearize_transport
                )
                electron_slopes, hole_slopes = transport_slopes if transport_slopes is not None else (None, None)
                
                # Sync local variables into state so the engines read the correct values
                self.state.phi = phi_curr
                self.state.n = n_curr
                self.state.p = p_curr

                # Compute coupled impact ionization and its 5-point-stencil derivatives once per iteration
                impact_data = self.physics_engine.get_newton_generation(
                    self.state,
                    electron_slopes=electron_slopes,
                    hole_slopes=hole_slopes,
                )

                # 3. Ask Engines for Physics (Calculates residuals and derivatives)
                F_psi, V_psi = self.poisson_engine.compute_equation(self.state)
                F_n, V_n = self.electron_engine.compute_equation(
                    self.state, electron_slopes, hole_slopes, impact_data=impact_data
                )
                F_p, V_p = self.hole_engine.compute_equation(
                    self.state, hole_slopes, electron_slopes, impact_data=impact_data
                )
                
                # 4. Assemble the Global System
                F_sys = np.zeros(3 * N)
                F_sys[0::3] = F_psi
                F_sys[1::3] = F_n
                F_sys[2::3] = F_p
                
                V_sys = np.concatenate([V_psi, V_n, V_p])
                if not (np.isfinite(F_sys).all() and np.isfinite(V_sys).all()):
                    if adaptive_derivs and linearize_transport:
                        print(f"{newton:4d}      N  RETRY (nonfinite residual/Jacobian) -> mob_d=OFF(fb)")
                        derivs_disabled_after_overshoot = True
                        continue
                    print("Newton failed: nonfinite residual or Jacobian.")
                    self.iterations_lim_reached = True
                    break

                J_sys = coo_matrix((V_sys, (self.I_global, self.J_global)), shape=(3*N, 3*N)).tocsr()
                
                # 5. Solve the Linear System
                # dx = spsolve(J_sys, -F_sys)

                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", MatrixRankWarning)
                        dx = spsolve(J_sys, -F_sys)
                except (RuntimeError, MatrixRankWarning) as e:
                    if adaptive_derivs and linearize_transport:
                        print(f"{newton:4d}      N  RETRY (factorization error: {e}) -> mob_d=OFF(fb)")
                        derivs_disabled_after_overshoot = True
                        continue
                    print(f"Newton failed: Jacobian factorization error: {e}")
                    self.iterations_lim_reached = True
                    break
                
                if not np.isfinite(dx).all():
                    if adaptive_derivs and linearize_transport:
                        print(f"{newton:4d}      N  RETRY (nonfinite linear solve) -> mob_d=OFF(fb)")
                        derivs_disabled_after_overshoot = True
                        continue
                    print("Newton failed: nonfinite linear solve.")
                    self.iterations_lim_reached = True
                    break

                dx_phi = dx[0::3]
                dx_var_n = dx[1::3]
                dx_var_p = dx[2::3]

                # In exponential carrier coordinates a large step can overflow or
                # deplete a node so far that the next Jacobian becomes singular.
                # Limit the coupled direction before applying the variable transform.
                max_step = 5.0 * VT
                raw_max_dphi = float(np.max(np.abs(dx_phi)))
                step_fraction = 1.0
                largest_log_step = 0.0
                limit_reason = "-"
                use_coupled_limiter = (
                    has_field_mobility
                    and not orig_impact_enabled
                    and self.solving_variable in ('LOGARITHMIC', 'QUASI_FERMI')
                )
                if use_coupled_limiter:
                    if self.solving_variable == 'QUASI_FERMI':
                        log_n_step = (dx_phi - dx_var_n) / VT
                        log_p_step = (dx_var_p - dx_phi) / VT
                    else:
                        log_n_step, log_p_step = dx_var_n, dx_var_p
                    semi = self.state.non_oxide_idx
                    max_ln_n = float(np.max(np.abs(log_n_step[semi]), initial=0.0))
                    max_ln_p = float(np.max(np.abs(log_p_step[semi]), initial=0.0))
                    largest_log_step = max(max_ln_n, max_ln_p)
                    max_log_density_step = 2.0  # at most a factor of exp(2) in either density
                    phi_ratio = raw_max_dphi / max_step
                    n_ratio = max_ln_n / max_log_density_step
                    p_ratio = max_ln_p / max_log_density_step
                    max_ratio = max(1.0, phi_ratio, n_ratio, p_ratio)
                    step_fraction = 1.0 / max_ratio
                    if step_fraction < 1.0:
                        if phi_ratio >= n_ratio and phi_ratio >= p_ratio:
                            limit_reason = "dphi"
                        elif n_ratio >= p_ratio:
                            limit_reason = "dln_n"
                        else:
                            limit_reason = "dln_p"
                    if adaptive_derivs and linearize_transport and step_fraction < 1.0:
                        # Exact mobility derivatives overshot; retry cleanly with lagged Jacobian.
                        print(
                            f"{newton:4d}      N  RETRY (overshoot: sf={format_sf(step_fraction)}, "
                            f"limit={limit_reason}, raw|dln|={format_raw_log(largest_log_step)}) -> mob_d=OFF(fb)"
                        )
                        derivs_disabled_after_overshoot = True
                        continue
                    dx_phi = dx_phi * step_fraction
                    dx_var_n = dx_var_n * step_fraction
                    dx_var_p = dx_var_p * step_fraction
                else:
                    if self.solving_variable in ('LOGARITHMIC', 'QUASI_FERMI'):
                        # Compute raw log-density steps BEFORE clipping dx_phi so that
                        # quasi-Fermi shifts (dx_phi_raw - dx_var_n) stay consistent with
                        # charge neutrality when dx_phi is clipped, regardless of II state.
                        max_log_elem = 5.0 if orig_impact_enabled else 8.0
                        semi = self.state.non_oxide_idx
                        if self.solving_variable == 'QUASI_FERMI':
                            log_n_raw = (dx_phi - dx_var_n) / VT
                            log_p_raw = (dx_var_p - dx_phi) / VT
                        else:
                            log_n_raw, log_p_raw = dx_var_n, dx_var_p
                        largest_log_step = max(
                            float(np.max(np.abs(log_n_raw[semi]), initial=0.0)),
                            float(np.max(np.abs(log_p_raw[semi]), initial=0.0)),
                        )
                        if raw_max_dphi > max_step:
                            limit_reason = "clip_phi"
                        elif largest_log_step > max_log_elem:
                            limit_reason = "clip_ln"
                        dx_phi = np.clip(dx_phi, -max_step, max_step)
                        log_n_clamped = np.clip(log_n_raw, -max_log_elem, max_log_elem)
                        log_p_clamped = np.clip(log_p_raw, -max_log_elem, max_log_elem)
                        if self.solving_variable == 'QUASI_FERMI':
                            dx_var_n = dx_phi - VT * log_n_clamped
                            dx_var_p = dx_phi + VT * log_p_clamped
                        else:
                            dx_var_n = log_n_clamped
                            dx_var_p = log_p_clamped
                    else:
                        if raw_max_dphi > max_step:
                            limit_reason = "clip_phi"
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
                    n_new = np.maximum(n_curr * np.exp(dx_var_n), 1e-100)
                    p_new = np.maximum(p_curr * np.exp(dx_var_p), 1e-100)
                    
                elif self.solving_variable == 'QUASI_FERMI':
                    # dx_var_n and dx_var_p represent Delta phi_n and Delta phi_p in Volts
                    # dx_phi represents Delta psi in Volts
                    
                    # Direct exponential update bypassing logarithmic back-calculation
                    n_new = np.maximum(n_curr * np.exp((dx_phi - dx_var_n) / VT), 1e-100)
                    p_new = np.maximum(p_curr * np.exp((dx_var_p - dx_phi) / VT), 1e-100)
                    
                elif self.solving_variable == 'SLOTBOOM':
                    # dx_var_n and dx_var_p represent the additive linear steps Delta Phi_n and Delta Phi_p
                    # Evaluate only on semiconductor nodes so large oxide potentials never trigger 0 * exp(phi/VT) = NaN.
                    semi = self.state.non_oxide_idx
                    n_new = np.zeros_like(n_curr)
                    p_new = np.zeros_like(p_curr)
                    n_new[semi] = n_curr[semi] * np.exp(dx_phi[semi] / VT) + self.state.nie[semi] * dx_var_n[semi] * np.exp(phi_new[semi] / VT)
                    p_new[semi] = p_curr[semi] * np.exp(-dx_phi[semi] / VT) + self.state.nie[semi] * dx_var_p[semi] * np.exp(-phi_new[semi] / VT)

                n_new[self.state.oxide_idx] = 0.0
                p_new[self.state.oxide_idx] = 0.0
                




                # err_n = np.max(np.abs(n_new - n_curr) / np.maximum(n_curr, 4.5e13))
                # err_p = np.max(np.abs(p_new - p_curr) / np.maximum(p_curr, 4.5e13))

                if not (np.isfinite(phi_new).all() and np.isfinite(n_new).all() and np.isfinite(p_new).all()):
                    print("Newton failed: nonfinite trial state.")
                    self.iterations_lim_reached = True
                    break

                err_n = np.max(np.abs(n_new - n_curr) / np.maximum(n_curr, 4.5e13))
                err_p = np.max(np.abs(p_new - p_curr) / np.maximum(p_curr, 4.5e13))

                # 8. Cycle the local variables for the next iteration
                phi_curr = phi_new
                n_curr =   n_new
                p_curr =   p_new

                if (
                    adaptive_derivs
                    and not adaptive_ready
                    and not derivs_disabled_after_overshoot
                    and step_fraction == 1.0
                    and err_phi < VT
                    and err_n < 0.1
                    and err_p < 0.1
                    and largest_log_step < 1.0
                ):
                    adaptive_ready = True
                    if newton >= skip_deriv_iters:
                        mob_d_status = f"{mob_d_status}->ON"

                # Enable impact ionization once the contact voltage jump has diffused
                # into the interior (or the no-impact state has already converged).
                no_impact_converged = (
                    step_fraction == 1.0
                    and err_phi < tol_phi
                    and err_n < tol_n_var
                    and err_p < tol_p_var
                )
                if orig_impact_enabled and not impact_active:
                    if no_impact_converged or (
                        newton >= impact_warmup_iters
                        and step_fraction == 1.0
                        and raw_max_dphi < max_step
                    ):
                        impact_active = True
                        ii_status = f"{ii_status}->ON"

                # --- SILVACO-STYLE ROW LOGGING ---
                def format_silvaco_log(err, tol):
                    # Clamp at 1e-30 to prevent log10(0) runtime warnings
                    val = np.log10(err) if err > 1e-30 else -30.0
                    # Add asterisk if convergence limit is met
                    mark = "*" if err < tol else " "
                    return f"{val:5.1f}{mark}"

                log_phi = format_silvaco_log(err_phi, tol_phi)
                log_n   = format_silvaco_log(err_n, tol_n_var)
                log_p   = format_silvaco_log(err_p, tol_p_var)

                print(
                    f"{newton:4d}      N  {log_phi:<7}  {log_n:<7}  {log_p:<7}  "
                    f"{format_sf(step_fraction):<8}  {limit_reason:<8}  {format_raw_log(largest_log_step):<8}  "
                    f"{mob_d_status:<8}  {ii_status}"
                )

                # 9. Check Convergence (never declare convergence before impact ionization is active)
                if (
                    (not orig_impact_enabled or impact_active_this_iter)
                    and step_fraction == 1.0
                    and err_phi < tol_phi
                    and err_n < tol_n_var
                    and err_p < tol_p_var
                ):
                    print("-" * 92)
                    break
                    
                if newton == max_iter:
                    self.iterations_lim_reached = True
        finally:
            self.config.linear_impact_ionization = orig_impact_enabled

        # 10. Commit only on convergence; restore initial state on failure so trial arrays do not leak.
        if self.iterations_lim_reached:
            self.state.phi = phi_init
            self.state.n = n_init
            self.state.p = p_init
        else:
            self.state.phi = phi_curr
            self.state.n = n_curr
            self.state.p = p_curr

        # Refresh physics models for the kept state (post-processing or clean rollback)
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