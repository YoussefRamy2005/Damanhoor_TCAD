import numpy as np
from Physics import constants
from Physics.state_dependent_models import StateDependentModels

# Import our new modular engines
from solver.Device_State import DeviceState
from solver.Engines.Gummel.Poisson_Engine import PoissonEngine
from solver.Engines.Gummel.Continuity_Engine import ContinuityEngine
from solver.Engines.rhs_utils import (
    DEFAULT_CLIMIT,
    DEFAULT_TOL_CARRIER_RHS,
    DEFAULT_TOL_PHI_RHS,
    DEFAULT_TOL_RHS_REL,
    RHSStatus,
    build_rhs_config,
    compute_carrier_floor,
    compute_carrier_x_errors,
    evaluate_rhs_residual,
    format_silvaco_log,
)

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
        self.state_dependent_physics = StateDependentModels(self.state, self.physics_engine.config, self.adapter)
        self.last_rhs_errors = (float("inf"), float("inf"), float("inf"))

    # ==========================================
    # Main Solver Loop
    # ==========================================
    def solve_gummel_loop(
        self,
        max_iter=1000,
        tol_phi=1e-5,
        tol_n=1e-4,
        tol_p=1e-4,
        tol_phi_rhs=DEFAULT_TOL_PHI_RHS,
        tol_n_rhs=DEFAULT_TOL_CARRIER_RHS,
        tol_p_rhs=DEFAULT_TOL_CARRIER_RHS,
        tol_rhs_rel=DEFAULT_TOL_RHS_REL,
        climit=DEFAULT_CLIMIT,
        clim_dd=None,
    ):
        """Executes the coupled Drift-Diffusion Newton-Gummel loop."""
        self.iterations_lim_reached = False
        constants.SimState.T = constants.SimState.T
        constants.SimState.VT = constants.SimState.VT

        rhs_cfg = build_rhs_config(self.state, tol_phi_rhs, tol_n_rhs, tol_p_rhs, tol_rhs_rel)
        carrier_floor = compute_carrier_floor(
            self.state, self.physics_engine, climit=climit, clim_dd=clim_dd
        )
        self._print_header(tol_phi, tol_n, tol_p, rhs_cfg)
        print_counter = 1

        # 1. Extract the initial state to local variables
        phi_curr = np.copy(self.state.phi)
        n_curr   = np.copy(self.state.n)
        p_curr   = np.copy(self.state.p)

        for gummel in range(1, max_iter + 1):
            # 2. Solve Poisson
            self.poisson_engine.current_gummel_iter = gummel
            self.poisson_engine.print_counter = print_counter
            phi_new, n_inter, p_inter, err_phi = self.poisson_engine.solve_gummel_step(
                self.state,
                phi_curr, n_curr, p_curr,
                max_iter=7,
                tol_x=tol_phi, tol_rhs=tol_phi_rhs, tol_rhs_rel=tol_rhs_rel,
            )
            print_counter = self.poisson_engine.print_counter

            # 3. Update Physics (Prevents the Ping-Pong Freeze bug)
            self.state_dependent_physics.update_all_state_dependent_models(phi_new, n_inter, p_inter)

            # 4. Solve Continuity
            n_new = self.continuity_engine.solve_electrons(self.state, phi_new, n_inter, p_inter)
            p_new = self.continuity_engine.solve_holes(self.state, phi_new, n_inter, p_inter)
            n_new[self.state.oxide_idx] = 0.0
            p_new[self.state.oxide_idx] = 0.0

            # 5. Compute Step Deltas (X-norm) & Equation Residuals (RHS-norm)
            err_n, err_p = compute_carrier_x_errors(
                self.state, n_curr, p_curr, n_new, p_new, carrier_floor
            )
            rhs = self._compute_rhs_status(phi_new, n_new, p_new, rhs_cfg)

            print_counter = self._log_continuity_rows(
                gummel, print_counter, err_n, err_p, tol_n, tol_p, rhs, rhs_cfg
            )

            # 6. Cycle variables and check convergence
            phi_curr, n_curr, p_curr = phi_new, n_new, p_new
            x_ok = (err_phi < tol_phi) and (err_n < tol_n) and (err_p < tol_p)
            if x_ok and rhs.all_ok:
                print("-" * 61)
                break

            if gummel == max_iter:
                self.iterations_lim_reached = True

            self.state.phi = phi_curr
            self.state.n = n_curr
            self.state.p = p_curr

        # 7. Commit the final converged arrays and refresh physics
        self.state.phi = phi_curr
        self.state.n = n_curr
        self.state.p = p_curr
        self.state_dependent_physics.update_all_state_dependent_models(
            self.state.phi, self.state.n, self.state.p
        )

    # ==========================================
    # RHS Residual Verification
    # ==========================================
    def _compute_rhs_status(self, phi_new, n_new, p_new, rhs_cfg):
        """Evaluate Poisson (inner) and Continuity (outer) RHS residuals."""
        if (
            self.physics_engine.config.field_dependent_mobility_quasi
            or self.physics_engine.config.field_dependent_mobility_zak
        ):
            self.state_dependent_physics.update_all_state_dependent_models(phi_new, n_new, p_new)

        F_n, scale_n = self.continuity_engine.compute_electron_residual(
            self.state, phi_new, n_new, p_new
        )
        F_p, scale_p = self.continuity_engine.compute_hole_residual(
            self.state, phi_new, n_new, p_new
        )
        err_n_rhs, n_rhs_ok = evaluate_rhs_residual(
            F_n, rhs_cfg.area_um, rhs_cfg.n_abs, scale=scale_n, rtol=rhs_cfg.rtol
        )
        err_p_rhs, p_rhs_ok = evaluate_rhs_residual(
            F_p, rhs_cfg.area_um, rhs_cfg.p_abs, scale=scale_p, rtol=rhs_cfg.rtol
        )
        status = RHSStatus(
            err_phi=self.poisson_engine.last_err_rhs,
            phi_ok=self.poisson_engine.last_rhs_converged,
            err_n=err_n_rhs,
            n_ok=n_rhs_ok,
            err_p=err_p_rhs,
            p_ok=p_rhs_ok,
        )
        self.last_rhs_errors = status.errors
        return status

    # ==========================================
    # Silvaco-Style Logging
    # ==========================================
    @staticmethod
    def _print_header(tol_phi, tol_n, tol_p, rhs_cfg):
        print("\nprev            psi     n      p     psi     n      p  ")
        print("direct          x      x      x     rhs    rhs    rhs ")
        t_phi_log = np.log10(tol_phi) if tol_phi > 0 else -30.0
        t_n_log   = np.log10(tol_n) if tol_n > 0 else -30.0
        t_p_log   = np.log10(tol_p) if tol_p > 0 else -30.0
        print(
            f"   i    j  m {t_phi_log:6.2f}* {t_n_log:6.2f}* {t_p_log:6.2f}* "
            f"{rhs_cfg.phi_log:6.2f}* {rhs_cfg.n_log:6.2f}* {rhs_cfg.p_log:6.2f}*"
        )
        print("-" * 61)

    @staticmethod
    def _log_continuity_rows(gummel, print_counter, err_n, err_p, tol_n, tol_p, rhs, rhs_cfg):
        log_n     = format_silvaco_log(err_n, tol_n)
        log_p     = format_silvaco_log(err_p, tol_p)
        log_n_rhs = format_silvaco_log(rhs.err_n, rhs_cfg.n_abs, converged=rhs.n_ok)
        log_p_rhs = format_silvaco_log(rhs.err_p, rhs_cfg.p_abs, converged=rhs.p_ok)
        print(f"{gummel:4d} {print_counter:4d}  G         {log_n:>7}                 {log_n_rhs:>7}")
        print_counter += 1
        print(f"{gummel:4d} {print_counter:4d}  G                 {log_p:>7}                 {log_p_rhs:>7}")
        print_counter += 1
        return print_counter