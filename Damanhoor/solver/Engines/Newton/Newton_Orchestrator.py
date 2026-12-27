import numpy as np

from Physics import constants
from Physics.state_dependent_models import StateDependentModels

# Coupled Newton PDE engines
from solver.Engines.Newton.Poisson_Newton import PoissonNewton
from solver.Engines.Newton.Electron_Newton import ElectronNewton
from solver.Engines.Newton.Hole_Newton import HoleNewton

# Newton helpers (linear solver, step control, continuation policies, logging)
from solver.Engines.Newton.Helpers import Newton_Logger as logger
from solver.Engines.Newton.Helpers.Newton_Linear_Solver import NewtonLinearSolver
from solver.Engines.Newton.Helpers.Newton_Policies import (
    ImpactWarmupPolicy,
    MobilityDerivativePolicy,
)
from solver.Engines.Newton.Helpers.Newton_Step_Control import (
    apply_variable_update,
    limit_newton_step,
)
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
)


class NewtonOrchestrator:
    """
    High-level controller for the 2D Drift-Diffusion Fully Coupled Newton-Raphson solver.
    Orchestrates the PDE engines, state-dependent physics, linear solver, step control,
    continuation policies, and convergence verification.
    """
    def __init__(self, device_state, physics_engine, solving_variable, adapter):
        self.iterations_lim_reached = False
        self.physics_engine = physics_engine
        self.config = physics_engine.config
        self.solving_variable = solving_variable.upper()
        self.adapter = adapter
        self.state = device_state

        # 1. Instantiate the coupled PDE engines
        self.poisson_engine = PoissonNewton(self.physics_engine, self.solving_variable, self.state)
        self.electron_engine = ElectronNewton(self.physics_engine, self.solving_variable, self.state)
        self.hole_engine = HoleNewton(self.physics_engine, self.solving_variable, self.state)

        # 2. Initialize state-dependent transport physics
        self.state_dependent_physics = StateDependentModels(self.state, self.config, self.adapter)
        self.last_rhs_errors = (float("inf"), float("inf"), float("inf"))

        # 3. Static sparsity handoff to the linear solver
        self.I_global = np.concatenate([
            self.poisson_engine.I_cached,
            self.electron_engine.I_cached,
            self.hole_engine.I_cached,
        ])
        self.J_global = np.concatenate([
            self.poisson_engine.J_cached,
            self.electron_engine.J_cached,
            self.hole_engine.J_cached,
        ])
        self.linear_solver = NewtonLinearSolver(self.I_global, self.J_global, self.state.N_unk)

    # ==========================================
    # Main Solver Loop
    # ==========================================
    def solve_newton_loop(
        self, max_iter=25,
        tol_phi=1e-5, tol_n_var=1e-5, tol_p_var=1e-5,
        tol_phi_rhs=DEFAULT_TOL_PHI_RHS, tol_n_rhs=DEFAULT_TOL_CARRIER_RHS, tol_p_rhs=DEFAULT_TOL_CARRIER_RHS,
        tol_rhs_rel=DEFAULT_TOL_RHS_REL,
        climit=DEFAULT_CLIMIT, clim_dd=None,
    ):
        """Executes the Fully Coupled Drift-Diffusion Newton-Raphson loop."""
        self.iterations_lim_reached = False
        VT = constants.SimState.VT

        phi_curr = self.state.phi
        n_curr   = self.state.n
        p_curr   = self.state.p

        mob_policy = MobilityDerivativePolicy(self.config)
        ii_policy = ImpactWarmupPolicy(self.config)
        rhs_cfg = build_rhs_config(self.state, tol_phi_rhs, tol_n_rhs, tol_p_rhs, tol_rhs_rel)
        carrier_floor = compute_carrier_floor(
            self.state, self.physics_engine, climit=climit, clim_dd=clim_dd
        )

        logger.print_header(
            self.config, self.solving_variable, tol_phi, tol_n_var, tol_p_var,
            rhs_cfg, mob_policy, ii_policy,
        )

        try:
            for newton in range(1, max_iter + 1):
                linearize_transport, mob_d_status = mob_policy.begin_iter(newton)
                _, ii_status = ii_policy.begin_iter()

                # 1. Assemble coupled equations and solve linear system
                dx, fail_reason = self._assemble_and_solve_step(
                    phi_curr, n_curr, p_curr, linearize_transport
                )
                if dx is None:
                    if mob_policy.should_retry_on_failure(linearize_transport):
                        logger.log_retry_failure(newton, fail_reason)
                        continue
                    logger.log_failure(fail_reason)
                    self.iterations_lim_reached = True
                    break

                # 2. Damp / clamp Newton step
                step = limit_newton_step(
                    dx, self.state, self.solving_variable, VT,
                    has_field_mobility=mob_policy.has_field_mobility,
                    use_elementwise_clamp=ii_policy.orig_enabled,
                )
                if mob_policy.should_retry_on_overshoot(linearize_transport, step['step_fraction']):
                    logger.log_retry_overshoot(newton, step)
                    continue

                # 3. Apply coordinate update and verify finiteness
                phi_new, n_new, p_new = apply_variable_update(
                    self.state, self.solving_variable,
                    phi_curr, n_curr, p_curr,
                    step['dx_phi'], step['dx_var_n'], step['dx_var_p'], VT,
                )
                if not (np.isfinite(phi_new).all() and np.isfinite(n_new).all() and np.isfinite(p_new).all()):
                    logger.log_failure("nonfinite trial state")
                    self.iterations_lim_reached = True
                    break

                # 4. Evaluate X-norm step errors, advance iterate, and compute RHS residuals
                err_phi, err_n, err_p = self._compute_x_errors(
                    step['dx_phi'], n_curr, p_curr, n_new, p_new, carrier_floor
                )
                phi_curr, n_curr, p_curr = phi_new, n_new, p_new
                rhs = self._compute_rhs_status(phi_curr, n_curr, p_curr, rhs_cfg)

                # 5. Update continuation policies and log iteration
                mob_d_status = mob_policy.update_after_step(
                    newton, step, err_phi, err_n, err_p, VT, mob_d_status
                )
                x_ok = (
                    step['step_fraction'] == 1.0
                    and err_phi < tol_phi
                    and err_n < tol_n_var
                    and err_p < tol_p_var
                )
                ii_status = ii_policy.update_after_step(newton, x_ok, step, VT, ii_status)

                logger.log_iteration(
                    newton, err_phi, err_n, err_p, tol_phi, tol_n_var, tol_p_var,
                    rhs, rhs_cfg, step, mob_d_status, ii_status,
                )

                # 6. Check convergence (X-norm AND RHS-norm; never converge before II is active)
                if ii_policy.can_converge() and x_ok and rhs.all_ok:
                    logger.print_footer()
                    break

                if newton == max_iter:
                    self.iterations_lim_reached = True
        finally:
            ii_policy.restore()

        # Commit final arrays and refresh physics for post-processing accuracy
        self.state.phi = phi_curr
        self.state.n = n_curr
        self.state.p = p_curr
        self.state_dependent_physics.update_all_state_dependent_models(
            self.state.phi, self.state.n, self.state.p
        )

    # ==========================================
    # Engine & Residual Wiring
    # ==========================================
    def _assemble_and_solve_step(self, phi_curr, n_curr, p_curr, linearize_transport):
        transport_slopes = self.state_dependent_physics.update_all_state_dependent_models(
            phi_curr, n_curr, p_curr, linearize=linearize_transport
        )
        electron_slopes, hole_slopes = transport_slopes if transport_slopes is not None else (None, None)

        self.state.phi = phi_curr
        self.state.n = n_curr
        self.state.p = p_curr

        F_psi, V_psi = self.poisson_engine.compute_equation(self.state)
        F_n, V_n = self.electron_engine.compute_equation(self.state, electron_slopes, hole_slopes)
        F_p, V_p = self.hole_engine.compute_equation(self.state, hole_slopes, electron_slopes)

        return self.linear_solver.solve(F_psi, F_n, F_p, V_psi, V_n, V_p)

    def _compute_x_errors(self, dx_phi, n_curr, p_curr, n_new, p_new, carrier_floor):
        err_phi = float(np.max(np.abs(dx_phi)))
        err_n, err_p = compute_carrier_x_errors(
            self.state, n_curr, p_curr, n_new, p_new, carrier_floor
        )
        return err_phi, err_n, err_p

    def _compute_rhs_status(self, phi, n, p, rhs_cfg):
        """Evaluate post-step coupled equation residuals at (phi, n, p)."""
        self.state.phi = phi
        self.state.n = n
        self.state.p = p
        self.state_dependent_physics.update_all_state_dependent_models(phi, n, p, linearize=False)

        F_psi, scale_psi = self.poisson_engine.compute_residual(self.state)
        F_n, scale_n = self.electron_engine.compute_residual(self.state)
        F_p, scale_p = self.hole_engine.compute_residual(self.state)

        err_phi_rhs, phi_rhs_ok = evaluate_rhs_residual(
            F_psi, rhs_cfg.area_um, rhs_cfg.phi_abs, scale=scale_psi, rtol=rhs_cfg.rtol
        )
        err_n_rhs, n_rhs_ok = evaluate_rhs_residual(
            F_n, rhs_cfg.area_um, rhs_cfg.n_abs, scale=scale_n, rtol=rhs_cfg.rtol
        )
        err_p_rhs, p_rhs_ok = evaluate_rhs_residual(
            F_p, rhs_cfg.area_um, rhs_cfg.p_abs, scale=scale_p, rtol=rhs_cfg.rtol
        )
        status = RHSStatus(
            err_phi=err_phi_rhs, phi_ok=phi_rhs_ok,
            err_n=err_n_rhs, n_ok=n_rhs_ok,
            err_p=err_p_rhs, p_ok=p_rhs_ok,
        )
        self.last_rhs_errors = status.errors
        return status
