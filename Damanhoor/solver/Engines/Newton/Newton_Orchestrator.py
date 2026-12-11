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
from solver.Engines.rhs_utils import (
    DEFAULT_TOL_CARRIER_RHS,
    DEFAULT_TOL_PHI_RHS,
    DEFAULT_TOL_RHS_REL,
    RHSStatus,
    build_rhs_config,
    evaluate_rhs_residual,
    format_silvaco_log,
)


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
        self.last_rhs_errors = (float("inf"), float("inf"), float("inf"))

        # 4. STATIC TOPOLOGY HANDOFF
        # The orchestrator reaches into the engines ONCE to stitch together the global matrix blueprint.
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

    # ==========================================
    # Main Solver Loop
    # ==========================================
    def solve_newton_loop(
        self,
        max_iter=25,
        tol_phi=1e-5,
        tol_n_var=1e-5,
        tol_p_var=1e-5,
        tol_phi_rhs=DEFAULT_TOL_PHI_RHS,
        tol_n_rhs=DEFAULT_TOL_CARRIER_RHS,
        tol_p_rhs=DEFAULT_TOL_CARRIER_RHS,
        tol_rhs_rel=DEFAULT_TOL_RHS_REL,
    ):
        """Executes the Fully Coupled Drift-Diffusion Newton-Raphson loop."""
        self.iterations_lim_reached = False
        constants.SimState.T = constants.SimState.T
        VT = constants.SimState.VT

        phi_curr = self.state.phi
        n_curr   = self.state.n
        p_curr   = self.state.p

        has_field_mobility = self.config.has_field_dependent_mobility
        allow_mob_derivs = has_field_mobility and self.config.linearize_field_mobility
        skip_deriv_iters = self.config.field_mobility_skip_derivative_iters
        adaptive_derivs = allow_mob_derivs and self.config.use_adaptive_field_mobility_derivatives

        rhs_cfg = build_rhs_config(self.state, tol_phi_rhs, tol_n_rhs, tol_p_rhs, tol_rhs_rel)
        self._print_header(tol_phi, tol_n_var, tol_p_var, rhs_cfg, skip_deriv_iters, adaptive_derivs)

        adaptive_ready = not adaptive_derivs
        derivs_disabled_after_overshoot = False

        for newton in range(1, max_iter + 1):
            linearize_transport, mob_d_status = self._mobility_derivative_mode(
                newton, has_field_mobility, allow_mob_derivs, skip_deriv_iters,
                adaptive_ready, derivs_disabled_after_overshoot,
            )

            # 1. Assemble and solve the coupled 3N linear system
            dx, fail_reason = self._assemble_and_solve_step(
                phi_curr, n_curr, p_curr, linearize_transport
            )
            if dx is None:
                if adaptive_derivs and linearize_transport:
                    print(f"{newton:4d}      N  RETRY ({fail_reason}) -> mob_d=OFF(fb)")
                    derivs_disabled_after_overshoot = True
                    continue
                print(f"Newton failed: {fail_reason}.")
                self.iterations_lim_reached = True
                break

            # 2. Limit step size in exponential carrier coordinates
            dx_phi, dx_var_n, dx_var_p, step_fraction, limit_reason, largest_log_step = (
                self._limit_step(dx, VT, has_field_mobility)
            )
            if adaptive_derivs and linearize_transport and step_fraction < 1.0:
                print(
                    f"{newton:4d}      N  RETRY (overshoot: sf={self._format_sf(step_fraction)}, "
                    f"limit={limit_reason}, raw|dln|={self._format_raw_log(largest_log_step)}) -> mob_d=OFF(fb)"
                )
                derivs_disabled_after_overshoot = True
                continue

            # 3. Apply coordinate update and check finiteness
            phi_new, n_new, p_new = self._apply_variable_update(
                phi_curr, n_curr, p_curr, dx_phi, dx_var_n, dx_var_p, VT
            )
            if not (np.isfinite(phi_new).all() and np.isfinite(n_new).all() and np.isfinite(p_new).all()):
                print("Newton failed: nonfinite trial state.")
                self.iterations_lim_reached = True
                break

            # 4. Compute X-norm step errors, advance iterate, and evaluate post-step RHS residuals
            err_phi, err_n, err_p = self._compute_x_errors(dx_phi, n_curr, p_curr, n_new, p_new)
            phi_curr, n_curr, p_curr = phi_new, n_new, p_new
            rhs = self._compute_rhs_status(phi_curr, n_curr, p_curr, rhs_cfg)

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

            self._log_iteration(
                newton, err_phi, err_n, err_p, tol_phi, tol_n_var, tol_p_var,
                rhs, rhs_cfg, step_fraction, limit_reason, largest_log_step, mob_d_status,
            )

            # 5. Check convergence (strict X-norm AND RHS-norm)
            x_ok = (
                step_fraction == 1.0
                and err_phi < tol_phi
                and err_n < tol_n_var
                and err_p < tol_p_var
            )
            if x_ok and rhs.all_ok:
                print("-" * 109)
                break

            if newton == max_iter:
                self.iterations_lim_reached = True

        # 6. Commit final arrays and refresh physics for post-processing accuracy
        self.state.phi = phi_curr
        self.state.n = n_curr
        self.state.p = p_curr
        self.state_dependent_physics.update_all_state_dependent_models(
            self.state.phi, self.state.n, self.state.p
        )

    # ==========================================
    # Linear System & Step Helpers
    # ==========================================
    def _mobility_name(self):
        if self.config.field_dependent_mobility_zak:
            return "zak"
        if self.config.field_dependent_mobility_quasi:
            return "quasi"
        if self.config.field_dependent_mobility:
            return "efld"
        return "none"

    def _mobility_derivative_mode(
        self,
        newton,
        has_field_mobility,
        allow_mob_derivs,
        skip_deriv_iters,
        adaptive_ready,
        derivs_disabled_after_overshoot,
    ):
        linearize_transport = (
            allow_mob_derivs
            and (newton > skip_deriv_iters)
            and adaptive_ready
            and not derivs_disabled_after_overshoot
        )
        if linearize_transport:
            return True, "ON"
        if not has_field_mobility:
            return False, "OFF"
        if not self.config.linearize_field_mobility:
            return False, "OFF(cfg)"
        if derivs_disabled_after_overshoot:
            return False, "OFF(fb)"
        if newton <= skip_deriv_iters:
            return False, "OFF(skip)"
        return False, "OFF(wait)"

    def _assemble_and_solve_step(self, phi_curr, n_curr, p_curr, linearize_transport):
        N = self.state.N_unk
        transport_slopes = self.state_dependent_physics.update_all_state_dependent_models(
            phi_curr, n_curr, p_curr, linearize=linearize_transport
        )
        electron_slopes, hole_slopes = transport_slopes if transport_slopes is not None else (None, None)

        self.state.phi = phi_curr
        self.state.n = n_curr
        self.state.p = p_curr

        F_psi, V_psi = self.poisson_engine.compute_equation(self.state)
        F_n, V_n = self.electron_engine.compute_equation(self.state, electron_slopes)
        F_p, V_p = self.hole_engine.compute_equation(self.state, hole_slopes)

        F_sys = np.zeros(3 * N)
        F_sys[0::3] = F_psi
        F_sys[1::3] = F_n
        F_sys[2::3] = F_p
        V_sys = np.concatenate([V_psi, V_n, V_p])

        if not (np.isfinite(F_sys).all() and np.isfinite(V_sys).all()):
            return None, "nonfinite residual or Jacobian"

        J_sys = coo_matrix((V_sys, (self.I_global, self.J_global)), shape=(3 * N, 3 * N)).tocsr()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", MatrixRankWarning)
                dx = spsolve(J_sys, -F_sys)
        except (RuntimeError, MatrixRankWarning) as e:
            return None, f"Jacobian factorization error: {e}"

        if not np.isfinite(dx).all():
            return None, "nonfinite linear solve"
        return dx, None

    def _limit_step(self, dx, VT, has_field_mobility):
        dx_phi = dx[0::3]
        dx_var_n = dx[1::3]
        dx_var_p = dx[2::3]

        max_step = 5.0 * VT
        step_fraction = 1.0
        largest_log_step = 0.0
        limit_reason = "-"

        if self.solving_variable in ('LOGARITHMIC', 'QUASI_FERMI'):
            if self.solving_variable == 'QUASI_FERMI':
                log_n_step = (dx_phi - dx_var_n) / VT
                log_p_step = (dx_var_p - dx_phi) / VT
            else:
                log_n_step, log_p_step = dx_var_n, dx_var_p
            semi = self.state.non_oxide_idx
            max_ln_n = float(np.max(np.abs(log_n_step[semi]), initial=0.0))
            max_ln_p = float(np.max(np.abs(log_p_step[semi]), initial=0.0))
            largest_log_step = max(max_ln_n, max_ln_p)
            max_log_density_step = 2.0 if has_field_mobility else 5.0
            phi_ratio = float(np.max(np.abs(dx_phi))) / max_step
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
            dx_phi = dx_phi * step_fraction
            dx_var_n = dx_var_n * step_fraction
            dx_var_p = dx_var_p * step_fraction
        else:
            if float(np.max(np.abs(dx_phi))) > max_step:
                limit_reason = "clip_phi"
            dx_phi = np.clip(dx_phi, -max_step, max_step)

        return dx_phi, dx_var_n, dx_var_p, step_fraction, limit_reason, largest_log_step

    def _apply_variable_update(self, phi_curr, n_curr, p_curr, dx_phi, dx_var_n, dx_var_p, VT):
        phi_new = phi_curr + dx_phi

        if self.solving_variable == 'LINEAR':
            n_new = n_curr + dx_var_n
            p_new = p_curr + dx_var_p
        elif self.solving_variable == 'LOGARITHMIC':
            n_new = n_curr * np.exp(dx_var_n)
            p_new = p_curr * np.exp(dx_var_p)
        elif self.solving_variable == 'QUASI_FERMI':
            n_new = n_curr * np.exp((dx_phi - dx_var_n) / VT)
            p_new = p_curr * np.exp((dx_var_p - dx_phi) / VT)
        elif self.solving_variable == 'SLOTBOOM':
            semi = self.state.non_oxide_idx
            n_new = np.zeros_like(n_curr)
            p_new = np.zeros_like(p_curr)
            n_new[semi] = n_curr[semi] * np.exp(dx_phi[semi] / VT) + self.state.nie[semi] * dx_var_n[semi] * np.exp(phi_new[semi] / VT)
            p_new[semi] = p_curr[semi] * np.exp(-dx_phi[semi] / VT) + self.state.nie[semi] * dx_var_p[semi] * np.exp(-phi_new[semi] / VT)

        n_new[self.state.oxide_idx] = 0.0
        p_new[self.state.oxide_idx] = 0.0
        return phi_new, n_new, p_new

    def _compute_x_errors(self, dx_phi, n_curr, p_curr, n_new, p_new):
        err_phi = np.max(np.abs(dx_phi))
        err_n = float(np.max(np.abs(n_new - n_curr) / np.maximum(n_curr, 1.0e10)))
        err_p = float(np.max(np.abs(p_new - p_curr) / np.maximum(p_curr, 1.0e10)))

        # Active Schottky thermionic-emission nodes govern terminal current directly even
        # when their equilibrium density lies far below the bulk 1e10 floor.
        s_idx = self.state.schottky_vsurf_true_nodes
        if s_idx.size:
            active = self.state.schottky_vsurf_mask
            n_scale_s = np.maximum(np.maximum(n_curr[s_idx], self.state.schottky_n_bnd[active]), 1e-60)
            p_scale_s = np.maximum(np.maximum(p_curr[s_idx], self.state.schottky_p_bnd[active]), 1e-60)
            err_n = max(err_n, float(np.max(np.abs(n_new[s_idx] - n_curr[s_idx]) / n_scale_s)))
            err_p = max(err_p, float(np.max(np.abs(p_new[s_idx] - p_curr[s_idx]) / p_scale_s)))

        return err_phi, err_n, err_p

    # ==========================================
    # RHS Residual Verification
    # ==========================================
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

    # ==========================================
    # Silvaco-Style Logging
    # ==========================================
    @staticmethod
    def _format_sf(val):
        return f"{val:.3f}" if val >= 0.01 else f"{val:.2e}"

    @staticmethod
    def _format_raw_log(val):
        return f"{val:.2f}" if val < 100.0 else f"{val:.2e}"

    def _print_header(self, tol_phi, tol_n_var, tol_p_var, rhs_cfg, skip_deriv_iters, adaptive_derivs):
        t_phi_log = np.log10(tol_phi) if tol_phi > 0 else -30.0
        t_n_log   = np.log10(tol_n_var) if tol_n_var > 0 else -30.0
        t_p_log   = np.log10(tol_p_var) if tol_p_var > 0 else -30.0

        print(
            f"\nNewton settings: mob={self._mobility_name()} | lin={'ON' if self.config.linearize_field_mobility else 'OFF'} "
            f"| skip={skip_deriv_iters} | adaptive={'ON' if adaptive_derivs else 'OFF'} | var={self.solving_variable}"
        )
        print("prev            psi      n        p        psi_rhs  n_rhs    p_rhs    sf        limit     raw|dln|  mob_d")
        print(
            f"   i      m {t_phi_log:6.2f}*  {t_n_log:6.2f}*  {t_p_log:6.2f}*  "
            f"{rhs_cfg.phi_log:6.2f}*  {rhs_cfg.n_log:6.2f}*  {rhs_cfg.p_log:6.2f}*"
        )
        print("-" * 109)

    def _log_iteration(
        self,
        newton,
        err_phi,
        err_n,
        err_p,
        tol_phi,
        tol_n_var,
        tol_p_var,
        rhs,
        rhs_cfg,
        step_fraction,
        limit_reason,
        largest_log_step,
        mob_d_status,
    ):
        log_phi     = format_silvaco_log(err_phi, tol_phi)
        log_n       = format_silvaco_log(err_n, tol_n_var)
        log_p       = format_silvaco_log(err_p, tol_p_var)
        log_phi_rhs = format_silvaco_log(rhs.err_phi, rhs_cfg.phi_abs, converged=rhs.phi_ok)
        log_n_rhs   = format_silvaco_log(rhs.err_n, rhs_cfg.n_abs, converged=rhs.n_ok)
        log_p_rhs   = format_silvaco_log(rhs.err_p, rhs_cfg.p_abs, converged=rhs.p_ok)

        print(
            f"{newton:4d}      N  {log_phi:<7}  {log_n:<7}  {log_p:<7}  "
            f"{log_phi_rhs:<7}  {log_n_rhs:<7}  {log_p_rhs:<7}  "
            f"{self._format_sf(step_fraction):<8}  {limit_reason:<8}  {self._format_raw_log(largest_log_step):<8}  {mob_d_status}"
        )

    # ==========================================
    # Variable Coordinate Helper
    # ==========================================
    def update_solving_variable(self, phi_curr, n_curr, p_curr):
        VT = constants.SimState.VT

        n_oxide_mask = np.maximum(np.maximum(n_curr, 1e-10), 1)
        p_oxide_mask = np.maximum(np.maximum(p_curr, 1e-10), 1)
        nie_oxide_mask = np.maximum(self.state.nie, 1)

        if self.solving_variable == 'LINEAR':
            var_n_curr = n_curr
            var_p_curr = p_curr
        elif self.solving_variable == 'LOGARITHMIC':
            var_n_curr = np.log(n_oxide_mask)
            var_p_curr = np.log(p_oxide_mask)
        elif self.solving_variable == 'QUASI_FERMI':
            var_n_curr = phi_curr - VT * np.log(n_oxide_mask / nie_oxide_mask)
            var_p_curr = phi_curr + VT * np.log(p_oxide_mask / nie_oxide_mask)
        elif self.solving_variable == 'SLOTBOOM':
            var_n_curr = n_curr * (np.exp(-phi_curr / VT))
            var_p_curr = p_curr * (np.exp(phi_curr / VT))

        return var_n_curr, var_p_curr
