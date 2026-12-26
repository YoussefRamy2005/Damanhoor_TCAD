import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from Physics import constants
from solver.Engines.rhs_utils import (
    DEFAULT_TOL_PHI_RHS,
    DEFAULT_TOL_RHS_REL,
    cv_area_um,
    evaluate_rhs_residual,
    format_silvaco_log,
    resolve_rhs_tolerance,
)


class PoissonEngine:
    """
    Handles all electrostatic matrix assembly and solving (Poisson's Equation).
    Operates directly on the provided DeviceState object.
    """
    def __init__(self, physics_engine):
        self.physics_engine = physics_engine
        self.current_gummel_iter = 0
        self.print_counter = 1
        self.q = constants.q
        self.last_err_rhs = float("inf")
        self.last_rhs_converged = False

    # ==========================================
    # Boundary & Residual Helpers
    # ==========================================
    def _apply_dirichlet(self, J, F, state, RHS=0.0):
        """Applies Dirichlet boundary conditions for the Poisson matrix."""
        J_lil = J.tolil()
        for nodes in (state.ohmic_nodes, state.schottky_contact_nodes):
            for idx in nodes:
                J_lil.rows[idx] = [idx]
                J_lil.data[idx] = [1.0]
            F[nodes] = RHS
        return J_lil.tocsr(), F

    def _apply_dirichlet_residual(self, F, state, RHS=0.0):
        """Applies Dirichlet boundary conditions for the Residual Column."""
        F[state.ohmic_nodes] = RHS
        F[state.schottky_contact_nodes] = RHS
        return F

    def _compute_residual_and_scale(self, F_Matrix, maindiag_F, state, phi, n, p, VT):
        """Compute the Poisson residual vector (C/cm^3) and per-node scale for relative guarding."""
        Residual_column = self.q * ((p - n) * state.semi_fvm_fraction + state.C_net)
        Residual = F_Matrix.dot(phi) + Residual_column
        Residual = self._apply_dirichlet_residual(Residual, state, RHS=0.0)

        scale = (
            np.abs(maindiag_F) * np.maximum(np.abs(phi), VT)
            + self.q * ((p + n) * state.semi_fvm_fraction + np.abs(state.C_net))
        )
        scale[state.ohmic_nodes] = 0.0
        scale[state.schottky_contact_nodes] = 0.0
        return Residual, scale

    # ==========================================
    # Poisson Assembly & Solve
    # ==========================================
    def _assemble_poisson_system(self, state, phi_curr, n_curr, p_curr, VT):
        """Assemble the Poisson Jacobian, residual vector, and electrostatic operator with Dirichlet BCs."""
        offdiag_x_r = state.eps_x / (state.dx * state.cv_x[:-1])
        offdiag_x_l = state.eps_x / (state.dx * state.cv_x[1:])
        offdiag_y_t = state.eps_y / (state.dy * state.cv_y[:-state.Nx])
        offdiag_y_b = state.eps_y / (state.dy * state.cv_y[state.Nx:])

        horizontal_fix = np.arange(state.Nx - 1, state.N_unk - state.Nx, state.Nx)
        offdiag_x_r[horizontal_fix] = 0
        offdiag_x_l[horizontal_fix] = 0

        eps_R = np.zeros(state.N_unk)
        eps_L = np.zeros(state.N_unk)
        eps_T = np.zeros(state.N_unk)
        eps_B = np.zeros(state.N_unk)

        eps_R[:-1] = offdiag_x_r
        eps_L[1:]  = offdiag_x_l
        eps_T[:-state.Nx] = offdiag_y_t
        eps_B[state.Nx:]  = offdiag_y_b

        maindiag_F = -(eps_R + eps_L + eps_T + eps_B)
        maindiag = maindiag_F - (self.q / VT) * (p_curr + n_curr) * state.semi_fvm_fraction

        I_idx = np.concatenate([
            np.arange(state.N_unk),
            np.arange(state.N_unk - 1),
            np.arange(1, state.N_unk),
            np.arange(state.N_unk - state.Nx),
            np.arange(state.Nx, state.N_unk),
        ])
        J_idx = np.concatenate([
            np.arange(state.N_unk),
            np.arange(1, state.N_unk),
            np.arange(state.N_unk - 1),
            np.arange(state.Nx, state.N_unk),
            np.arange(state.N_unk - state.Nx),
        ])

        V_val_J = np.concatenate([maindiag, offdiag_x_r, offdiag_x_l, offdiag_y_t, offdiag_y_b])
        J_poisson = coo_matrix((V_val_J, (I_idx, J_idx)), shape=(state.N_unk, state.N_unk)).tocsr()

        V_val_F = np.concatenate([maindiag_F, offdiag_x_r, offdiag_x_l, offdiag_y_t, offdiag_y_b])
        F_Matrix = coo_matrix((V_val_F, (I_idx, J_idx)), shape=(state.N_unk, state.N_unk)).tocsr()

        F_column = self.q * ((p_curr - n_curr) * state.semi_fvm_fraction + state.C_net)
        F = F_Matrix.dot(phi_curr) + F_column

        J_poisson, F = self._apply_dirichlet(J_poisson, F, state, 0.0)
        return J_poisson, F, F_Matrix, maindiag_F

    def solve_gummel_step(
        self,
        state,
        phi_curr,
        n_curr,
        p_curr,
        max_iter=5,
        tol_x=1e-5,
        tol_rhs=DEFAULT_TOL_PHI_RHS,
        tol_rhs_rel=DEFAULT_TOL_RHS_REL,
    ):
        """
        Executes a single Poisson update during the Gummel loop.
        Returns the updated fields and outer max |phi_new - phi_initial| error.
        """
        VT = constants.SimState.VT
        phi_initial = np.copy(phi_curr)
        inner_err_phi = 0.0
        tol_rhs_abs, _ = resolve_rhs_tolerance(tol_rhs)
        area_um = cv_area_um(state)
        err_res = float("inf")
        rhs_ok = False

        for _ in range(1, max_iter + 1):
            J_poisson, F, F_Matrix, maindiag_F = self._assemble_poisson_system(
                state, phi_curr, n_curr, p_curr, VT
            )

            dphi = spsolve(J_poisson, -F)
            inner_err_phi = float(np.max(np.abs(dphi)))

            maxStep = 5 * VT
            dphi = np.clip(dphi, -maxStep, maxStep)

            phi_curr = phi_curr + dphi
            n_curr = np.maximum(n_curr * np.exp(dphi / VT), constants.CARRIER_FLOOR)
            p_curr = np.maximum(p_curr * np.exp(-dphi / VT), constants.CARRIER_FLOOR)

            # --- RHS Residual Evaluation ---
            Residual, scale = self._compute_residual_and_scale(
                F_Matrix, maindiag_F, state, phi_curr, n_curr, p_curr, VT
            )
            err_res, rhs_ok = evaluate_rhs_residual(
                Residual, area_um, tol_rhs_abs, scale=scale, rtol=tol_rhs_rel
            )

            # --- Silvaco-Style Row Logging ---
            log_phi = format_silvaco_log(inner_err_phi, tol_x)
            log_res = format_silvaco_log(err_res, tol_rhs_abs, converged=rhs_ok)
            print(
                f"{self.current_gummel_iter:4d} {self.print_counter:4d}  G "
                f"{log_phi:>7}                 {log_res:>7}"
            )
            self.print_counter += 1

            if inner_err_phi < tol_x and rhs_ok:
                break

        self.last_err_rhs = err_res
        self.last_rhs_converged = rhs_ok
        outer_err_phi = float(np.max(np.abs(phi_curr - phi_initial)))
        # Report total Gummel-step potential displacement (and keep inner unconverged errors visible).
        return phi_curr, n_curr, p_curr, max(outer_err_phi, inner_err_phi)
