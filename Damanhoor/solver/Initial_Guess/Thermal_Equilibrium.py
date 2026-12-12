import warnings
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve
from Physics import constants
from Physics.physical_models.carrier_statistics import (
    EquilibriumCarrierModel,
    evaluate_state_equilibrium_carriers,
    prepare_equilibrium_carrier_model,
)


class ThermalEquilibrium:
    def __init__(self, physics_engine):
        self.physics_engine = physics_engine
        self.q = constants.q

    def solve_equilibrium(self, state, max_iter=100, tol=1e-5):
        """Solve the non-linear Poisson equation at zero bias with fixed contact Dirichlet BCs."""
        VT = constants.SimState.VT
        carrier_model = prepare_equilibrium_carrier_model(state, self.physics_engine)
        self._print_header(tol)

        snapshot = self._snapshot_state(state)
        n, p, density_slope = self._carrier_terms(state, VT, carrier_model)
        if not self._is_finite_carriers(n, p, density_slope):
            print("Equilibrium failed: nonfinite initial carrier density.")
            return False

        operator = self._build_poisson_operator(state)
        F_Matrix = operator[0]

        converged = False
        for iter_idx in range(1, max_iter + 1):
            J_poisson = self._assemble_poisson_jacobian(state, operator, density_slope, VT)
            F = self._compute_poisson_residual(state, F_Matrix, n, p)
            J_poisson, rhs = self._apply_dirichlet(J_poisson, -F, state, 0.0)

            dphi = self._solve_linear_step(J_poisson, rhs, VT)
            if dphi is None:
                break

            state.phi += dphi
            max_dphi = float(np.max(np.abs(dphi)))

            n, p, density_slope = self._carrier_terms(state, VT, carrier_model)
            if not self._is_finite_carriers(n, p, density_slope):
                print("Equilibrium failed: nonfinite carrier density.")
                break

            F = self._compute_poisson_residual(state, F_Matrix, n, p)
            F = self._apply_dirichlet_residual(F, state, 0.0)
            if not np.isfinite(F).all():
                print("Equilibrium failed: nonfinite residual.")
                break

            rhs_norm = float(np.max(np.abs(F)))
            self._print_iteration(iter_idx, max_dphi, rhs_norm, tol)

            if max_dphi < tol:
                converged = True
                break

        if not converged:
            self._restore_state(state, snapshot)
            return False

        self._commit_carriers(state, n, p)
        return True

    # ------------------------------------------------------------------
    # State Snapshot & Validation Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _commit_carriers(state, n, p):
        """Store converged carrier densities, flooring semiconductor nodes and keeping oxide at 0."""
        semiconductor = state.non_oxide_idx
        n_out = np.zeros_like(state.phi, dtype=float)
        p_out = np.zeros_like(state.phi, dtype=float)
        if semiconductor.size:
            n_out[semiconductor] = np.maximum(n[semiconductor], constants.CARRIER_FLOOR)
            p_out[semiconductor] = np.maximum(p[semiconductor], constants.CARRIER_FLOOR)
        state.n = n_out
        state.p = p_out

    @staticmethod
    def _snapshot_state(state):
        return np.copy(state.phi), np.copy(state.n), np.copy(state.p)

    @staticmethod
    def _restore_state(state, snapshot):
        phi_init, n_init, p_init = snapshot
        state.phi[:] = phi_init
        state.n[:] = n_init
        state.p[:] = p_init

    @staticmethod
    def _is_finite_carriers(n, p, density_slope):
        return bool(
            np.isfinite(n).all()
            and np.isfinite(p).all()
            and np.isfinite(density_slope).all()
        )

    # ------------------------------------------------------------------
    # FVM Poisson Matrix & Residual Assembly
    # ------------------------------------------------------------------

    @staticmethod
    def _build_poisson_operator(state):
        """Assemble the constant FVM Laplacian stencil and sparsity pattern."""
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
        eps_L[1:] = offdiag_x_l
        eps_T[:-state.Nx] = offdiag_y_t
        eps_B[state.Nx:] = offdiag_y_b

        maindiag_F = -(eps_R + eps_L + eps_T + eps_B)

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

        offdiags = (offdiag_x_r, offdiag_x_l, offdiag_y_t, offdiag_y_b)
        V_val_F = np.concatenate([maindiag_F, *offdiags])
        F_Matrix = coo_matrix((V_val_F, (I_idx, J_idx)), shape=(state.N_unk, state.N_unk)).tocsr()
        return F_Matrix, maindiag_F, offdiags, I_idx, J_idx

    def _assemble_poisson_jacobian(self, state, operator, density_slope, VT):
        """Build the Poisson Newton Jacobian CSR matrix for the current carrier screening slope."""
        _, maindiag_F, offdiags, I_idx, J_idx = operator
        maindiag = maindiag_F - (self.q / VT) * density_slope * state.semi_fvm_fraction
        V_val_J = np.concatenate([maindiag, *offdiags])
        return coo_matrix((V_val_J, (I_idx, J_idx)), shape=(state.N_unk, state.N_unk)).tocsr()

    def _compute_poisson_residual(self, state, F_Matrix, n, p):
        """Evaluate the discrete Poisson residual vector F(phi)."""
        F_column = self.q * ((p - n) * state.semi_fvm_fraction + state.C_net)
        return F_Matrix.dot(state.phi) + F_column

    @staticmethod
    def _solve_linear_step(J_poisson, rhs, VT):
        """Validate, solve, and damp one Newton linear step; return None on failure."""
        if not (np.isfinite(J_poisson.data).all() and np.isfinite(rhs).all()):
            print("Equilibrium failed: nonfinite linear system.")
            return None

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", MatrixRankWarning)
                dphi = spsolve(J_poisson, rhs)
        except (RuntimeError, MatrixRankWarning) as e:
            print(f"Equilibrium failed: Jacobian factorization error: {e}")
            return None

        if not np.isfinite(dphi).all():
            print("Equilibrium failed: nonfinite linear solve.")
            return None

        max_step = 10.0 * VT
        return np.clip(dphi, -max_step, max_step)

    # ------------------------------------------------------------------
    # Carrier Statistics & Dirichlet Boundary Conditions
    # ------------------------------------------------------------------

    @staticmethod
    def _carrier_terms(state, VT, carrier_model=None):
        """Return n, p, and d(n - p) / d(phi / VT) via the carrier_statistics module."""
        if carrier_model is None:
            carrier_model = EquilibriumCarrierModel(
                statistics="boltzmann",
                semiconductor_idx=state.non_oxide_idx,
                nie=np.asarray(state.nie[state.non_oxide_idx], dtype=float),
            )
        return evaluate_state_equilibrium_carriers(state, VT, carrier_model)

    def _apply_dirichlet(self, J, F, state, RHS=0.0):
        """Apply Dirichlet boundary conditions to the Poisson Jacobian and RHS."""
        J_lil = J.tolil()
        for nodes in (state.ohmic_nodes, state.schottky_contact_nodes):
            for idx in nodes:
                J_lil.rows[idx] = [idx]
                J_lil.data[idx] = [1.0]
            F[nodes] = RHS
        return J_lil.tocsr(), F

    def _apply_dirichlet_residual(self, F, state, RHS=0.0):
        """Apply Dirichlet boundary conditions to the residual vector."""
        F[state.ohmic_nodes] = RHS
        F[state.schottky_contact_nodes] = RHS
        return F

    # ------------------------------------------------------------------
    # Silvaco-Style Iteration Logging
    # ------------------------------------------------------------------

    @staticmethod
    def _print_header(tol):
        print("\ninit            psi   psi ")
        print("direct          x     rhs ")
        tol_x_log = np.log10(tol) if tol > 0 else -5.0
        print(f"   i    j  m {tol_x_log:6.2f}* -26.0*")
        print("-" * 27)

    @staticmethod
    def _print_iteration(iter_idx, max_dphi, rhs_norm, tol):
        log_x = np.log10(max_dphi) if max_dphi > 1e-30 else -30.0
        if max_dphi < tol:
            str_x = f"{log_x:5.1f}*"
        else:
            str_x = f"{log_x:6.3f}" if log_x > -10 else f"{log_x:6.2f}"

        log_rhs = np.log10(rhs_norm) if rhs_norm > 1e-30 else -30.0
        str_rhs = f"{log_rhs:5.1f}*" if rhs_norm < 1e-26 else f"{log_rhs:6.2f}"

        print(f"   1 {iter_idx:4d}  G  {str_x:>6} {str_rhs:>6}")
