import warnings
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve


class NewtonLinearSolver:
    """
    Assembles and solves the coupled 3N sparse Newton linear system J * dx = -F.
    Isolated as a single drop-in backend for future matrix scaling or stronger
    sparse solvers (e.g. UMFPACK, Pardiso, ILU+GMRES).
    """
    def __init__(self, I_global, J_global, N_unk):
        self.I_global = I_global
        self.J_global = J_global
        self.N_unk = N_unk

    def solve(self, F_psi, F_n, F_p, V_psi, V_n, V_p):
        """
        Assemble the 3N residual/Jacobian and solve for dx.
        Returns (dx, None) on success, or (None, fail_reason) on failure.
        """
        N = self.N_unk
        F_sys = np.zeros(3 * N)
        F_sys[0::3] = F_psi
        F_sys[1::3] = F_n
        F_sys[2::3] = F_p
        V_sys = np.concatenate([V_psi, V_n, V_p])

        if not (np.isfinite(F_sys).all() and np.isfinite(V_sys).all()):
            return None, "nonfinite residual or Jacobian"

        J_sys = coo_matrix(
            (V_sys, (self.I_global, self.J_global)),
            shape=(3 * N, 3 * N),
        ).tocsr()

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", MatrixRankWarning)
                dx = spsolve(J_sys, -F_sys)
        except (RuntimeError, MatrixRankWarning) as e:
            return None, f"Jacobian factorization error: {e}"

        if not np.isfinite(dx).all():
            return None, "nonfinite linear solve"
        return dx, None
