import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from Physics import constants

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

    def _apply_dirichlet(self, J, F, state, RHS=0.0):
        """Applies Dirichlet boundary conditions for the Poisson matrix."""
        J_lil = J.tolil()
        for nodes in (state.ohmic_nodes, state.schottky_contact_nodes):
            for idx in nodes:
                J_lil.rows[idx] = [idx]
                J_lil.data[idx] = [1.0]
            F[nodes] = RHS
        return J_lil.tocsr(), F



    def solve_gummel_step(self, state, phi_curr, n_curr, p_curr, max_iter=5, tol_x=1e-5, tol_rhs=-26):
        """
        Executes a single Poisson update during the Gummel loop.
        Returns the updated fields and outer max |phi_new - phi_initial| error.
        """
        VT = constants.SimState.VT
        phi_initial = np.copy(phi_curr)
        inner_err_phi = 0.0

        for iter_idx in range(1, max_iter + 1):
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

            I_idx = np.concatenate([np.arange(state.N_unk), np.arange(state.N_unk-1), np.arange(1, state.N_unk), np.arange(state.N_unk-state.Nx), np.arange(state.Nx, state.N_unk)])
            J_idx = np.concatenate([np.arange(state.N_unk), np.arange(1, state.N_unk), np.arange(state.N_unk-1), np.arange(state.Nx, state.N_unk), np.arange(state.N_unk-state.Nx)])
            
            V_val_J = np.concatenate([maindiag, offdiag_x_r, offdiag_x_l, offdiag_y_t, offdiag_y_b])
            J_poisson = coo_matrix((V_val_J, (I_idx, J_idx)), shape=(state.N_unk, state.N_unk)).tocsr()
            
            V_val_F = np.concatenate([maindiag_F, offdiag_x_r, offdiag_x_l, offdiag_y_t, offdiag_y_b])
            F_Matrix = coo_matrix((V_val_F, (I_idx, J_idx)), shape=(state.N_unk, state.N_unk)).tocsr()

            F_column = self.q * ((p_curr - n_curr) * state.semi_fvm_fraction + state.C_net)
            F = F_Matrix.dot(phi_curr) + F_column
            
            J_poisson, F = self._apply_dirichlet(J_poisson, F, state, 0.0)

            dphi = spsolve(J_poisson, -F)
            inner_err_phi = float(np.max(np.abs(dphi)))


            
            maxStep = 5 * VT
            dphi = np.clip(dphi, -maxStep, maxStep)
            # Calculate the new potential locally
            phi_new = phi_curr + dphi 

            phi_curr = phi_new  # update for next iteration
            n_curr = np.maximum(n_curr * np.exp(dphi / constants.SimState.VT), 1e-60)
            p_curr = np.maximum(p_curr * np.exp(-dphi / constants.SimState.VT), 1e-60)


            Residual_column = self.q * ((p_curr - n_curr)*state.semi_fvm_fraction + state.C_net)
            Residual = F_Matrix.dot(phi_curr) + Residual_column
            Residual = self._apply_dirichlet_residual(Residual, state, RHS=0.0)

            err_res = np.max(np.abs(Residual))



            # err_phi = np.max(np.abs(dphi))



            # --- SILVACO-STYLE ROW LOGGING ---
            def format_silvaco_log(err, tol_x):
                # Clamp at 1e-30 to prevent log10(0) runtime warnings
                val = np.log10(err) if err > 1e-30 else -30.0
                # Add asterisk if convergence limit is met
                mark = "*" if err < tol_x else " "
                return f"{val:5.1f}{mark}"

            log_phi = format_silvaco_log(inner_err_phi, tol_x)
            log_res = format_silvaco_log(err_res, 10**tol_rhs)

            # print(f"{self.current_gummel_iter:4d}    {self.print_counter}  G  {log_phi:<7}")
            print(
                f"{self.current_gummel_iter:4d}    "
                f"{self.print_counter}  G  "
                f"{log_phi:<7}               {log_res:<7}"
            )

            self.print_counter += 1


            if inner_err_phi < tol_x:
                break
        
        outer_err_phi = float(np.max(np.abs(phi_curr - phi_initial)))
        # Report total Gummel-step potential displacement (and keep inner unconverged errors visible).
        return phi_curr, n_curr, p_curr, max(outer_err_phi, inner_err_phi)



    def _apply_dirichlet_residual(self, F, state, RHS=0.0):
        """Applies Dirichlet boundary conditions for the Residual Column."""
        F[state.ohmic_nodes] = RHS
        F[state.schottky_contact_nodes] = RHS
        return  F
