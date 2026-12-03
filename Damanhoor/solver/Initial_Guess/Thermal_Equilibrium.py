import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from Physics import constants


class ThermalEquilibrium:
    def __init__(self, physics_engine):
        self.physics_engine = physics_engine
        self.q = constants.q

    def solve_equilibrium(self, state, max_iter=50, tol=1e-5):
        """Solves the non-linear Poisson equation at zero bias."""
        VT = constants.SimState.VT


        # --- SILVACO EQUILIBRIUM HEADER ---
        print("\ninit            psi   psi ")
        print("direct          x     rhs ")
        tol_x_log = np.log10(tol) if tol > 0 else -5.0
        print(f"   i    j  m {tol_x_log:6.2f}* -26.0*")
        print("-" * 27)

        
        for iter_idx in range(1, max_iter + 1):
            n = state.nie * np.exp(state.phi / VT)
            p = state.nie * np.exp(-state.phi / VT)

            # ------------------------------------
            # FVM Matrix Assembly 
            # ------------------------------------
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
            maindiag = maindiag_F - ( (self.q / VT) * (p + n) * state.semi_fvm_fraction )


            I_idx = np.concatenate([np.arange(state.N_unk), np.arange(state.N_unk-1), np.arange(1, state.N_unk), np.arange(state.N_unk-state.Nx), np.arange(state.Nx, state.N_unk)])
            J_idx = np.concatenate([np.arange(state.N_unk), np.arange(1, state.N_unk), np.arange(state.N_unk-1), np.arange(state.Nx, state.N_unk), np.arange(state.N_unk-state.Nx)])

            V_val_J = np.concatenate([maindiag, offdiag_x_r, offdiag_x_l, offdiag_y_t, offdiag_y_b])
            J_poisson = coo_matrix((V_val_J, (I_idx, J_idx)), shape=(state.N_unk, state.N_unk)).tocsr()
            
            V_val_F = np.concatenate([maindiag_F, offdiag_x_r, offdiag_x_l, offdiag_y_t, offdiag_y_b])
            F_Matrix = coo_matrix((V_val_F, (I_idx, J_idx)), shape=(state.N_unk, state.N_unk)).tocsr()

            # Right Hand Side
            F_column = self.q * ( (p - n) * state.semi_fvm_fraction + state.C_net) 
            F = F_Matrix.dot(state.phi) + F_column
            
            J_poisson, F = self._apply_dirichlet(J_poisson, -F, state, 0.0) 

            # Step and update
            dphi = spsolve(J_poisson, F)
            maxStep = 10 * VT
            dphi = np.clip(dphi, -maxStep, maxStep)
            max_dphi = np.max(np.abs(dphi))


            # Update the state directly!
            state.phi += dphi

            n = state.nie * np.exp(state.phi / VT)
            p = state.nie * np.exp(-state.phi / VT)

            F_column = self.q * ( (p - n) * state.semi_fvm_fraction + state.C_net) 
            F = F_Matrix.dot(state.phi) + F_column

            F = self._apply_dirichlet_residual(F, state, 0.0) 

            rhs_norm = np.max(np.abs(F))
            # rhs_norm = 1e-30

            # --- SILVACO ROW FORMATTING ---
            log_x = np.log10(max_dphi) if max_dphi > 1e-30 else -30.0
            if max_dphi < tol:
                str_x = f"{log_x:5.1f}*"
            else:
                str_x = f"{log_x:6.3f}" if log_x > -10 else f"{log_x:6.2f}"

            log_rhs = np.log10(rhs_norm) if rhs_norm > 1e-30 else -30.0
            str_rhs = f"{log_rhs:5.1f}*" if rhs_norm < 1e-26 else f"{log_rhs:6.2f}"

            print(f"   1 {iter_idx:4d}  G  {str_x:>6} {str_rhs:>6}")
            
    

            if max_dphi < tol:
                break
                
        # Lock in Equilibrium Carriers to the state
        state.n = state.nie * np.exp(state.phi / VT)
        state.p = state.nie * np.exp(-state.phi / VT)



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
        return  F

