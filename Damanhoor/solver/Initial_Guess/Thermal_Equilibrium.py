import warnings
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve
from Physics import constants
from solver.Mathematical_functions.Fermi_Dirac import normalized_fermi_dirac_integral


class ThermalEquilibrium:
    def __init__(self, physics_engine):
        self.physics_engine = physics_engine
        self.q = constants.q

    def solve_equilibrium(self, state, max_iter=100, tol=1e-5):
        """Solves the non-linear Poisson equation at zero bias."""
        VT = constants.SimState.VT
        fermi_parameters = None
        neutral_contacts = state.ohmic_nodes[:0]
        if self.physics_engine is not None and self.physics_engine.config.carrier_statistics == "fermi":
            fermi_parameters = self._fermi_parameters(state)
            neutral_contacts = state.ohmic_nodes[state.semiconductor_mask[state.ohmic_nodes]]
            contact_doping = state.contact_node_ND[neutral_contacts] - state.contact_node_NA[neutral_contacts]

        # --- SILVACO EQUILIBRIUM HEADER ---
        print("\ninit            psi   psi ")
        print("direct          x     rhs ")
        tol_x_log = np.log10(tol) if tol > 0 else -5.0
        print(f"   i    j  m {tol_x_log:6.2f}* -26.0*")
        print("-" * 27)

        phi_init = np.copy(state.phi)
        n_init = np.copy(state.n)
        p_init = np.copy(state.p)

        n, p, density_slope = self._carrier_terms(state, VT, fermi_parameters)
        if not (
            np.isfinite(n).all()
            and np.isfinite(p).all()
            and np.isfinite(density_slope).all()
        ):
            print("Equilibrium failed: nonfinite initial carrier density.")
            return False

        converged = False
        for iter_idx in range(1, max_iter + 1):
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
            maindiag = maindiag_F - (self.q / VT) * density_slope * state.semi_fvm_fraction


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
            if neutral_contacts.size:
                # Use charge neutrality for semiconductor ohmic nodes in Fermi equilibrium.
                charge = contact_doping - (n[neutral_contacts] - p[neutral_contacts])
                F[neutral_contacts] = VT * charge / density_slope[neutral_contacts]

            if not (np.isfinite(J_poisson.data).all() and np.isfinite(F).all()):
                print("Equilibrium failed: nonfinite linear system.")
                break

            # Step and update
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", MatrixRankWarning)
                    dphi = spsolve(J_poisson, F)
            except (RuntimeError, MatrixRankWarning) as e:
                print(f"Equilibrium failed: Jacobian factorization error: {e}")
                break

            if not np.isfinite(dphi).all():
                print("Equilibrium failed: nonfinite linear solve.")
                break

            maxStep = 10 * VT 
            dphi = np.clip(dphi, -maxStep, maxStep)
            max_dphi = np.max(np.abs(dphi))


            # Update the state directly!
            state.phi += dphi

            n, p, density_slope = self._carrier_terms(state, VT, fermi_parameters)
            if not (
                np.isfinite(n).all()
                and np.isfinite(p).all()
                and np.isfinite(density_slope).all()
            ):
                print("Equilibrium failed: nonfinite carrier density.")
                break

            F_column = self.q * ( (p - n) * state.semi_fvm_fraction + state.C_net) 
            F = F_Matrix.dot(state.phi) + F_column

            F = self._apply_dirichlet_residual(F, state, 0.0)
            if neutral_contacts.size:
                charge = contact_doping - (n[neutral_contacts] - p[neutral_contacts])
                F[neutral_contacts] = self.q * charge

            if not np.isfinite(F).all():
                print("Equilibrium failed: nonfinite residual.")
                break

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
                converged = True
                break

        if not converged:
            state.phi[:] = phi_init
            state.n[:] = n_init
            state.p[:] = p_init
            return False

        # Lock in Equilibrium Carriers to the state
        state.n = n
        state.p = p
        return True

    def _fermi_parameters(self, state):
        semiconductor = state.non_oxide_idx
        nie = state.nie[semiconductor]

        # Legacy payloads use the uniform material values from the physics engine.
        Nc = self.physics_engine.Nc if state.Nc is None else state.Nc
        Nv = self.physics_engine.Nv if state.Nv is None else state.Nv
        Nc = np.broadcast_to(Nc, state.phi.shape)[semiconductor]
        Nv = np.broadcast_to(Nv, state.phi.shape)[semiconductor]
        if not all(np.all(np.isfinite(values) & (values > 0)) for values in (nie, Nc, Nv)):
            raise ValueError("Fermi equilibrium requires positive, finite nie, Nc, and Nv on semiconductor nodes.")

        # Use the existing intrinsic-potential reference and symmetric bandgap narrowing.
        # These offsets recover the existing nie * exp(±phi / VT) law in the dilute limit.
        log_nie = np.log(nie)
        return semiconductor, Nc, Nv, log_nie - np.log(Nc), log_nie - np.log(Nv)

    @staticmethod
    def _carrier_terms(state, VT, fermi_parameters):
        """Return n, p, and the derivative of n - p with respect to phi / VT."""
        n = np.zeros_like(state.phi)
        p = np.zeros_like(state.phi)
        density_slope = np.zeros_like(state.phi)

        if fermi_parameters is None:
            semiconductor = state.non_oxide_idx
            reduced_potential = state.phi[semiconductor] / VT
            n[semiconductor] = state.nie[semiconductor] * np.exp(reduced_potential)
            p[semiconductor] = state.nie[semiconductor] * np.exp(-reduced_potential)
            density_slope[semiconductor] = n[semiconductor] + p[semiconductor]
            return n, p, density_slope

        semiconductor, Nc, Nv, eta_n0, eta_p0 = fermi_parameters
        reduced_potential = state.phi[semiconductor] / VT
        eta_n = eta_n0 + reduced_potential
        eta_p = eta_p0 - reduced_potential
        n[semiconductor] = Nc * normalized_fermi_dirac_integral(0.5, eta_n)
        p[semiconductor] = Nv * normalized_fermi_dirac_integral(0.5, eta_p)
        density_slope[semiconductor] = (
            Nc * normalized_fermi_dirac_integral(-0.5, eta_n)
            + Nv * normalized_fermi_dirac_integral(-0.5, eta_p)
        )
        return n, p, density_slope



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

