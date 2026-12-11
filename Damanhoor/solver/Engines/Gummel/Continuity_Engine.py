import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from solver.Mathematical_functions.Bernoulli import Bernoulli as B
from Physics import constants
from solver.Current_Density_Engine import CurrentDensityEngine

class ContinuityEngine:
    """
    Handles the drift-diffusion transport physics using Scharfetter-Gummel discretization.
    Assembles and solves the continuity equations for electrons and holes.
    """
    def __init__(self, physics_engine):
        self.physics_engine = physics_engine
        self.Current_Density_Engine = CurrentDensityEngine()
        self.q = constants.q

    def _apply_dirichlet_carriers(self, A, b, state, carrier):
        """Stamp the fixed contact densities after the oxide equations."""
        A_lil = A.tolil()
        fixed_schottky = state.schottky_vsurf_false_nodes
        for idx in np.concatenate((state.ohmic_nodes, fixed_schottky)):
            A_lil.rows[idx] = [idx]
            A_lil.data[idx] = [1.0]
        b[state.ohmic_nodes] = getattr(state, f'ohmic_{carrier}_bnd')
        b[fixed_schottky] = getattr(state, f'schottky_{carrier}_bnd')[~state.schottky_vsurf_mask]
        return A_lil.tocsr(), b

    def _oxide_carrier_equation(self, A, b, state, RHS=0.0):
        """Forces carrier concentrations to zero (or RHS) inside insulator/oxide regions."""
        A_lil = A.tolil()
        for idx in state.oxide_idx:
            A_lil.rows[idx] = [idx]
            A_lil.data[idx] = [1.0]
            b[idx] = RHS
        return A_lil.tocsr(), b

    def _compute_generation(self, state, phi_new, n_old, p_old, psi_x, psi_y, horizontal_fix, VT):
        """Compute generation matrix/RHS contributions on the current (phi_new, n_old, p_old) iterate."""
        current_dict = self.Current_Density_Engine.calculate_edge_currents(
            state, phi=phi_new, n=n_old, p=p_old
        )
        E_edge_x = -psi_x * VT / state.dx
        E_edge_x[horizontal_fix] = 0.0
        E_edge_y = -psi_y * VT / state.dy

        return self.physics_engine.get_generation(
            n=n_old,
            p=p_old,
            E_edge_x=E_edge_x,
            E_edge_y=E_edge_y,
            Jn_edge_x=current_dict['Jn_x'],
            Jn_edge_y=current_dict['Jn_y'],
            Jp_edge_x=current_dict['Jp_x'],
            Jp_edge_y=current_dict['Jp_y'],
            dx=state.dx,
            dy=state.dy,
            contact_nodes=state.ohmic_nodes,
        )

    def solve_electrons(self, state, phi_new, n_old, p_old):
        """Assembles and solves the electron continuity equation."""
        VT = constants.SimState.VT
        
        # 1. Potential differences (Electric Field Driver)
        psi_x = (phi_new[1:] - phi_new[:-1]) / VT
        psi_y = (phi_new[state.Nx:] - phi_new[:-state.Nx]) / VT
        psi_n_x = psi_x + getattr(state, 'd_ln_nie_x', 0.0)
        psi_n_y = psi_y + getattr(state, 'd_ln_nie_y', 0.0)

        # 2. Diffusivity Coefficients
        alpha_x_r = self.q * state.Dn_x / (state.dx * state.cv_x[:-1])
        alpha_x_l = self.q * state.Dn_x / (state.dx * state.cv_x[1:])
        
        # Sever horizontal connections at the right edges of the grid
        horizontal_fix = np.arange(state.Nx - 1, state.N_unk - state.Nx, state.Nx)
        alpha_x_r[horizontal_fix] = 0
        alpha_x_l[horizontal_fix] = 0

        alpha_y_t = self.q * state.Dn_y / (state.dy * state.cv_y[:-state.Nx])
        alpha_y_b = self.q * state.Dn_y / (state.dy * state.cv_y[state.Nx:])

        # 3. Main-diagonal Assembly
        main_diag_n = np.zeros(state.N_unk)
        main_diag_n[:-1]       += (alpha_x_r * B(-psi_n_x))
        main_diag_n[1:]        += (alpha_x_l * B(psi_n_x))
        main_diag_n[:-state.Nx] += (alpha_y_t * B(-psi_n_y))
        main_diag_n[state.Nx:]  += (alpha_y_b * B(psi_n_y))

        # 4. Off-diagonals Assembly
        v_right = -alpha_x_r * B(psi_n_x)
        v_left  = -alpha_x_l * B(-psi_n_x)
        v_up    = -alpha_y_t * B(psi_n_y)
        v_down  = -alpha_y_b * B(-psi_n_y)
        
        b_n = np.zeros(state.N_unk)

        # 5. Inject Recombination Physics
        recombination_main_diag, recombination_b = self.physics_engine.get_recombination(
            n=n_old, p=p_old, nie=state.nie, tau_n=state.tau_n, tau_p=state.tau_p, carrier_type='n'
        )           
        main_diag_n += recombination_main_diag
        b_n += recombination_b



        if self.physics_engine.config.linear_impact_ionization:
            current_dict = self.Current_Density_Engine.calculate_edge_currents(
                state, phi=phi_new, n=n_old, p=p_old
            )
            Jn_edge_x = current_dict['Jn_x']
            Jn_edge_y = current_dict['Jn_y']
            Jp_edge_x = current_dict['Jp_x']
            Jp_edge_y = current_dict['Jp_y']

            E_edge_x = -psi_x * VT / state.dx
            E_edge_x[horizontal_fix] = 0.0
            E_edge_y = -psi_y * VT / state.dy

            contact_nodes = np.concatenate([state.ohmic_nodes, state.schottky_vsurf_false_nodes])
            generation_main_diag, generation_b = self.physics_engine.get_generation(
                n=n_old, p=p_old,
                E_edge_x=E_edge_x, E_edge_y=E_edge_y,
                Jn_edge_x=Jn_edge_x, Jn_edge_y=Jn_edge_y,
                Jp_edge_x=Jp_edge_x, Jp_edge_y=Jp_edge_y,
                dx=state.dx, dy=state.dy,
                contact_nodes=contact_nodes,
                elem_semi=state.elem_semi,
                edge_semi_frac_x=state.edge_semi_frac_x,
                edge_semi_frac_y=state.edge_semi_frac_y,
                Nx=state.Nx, Ny=state.Ny,
            )

            main_diag_n += generation_main_diag
            b_n += generation_b

        s_idx = state.schottky_vsurf_true_nodes
        if s_idx.size:
            active = state.schottky_vsurf_mask
            exchange = self.q * state.schottky_s_n[active]
            main_diag_n[s_idx] += exchange
            b_n[s_idx] += exchange * state.schottky_n_bnd[active]

        # 6. Sparse Matrix Construction
        I_idx = np.concatenate([np.arange(state.N_unk), np.arange(state.N_unk-1), np.arange(1, state.N_unk), np.arange(state.N_unk-state.Nx), np.arange(state.Nx, state.N_unk)])
        J_idx = np.concatenate([np.arange(state.N_unk), np.arange(1, state.N_unk), np.arange(state.N_unk-1), np.arange(state.Nx, state.N_unk), np.arange(state.N_unk-state.Nx)])
        V_val = np.concatenate([main_diag_n, v_right, v_left, v_up, v_down])
        
        A_n = coo_matrix((V_val, (I_idx, J_idx)), shape=(state.N_unk, state.N_unk)).tocsr()

        # 7. Apply Boundaries and Solve
        A_n, b_n = self._oxide_carrier_equation(A_n, b_n, state, 0.0)
        A_n, b_n = self._apply_dirichlet_carriers(A_n, b_n, state, 'n')

        n_new = spsolve(A_n, b_n)


        return n_new

    def solve_holes(self, state, phi_new, n_old, p_old):
        """Assembles and solves the hole continuity equation."""
        VT = constants.SimState.VT
        
        # 1. Potential differences (Electric Field Driver)
        psi_x = (phi_new[1:] - phi_new[:-1]) / VT
        psi_y = (phi_new[state.Nx:] - phi_new[:-state.Nx]) / VT
        psi_p_x = psi_x - getattr(state, 'd_ln_nie_x', 0.0)
        psi_p_y = psi_y - getattr(state, 'd_ln_nie_y', 0.0)

        # 2. Diffusivity Coefficients
        alpha_x_p_r = self.q * state.Dp_x / (state.dx * state.cv_x[:-1])
        alpha_x_p_l = self.q * state.Dp_x / (state.dx * state.cv_x[1:])
        
        horizontal_fix = np.arange(state.Nx - 1, state.N_unk - state.Nx, state.Nx)
        alpha_x_p_r[horizontal_fix] = 0
        alpha_x_p_l[horizontal_fix] = 0

        alpha_y_p_t = self.q * state.Dp_y / (state.dy * state.cv_y[:-state.Nx])
        alpha_y_p_b = self.q * state.Dp_y / (state.dy * state.cv_y[state.Nx:])

        # 3. Main-diagonal Assembly
        main_diag_p = np.zeros(state.N_unk)
        main_diag_p[:-1]       += (alpha_x_p_r * B(psi_p_x))
        main_diag_p[1:]        += (alpha_x_p_l * B(-psi_p_x))
        main_diag_p[:-state.Nx] += (alpha_y_p_t * B(psi_p_y))
        main_diag_p[state.Nx:]  += (alpha_y_p_b * B(-psi_p_y))

        # 4. Off-diagonals Assembly
        v_right_p = -alpha_x_p_r * B(-psi_p_x)
        v_left_p  = -alpha_x_p_l * B(psi_p_x)
        v_up_p    = -alpha_y_p_t * B(-psi_p_y)
        v_down_p  = -alpha_y_p_b * B(psi_p_y)

        b_p = np.zeros(state.N_unk)

        # 5. Inject Recombination Physics
        recombination_main_diag, recombination_b = self.physics_engine.get_recombination(
            n=n_old, p=p_old, nie=state.nie, tau_n=state.tau_n, tau_p=state.tau_p, carrier_type='p'
        )
        main_diag_p += recombination_main_diag
        b_p += recombination_b



        if self.physics_engine.config.linear_impact_ionization:
            current_dict = self.Current_Density_Engine.calculate_edge_currents(
                state, phi=phi_new, n=n_old, p=p_old
            )
            Jn_edge_x = current_dict['Jn_x']
            Jn_edge_y = current_dict['Jn_y']
            Jp_edge_x = current_dict['Jp_x']
            Jp_edge_y = current_dict['Jp_y']

            E_edge_x = -psi_x * VT / state.dx
            E_edge_x[horizontal_fix] = 0.0
            E_edge_y = -psi_y * VT / state.dy

            contact_nodes = np.concatenate([state.ohmic_nodes, state.schottky_vsurf_false_nodes])
            generation_main_diag, generation_b = self.physics_engine.get_generation(
                n=n_old, p=p_old,
                E_edge_x=E_edge_x, E_edge_y=E_edge_y,
                Jn_edge_x=Jn_edge_x, Jn_edge_y=Jn_edge_y,
                Jp_edge_x=Jp_edge_x, Jp_edge_y=Jp_edge_y,
                dx=state.dx, dy=state.dy,
                contact_nodes=contact_nodes,
                elem_semi=state.elem_semi,
                edge_semi_frac_x=state.edge_semi_frac_x,
                edge_semi_frac_y=state.edge_semi_frac_y,
                Nx=state.Nx, Ny=state.Ny,
            )

            main_diag_p += generation_main_diag
            b_p += generation_b

        # 5b. Schottky Thermionic-Emission Boundary Condition
        s_idx = state.schottky_vsurf_true_nodes
        if s_idx.size:
            active = state.schottky_vsurf_mask
            exchange = self.q * state.schottky_s_p[active]
            main_diag_p[s_idx] += exchange
            b_p[s_idx] += exchange * state.schottky_p_bnd[active]

        # 6. Sparse Matrix Construction
        I_idx = np.concatenate([np.arange(state.N_unk), np.arange(state.N_unk-1), np.arange(1, state.N_unk), np.arange(state.N_unk-state.Nx), np.arange(state.Nx, state.N_unk)])
        J_idx = np.concatenate([np.arange(state.N_unk), np.arange(1, state.N_unk), np.arange(state.N_unk-1), np.arange(state.Nx, state.N_unk), np.arange(state.N_unk-state.Nx)])
        V_val_p = np.concatenate([main_diag_p, v_right_p, v_left_p, v_up_p, v_down_p])
        
        A_p = coo_matrix((V_val_p, (I_idx, J_idx)), shape=(state.N_unk, state.N_unk)).tocsr()

        # 7. Apply Boundaries and Solve
        A_p, b_p = self._oxide_carrier_equation(A_p, b_p, state, 0.0)
        A_p, b_p = self._apply_dirichlet_carriers(A_p, b_p, state, 'p')

        p_new = spsolve(A_p, b_p)


        return p_new
