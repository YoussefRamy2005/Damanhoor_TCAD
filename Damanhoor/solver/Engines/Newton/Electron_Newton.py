import numpy as np
from solver.Mathematical_functions.Bernoulli import Bernoulli as B, dBernoulli as dB
from Physics import constants
from solver.Current_Density_Engine import CurrentDensityEngine

class ElectronNewton:
    """
    Vectorized Newton engine for the 2D Electron Continuity Equation.
    Computes exact transport derivatives w.r.t phi, n, p and localizes 3N matrix assembly.
    """
    def __init__(self, physics_engine, solving_variable, state):
        self.physics_engine = physics_engine
        self.solving_variable = solving_variable.upper()  # Configuration for solver variables (e.g., solving_variable)
        self.Current_Density_Engine = CurrentDensityEngine()
        self.q = constants.q

        self.ROW_OFFSET = 1  # Electron Continuity sits on row 3i + 1
        
        # 1. Initialize static architecture
        self._setup_geometry(state)
        self._setup_matrix_coordinates(state)
        self._setup_boundary_and_oxide_masks(state)



    # =========================================================================
    # PHASE 1: STATIC BLUEPRINTING (Runs Once)
    # =========================================================================
    def _setup_geometry(self, state):
        """Pre-calculates all slicing indices for the 2D grid."""
        N = state.N_unk
        self.nodes = np.arange(N)
        
        # Mask to prevent horizontal wrap-around
        self.horizontal_fix = np.arange(state.Nx - 1, N - state.Nx, state.Nx)
        
        # Valid connections for spatial slicing
        self.nodes_R = np.delete(np.arange(N - 1), self.horizontal_fix)
        # self.nodes_L = np.delete(np.arange(1, N), self.horizontal_fix + 1) # da kan ghalat
        self.nodes_L = np.delete(np.arange(1, N), self.horizontal_fix) 
        # CORRECTED:
        self.nodes_T = np.arange(N - state.Nx)   # Matches [:-state.Nx] slice
        self.nodes_B = np.arange(state.Nx, N)    # Matches [state.Nx:] slice

    def _setup_matrix_coordinates(self, state):
        """Builds the 1D arrays for Row (I) and Col (J) matrix coordinates."""
        I_row = 3 * self.nodes + self.ROW_OFFSET

        # Must perfectly match the concatenation order in compute_equation()
        self.I_cached = np.concatenate([
            I_row, I_row, I_row,                             # Main block:          dF_dpsi,         dF_dn,         dF_dp
            I_row[self.nodes_R], I_row[self.nodes_R],        # Right connections:   dF_dpsi_right,   dF_dn_right
            I_row[self.nodes_L], I_row[self.nodes_L],        # Left connections:    dF_dpsi_left,    dF_dn_left
            I_row[self.nodes_T], I_row[self.nodes_T],        # Top connections:     dF_dpsi_top,     dF_dn_top
            I_row[self.nodes_B], I_row[self.nodes_B]         # Bottom connections:  dF_dpsi_bottom,  dF_dn_bottom
        ])

        self.J_cached = np.concatenate([
            3 * self.nodes,                     3 * self.nodes + 1,                 3 * self.nodes + 2,
            3 * (self.nodes_R + 1),             3 * (self.nodes_R + 1) + 1,
            3 * (self.nodes_L - 1),             3 * (self.nodes_L - 1) + 1,
            3 * (self.nodes_T + state.Nx),      3 * (self.nodes_T + state.Nx) + 1,
            3 * (self.nodes_B - state.Nx),      3 * (self.nodes_B - state.Nx) + 1
        ])

    def _setup_boundary_and_oxide_masks(self, state):
        """Pre-computes boolean arrays for instant boundary wiping at C-speed."""
        self.ox_idx = state.oxide_idx
        # self.bnd_idx = state.ohmic_nodes
        self.bnd_idx = np.concatenate([state.ohmic_nodes, state.schottky_vsurf_false_nodes])
        self.schottky_exchange_nodes = state.schottky_vsurf_true_nodes
        
        ox_rows = 3 * self.ox_idx + self.ROW_OFFSET
        bnd_rows = 3 * self.bnd_idx + self.ROW_OFFSET
        all_bnd_rows = np.concatenate([ox_rows, bnd_rows])
        
        # Boolean tracking against the cached coordinates
        is_bnd_row = np.isin(self.I_cached, all_bnd_rows)
        is_main_diag = self.I_cached == self.J_cached
        
        # Mask 1: Target all off-diagonal elements in a boundary row to become 0.0
        self.mask_zero_out = is_bnd_row & ~is_main_diag
        
        # Mask 2: Target the main diagonal element in a boundary row to become 1.0
        self.mask_identity = is_bnd_row & is_main_diag


    

    def _compute_generation(self, state, dpsi_x, dpsi_y, horizontal_fix, VT):
        """Evaluate generation source vector for the electron continuity residual."""
        current_dict = self.Current_Density_Engine.calculate_edge_currents(state)
        E_edge_x = -dpsi_x * VT / state.dx
        E_edge_x[horizontal_fix] = 0.0
        E_edge_y = -dpsi_y * VT / state.dy

        _, generation_b = self.physics_engine.get_generation(
            n=state.n, p=state.p,
            E_edge_x=E_edge_x, E_edge_y=E_edge_y,
            Jn_edge_x=current_dict['Jn_x'], Jn_edge_y=current_dict['Jn_y'],
            Jp_edge_x=current_dict['Jp_x'], Jp_edge_y=current_dict['Jp_y'],
            dx=state.dx, dy=state.dy,
            contact_nodes=state.ohmic_nodes,
        )
        return generation_b

    def compute_residual(self, state):
        """Return the electron continuity residual (A/cm^3) and per-node scale."""
        return self.compute_equation(state, residual_only=True)

    def compute_equation(self, state, diffusivity_slopes=None, residual_only=False):
        N = state.N_unk
        VT = constants.SimState.VT

        # ========================================================
        # 1. Potential Differences (Electric Field Drivers)
        # ========================================================
        dpsi_x = (state.phi[1:] - state.phi[:-1]) / VT
        dpsi_y = (state.phi[state.Nx:] - state.phi[:-state.Nx]) / VT
        dpsi_n_x = dpsi_x + getattr(state, 'd_ln_nie_x', 0.0)
        dpsi_n_y = dpsi_y + getattr(state, 'd_ln_nie_y', 0.0)

        # ========================================================
        # 2. Diffusivity Coefficients (From Reference Continuity_Engine)
        # ========================================================
        alpha_x_r = self.q * state.Dn_x / (state.dx * state.cv_x[:-1])
        alpha_x_l = self.q * state.Dn_x / (state.dx * state.cv_x[1:])

        horizontal_fix = np.arange(state.Nx - 1, N - state.Nx, state.Nx)
        alpha_x_r[horizontal_fix] = 0
        alpha_x_l[horizontal_fix] = 0

        alpha_y_t = self.q * state.Dn_y / (state.dy * state.cv_y[:-state.Nx])
        alpha_y_b = self.q * state.Dn_y / (state.dy * state.cv_y[state.Nx:])

        # ========================================================
        # 3. Base Transport Coefficients w.r.t Electrons (Linear 'n')
        # ========================================================
        B_x, B_neg_x = B(dpsi_n_x), B(-dpsi_n_x)
        B_y, B_neg_y = B(dpsi_n_y), B(-dpsi_n_y)
        dFn_dn_main = np.zeros(N)
        dFn_dn_main[:-1]        += alpha_x_r * B_neg_x
        dFn_dn_main[1:]         += alpha_x_l * B_x
        dFn_dn_main[:-state.Nx] += alpha_y_t * B_neg_y
        dFn_dn_main[state.Nx:]  += alpha_y_b * B_y

        dFn_dn_right = np.zeros(N); dFn_dn_right[:-1] = -alpha_x_r * B_x
        dFn_dn_left = np.zeros(N); dFn_dn_left[1:] = -alpha_x_l * B_neg_x
        dFn_dn_top = np.zeros(N); dFn_dn_top[:-state.Nx] = -alpha_y_t * B_y
        dFn_dn_bottom = np.zeros(N); dFn_dn_bottom[state.Nx:] = -alpha_y_b * B_neg_y

        # ========================================================
        # 4. RHS Residual Calculation (F_n)
        # ========================================================
        F_n = (dFn_dn_main * state.n +
               dFn_dn_right * np.roll(state.n, -1) +
               dFn_dn_left * np.roll(state.n, 1) +
               dFn_dn_top * np.roll(state.n, -state.Nx) +
               dFn_dn_bottom * np.roll(state.n, state.Nx))

        R, dR_dn, dR_dp = self.physics_engine.get_newton_recombination(
            n=state.n, p=state.p, nie=state.nie, tau_n=state.tau_n, tau_p=state.tau_p
        )
        F_n += self.q * R * state.semi_fvm_fraction

        generation_b = self._compute_generation(state, dpsi_x, dpsi_y, horizontal_fix, VT)
        F_n -= generation_b

        s_idx = self.schottky_exchange_nodes
        if s_idx.size:
            active = state.schottky_vsurf_mask
            exchange = self.q * state.schottky_s_n[active]
            F_n[s_idx] += exchange * (state.n[s_idx] - state.schottky_n_bnd[active])

        F_n[self.ox_idx] = 0.0
        F_n[self.bnd_idx] = 0.0

        if residual_only:
            scale = (
                np.abs(dFn_dn_main) * np.abs(state.n)
                + self.q * (np.abs(R) + np.abs(dR_dn) * np.abs(state.n)) * state.semi_fvm_fraction
                + np.abs(generation_b)
            )
            if s_idx.size:
                scale[s_idx] += exchange * (np.abs(state.n[s_idx]) + np.abs(state.schottky_n_bnd[active]))
            scale[self.ox_idx] = 0.0
            scale[self.bnd_idx] = 0.0
            return F_n, scale

        # ========================================================
        # 5. Transport Derivatives w.r.t Potential ('phi') & Mobility Slopes
        # ========================================================
        dFn_dpsi_right = np.zeros(N)
        dFn_dpsi_right[:-1] = (alpha_x_r / VT) * (-dB(-dpsi_n_x) * state.n[:-1] - dB(dpsi_n_x) * state.n[1:])

        dFn_dpsi_top = np.zeros(N)
        dFn_dpsi_top[:-state.Nx] = (alpha_y_t / VT) * (-dB(-dpsi_n_y) * state.n[:-state.Nx] - dB(dpsi_n_y) * state.n[state.Nx:])

        dFn_dpsi_left = np.zeros(N)
        dFn_dpsi_left[1:] = (alpha_x_l / VT) * (-dB(dpsi_n_x) * state.n[1:] - dB(-dpsi_n_x) * state.n[:-1])

        dFn_dpsi_bottom = np.zeros(N)
        dFn_dpsi_bottom[state.Nx:] = (alpha_y_b / VT) * (-dB(dpsi_n_y) * state.n[state.Nx:] - dB(-dpsi_n_y) * state.n[:-state.Nx])

        if diffusivity_slopes is not None:
            start, end = self.nodes_R, self.nodes_L
            # Product rule for D times the Scharfetter-Gummel balance.
            balance_x = B_neg_x[start] * state.n[start] - B_x[start] * state.n[end]
            balance_y = B_neg_y * state.n[:-state.Nx] - B_y * state.n[state.Nx:]
            coeff_x = self.q * balance_x / state.dx[start]
            coeff_y = self.q * balance_y / state.dy

            # Potential derivatives: dD/d(phi_end - phi_start)
            flux_dphi_x = coeff_x * diffusivity_slopes.dD_dphi_x[start]
            dFn_dpsi_right[start] += flux_dphi_x / state.cv_x[start]
            dFn_dpsi_left[end] += flux_dphi_x / state.cv_x[end]

            if diffusivity_slopes.dD_dphi_y is not None:
                flux_dphi_y = coeff_y * diffusivity_slopes.dD_dphi_y
                dFn_dpsi_top[:-state.Nx] += flux_dphi_y / state.cv_y[:-state.Nx]
                dFn_dpsi_bottom[state.Nx:] += flux_dphi_y / state.cv_y[state.Nx:]

            # Carrier-density derivatives: dD/dn_start and dD/dn_end (quasi-Fermi mobility)
            if diffusivity_slopes.dD_dc_start_x is not None:
                flux_dn_start_x = coeff_x * diffusivity_slopes.dD_dc_start_x[start]
                flux_dn_end_x = coeff_x * diffusivity_slopes.dD_dc_end_x[start]
                dFn_dn_main[start] += flux_dn_start_x / state.cv_x[start]
                dFn_dn_right[start] += flux_dn_end_x / state.cv_x[start]
                dFn_dn_main[end] -= flux_dn_end_x / state.cv_x[end]
                dFn_dn_left[end] -= flux_dn_start_x / state.cv_x[end]

            if diffusivity_slopes.dD_dc_start_y is not None:
                flux_dn_start_y = coeff_y * diffusivity_slopes.dD_dc_start_y
                flux_dn_end_y = coeff_y * diffusivity_slopes.dD_dc_end_y
                dFn_dn_main[:-state.Nx] += flux_dn_start_y / state.cv_y[:-state.Nx]
                dFn_dn_top[:-state.Nx] += flux_dn_end_y / state.cv_y[:-state.Nx]
                dFn_dn_main[state.Nx:] -= flux_dn_end_y / state.cv_y[state.Nx:]
                dFn_dn_bottom[state.Nx:] -= flux_dn_start_y / state.cv_y[state.Nx:]

        # The derivative w.r.t the local node potential is exactly the negative sum of its outgoing edge dependencies
        dFn_dpsi_main = -(dFn_dpsi_right + dFn_dpsi_left + dFn_dpsi_top + dFn_dpsi_bottom)

        # ========================================================
        # 6. Source & Schottky Jacobian Terms
        # ========================================================
        dFn_dn_main += self.q * dR_dn * state.semi_fvm_fraction
        dFn_dp_main = self.q * dR_dp * state.semi_fvm_fraction

        if s_idx.size:
            dFn_dn_main[s_idx] += exchange

        # ========================================================
        # 7. Variable Strategy Transformation (Chain Rule)
        # ========================================================

        if self.solving_variable in ['QUASI_FERMI', 'SLOTBOOM']:
            # if self.solving_variable == 'QUASI_FERMI':
            dn_dpsi = state.n / VT
            dp_dpsi = -state.p / VT
            # else:
            #     dn_dpsi = state.nie * np.exp(state.phi / VT) / VT
                
            dFn_dpsi_main += dFn_dn_main * dn_dpsi + dFn_dp_main * dp_dpsi
            dFn_dpsi_right += dFn_dn_right * np.roll(dn_dpsi, -1)
            dFn_dpsi_left += dFn_dn_left * np.roll(dn_dpsi, 1)
            dFn_dpsi_top += dFn_dn_top * np.roll(dn_dpsi, -state.Nx)
            dFn_dpsi_bottom += dFn_dn_bottom * np.roll(dn_dpsi, state.Nx)


        if self.solving_variable == 'LOGARITHMIC':
            dFn_dn_main *= state.n
            dFn_dn_right    *= np.roll(state.n, -1)
            dFn_dn_left    *= np.roll(state.n, 1)
            dFn_dn_top    *= np.roll(state.n, -state.Nx)
            dFn_dn_bottom    *= np.roll(state.n, state.Nx)
            dFn_dp_main *= state.p

            
        elif self.solving_variable == 'QUASI_FERMI':
            dFn_dn_main *= (-state.n / VT)
            dFn_dn_right    *= (-np.roll(state.n, -1) / VT)
            dFn_dn_left    *= (-np.roll(state.n, 1) / VT)
            dFn_dn_top    *= (-np.roll(state.n, -state.Nx) / VT)
            dFn_dn_bottom    *= (-np.roll(state.n, state.Nx) / VT)
            dFn_dp_main *= (state.p / VT)


        elif self.solving_variable == 'SLOTBOOM':
            # Slotboom variables: u = Phi_n, v = Phi_p
            # n = nie * exp(phi / VT) * u  =>  dn/du = nie * exp(phi / VT)
            # p = nie * exp(-phi / VT) * v =>  dp/dv = nie * exp(-phi / VT)
            semi = state.non_oxide_idx
            dn_du = np.zeros(N)
            dp_dv = np.zeros(N)
            dn_du[semi] = state.nie[semi] * np.exp(state.phi[semi] / VT)
            dp_dv[semi] = state.nie[semi] * np.exp(-state.phi[semi] / VT)
            
            dFn_dn_main *= dn_du
            dFn_dn_right    *= np.roll(dn_du, -1)
            dFn_dn_left    *= np.roll(dn_du, 1)
            dFn_dn_top    *= np.roll(dn_du, -state.Nx)
            dFn_dn_bottom    *= np.roll(dn_du, state.Nx)
            
            dFn_dp_main *= dp_dv



        # ----------------------------------------------------
        # 8. Concatenate 
        # ----------------------------------------------------
        V_loc = np.concatenate([
            dFn_dpsi_main,                  dFn_dn_main,                    dFn_dp_main,
            dFn_dpsi_right[self.nodes_R],   dFn_dn_right[self.nodes_R],
            dFn_dpsi_left[self.nodes_L],    dFn_dn_left[self.nodes_L],
            dFn_dpsi_top[self.nodes_T],     dFn_dn_top[self.nodes_T],
            dFn_dpsi_bottom[self.nodes_B],  dFn_dn_bottom[self.nodes_B]
        ])

        # ----------------------------------------------------
        # 9. Apply Boolean Masks natively
        # ----------------------------------------------------
        # Execute the masks instantly in C-memory
        V_loc[self.mask_zero_out] = 0.0
        V_loc[self.mask_identity] = 1.0

        # Update the residual equations for boundaries
        F_n[self.ox_idx] = 0.0
        F_n[self.bnd_idx] = 0.0

        # Flat, rigorous matrix package ready for the assembler
        return F_n, V_loc