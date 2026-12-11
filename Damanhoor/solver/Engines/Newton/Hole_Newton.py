import numpy as np
from solver.Mathematical_functions.Bernoulli import Bernoulli as B, dBernoulli as dB
from Physics import constants
from solver.Current_Density_Engine import CurrentDensityEngine

class HoleNewton:
    """
    Vectorized Newton engine for the 2D Hole Continuity Equation.
    Computes exact transport derivatives w.r.t phi, n, p and localizes 3N matrix assembly.
    """
    def __init__(self, physics_engine, solving_variable, state):
        self.physics_engine = physics_engine
        self.solving_variable = solving_variable.upper()  
        self.Current_Density_Engine = CurrentDensityEngine()
        self.q = constants.q

        # Hole Continuity sits on row 3i + 2
        self.ROW_OFFSET = 2  
        
        self._setup_geometry(state)
        self._setup_matrix_coordinates(state)
        self._setup_boundary_and_oxide_masks(state)



    def _setup_geometry(self, state):
        N = state.N_unk
        self.nodes = np.arange(N)
        self.horizontal_fix = np.arange(state.Nx - 1, N - state.Nx, state.Nx)
        self.nodes_R = np.delete(np.arange(N - 1), self.horizontal_fix)
        # self.nodes_L = np.delete(np.arange(1, N), self.horizontal_fix + 1) # da kan ghalat
        self.nodes_L = np.delete(np.arange(1, N), self.horizontal_fix) 
        self.nodes_T = np.arange(N - state.Nx)   
        self.nodes_B = np.arange(state.Nx, N)    


    def _setup_matrix_coordinates(self, state):
        I_row = 3 * self.nodes + self.ROW_OFFSET
        self.I_cached = np.concatenate([
            I_row, I_row, I_row,                                           # Main block:          dF_dpsi,         dF_dn,         dF_dp 
            I_row[self.nodes_R], I_row[self.nodes_R], I_row[self.nodes_R], # Right connections:   dF_dpsi_right,   dF_dn_right,   dF_dp_right
            I_row[self.nodes_L], I_row[self.nodes_L], I_row[self.nodes_L], # Left connections:    dF_dpsi_left,    dF_dn_left,    dF_dp_left
            I_row[self.nodes_T], I_row[self.nodes_T], I_row[self.nodes_T], # Top connections:     dF_dpsi_top,     dF_dn_top,     dF_dp_top 
            I_row[self.nodes_B], I_row[self.nodes_B], I_row[self.nodes_B], # Bottom connections:  dF_dpsi_bottom,  dF_dn_bottom,  dF_dp_bottom 
        ])

        self.J_cached = np.concatenate([
            3 * self.nodes,                     3 * self.nodes + 1,                 3 * self.nodes + 2,
            3 * (self.nodes_R + 1),             3 * (self.nodes_R + 1) + 1,         3 * (self.nodes_R + 1) + 2,
            3 * (self.nodes_L - 1),             3 * (self.nodes_L - 1) + 1,         3 * (self.nodes_L - 1) + 2,
            3 * (self.nodes_T + state.Nx),      3 * (self.nodes_T + state.Nx) + 1,  3 * (self.nodes_T + state.Nx) + 2,
            3 * (self.nodes_B - state.Nx),      3 * (self.nodes_B - state.Nx) + 1,  3 * (self.nodes_B - state.Nx) + 2,
        ])

    def _setup_boundary_and_oxide_masks(self, state):
        self.ox_idx = state.oxide_idx
        # self.bnd_idx = state.ohmic_nodes
        self.bnd_idx = np.concatenate([state.ohmic_nodes, state.schottky_vsurf_false_nodes])
        self.schottky_exchange_nodes = state.schottky_vsurf_true_nodes
        
        ox_rows = 3 * self.ox_idx + self.ROW_OFFSET
        bnd_rows = 3 * self.bnd_idx + self.ROW_OFFSET
        all_bnd_rows = np.concatenate([ox_rows, bnd_rows])
        
        is_bnd_row = np.isin(self.I_cached, all_bnd_rows)
        is_main_diag = self.I_cached == self.J_cached
        
        self.mask_zero_out = is_bnd_row & ~is_main_diag
        self.mask_identity = is_bnd_row & is_main_diag





    def compute_equation(self, state, diffusivity_slopes=None, electron_diffusivity_slopes=None, impact_data=None):
        N = state.N_unk
        VT = constants.SimState.VT

        # 1. Potential Differences (Electric Field Drivers)
        dpsi_x = (state.phi[1:] - state.phi[:-1]) / VT
        dpsi_y = (state.phi[state.Nx:] - state.phi[:-state.Nx]) / VT
        dpsi_p_x = dpsi_x - getattr(state, 'd_ln_nie_x', 0.0)
        dpsi_p_y = dpsi_y - getattr(state, 'd_ln_nie_y', 0.0)

        # 2. Diffusivity Coefficients for Holes
        alpha_x_r = self.q * state.Dp_x / (state.dx * state.cv_x[:-1])
        alpha_x_l = self.q * state.Dp_x / (state.dx * state.cv_x[1:])
        
        horizontal_fix = np.arange(state.Nx - 1, N - state.Nx, state.Nx)
        alpha_x_r[horizontal_fix] = 0
        alpha_x_l[horizontal_fix] = 0

        alpha_y_t = self.q * state.Dp_y / (state.dy * state.cv_y[:-state.Nx])
        alpha_y_b = self.q * state.Dp_y / (state.dy * state.cv_y[state.Nx:])

        # 3. Base Transport Derivatives w.r.t Holes (Linear 'p')
        # Notice the Bernoulli arguments are inverted compared to ElectronNewton
        B_x, B_neg_x = B(dpsi_p_x), B(-dpsi_p_x)
        B_y, B_neg_y = B(dpsi_p_y), B(-dpsi_p_y)
        dFp_dp_main = np.zeros(N)
        dFp_dp_main[:-1]        += alpha_x_r * B_x
        dFp_dp_main[1:]         += alpha_x_l * B_neg_x
        dFp_dp_main[:-state.Nx] += alpha_y_t * B_y
        dFp_dp_main[state.Nx:]  += alpha_y_b * B_neg_y

        dFp_dp_right = np.zeros(N); dFp_dp_right[:-1] = -alpha_x_r * B_neg_x
        dFp_dp_left = np.zeros(N); dFp_dp_left[1:] = -alpha_x_l * B_x
        dFp_dp_top = np.zeros(N); dFp_dp_top[:-state.Nx] = -alpha_y_t * B_neg_y
        dFp_dp_bottom = np.zeros(N); dFp_dp_bottom[state.Nx:] = -alpha_y_b * B_y

        # 4. Base Transport Derivatives w.r.t Potential ('phi')
        # The chain rule derivation for holes yields positive additions for the dB components
        dFp_dpsi_right = np.zeros(N)
        dFp_dpsi_right[:-1] = (alpha_x_r / VT) * (dB(dpsi_p_x) * state.p[:-1] + dB(-dpsi_p_x) * state.p[1:])

        dFp_dpsi_top = np.zeros(N)
        dFp_dpsi_top[:-state.Nx] = (alpha_y_t / VT) * (dB(dpsi_p_y) * state.p[:-state.Nx] + dB(-dpsi_p_y) * state.p[state.Nx:])

        dFp_dpsi_left = np.zeros(N)
        dFp_dpsi_left[1:] = (alpha_x_l / VT) * (dB(-dpsi_p_x) * state.p[1:] + dB(dpsi_p_x) * state.p[:-1])

        dFp_dpsi_bottom = np.zeros(N)
        dFp_dpsi_bottom[state.Nx:] = (alpha_y_b / VT) * (dB(-dpsi_p_y) * state.p[state.Nx:] + dB(dpsi_p_y) * state.p[:-state.Nx])

        # 5. Residual Calculation (F_p)
        # Computed before adding nonlinear dD/dp terms to dFp_dp_*.
        F_p = (dFp_dp_main * state.p +
               dFp_dp_right * np.roll(state.p, -1) +
               dFp_dp_left * np.roll(state.p, 1) +
               dFp_dp_top * np.roll(state.p, -state.Nx) +
               dFp_dp_bottom * np.roll(state.p, state.Nx))

        if diffusivity_slopes is not None:
            start, end = self.nodes_R, self.nodes_L
            # Product rule for D times the Scharfetter-Gummel balance.
            balance_x = B_x[start] * state.p[start] - B_neg_x[start] * state.p[end]
            balance_y = B_y * state.p[:-state.Nx] - B_neg_y * state.p[state.Nx:]
            coeff_x = self.q * balance_x / state.dx[start]
            coeff_y = self.q * balance_y / state.dy

            # Potential derivatives: dD/d(phi_end - phi_start)
            flux_dphi_x = coeff_x * diffusivity_slopes.dD_dphi_x[start]
            dFp_dpsi_right[start] += flux_dphi_x / state.cv_x[start]
            dFp_dpsi_left[end] += flux_dphi_x / state.cv_x[end]

            if diffusivity_slopes.dD_dphi_y is not None:
                flux_dphi_y = coeff_y * diffusivity_slopes.dD_dphi_y
                dFp_dpsi_top[:-state.Nx] += flux_dphi_y / state.cv_y[:-state.Nx]
                dFp_dpsi_bottom[state.Nx:] += flux_dphi_y / state.cv_y[state.Nx:]

            # Carrier-density derivatives: dD/dp_start and dD/dp_end (quasi-Fermi mobility)
            if diffusivity_slopes.dD_dc_start_x is not None:
                flux_dp_start_x = coeff_x * diffusivity_slopes.dD_dc_start_x[start]
                flux_dp_end_x = coeff_x * diffusivity_slopes.dD_dc_end_x[start]
                dFp_dp_main[start] += flux_dp_start_x / state.cv_x[start]
                dFp_dp_right[start] += flux_dp_end_x / state.cv_x[start]
                dFp_dp_main[end] -= flux_dp_end_x / state.cv_x[end]
                dFp_dp_left[end] -= flux_dp_start_x / state.cv_x[end]

            if diffusivity_slopes.dD_dc_start_y is not None:
                flux_dp_start_y = coeff_y * diffusivity_slopes.dD_dc_start_y
                flux_dp_end_y = coeff_y * diffusivity_slopes.dD_dc_end_y
                dFp_dp_main[:-state.Nx] += flux_dp_start_y / state.cv_y[:-state.Nx]
                dFp_dp_top[:-state.Nx] += flux_dp_end_y / state.cv_y[:-state.Nx]
                dFp_dp_main[state.Nx:] -= flux_dp_end_y / state.cv_y[state.Nx:]
                dFp_dp_bottom[state.Nx:] -= flux_dp_start_y / state.cv_y[state.Nx:]

        dFp_dpsi_main = -(dFp_dpsi_right + dFp_dpsi_left + dFp_dpsi_top + dFp_dpsi_bottom)

        # 6. Recombination Injection
        R, dR_dn, dR_dp = self.physics_engine.get_newton_recombination(
            n=state.n, p=state.p, nie=state.nie, tau_n=state.tau_n, tau_p=state.tau_p
        )
        
        F_p += self.q * R * state.semi_fvm_fraction
        dFp_dp_main += self.q * dR_dp * state.semi_fvm_fraction
        dFp_dn_main = self.q * dR_dn * state.semi_fvm_fraction



        # ========================================================
        # 6. Generation Injection (Analytical Impact Ionization)
        # ========================================================
        dFp_dn_right = np.zeros(N)
        dFp_dn_left = np.zeros(N)
        dFp_dn_top = np.zeros(N)
        dFp_dn_bottom = np.zeros(N)

        if impact_data is None and self.physics_engine.config.linear_impact_ionization:
            impact_data = self.physics_engine.get_newton_generation(
                state,
                electron_slopes=electron_diffusivity_slopes,
                hole_slopes=diffusivity_slopes,
            )

        if impact_data is not None:
            F_p -= impact_data.G
            dFp_dpsi_main -= impact_data.dG_dphi_main
            dFp_dpsi_right -= impact_data.dG_dphi_right
            dFp_dpsi_left -= impact_data.dG_dphi_left
            dFp_dpsi_top -= impact_data.dG_dphi_top
            dFp_dpsi_bottom -= impact_data.dG_dphi_bottom

            dFp_dn_main -= impact_data.dG_dn_main
            dFp_dn_right -= impact_data.dG_dn_right
            dFp_dn_left -= impact_data.dG_dn_left
            dFp_dn_top -= impact_data.dG_dn_top
            dFp_dn_bottom -= impact_data.dG_dn_bottom

            dFp_dp_main -= impact_data.dG_dp_main
            dFp_dp_right -= impact_data.dG_dp_right
            dFp_dp_left -= impact_data.dG_dp_left
            dFp_dp_top -= impact_data.dG_dp_top
            dFp_dp_bottom -= impact_data.dG_dp_bottom

        # # 6b. Schottky Thermionic-Emission Boundary Condition
        # if len(getattr(state, 'schottky_nodes', ())) > 0:
        #     # s_idx = state.schottky_nodes
        #     s_idx = state.schottky_vsurf_true_nodes
        #     F_p[s_idx] += self.q * state.schottky_s_p * (state.p[s_idx] - state.schottky_p_bnd)
        #     dFp_dp_main[s_idx] += self.q * state.schottky_s_p

        s_idx = self.schottky_exchange_nodes
        if s_idx.size:
            active = state.schottky_vsurf_mask
            exchange = self.q * state.schottky_s_p[active]
            F_p[s_idx] += exchange * (state.p[s_idx] - state.schottky_p_bnd[active])
            dFp_dp_main[s_idx] += exchange

        # 7. Variable Strategy Transformation (Chain Rule)
        if self.solving_variable in ['QUASI_FERMI', 'SLOTBOOM']:
            # if self.solving_variable == 'QUASI_FERMI':
            dp_dpsi = -state.p / VT
            dn_dpsi = state.n / VT
            # else:
            #     dp_dpsi = -state.nie * np.exp(-state.phi / VT) / VT
                
            dFp_dpsi_main += dFp_dp_main * dp_dpsi + dFp_dn_main * dn_dpsi
            dFp_dpsi_right += dFp_dp_right * np.roll(dp_dpsi, -1) + dFp_dn_right * np.roll(dn_dpsi, -1)
            dFp_dpsi_left += dFp_dp_left * np.roll(dp_dpsi, 1) + dFp_dn_left * np.roll(dn_dpsi, 1)
            dFp_dpsi_top += dFp_dp_top * np.roll(dp_dpsi, -state.Nx) + dFp_dn_top * np.roll(dn_dpsi, -state.Nx)
            dFp_dpsi_bottom += dFp_dp_bottom * np.roll(dp_dpsi, state.Nx) + dFp_dn_bottom * np.roll(dn_dpsi, state.Nx)

        if self.solving_variable == 'LOGARITHMIC':
            dFp_dp_main *= state.p
            dFp_dp_right    *= np.roll(state.p, -1)
            dFp_dp_left    *= np.roll(state.p, 1)
            dFp_dp_top    *= np.roll(state.p, -state.Nx)
            dFp_dp_bottom    *= np.roll(state.p, state.Nx)
            dFp_dn_main *= state.n
            dFp_dn_right    *= np.roll(state.n, -1)
            dFp_dn_left     *= np.roll(state.n, 1)
            dFp_dn_top      *= np.roll(state.n, -state.Nx)
            dFp_dn_bottom   *= np.roll(state.n, state.Nx)
            
        elif self.solving_variable == 'QUASI_FERMI':
            # Note the positive sign for holes compared to electrons
            dFp_dp_main *= (state.p / VT)
            dFp_dp_right    *= (np.roll(state.p, -1) / VT)
            dFp_dp_left    *= (np.roll(state.p, 1) / VT)
            dFp_dp_top    *= (np.roll(state.p, -state.Nx) / VT)
            dFp_dp_bottom    *= (np.roll(state.p, state.Nx) / VT)
            dFp_dn_main *= (-state.n / VT)
            dFp_dn_right    *= (-np.roll(state.n, -1) / VT)
            dFp_dn_left     *= (-np.roll(state.n, 1) / VT)
            dFp_dn_top      *= (-np.roll(state.n, -state.Nx) / VT)
            dFp_dn_bottom   *= (-np.roll(state.n, state.Nx) / VT)

        elif self.solving_variable == 'SLOTBOOM':
            semi = state.non_oxide_idx
            dn_du = np.zeros(N)
            dp_dv = np.zeros(N)
            dn_du[semi] = state.nie[semi] * np.exp(state.phi[semi] / VT)
            dp_dv[semi] = state.nie[semi] * np.exp(-state.phi[semi] / VT)
            
            dFp_dp_main *= dp_dv
            dFp_dp_right    *= np.roll(dp_dv, -1)
            dFp_dp_left    *= np.roll(dp_dv, 1)
            dFp_dp_top    *= np.roll(dp_dv, -state.Nx)
            dFp_dp_bottom    *= np.roll(dp_dv, state.Nx)
            dFp_dn_main *= dn_du
            dFp_dn_right    *= np.roll(dn_du, -1)
            dFp_dn_left     *= np.roll(dn_du, 1)
            dFp_dn_top      *= np.roll(dn_du, -state.Nx)
            dFp_dn_bottom   *= np.roll(dn_du, state.Nx)

        # 8. Concatenate 
        V_loc = np.concatenate([
            dFp_dpsi_main,                  dFp_dn_main,                    dFp_dp_main,
            dFp_dpsi_right[self.nodes_R],   dFp_dn_right[self.nodes_R],     dFp_dp_right[self.nodes_R],
            dFp_dpsi_left[self.nodes_L],    dFp_dn_left[self.nodes_L],      dFp_dp_left[self.nodes_L],
            dFp_dpsi_top[self.nodes_T],     dFp_dn_top[self.nodes_T],       dFp_dp_top[self.nodes_T],
            dFp_dpsi_bottom[self.nodes_B],  dFp_dn_bottom[self.nodes_B],    dFp_dp_bottom[self.nodes_B],
        ])

        # 9. Apply Boolean Masks
        V_loc[self.mask_zero_out] = 0.0
        V_loc[self.mask_identity] = 1.0

        F_p[self.ox_idx] = 0.0
        F_p[self.bnd_idx] = 0.0

        return F_p, V_loc