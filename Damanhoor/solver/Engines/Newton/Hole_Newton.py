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
        self.nodes_L = np.delete(np.arange(1, N), self.horizontal_fix)
        self.nodes_T = np.arange(N - state.Nx)
        self.nodes_B = np.arange(state.Nx, N)

    def _setup_matrix_coordinates(self, state):
        """Builds the 1D arrays for Row (I) and Col (J) matrix coordinates."""
        I_row = 3 * self.nodes + self.ROW_OFFSET

        # Must perfectly match the concatenation order in compute_equation()
        self.I_cached = np.concatenate([
            I_row, I_row, I_row,                                             # Main:   dF_dpsi,        dF_dn,        dF_dp
            I_row[self.nodes_R], I_row[self.nodes_R], I_row[self.nodes_R],   # Right:  dF_dpsi_right,  dF_dn_right,  dF_dp_right
            I_row[self.nodes_L], I_row[self.nodes_L], I_row[self.nodes_L],   # Left:   dF_dpsi_left,   dF_dn_left,   dF_dp_left
            I_row[self.nodes_T], I_row[self.nodes_T], I_row[self.nodes_T],   # Top:    dF_dpsi_top,    dF_dn_top,    dF_dp_top
            I_row[self.nodes_B], I_row[self.nodes_B], I_row[self.nodes_B],   # Bottom: dF_dpsi_bottom, dF_dn_bottom, dF_dp_bottom
        ])

        self.J_cached = np.concatenate([
            3 * self.nodes,                 3 * self.nodes + 1,                 3 * self.nodes + 2,
            3 * (self.nodes_R + 1),         3 * (self.nodes_R + 1) + 1,         3 * (self.nodes_R + 1) + 2,
            3 * (self.nodes_L - 1),         3 * (self.nodes_L - 1) + 1,         3 * (self.nodes_L - 1) + 2,
            3 * (self.nodes_T + state.Nx),  3 * (self.nodes_T + state.Nx) + 1,  3 * (self.nodes_T + state.Nx) + 2,
            3 * (self.nodes_B - state.Nx),  3 * (self.nodes_B - state.Nx) + 1,  3 * (self.nodes_B - state.Nx) + 2,
        ])

    def _setup_boundary_and_oxide_masks(self, state):
        """Pre-computes boolean arrays for instant boundary wiping at C-speed."""
        self.ox_idx = state.oxide_idx
        self.bnd_idx = np.concatenate([state.ohmic_nodes, state.schottky_vsurf_false_nodes])
        self.schottky_exchange_nodes = state.schottky_vsurf_true_nodes

        ox_rows = 3 * self.ox_idx + self.ROW_OFFSET
        bnd_rows = 3 * self.bnd_idx + self.ROW_OFFSET
        all_bnd_rows = np.concatenate([ox_rows, bnd_rows])

        is_bnd_row = np.isin(self.I_cached, all_bnd_rows)
        is_main_diag = self.I_cached == self.J_cached

        self.mask_zero_out = is_bnd_row & ~is_main_diag
        self.mask_identity = is_bnd_row & is_main_diag

    # =========================================================================
    # RECOMBINATION, GENERATION & MOBILITY TERMS
    # =========================================================================
    def _compute_recombination(self, state):
        """Return scaled recombination residual and Jacobian derivatives."""
        R, dR_dn, dR_dp = self.physics_engine.get_newton_recombination(
            n=state.n, p=state.p, nie=state.nie, tau_n=state.tau_n, tau_p=state.tau_p
        )
        weight = self.q * state.semi_fvm_fraction
        return {
            'R':       weight * R,
            'dR_dn':   weight * dR_dn,
            'dR_dp':   weight * dR_dp,
            'dR_dpsi': 0.0,
        }

    def _compute_generation(self, state, dpsi_x, dpsi_y, VT):
        """Return generation residual and Jacobian derivatives."""
        current_dict = self.Current_Density_Engine.calculate_edge_currents(state)
        E_edge_x = -dpsi_x * VT / state.dx
        E_edge_x[self.horizontal_fix] = 0.0
        E_edge_y = -dpsi_y * VT / state.dy

        _, generation_b = self.physics_engine.get_generation(
            n=state.n, p=state.p,
            E_edge_x=E_edge_x, E_edge_y=E_edge_y,
            Jn_edge_x=current_dict['Jn_x'], Jn_edge_y=current_dict['Jn_y'],
            Jp_edge_x=current_dict['Jp_x'], Jp_edge_y=current_dict['Jp_y'],
            dx=state.dx, dy=state.dy,
            contact_nodes=state.ohmic_nodes,
        )
        return {
            'G':              generation_b,
            # Potential derivatives: dG_i / d(phi) at center and 4 neighbors (from E_i, J_n, J_p)
            'dG_dpsi_main':   0.0,
            'dG_dpsi_right':  0.0,
            'dG_dpsi_left':   0.0,
            'dG_dpsi_top':    0.0,
            'dG_dpsi_bottom': 0.0,
            # Electron derivatives: dG_i / d(n) at center and 4 neighbors (from alpha_n * |J_n|)
            'dG_dn_main':     0.0,
            'dG_dn_right':    0.0,
            'dG_dn_left':     0.0,
            'dG_dn_top':      0.0,
            'dG_dn_bottom':   0.0,
            # Hole derivatives: dG_i / d(p) at center and 4 neighbors (from alpha_p * |J_p|)
            'dG_dp_main':     0.0,
            'dG_dp_right':    0.0,
            'dG_dp_left':     0.0,
            'dG_dp_top':      0.0,
            'dG_dp_bottom':   0.0,
        }

    def _compute_mobility_derivatives(self, state, B_x, B_neg_x, B_y, B_neg_y, diffusivity_slopes):
        """Return x- and y-edge mobility derivative contributions to the hole Jacobian."""
        if diffusivity_slopes is None:
            return None

        N = state.N_unk
        dpsi_right  = np.zeros(N)
        dpsi_left   = np.zeros(N)
        dpsi_top    = np.zeros(N)
        dpsi_bottom = np.zeros(N)
        dp_main     = np.zeros(N)
        dp_right    = np.zeros(N)
        dp_left     = np.zeros(N)
        dp_top      = np.zeros(N)
        dp_bottom   = np.zeros(N)

        x_start, x_end = self.nodes_R, self.nodes_L
        y_start, y_end = self.nodes_T, self.nodes_B
        coeff_x = self.q * (B_x[x_start] * state.p[x_start] - B_neg_x[x_start] * state.p[x_end]) / state.dx[x_start]
        coeff_y = self.q * (B_y * state.p[y_start] - B_neg_y * state.p[y_end]) / state.dy

        axes = (
            (
                x_start, x_end, coeff_x, state.cv_x,
                None if diffusivity_slopes.dD_dphi_x is None else diffusivity_slopes.dD_dphi_x[x_start],
                None if diffusivity_slopes.dD_dc_start_x is None else diffusivity_slopes.dD_dc_start_x[x_start],
                None if diffusivity_slopes.dD_dc_end_x is None else diffusivity_slopes.dD_dc_end_x[x_start],
                dpsi_right, dpsi_left, dp_right, dp_left,
            ),
            (
                y_start, y_end, coeff_y, state.cv_y,
                diffusivity_slopes.dD_dphi_y,
                diffusivity_slopes.dD_dc_start_y,
                diffusivity_slopes.dD_dc_end_y,
                dpsi_top, dpsi_bottom, dp_top, dp_bottom,
            ),
        )

        for start, end, coeff, cv, dD_dphi, dD_dc_start, dD_dc_end, dpsi_fwd, dpsi_bwd, dp_fwd, dp_bwd in axes:
            if dD_dphi is not None:
                flux_dphi = coeff * dD_dphi
                dpsi_fwd[start] += flux_dphi / cv[start]
                dpsi_bwd[end]   += flux_dphi / cv[end]

            if dD_dc_start is not None:
                flux_dc_start = coeff * dD_dc_start
                flux_dc_end   = coeff * dD_dc_end
                dp_main[start] += flux_dc_start / cv[start]
                dp_fwd[start]  += flux_dc_end / cv[start]
                dp_main[end]   -= flux_dc_end / cv[end]
                dp_bwd[end]    -= flux_dc_start / cv[end]

        return {
            'dpsi_right':  dpsi_right,
            'dpsi_left':   dpsi_left,
            'dpsi_top':    dpsi_top,
            'dpsi_bottom': dpsi_bottom,
            'dp_main':     dp_main,
            'dp_right':    dp_right,
            'dp_left':     dp_left,
            'dp_top':      dp_top,
            'dp_bottom':   dp_bottom,
        }

    # =========================================================================
    # PHASE 2: EXECUTION ENGINE (Runs every Newton iteration)
    # =========================================================================
    def compute_residual(self, state):
        """Return the hole continuity residual (A/cm^3) and per-node scale."""
        return self.compute_equation(state, residual_only=True)

    def compute_equation(self, state, diffusivity_slopes=None, residual_only=False):
        N = state.N_unk
        VT = constants.SimState.VT

        # ========================================================
        # 1. Potential Differences (Electric Field Drivers)
        # ========================================================
        dpsi_x   = (state.phi[1:] - state.phi[:-1]) / VT
        dpsi_y   = (state.phi[state.Nx:] - state.phi[:-state.Nx]) / VT
        dpsi_p_x = dpsi_x - getattr(state, 'd_ln_nie_x', 0.0)
        dpsi_p_y = dpsi_y - getattr(state, 'd_ln_nie_y', 0.0)

        # ========================================================
        # 2. Diffusivity Coefficients
        # ========================================================
        alpha_x_r = self.q * state.Dp_x / (state.dx * state.cv_x[:-1])
        alpha_x_l = self.q * state.Dp_x / (state.dx * state.cv_x[1:])
        alpha_x_r[self.horizontal_fix] = 0.0
        alpha_x_l[self.horizontal_fix] = 0.0

        alpha_y_t = self.q * state.Dp_y / (state.dy * state.cv_y[:-state.Nx])
        alpha_y_b = self.q * state.Dp_y / (state.dy * state.cv_y[state.Nx:])

        # ========================================================
        # 3. Base Transport Coefficients w.r.t Holes (Linear 'p')
        # ========================================================
        B_x, B_neg_x = B(dpsi_p_x), B(-dpsi_p_x)
        B_y, B_neg_y = B(dpsi_p_y), B(-dpsi_p_y)

        dFp_dp_main = np.zeros(N)
        dFp_dp_main[:-1]        += alpha_x_r * B_x
        dFp_dp_main[1:]         += alpha_x_l * B_neg_x
        dFp_dp_main[:-state.Nx] += alpha_y_t * B_y
        dFp_dp_main[state.Nx:]  += alpha_y_b * B_neg_y

        dFp_dp_right  = np.zeros(N); dFp_dp_right[:-1]        = -alpha_x_r * B_neg_x
        dFp_dp_left   = np.zeros(N); dFp_dp_left[1:]          = -alpha_x_l * B_x
        dFp_dp_top    = np.zeros(N); dFp_dp_top[:-state.Nx]   = -alpha_y_t * B_neg_y
        dFp_dp_bottom = np.zeros(N); dFp_dp_bottom[state.Nx:] = -alpha_y_b * B_y

        # ========================================================
        # 4. RHS Residual Calculation (F_p)
        # ========================================================
        F_p = (
            dFp_dp_main   * state.p
            + dFp_dp_right  * np.roll(state.p, -1)
            + dFp_dp_left   * np.roll(state.p, 1)
            + dFp_dp_top    * np.roll(state.p, -state.Nx)
            + dFp_dp_bottom * np.roll(state.p, state.Nx)
        )

        # Recombination & Generation source contributions (F_p += R - G)
        rec = self._compute_recombination(state)
        gen = self._compute_generation(state, dpsi_x, dpsi_y, VT)
        F_p += rec['R'] - gen['G']

        # Schottky thermionic-emission boundary contribution
        s_idx = self.schottky_exchange_nodes
        if s_idx.size:
            active = state.schottky_vsurf_mask
            exchange = self.q * state.schottky_s_p[active]
            F_p[s_idx] += exchange * (state.p[s_idx] - state.schottky_p_bnd[active])

        # Enforce zero residual on oxide and Dirichlet boundary nodes
        F_p[self.ox_idx]  = 0.0
        F_p[self.bnd_idx] = 0.0

        if residual_only:
            scale = (
                np.abs(dFp_dp_main) * np.abs(state.p)
                + np.abs(rec['R']) + np.abs(rec['dR_dp']) * np.abs(state.p)
                + np.abs(gen['G'])
            )
            if s_idx.size:
                scale[s_idx] += exchange * (np.abs(state.p[s_idx]) + np.abs(state.schottky_p_bnd[active]))
            scale[self.ox_idx]  = 0.0
            scale[self.bnd_idx] = 0.0
            return F_p, scale

        # ========================================================
        # 5. Base Transport Derivatives w.r.t Potential ('phi')
        # ========================================================
        dFp_dpsi_right = np.zeros(N)
        dFp_dpsi_right[:-1] = (alpha_x_r / VT) * (dB(dpsi_p_x) * state.p[:-1] + dB(-dpsi_p_x) * state.p[1:])

        dFp_dpsi_top = np.zeros(N)
        dFp_dpsi_top[:-state.Nx] = (alpha_y_t / VT) * (dB(dpsi_p_y) * state.p[:-state.Nx] + dB(-dpsi_p_y) * state.p[state.Nx:])

        dFp_dpsi_left = np.zeros(N)
        dFp_dpsi_left[1:] = (alpha_x_l / VT) * (dB(-dpsi_p_x) * state.p[1:] + dB(dpsi_p_x) * state.p[:-1])

        dFp_dpsi_bottom = np.zeros(N)
        dFp_dpsi_bottom[state.Nx:] = (alpha_y_b / VT) * (dB(-dpsi_p_y) * state.p[state.Nx:] + dB(dpsi_p_y) * state.p[:-state.Nx])

        # ========================================================
        # 6. Mobility Derivatives (dD/dphi, dD/dp)
        # ========================================================
        mob = self._compute_mobility_derivatives(
            state, B_x, B_neg_x, B_y, B_neg_y, diffusivity_slopes
        )
        if mob is not None:
            dFp_dpsi_right  += mob['dpsi_right']
            dFp_dpsi_left   += mob['dpsi_left']
            dFp_dpsi_top    += mob['dpsi_top']
            dFp_dpsi_bottom += mob['dpsi_bottom']

            dFp_dp_main     += mob['dp_main']
            dFp_dp_right    += mob['dp_right']
            dFp_dp_left     += mob['dp_left']
            dFp_dp_top      += mob['dp_top']
            dFp_dp_bottom   += mob['dp_bottom']

        # Local potential diagonal from transport + mobility is the negative sum of outgoing edge terms
        dFp_dpsi_main = -(dFp_dpsi_right + dFp_dpsi_left + dFp_dpsi_top + dFp_dpsi_bottom)

        # ========================================================
        # 7. Source & Schottky Jacobian Terms (R, G, Schottky)
        # ========================================================
        dFp_dn_main   = np.zeros(N)
        dFp_dn_right  = np.zeros(N)
        dFp_dn_left   = np.zeros(N)
        dFp_dn_top    = np.zeros(N)
        dFp_dn_bottom = np.zeros(N)

        # Recombination Jacobian (+dR)
        dFp_dpsi_main += rec['dR_dpsi']
        dFp_dp_main   += rec['dR_dp']
        dFp_dn_main   += rec['dR_dn']

        # Generation Jacobian (-dG)
        dFp_dpsi_main   -= gen['dG_dpsi_main']
        dFp_dpsi_right  -= gen['dG_dpsi_right']
        dFp_dpsi_left   -= gen['dG_dpsi_left']
        dFp_dpsi_top    -= gen['dG_dpsi_top']
        dFp_dpsi_bottom -= gen['dG_dpsi_bottom']

        dFp_dp_main     -= gen['dG_dp_main']
        dFp_dp_right    -= gen['dG_dp_right']
        dFp_dp_left     -= gen['dG_dp_left']
        dFp_dp_top      -= gen['dG_dp_top']
        dFp_dp_bottom   -= gen['dG_dp_bottom']

        dFp_dn_main     -= gen['dG_dn_main']
        dFp_dn_right    -= gen['dG_dn_right']
        dFp_dn_left     -= gen['dG_dn_left']
        dFp_dn_top      -= gen['dG_dn_top']
        dFp_dn_bottom   -= gen['dG_dn_bottom']

        # Schottky thermionic-emission Jacobian
        if s_idx.size:
            dFp_dp_main[s_idx] += exchange

        # ========================================================
        # 8. Variable Strategy Transformation (Chain Rule)
        # ========================================================
        if self.solving_variable in ['QUASI_FERMI', 'SLOTBOOM']:
            dp_dpsi = -state.p / VT
            dn_dpsi = state.n / VT

            dFp_dpsi_main   += dFp_dp_main   * dp_dpsi                     + dFp_dn_main   * dn_dpsi
            dFp_dpsi_right  += dFp_dp_right  * np.roll(dp_dpsi, -1)        + dFp_dn_right  * np.roll(dn_dpsi, -1)
            dFp_dpsi_left   += dFp_dp_left   * np.roll(dp_dpsi, 1)         + dFp_dn_left   * np.roll(dn_dpsi, 1)
            dFp_dpsi_top    += dFp_dp_top    * np.roll(dp_dpsi, -state.Nx) + dFp_dn_top    * np.roll(dn_dpsi, -state.Nx)
            dFp_dpsi_bottom += dFp_dp_bottom * np.roll(dp_dpsi, state.Nx)  + dFp_dn_bottom * np.roll(dn_dpsi, state.Nx)

        if self.solving_variable == 'LOGARITHMIC':
            dFp_dp_main   *= state.p
            dFp_dp_right  *= np.roll(state.p, -1)
            dFp_dp_left   *= np.roll(state.p, 1)
            dFp_dp_top    *= np.roll(state.p, -state.Nx)
            dFp_dp_bottom *= np.roll(state.p, state.Nx)

            dFp_dn_main   *= state.n
            dFp_dn_right  *= np.roll(state.n, -1)
            dFp_dn_left   *= np.roll(state.n, 1)
            dFp_dn_top    *= np.roll(state.n, -state.Nx)
            dFp_dn_bottom *= np.roll(state.n, state.Nx)

        elif self.solving_variable == 'QUASI_FERMI':
            # Note the positive sign for holes compared to electrons
            dFp_dp_main   *= (state.p / VT)
            dFp_dp_right  *= (np.roll(state.p, -1) / VT)
            dFp_dp_left   *= (np.roll(state.p, 1) / VT)
            dFp_dp_top    *= (np.roll(state.p, -state.Nx) / VT)
            dFp_dp_bottom *= (np.roll(state.p, state.Nx) / VT)

            dFp_dn_main   *= (-state.n / VT)
            dFp_dn_right  *= (-np.roll(state.n, -1) / VT)
            dFp_dn_left   *= (-np.roll(state.n, 1) / VT)
            dFp_dn_top    *= (-np.roll(state.n, -state.Nx) / VT)
            dFp_dn_bottom *= (-np.roll(state.n, state.Nx) / VT)

        elif self.solving_variable == 'SLOTBOOM':
            semi = state.non_oxide_idx
            dn_du = np.zeros(N)
            dp_dv = np.zeros(N)
            dn_du[semi] = state.nie[semi] * np.exp(state.phi[semi] / VT)
            dp_dv[semi] = state.nie[semi] * np.exp(-state.phi[semi] / VT)

            dFp_dp_main   *= dp_dv
            dFp_dp_right  *= np.roll(dp_dv, -1)
            dFp_dp_left   *= np.roll(dp_dv, 1)
            dFp_dp_top    *= np.roll(dp_dv, -state.Nx)
            dFp_dp_bottom *= np.roll(dp_dv, state.Nx)

            dFp_dn_main   *= dn_du
            dFp_dn_right  *= np.roll(dn_du, -1)
            dFp_dn_left   *= np.roll(dn_du, 1)
            dFp_dn_top    *= np.roll(dn_du, -state.Nx)
            dFp_dn_bottom *= np.roll(dn_du, state.Nx)

        # ========================================================
        # 9. Local Jacobian Assembly & Boundary Masks
        # ========================================================
        V_loc = np.concatenate([
            dFp_dpsi_main,                  dFp_dn_main,                    dFp_dp_main,
            dFp_dpsi_right[self.nodes_R],   dFp_dn_right[self.nodes_R],     dFp_dp_right[self.nodes_R],
            dFp_dpsi_left[self.nodes_L],    dFp_dn_left[self.nodes_L],      dFp_dp_left[self.nodes_L],
            dFp_dpsi_top[self.nodes_T],     dFp_dn_top[self.nodes_T],       dFp_dp_top[self.nodes_T],
            dFp_dpsi_bottom[self.nodes_B],  dFp_dn_bottom[self.nodes_B],    dFp_dp_bottom[self.nodes_B],
        ])

        V_loc[self.mask_zero_out] = 0.0
        V_loc[self.mask_identity] = 1.0

        F_p[self.ox_idx] = 0.0
        F_p[self.bnd_idx] = 0.0

        return F_p, V_loc
