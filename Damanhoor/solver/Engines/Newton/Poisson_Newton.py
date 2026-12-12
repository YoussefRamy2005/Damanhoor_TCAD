import numpy as np
from Physics import constants

class PoissonNewton:
    """
    High-performance Newton engine for the 2D Electrostatic Poisson Equation.
    Utilizes a Static Sparsity Pattern and pre-computed boolean masks for Dirichlet boundaries.
    """
    def __init__(self, physics_engine, solving_variable, state):
        self.physics_engine = physics_engine
        self.solving_variable = solving_variable.upper()
        self.q = constants.q
        
        # Poisson Equation sits on row 3i in the global Jacobian
        self.ROW_OFFSET = 0  
        
        # 1. Initialize static architecture
        self._setup_geometry(state)
        self._setup_matrix_coordinates(state)
        self._setup_boundary_masks(state)

    # =========================================================================
    # PHASE 1: STATIC BLUEPRINTING (Runs Once)
    # =========================================================================
    def _setup_geometry(self, state):
        """Pre-calculates all slicing indices for the 2D grid."""
        N = state.N_unk
        self.nodes = np.arange(N)
        
        self.horizontal_fix = np.arange(state.Nx - 1, N - state.Nx, state.Nx)
        
        self.nodes_R = np.delete(np.arange(N - 1), self.horizontal_fix)
        # self.nodes_L = np.delete(np.arange(1, N), self.horizontal_fix + 1) # da kan ghalat
        self.nodes_L = np.delete(np.arange(1, N), self.horizontal_fix)
        self.nodes_T = np.arange(N - state.Nx)   
        self.nodes_B = np.arange(state.Nx, N)    

    def _setup_matrix_coordinates(self, state):
        """Builds the 1D arrays for Row (I) and Col (J) matrix coordinates."""
        I_row = 3 * self.nodes + self.ROW_OFFSET

        # Poisson connections: Main (phi, n, p), Right (phi), Left (phi), Top (phi), Bottom (phi)
        self.I_cached = np.concatenate([
            I_row, I_row, I_row,                             # Main block:          dF_dpsi, dF_dn, dF_dp
            I_row[self.nodes_R],                             # Right connections:   dF_dpsi_right
            I_row[self.nodes_L],                             # Left connections:    dF_dpsi_left
            I_row[self.nodes_T],                             # Top connections:     dF_dpsi_top
            I_row[self.nodes_B]                              # Bottom connections:  dF_dpsi_bottom
        ])

        self.J_cached = np.concatenate([
            3 * self.nodes,                 3 * self.nodes + 1,         3 * self.nodes + 2, # Main cols:    phi, n, p
            3 * (self.nodes_R + 1),                                                         # Right col:    phi
            3 * (self.nodes_L - 1),                                                         # Left col:     phi
            3 * (self.nodes_T + state.Nx),                                                  # Top col:      phi
            3 * (self.nodes_B - state.Nx)                           #                       # Bottom col:   phi
        ])

    def _setup_boundary_masks(self, state):
        """
        Pre-computes boolean arrays for instant boundary wiping at C-speed.
        Note: Poisson operates inside the oxide, so ONLY Dirichlet contacts are masked.
        """
        is_bnd_row = np.isin(self.I_cached, 3 * state.ohmic_nodes + self.ROW_OFFSET)
        is_bnd_row |= np.isin(self.I_cached, 3 * state.schottky_contact_nodes + self.ROW_OFFSET)
        is_main_diag = self.I_cached == self.J_cached
        
        self.mask_zero_out = is_bnd_row & ~is_main_diag
        self.mask_identity = is_bnd_row & is_main_diag


    # =========================================================================
    # PHASE 2: EXECUTION ENGINE (Runs every Newton iteration)
    # =========================================================================
    def compute_residual(self, state):
        """Return the Poisson residual vector (C/cm^3) and per-node scale without Jacobian assembly."""
        return self.compute_equation(state, residual_only=True)

    def compute_equation(self, state, residual_only=False):
        N = state.N_unk
        VT = constants.SimState.VT

        # ----------------------------------------------------
        # 1. Physics Calculations (Spatial Fluxes)
        # ----------------------------------------------------
        coeff_right = state.eps_x / (state.dx * state.cv_x[:-1])
        coeff_left  = state.eps_x / (state.dx * state.cv_x[1:])
        coeff_top   = state.eps_y / (state.dy * state.cv_y[:-state.Nx])
        coeff_bottom = state.eps_y / (state.dy * state.cv_y[state.Nx:])

        # Terminate horizontal connections at grid boundaries
        coeff_right[self.horizontal_fix] = 0
        coeff_left[self.horizontal_fix] = 0

        # Construct spatial Jacobian derivatives for phi
        dF_dpsi_right = np.zeros(N); dF_dpsi_right[:-1]        = coeff_right
        dF_dpsi_left  = np.zeros(N); dF_dpsi_left[1:]          = coeff_left
        dF_dpsi_top   = np.zeros(N); dF_dpsi_top[:-state.Nx]   = coeff_top
        dF_dpsi_bottom = np.zeros(N); dF_dpsi_bottom[state.Nx:] = coeff_bottom

        # Main diagonal is the negative sum of outgoing connections
        dF_dpsi_main = -(dF_dpsi_right + dF_dpsi_left + dF_dpsi_top + dF_dpsi_bottom)

        # ----------------------------------------------------
        # 2. RHS Residual Calculation (F_psi)
        # ----------------------------------------------------
        F_div = (dF_dpsi_main * state.phi +
                 dF_dpsi_right * np.roll(state.phi, -1) +
                 dF_dpsi_left * np.roll(state.phi, 1) +
                 dF_dpsi_top * np.roll(state.phi, -state.Nx) +
                 dF_dpsi_bottom * np.roll(state.phi, state.Nx))

        # F_psi = Div(eps * grad(phi)) + q(p - n + C_net)
        F_psi = F_div + self.q * ((state.p - state.n) * state.semi_fvm_fraction + state.C_net)
        F_psi[state.ohmic_nodes] = 0.0
        F_psi[state.schottky_contact_nodes] = 0.0

        if residual_only:
            scale = (
                np.abs(dF_dpsi_main) * np.maximum(np.abs(state.phi), VT)
                + self.q * ((state.p + state.n) * state.semi_fvm_fraction + np.abs(state.C_net))
            )
            scale[state.ohmic_nodes] = 0.0
            scale[state.schottky_contact_nodes] = 0.0
            return F_psi, scale

        # ----------------------------------------------------
        # 3. Jacobian Cross-Derivatives & Chain Rules
        # ----------------------------------------------------
        dF_dn_main = -self.q * np.ones(N) * state.semi_fvm_fraction
        dF_dp_main =  self.q * np.ones(N) * state.semi_fvm_fraction

        # If 'n' or 'p' fundamentally rely on 'phi', inject the chain rule into the potential diagonal
        if self.solving_variable in ['QUASI_FERMI', 'SLOTBOOM']:
            # d(F_psi)/d(phi) += d(F_psi)/d(n) * d(n)/d(phi) + d(F_psi)/d(p) * d(p)/d(phi)
            # which simplifies to -q * (n/VT) + q * (-p/VT) = -(q/VT)*(n + p)
            dF_dpsi_main -= (self.q / VT) * (state.n + state.p) * state.semi_fvm_fraction

        # Apply carrier parameter chain rules 
        if self.solving_variable == 'LOGARITHMIC':
            dF_dn_main *= state.n
            dF_dp_main *= state.p
            
        elif self.solving_variable == 'QUASI_FERMI':
            dF_dn_main *= (-state.n / VT)
            dF_dp_main *= (state.p / VT)
            
        elif self.solving_variable == 'SLOTBOOM':
            dF_dn_main *= (state.nie * np.exp(state.phi / VT))
            dF_dp_main *= (state.nie * np.exp(-state.phi / VT))

        # ----------------------------------------------------
        # 4. Concatenate and Apply Boolean Masks
        # ----------------------------------------------------
        V_loc = np.concatenate([
            dF_dpsi_main,                   dF_dn_main,         dF_dp_main,
            dF_dpsi_right[self.nodes_R],
            dF_dpsi_left[self.nodes_L],
            dF_dpsi_top[self.nodes_T],
            dF_dpsi_bottom[self.nodes_B]
        ])

        # Execute masks natively in C-memory
        V_loc[self.mask_zero_out] = 0.0
        V_loc[self.mask_identity] = 1.0

        return F_psi, V_loc
