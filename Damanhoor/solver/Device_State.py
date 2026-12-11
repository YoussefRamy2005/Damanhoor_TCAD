import numpy as np
from Physics import constants

class DeviceState:
    """
    Pure data container for the 2D Device Simulator.
    Holds grid geometry, static physical arrays, dynamic state variables,
    and boundary condition constraints. Performs zero matrix math.
    """
    def __init__(self, payload):
        # ==========================================
        # 1. Grid Dimensions & Geometry
        # ==========================================
        self.Nx = payload['grid']['Nx']
        self.Ny = payload['grid']['Ny']
        self.N_unk = payload['grid']['N_unk']

        self.x = payload['grid']['x']
        self.y = payload['grid']['y']

        self.dx = payload['grid']['dx']
        self.dy = payload['grid']['dy']

        self.cv_x = payload['grid']['cv_x']
        self.cv_y = payload['grid']['cv_y']

        # ==========================================
        # 2. Physics & Material Arrays (Static)
        # ==========================================
        self.C_net = payload['physics']['C_net_col']
        self.NA = payload['physics']['N_A_col']
        self.ND = payload['physics']['N_D_col']
        self.eps_x = payload['physics']['eps_x']
        self.eps_y = payload['physics']['eps_y']
        self.nie = payload['physics']['nie_col']
        # Older payloads did not carry densities of states.
        self.Nc = payload['physics'].get('Nc_col')
        self.Nv = payload['physics'].get('Nv_col')

        # Precompute BGN quasi-electric field driver: Delta(ln(nie)) on semiconductor edges
        mask_nie_x = (self.nie[1:] > 0.0) & (self.nie[:-1] > 0.0)
        self.d_ln_nie_x = np.zeros(self.N_unk - 1)
        self.d_ln_nie_x[mask_nie_x] = np.log(self.nie[1:][mask_nie_x] / self.nie[:-1][mask_nie_x])

        mask_nie_y = (self.nie[self.Nx:] > 0.0) & (self.nie[:-self.Nx] > 0.0)
        self.d_ln_nie_y = np.zeros(self.N_unk - self.Nx)
        self.d_ln_nie_y[mask_nie_y] = np.log(self.nie[self.Nx:][mask_nie_y] / self.nie[:-self.Nx][mask_nie_y])
        
        self.tau_n = payload['physics']['tau_n_col']
        self.tau_p = payload['physics']['tau_p_col']
        
        self.Dn_x = payload['physics']['Dn_x']
        self.Dn_y = payload['physics']['Dn_y']
        self.Dp_x = payload['physics']['Dp_x']
        self.Dp_y = payload['physics']['Dp_y']

        contact_doping = payload.get('contact_boundary_conditions', {})
        self.contact_node_ND = contact_doping.get('contact_node_ND', self.ND)
        self.contact_node_NA = contact_doping.get('contact_node_NA', self.NA)


        self.semi_fvm_fraction = np.asarray(payload['interface_fractions'], dtype=float)

        # Node Categorization (e.g., isolating the oxide)
        self.all_idx = np.arange(self.N_unk)
        self.semiconductor_mask = payload['physics'].get('semiconductor_mask')
        if self.semiconductor_mask is None:
            # Older payloads represented non-semiconductor nodes with zero intrinsic density.
            self.semiconductor_mask = self.nie > 0.0
        else:
            self.semiconductor_mask = np.asarray(self.semiconductor_mask, dtype=bool)
        self.oxide_idx = np.flatnonzero(~self.semiconductor_mask)
        self.non_oxide_idx = np.flatnonzero(self.semiconductor_mask)

        # Element semiconductor mask & per-edge semiconductor FVM fractions
        # (used to identify active semiconductor sub-CVs and revert interface current scaling)
        elem_semi = payload['physics'].get('elem_semi')
        if elem_semi is not None:
            self.elem_semi = np.asarray(elem_semi, dtype=bool)
        elif self.Ny > 1 and self.Nx > 1:
            semi_2d = self.semiconductor_mask.reshape((self.Ny, self.Nx))
            self.elem_semi = (
                semi_2d[:-1, :-1] & semi_2d[:-1, 1:] & semi_2d[1:, :-1] & semi_2d[1:, 1:]
            )
        else:
            self.elem_semi = np.empty((max(0, self.Ny - 1), max(0, self.Nx - 1)), dtype=bool)

        edge_semi_x = payload['physics'].get('edge_semi_frac_x')
        edge_semi_y = payload['physics'].get('edge_semi_frac_y')
        if edge_semi_x is not None and edge_semi_y is not None:
            self.edge_semi_frac_x = np.asarray(edge_semi_x, dtype=float)
            self.edge_semi_frac_y = np.asarray(edge_semi_y, dtype=float)
        else:
            self.edge_semi_frac_x, self.edge_semi_frac_y = self._infer_edge_semi_fractions()

        # ==========================================
        # 3. Dynamic State Variables (Unknowns)
        # ==========================================
        self.phi = np.zeros(self.N_unk)
        self.n = 1e-60 * np.ones(self.N_unk)
        self.p = 1e-60 * np.ones(self.N_unk)
        self.n[self.oxide_idx] = 0.0
        self.p[self.oxide_idx] = 0.0

        # ==========================================
        # 4. Boundary Conditions
        # ==========================================
        # Contact values are in the same order as the corresponding node IDs.
        self.ohmic_nodes = np.array([], dtype=int)
        self.ohmic_phi_bnd = np.array([], dtype=float)
        self.ohmic_n_bnd = np.array([], dtype=float)
        self.ohmic_p_bnd = np.array([], dtype=float)
        
        self.schottky_contact_nodes = np.array([], dtype=int)
        self.schottky_phi_bnd = np.array([], dtype=float)

         # Arrays in the order of the semiconductor Schottky nodes.
        self.schottky_nodes = np.array([], dtype=int)
        self.schottky_vsurf_mask = np.array([], dtype=bool)
        self.schottky_s_n = np.array([], dtype=float)
        self.schottky_s_p = np.array([], dtype=float)
        self.schottky_n_bnd = np.array([], dtype=float)
        self.schottky_p_bnd = np.array([], dtype=float)

        # self.schottky_vsurf_true_nodes = np.array([], dtype=int)
        # self.schottky_vsurf_false_nodes = np.array([], dtype=int)


    @property
    def schottky_vsurf_true_nodes(self):
        return self.schottky_nodes[self.schottky_vsurf_mask]

    @property
    def schottky_vsurf_false_nodes(self):
        return self.schottky_nodes[~self.schottky_vsurf_mask]

    def _infer_edge_semi_fractions(self):
        """Fallback computation of per-edge semiconductor FVM fractions from elem_semi."""
        frac_x = np.zeros(max(0, self.N_unk - 1), dtype=float)
        frac_y = np.zeros(max(0, self.N_unk - self.Nx), dtype=float)

        if self.Ny <= 1:
            if self.Nx > 1:
                frac_x[:] = (self.semiconductor_mask[:-1] & self.semiconductor_mask[1:]).astype(float)
            return frac_x, frac_y

        if self.Nx <= 1:
            return frac_x, frac_y

        dx_1d = np.diff(self.x)
        dy_1d = np.diff(self.y)
        elem_semi = self.elem_semi.astype(float)

        # Horizontal edges (j, i) -> (j, i+1), j in 0..Ny-1, i in 0..Nx-2
        for j in range(self.Ny):
            semi_w = np.zeros(self.Nx - 1, dtype=float)
            tot_w = np.zeros(self.Nx - 1, dtype=float)
            if j > 0:
                w = 0.5 * dy_1d[j - 1]
                tot_w += w
                semi_w += w * elem_semi[j - 1, :]
            if j < self.Ny - 1:
                w = 0.5 * dy_1d[j]
                tot_w += w
                semi_w += w * elem_semi[j, :]
            start = j * self.Nx
            frac_x[start:start + self.Nx - 1] = np.divide(
                semi_w, tot_w, out=np.zeros_like(semi_w), where=tot_w > 0.0
            )

        # Vertical edges (j, i) -> (j+1, i), j in 0..Ny-2, i in 0..Nx-1
        for i in range(self.Nx):
            semi_w = np.zeros(self.Ny - 1, dtype=float)
            tot_w = np.zeros(self.Ny - 1, dtype=float)
            if i > 0:
                w = 0.5 * dx_1d[i - 1]
                tot_w += w
                semi_w += w * elem_semi[:, i - 1]
            if i < self.Nx - 1:
                w = 0.5 * dx_1d[i]
                tot_w += w
                semi_w += w * elem_semi[:, i]
            idx_y = np.arange(self.Ny - 1) * self.Nx + i
            frac_y[idx_y] = np.divide(
                semi_w, tot_w, out=np.zeros_like(semi_w), where=tot_w > 0.0
            )

        return frac_x, frac_y


    def load_initial_guess(self, guess_data):
        """Safely injects an extrapolated initial guess from either a dict or a DeviceState."""
        print("--- Loading Initial Guess into Device State ---")
        
        if isinstance(guess_data, dict):
            # Handles data coming from GuessManager
            self.phi = np.copy(guess_data['psi'])
            self.n   = np.copy(guess_data['n'])
            self.p   = np.copy(guess_data['p'])
        else:
            # Handles an entire DeviceState object passed directly from NPN.py
            self.phi = np.copy(guess_data.phi)
            self.n   = np.copy(guess_data.n)
            self.p   = np.copy(guess_data.p)

        self.n[self.oxide_idx] = 0.0
        self.p[self.oxide_idx] = 0.0
        # nodes = self.schottky_nodes
        # for carriers, equilibrium in ((self.n, self.schottky_n_bnd), (self.p, self.schottky_p_bnd)):
        #     guess = carriers[nodes]
        #     invalid = ~np.isfinite(guess) | (guess <= 1e-50)
        #     carriers[nodes[invalid]] = equilibrium[invalid]
