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
        
        self.tau_n = payload['physics']['tau_n_col']
        self.tau_p = payload['physics']['tau_p_col']
        
        self.Dn_x = payload['physics']['Dn_x']
        self.Dn_y = payload['physics']['Dn_y']
        self.Dp_x = payload['physics']['Dp_x']
        self.Dp_y = payload['physics']['Dp_y']


        self.semi_fvm_fraction = payload['interface_fractions']

        # Node Categorization (e.g., isolating the oxide)
        self.all_idx = np.arange(self.N_unk)
        self.oxide_idx = np.where(self.nie < 1e-10)[0]
        self.non_oxide_idx = np.setdiff1d(self.all_idx, self.oxide_idx)

        # ==========================================
        # 3. Dynamic State Variables (Unknowns)
        # ==========================================
        self.phi = np.zeros(self.N_unk)
        self.n = 1e-60 * np.ones(self.N_unk)
        self.p = 1e-60 * np.ones(self.N_unk)

        # ==========================================
        # 4. Boundary Condition Maps
        # ==========================================
        self.bnd_nodes = []
        self.phi_bnd = {}
        self.n_bnd = {}
        self.p_bnd = {}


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