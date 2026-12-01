import numpy as np
from Physics import constants

class BoundaryManager:
    """Handles all physical boundary conditions (Ohmic, Schottky)."""
    def __init__(self, payload):
        self.contacts_data = payload['contacts']
        self.bnd_nodes = []
        self.phi_bnd = {}
        self.n_bnd = {}
        self.p_bnd = {}


    def initialize_device_boundaries(self, state):
        """Calculates equilibrium values (0V) based strictly on doping."""
        VT = constants.SimState.VT
        
        for contact, data in self.contacts_data.items():
            contact_type = data['type'].upper()
            nodes = data['nodes']
            self.bnd_nodes.extend(nodes)
            
            for idx in nodes:
                is_metal_bulk = state.nie[idx] < 1e-10
                if contact_type == 'OHMIC':
                    if is_metal_bulk:
                        # For metal contacts, set the potential directly to the applied voltage.
                        self.phi_bnd[idx] = 0.0
                        self.n_bnd[idx] = 0.0
                        self.p_bnd[idx] = 0.0
                    else:
                        dop = state.C_net[idx]
                        nd = state.ND[idx]
                        na = state.NA[idx]

                        # Charge Neutrality Carrier Concentrations
                        self.n_bnd[idx] = 0.5 * (nd - na + np.sqrt((nd - na)**2 + 4 * state.nie[idx]**2))
                        self.p_bnd[idx] = state.nie[idx]**2 / self.n_bnd[idx]
                        
                        # Built-in Potential (0V Bias)
                        if dop > 0:
                            self.phi_bnd[idx] = VT * np.log(self.n_bnd[idx] / state.nie[idx])
                        elif dop < 0:
                            self.phi_bnd[idx] = -VT * np.log(self.p_bnd[idx] / state.nie[idx])
                        else:
                            self.phi_bnd[idx] = 0.

                elif contact_type == 'SCHOTTKY':
                    self.phi_bnd[idx] = 0.0
                    self.n_bnd[idx] = 0.0
                    self.p_bnd[idx] = 0.0

        state.bnd_nodes = np.array(self.bnd_nodes, dtype=int)
        state.phi_bnd = self.phi_bnd
        state.n_bnd = self.n_bnd
        state.p_bnd = self.p_bnd

        # THE FIX: Stamp the 0V built-in physics directly into the numerical arrays
        for idx in self.bnd_nodes:
            state.phi[idx] = self.phi_bnd[idx]
            state.n[idx] = self.n_bnd[idx]
            state.p[idx] = self.p_bnd[idx]

            

    def apply_bias(self, state):
        """Applies the active voltage to the target contact, locks others at 0V."""
        for contact, data in self.contacts_data.items():
            nodes = data['nodes']
            # Only apply the sweep voltage to the active contact; others remain grounded
            v_bias = data['voltage']
            
            for idx in nodes:
                # Phi shifts by the bias; Carriers stay pinned at equilibrium
                state.phi[idx] = self.phi_bnd[idx] + v_bias
                state.n[idx]   = self.n_bnd[idx]
                state.p[idx]   = self.p_bnd[idx]
                # Energy balance contacts: Tn = Tp = TL (ATLAS Eq. 3-212)
                state.Tn[idx]  = constants.SimState.T
                state.Tp[idx]  = constants.SimState.T