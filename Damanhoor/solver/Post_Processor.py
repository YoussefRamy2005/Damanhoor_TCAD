import numpy as np
from solver.Mathematical_functions.Bernoulli import Bernoulli as B
from Physics import constants

class PostProcessor:
    """
    Handles post-solution physical extractions such as calculating 
    terminal currents, electric fields, and spatial heatmaps.
    """
    def __init__(self):
        self.q = constants.q

    def calculate_currents(self, state):
        """
        Calculates Scharfetter-Gummel current densities (A/cm^2) post-solution.
        Currents are evaluated at the edges (midpoints) between nodes.
        Works seamlessly with non-uniform x and y grids.
        """
        # Hydrodynamic / energy balance solutions: use the temperature-dependent
        # generalized Scharfetter-Gummel fluxes that were solved for.
        hd_assembler = getattr(state, 'hd_assembler', None)
        if hd_assembler is not None:
            return hd_assembler.edge_currents(state)

        # print("Calculating Carrier Currents...")
        
        VT = constants.SimState.VT    
        
        # 1. Reshape nodal potentials and carriers to 2D
        phi_2d = state.phi.reshape((state.Ny, state.Nx))
        n_2d = state.n.reshape((state.Ny, state.Nx))
        p_2d = state.p.reshape((state.Ny, state.Nx))
        
        # ==========================================
        # Non-uniform grid spacing
        # ==========================================
        dx_array = np.diff(state.x)   # shape: (Nx-1,)
        dy_array = np.diff(state.y)   # shape: (Ny-1,)

        # ==========================================
        # X-Direction Currents (Horizontal Edges)
        # ==========================================
        
        # Potential difference between neighboring nodes
        psi_x = (phi_2d[:, 1:] - phi_2d[:, :-1]) / VT
        
        # Reshape diffusion coefficients to horizontal edges
        Dn_x_2d = np.append(state.Dn_x, 0).reshape((state.Ny, state.Nx))[:, :-1]
        Dp_x_2d = np.append(state.Dp_x, 0).reshape((state.Ny, state.Nx))[:, :-1]

        # Broadcast dx_array across all rows
        dx_2d = dx_array[np.newaxis, :]

        # Electron current
        Jn_x = (self.q * Dn_x_2d / dx_2d) * (n_2d[:, 1:] * B(psi_x) - n_2d[:, :-1] * B(-psi_x))

        # Hole current
        Jp_x = (self.q * Dp_x_2d / dx_2d) * (p_2d[:, :-1] * B(psi_x) - p_2d[:, 1:] * B(-psi_x))

        # Total current
        J_tot_x = Jn_x + Jp_x

        # ==========================================
        # Y-Direction Currents (Vertical Edges)
        # ==========================================
        if state.Ny > 1:
            # Potential difference between neighboring nodes
            psi_y = (phi_2d[1:, :] - phi_2d[:-1, :]) / VT
            
            # The Y diffusion arrays already correspond to (Ny-1) x Nx vertical edges
            Dn_y_2d = state.Dn_y.reshape((state.Ny - 1, state.Nx))
            Dp_y_2d = state.Dp_y.reshape((state.Ny - 1, state.Nx))

            # Broadcast dy_array down all columns
            dy_2d = dy_array[:, np.newaxis]

            # Electron current
            Jn_y = (self.q * Dn_y_2d / dy_2d) * (n_2d[1:, :] * B(psi_y) - n_2d[:-1, :] * B(-psi_y))

            # Hole current
            Jp_y = (self.q * Dp_y_2d / dy_2d) * (p_2d[:-1, :] * B(psi_y) - p_2d[1:, :] * B(-psi_y))

            # Total current
            J_tot_y = Jn_y + Jp_y

        else:
            Jn_y = np.zeros((1, state.Nx))
            Jp_y = np.zeros((1, state.Nx))
            J_tot_y = np.zeros((1, state.Nx))

        # Return a clean dictionary of extracted physics
        return {
            'Jn_x': Jn_x,
            'Jp_x': Jp_x,
            'J_tot_x': J_tot_x,
            'Jn_y': Jn_y,
            'Jp_y': Jp_y,
            'J_tot_y': J_tot_y
        }