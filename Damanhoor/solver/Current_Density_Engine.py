import numpy as np
from Mesh.mesh_helper import validate_surface_velocity
from solver.Mathematical_functions.Bernoulli import Bernoulli as B
from Physics import constants


def schottky_exchange_rates(state, contacts, defaults):
    """Thermionic surface velocities scaled for the continuity equations."""
    rates = []
    for name, contact in contacts.items():
        velocities = np.array(defaults, dtype=float)
        for i, key in enumerate(('v_surf_n', 'v_surf_p')):
            override = validate_surface_velocity(name, key, contact.get(key))
            if override is not None:
                velocities[i] = override
        nodes = np.asarray(contact['nodes'], dtype=int)
        nodes = nodes[state.semiconductor_mask[nodes]]
        if nodes.size:
            horizontal = contact.get('horizontal')
            if horizontal is None:
                horizontal = contact['x_max'] - contact['x_min'] >= contact['y_max'] - contact['y_min']
            cv_x, cv_y = state.cv_x[nodes], state.cv_y[nodes]
            width = cv_x if horizontal else cv_y
            rates.append(velocities[:, None] * width / (cv_x * cv_y))
    return np.concatenate(rates, axis=1) if rates else np.empty((2, 0))


class CurrentDensityEngine:
    """
    Computes 2D Scharfetter-Gummel current densities in x and y directions
    and returns them as 1D nodal vectors of length N_unk.

    Edge-based currents are averaged onto neighboring nodes so that each
    node carries a representative Jn_x, Jn_y, Jp_x, Jp_y value — ready
    to be injected as generation / source terms in the Gummel continuity
    equations.

    All current densities are in A/cm^2.
    """

    def __init__(self):
        self.q = constants.q

    # ==================================================================
    # Public API
    # ==================================================================
    def calculate_edge_currents(self, state, phi=None, n=None, p=None):
        """
        Returns a dict of 1D nodal current-density vectors (each length N_unk):

            Jn_x, Jn_y   – electron current densities in x / y
            Jp_x, Jp_y   – hole     current densities in x / y
            J_tot_x, J_tot_y – total current densities in x / y

        Optional phi, n, p override state arrays so solvers can evaluate edge
        currents on trial/intermediate iterates before committing to state.
        """
        VT = constants.SimState.VT
        Nx = state.Nx
        Ny = state.Ny
        N  = state.N_unk

        phi = state.phi if phi is None else phi
        n   = state.n   if n is None else n
        p   = state.p   if p is None else p

        # ==============================================================
        # X-Direction Edge Currents   (staggered, length N-1)
        # ==============================================================
        psi_x = np.diff(phi) / VT
        psi_n_x = psi_x + getattr(state, 'd_ln_nie_x', 0.0)
        psi_p_x = psi_x - getattr(state, 'd_ln_nie_x', 0.0)

        Jn_x_edge = (self.q * state.Dn_x / state.dx) * (
            n[1:] * B(psi_n_x) - n[:-1] * B(-psi_n_x)
        )
        Jp_x_edge = (self.q * state.Dp_x / state.dx) * (
            p[:-1] * B(psi_p_x) - p[1:] * B(-psi_p_x)
        )

        # Zero out spurious entries at row-boundary crossings
        # (last node of row i is NOT horizontally connected to first node of row i+1)
        row_breaks = np.arange(Nx - 1, N - 1, Nx)
        Jn_x_edge[row_breaks] = 0.0
        Jp_x_edge[row_breaks] = 0.0

        # ==============================================================
        # Y-Direction Edge Currents   (staggered, length N-Nx)
        # ==============================================================
        psi_y = (phi[Nx:] - phi[:-Nx]) / VT
        psi_n_y = psi_y + getattr(state, 'd_ln_nie_y', 0.0)
        psi_p_y = psi_y - getattr(state, 'd_ln_nie_y', 0.0)

        Jn_y_edge = (self.q * state.Dn_y / state.dy) * (
            n[Nx:] * B(psi_n_y) - n[:-Nx] * B(-psi_n_y)
        )
        Jp_y_edge = (self.q * state.Dp_y / state.dy) * (
            p[:-Nx] * B(psi_p_y) - p[Nx:] * B(-psi_p_y)
        )

        # ==============================================================
        # Map edge currents → 1D nodal vectors  (length N_unk)
        # ==============================================================
        Jn_x = Jn_x_edge
        Jp_x = Jp_x_edge
        Jn_y = Jn_y_edge
        Jp_y = Jp_y_edge

        return {
            'Jn_x':    Jn_x,
            'Jn_y':    Jn_y,
            'Jp_x':    Jp_x,
            'Jp_y':    Jp_y,
            'J_tot_x': Jn_x + Jp_x,
            'J_tot_y': Jn_y + Jp_y,
        }



    # # ==================================================================
    # # Private Helpers  (fully vectorized)
    # # ==================================================================
    # @staticmethod
    # def _edges_to_nodes_x(J_edge, Nx, Ny, N):
    #     """
    #     Average x-direction edge currents onto nodes.

    #     J_edge has length N-1.  Edge at flat index k connects node k ↔ node k+1.
    #     Row-boundary entries (indices Nx-1, 2Nx-1, …) are already zeroed.

    #     For each row of Nx nodes:
    #       - Left boundary node  : gets only its right-edge value
    #       - Right boundary node : gets only its left-edge value
    #       - Interior nodes      : average of left and right edge values
    #     """
    #     # Mask of valid (non-row-break) edges
    #     valid_mask = np.ones(N - 1, dtype=bool)
    #     valid_mask[np.arange(Nx - 1, N - 1, Nx)] = False

    #     # Accumulate edge contributions onto left-node and right-node
    #     J_node = np.zeros(N)
    #     count  = np.zeros(N)

    #     # Left node of edge k  =  node k
    #     J_node[:-1] += J_edge * valid_mask
    #     count[:-1]  += valid_mask.astype(float)

    #     # Right node of edge k  =  node k+1
    #     J_node[1:] += J_edge * valid_mask
    #     count[1:]  += valid_mask.astype(float)

    #     count = np.maximum(count, 1.0)
    #     return J_node / count

    # @staticmethod
    # def _edges_to_nodes_y(J_edge, Nx, Ny, N):
    #     """
    #     Average y-direction edge currents onto nodes.

    #     J_edge has length N-Nx.  Edge k connects node k ↔ node k+Nx
    #     (same column, adjacent rows).  No row-break issue here.

    #     For each column of Ny nodes:
    #       - Top boundary node    : gets only its bottom-edge value
    #       - Bottom boundary node : gets only its top-edge value
    #       - Interior nodes       : average of top and bottom edge values
    #     """
    #     J_node = np.zeros(N)
    #     count  = np.zeros(N)

    #     # Top node of edge k  =  node k   (contributes as "bottom edge" of that node)
    #     J_node[:-Nx] += J_edge
    #     count[:-Nx]  += 1.0

    #     # Bottom node of edge k  =  node k+Nx  (contributes as "top edge" of that node)
    #     J_node[Nx:] += J_edge
    #     count[Nx:]  += 1.0

    #     count = np.maximum(count, 1.0)
    #     return J_node / count

