# physical_models/generation.py

import numpy as np
from Physics import constants
from Physics.materials import silicon

def interpolate_edges_to_nodes_x(edge_vals, N_unk, Nx):
    """Linearly interpolates values defined on edges to the nodes."""
    node_vals = np.zeros(N_unk)
    
    # Interpolate interior nodes between the 2 adjacent edges
    node_vals[1:-1] = (edge_vals[:-1] + edge_vals[1:]) / 2.0  #edit it to make it weighted

    left_boundary_nodes = np.arange(0, N_unk - Nx + 1, Nx)
    right_boundary_nodes = np.arange(Nx - 1, N_unk, Nx)
    
    # Extrapolate/copy for boundary nodes
    node_vals[left_boundary_nodes] = edge_vals[left_boundary_nodes] / 2
    node_vals[right_boundary_nodes] = edge_vals[right_boundary_nodes - 1] / 2
    
    return node_vals



def interpolate_edges_to_nodes_y(edge_vals, N_unk, Nx):
    """Linearly interpolates values defined on edges to the nodes."""
    node_vals = np.zeros(N_unk)
    
    # Interpolate interior nodes between the 2 adjacent edges
    node_vals[Nx:-Nx] = (edge_vals[Nx:] + edge_vals[:-Nx]) / 2.0 #make it weighted

    bottom_boundary_nodes = np.arange(0, Nx)
    top_boundary_nodes = np.arange(N_unk - Nx, N_unk)
    
    # Extrapolate/copy for boundary nodes
    node_vals[bottom_boundary_nodes] = edge_vals[bottom_boundary_nodes] / 2
    node_vals[top_boundary_nodes] = edge_vals[top_boundary_nodes - Nx] / 2
    
    return node_vals



def calculate_impact_ionization(n, p, E_edge_x, E_edge_y, Jn_edge_x, Jn_edge_y, Jp_edge_x, Jp_edge_y,):
    """Pure math for Impact Ionization components (Gummel Scheme)."""
    # Linear interpolate between 2 edges to evaluate variables at the nodes
    #edges_x = ny*nx - 1
    #edges_y = ny-1*(nx)

    Nx = np.size(E_edge_x) - np.size(E_edge_y) + 1
    N_unk = np.size(E_edge_x) + 1

    E_node_x = interpolate_edges_to_nodes_x(E_edge_x, N_unk, Nx)
    E_node_y = interpolate_edges_to_nodes_y(E_edge_y, N_unk, Nx)
    Jn_node_x = interpolate_edges_to_nodes_x(Jn_edge_x, N_unk, Nx)
    Jn_node_y = interpolate_edges_to_nodes_y(Jn_edge_y, N_unk, Nx)
    Jp_node_x = interpolate_edges_to_nodes_x(Jp_edge_x, N_unk, Nx)
    Jp_node_y = interpolate_edges_to_nodes_y(Jp_edge_y, N_unk, Nx)

    main_diag = np.zeros_like(n)
    b_vec = np.zeros_like(n)
    q = constants.q

#Assuming Chynoweth model parameters are defined in silicon.py
    An = silicon.An_ii
    Bn = silicon.Bn_ii
    Ap = silicon.Ap_ii
    Bp = silicon.Bp_ii
    beta_n = silicon.beta_n_ii
    beta_p = silicon.beta_p_ii

#Prevent division by zero
    E_mag_x = np.maximum(np.abs(E_node_x), 1e-10)
    E_mag_y = np.maximum(np.abs(E_node_y), 1e-10)

#Ionization coefficients
    alpha_n_x = An * np.exp(-(Bn / E_mag_x)**beta_n)
    alpha_n_y = An * np.exp(-(Bn / E_mag_y)**beta_n)
    alpha_p_x = Ap * np.exp(-(Bp / E_mag_x)**beta_p)
    alpha_p_y = Ap * np.exp(-(Bp / E_mag_y)**beta_p)

#Generation Rate: G = (alpha_n * |J_n| + alpha_p * |J_p|) / q
    G_i = (alpha_n_x * np.abs(Jn_node_x) + alpha_p_x * np.abs(Jp_node_x))
    G_j = (alpha_n_y * np.abs(Jn_node_y) + alpha_p_y * np.abs(Jp_node_y))

#Generation adds directly to the right-hand side source vector
    b_vec += (G_i + G_j) * q

    return main_diag, b_vec





def calculate_impact_ionization_newton(E_edge, Jn_edge, Jp_edge):
    """Calculates Impact Ionization rate and its derivatives for a Newton solver."""
    return 