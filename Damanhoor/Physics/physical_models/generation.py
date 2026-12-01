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
    b_vec += (G_i + G_j)

    return main_diag, b_vec





def calculate_impact_ionization_newton(E_edge, Jn_edge, Jp_edge):
    """Calculates Impact Ionization rate and its derivatives for a Newton solver."""
    return 

def calculate_impact_ionization_carrier_temperature(Tn, Tp, Jn_mag, Jp_mag, E_mag,
                                                    use_Tn=True, use_Tp=True):
    """
    Impact ionization for the hydrodynamic / energy balance solver.

    Carriers with a solved temperature use the Toyabe model (ATLAS 3-486..3-491):
        alpha = A * exp(-B / E_eff),   E_eff = 3/2 k_B T_c / (q LREL)
    Carriers without a temperature equation fall back to the local field model
    (Chynoweth parameters of silicon.py) evaluated with the nodal |E|.

    Jn_mag, Jp_mag : nodal current density magnitudes (A/cm^2)
    E_mag          : nodal electric field magnitude (V/cm)
    Returns (G_n, G_p) in cm^-3 s^-1, the generation initiated by electrons and
    by holes respectively. Total generation is G_n + G_p.
    """
    from Physics.physical_models.mobility import calculate_effective_field_from_temperature
    q = constants.q
    t = silicon.toyabe
    E_loc = np.maximum(E_mag, 1e-10)

    if use_Tn:
        E_eff_n = np.maximum(calculate_effective_field_from_temperature(Tn, 'n', t['LREL_EL']), 1e-10)
        alpha_n = t['AN'] * np.exp(-t['BN'] / E_eff_n)
    else:
        alpha_n = silicon.An_ii * np.exp(-(silicon.Bn_ii / E_loc) ** silicon.beta_n_ii)

    if use_Tp:
        E_eff_p = np.maximum(calculate_effective_field_from_temperature(Tp, 'p', t['LREL_HO']), 1e-10)
        alpha_p = t['AP'] * np.exp(-t['BP'] / E_eff_p)
    else:
        alpha_p = silicon.Ap_ii * np.exp(-(silicon.Bp_ii / E_loc) ** silicon.beta_p_ii)

    G_n = alpha_n * np.abs(Jn_mag) / q
    G_p = alpha_p * np.abs(Jp_mag) / q
    return G_n, G_p
