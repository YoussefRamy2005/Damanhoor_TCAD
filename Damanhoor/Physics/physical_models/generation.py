# physical_models/generation.py

import numpy as np
from Physics import constants
from Physics.materials import silicon


def interpolate_edges_to_nodes_x(edge_vals, N_unk, Nx, dx=None):
    """
    Distance-weighted linear interpolation of x-edge values to nodes.

    For an interior node i between left edge (length dx_L = dx[i-1], midpoint at
    x_i - dx_L/2) and right edge (length dx_R = dx[i], midpoint at x_i + dx_R/2):
        u_node[i] = (dx_R * u_edge[i-1] + dx_L * u_edge[i]) / (dx_L + dx_R)
    If dx is None, falls back to unweighted 0.5 * (u_edge[i-1] + u_edge[i]).

    For left/right boundary nodes, a ghost edge outside the mesh is assumed to
    have value 0 (with symmetric spacing), yielding 0.5 * u_adjacent.
    """
    node_vals = np.zeros(N_unk, dtype=float)
    edge_vals = np.asarray(edge_vals, dtype=float)

    if Nx <= 1 or edge_vals.size == 0:
        return node_vals

    idx = np.arange(N_unk)
    is_left = (idx % Nx) == 0
    is_right = (idx % Nx) == (Nx - 1)
    interior = idx[~(is_left | is_right)]

    # Weighted linear interpolation on genuine interior nodes (never touches row breaks)
    if interior.size > 0:
        if dx is not None:
            dx_arr = np.asarray(dx, dtype=float)
            dx_l = dx_arr[interior - 1]
            dx_r = dx_arr[interior]
            node_vals[interior] = (
                dx_r * edge_vals[interior - 1] + dx_l * edge_vals[interior]
            ) / (dx_l + dx_r)
        else:
            node_vals[interior] = 0.5 * (edge_vals[interior - 1] + edge_vals[interior])

    # Boundary nodes: ghost outer edge = 0 -> 0.5 * adjacent edge
    left_boundary_nodes = idx[is_left]
    right_boundary_nodes = idx[is_right]
    node_vals[left_boundary_nodes] = 0.5 * edge_vals[left_boundary_nodes]
    node_vals[right_boundary_nodes] = 0.5 * edge_vals[right_boundary_nodes - 1]

    return node_vals


def interpolate_edges_to_nodes_y(edge_vals, N_unk, Nx, dy=None):
    """
    Distance-weighted linear interpolation of y-edge values to nodes.

    For an interior node j between bottom edge (length dy_B = dy[j-Nx]) and top
    edge (length dy_T = dy[j]):
        v_node[j] = (dy_T * v_edge[j-Nx] + dy_B * v_edge[j]) / (dy_B + dy_T)
    If dy is None, falls back to unweighted 0.5 * (v_edge[j-Nx] + v_edge[j]).

    For bottom/top boundary nodes, a ghost edge outside the mesh is assumed to
    have value 0 (with symmetric spacing), yielding 0.5 * v_adjacent.
    """
    node_vals = np.zeros(N_unk, dtype=float)
    edge_vals = np.asarray(edge_vals, dtype=float)

    if edge_vals.size == 0 or N_unk <= Nx:
        return node_vals

    # Weighted linear interpolation on interior y-nodes
    if N_unk > 2 * Nx:
        if dy is not None:
            dy_arr = np.asarray(dy, dtype=float)
            dy_b = dy_arr[:-Nx]
            dy_t = dy_arr[Nx:]
            node_vals[Nx:-Nx] = (
                dy_t * edge_vals[:-Nx] + dy_b * edge_vals[Nx:]
            ) / (dy_b + dy_t)
        else:
            node_vals[Nx:-Nx] = 0.5 * (edge_vals[:-Nx] + edge_vals[Nx:])

    # Boundary nodes: ghost outer edge = 0 -> 0.5 * adjacent edge
    bottom_boundary_nodes = np.arange(0, Nx)
    top_boundary_nodes = np.arange(N_unk - Nx, N_unk)
    node_vals[bottom_boundary_nodes] = 0.5 * edge_vals[bottom_boundary_nodes]
    node_vals[top_boundary_nodes] = 0.5 * edge_vals[top_boundary_nodes - Nx]

    return node_vals


def _eval_impact_generation(
    Ex,
    Ey,
    Jnx,
    Jny,
    Jpx,
    Jpy,
    I_crit=silicon.I_crit_ii,
    E_min=silicon.E_min_ii,
    T=None,
):
    """
    Shared vectorized Selberherr impact ionization kernel (Silvaco ATLAS Manual
    pp. 251-254, Eq. 3-428 to 3-435, Tables 3-102 & 3-103) using 2D vector E.DIR
    drift projection and lattice-temperature-dependent AN, AP, BN, BP.

    Returns the solver-scaled generation source term:
        q * G = alpha_n(E_eff,n) * |J_n| + alpha_p(E_eff,p) * |J_p|
    (Continuity assembly already carries the factor of q; do NOT divide by q.)
    """
    Ex = np.asarray(Ex, dtype=float)
    Ey = np.asarray(Ey, dtype=float)
    Jnx = np.asarray(Jnx, dtype=float)
    Jny = np.asarray(Jny, dtype=float)
    Jpx = np.asarray(Jpx, dtype=float)
    Jpy = np.asarray(Jpy, dtype=float)

    Jn_mag = np.hypot(Jnx, Jny)
    Jp_mag = np.hypot(Jpx, Jpy)

    mask_n = Jn_mag >= I_crit
    mask_p = Jp_mag >= I_crit

    # E.DIR projection: E_eff = max(0, (E . J) / |J|)
    # Electrical current densities Jn, Jp satisfy E . J > 0 for drift-dominated flow.
    E_eff_n = np.zeros_like(Jn_mag)
    E_eff_p = np.zeros_like(Jp_mag)

    if np.any(mask_n):
        E_eff_n[mask_n] = np.maximum(
            0.0,
            (Ex[mask_n] * Jnx[mask_n] + Ey[mask_n] * Jny[mask_n]) / Jn_mag[mask_n],
        )
    if np.any(mask_p):
        E_eff_p[mask_p] = np.maximum(
            0.0,
            (Ex[mask_p] * Jpx[mask_p] + Ey[mask_p] * Jpy[mask_p]) / Jp_mag[mask_p],
        )

    # Temperature scaling factors (ATLAS Eq. 3-432 to 3-435, Table 3-103)
    T_L = constants.SimState.T if T is None else float(T)
    t_ratio = T_L / 300.0
    f_An = 1.0 + silicon.A_nt_ii * ((t_ratio ** silicon.M_ant_ii) - 1.0)
    f_Ap = 1.0 + silicon.A_pt_ii * ((t_ratio ** silicon.M_apt_ii) - 1.0)
    f_Bn = 1.0 + silicon.B_nt_ii * ((t_ratio ** silicon.M_bnt_ii) - 1.0)
    f_Bp = 1.0 + silicon.B_pt_ii * ((t_ratio ** silicon.M_bpt_ii) - 1.0)

    E_gran = silicon.E_gran_ii
    beta_n = silicon.beta_n_ii
    beta_p = silicon.beta_p_ii

    # Electron ionization coefficient (bypass exp where E_eff <= E_min)
    alpha_n = np.zeros_like(E_eff_n)
    active_n = mask_n & (E_eff_n > E_min)
    if np.any(active_n):
        En_act = E_eff_n[active_n]
        An = np.where(En_act >= E_gran, silicon.An1_ii, silicon.An2_ii) * f_An
        Bn = np.where(En_act >= E_gran, silicon.Bn1_ii, silicon.Bn2_ii) * f_Bn
        alpha_n[active_n] = An * np.exp(-((Bn / En_act) ** beta_n))

    # Hole ionization coefficient (bypass exp where E_eff <= E_min)
    alpha_p = np.zeros_like(E_eff_p)
    active_p = mask_p & (E_eff_p > E_min)
    if np.any(active_p):
        Ep_act = E_eff_p[active_p]
        Ap = np.where(Ep_act >= E_gran, silicon.Ap1_ii, silicon.Ap2_ii) * f_Ap
        Bp = np.where(Ep_act >= E_gran, silicon.Bp1_ii, silicon.Bp2_ii) * f_Bp
        alpha_p[active_p] = Ap * np.exp(-((Bp / Ep_act) ** beta_p))

    return alpha_n * Jn_mag + alpha_p * Jp_mag


def calculate_impact_ionization(
    n,
    p,
    E_edge_x,
    E_edge_y,
    Jn_edge_x,
    Jn_edge_y,
    Jp_edge_x,
    Jp_edge_y,
    dx=None,
    dy=None,
    contact_nodes=None,
    I_crit=silicon.I_crit_ii,
    E_min=silicon.E_min_ii,
    T=None,
):
    """
    Computes Impact Ionization source terms (explicit Gummel coupling) using
    distance-weighted linear edge-to-node interpolation (with zero ghost outer
    edges at boundaries) and the temperature-dependent Selberherr E.DIR kernel.
    """
    Nx = np.size(E_edge_x) - np.size(E_edge_y) + 1
    N_unk = np.size(E_edge_x) + 1

    E_node_x = interpolate_edges_to_nodes_x(E_edge_x, N_unk, Nx, dx=dx)
    E_node_y = interpolate_edges_to_nodes_y(E_edge_y, N_unk, Nx, dy=dy)
    Jn_node_x = interpolate_edges_to_nodes_x(Jn_edge_x, N_unk, Nx, dx=dx)
    Jn_node_y = interpolate_edges_to_nodes_y(Jn_edge_y, N_unk, Nx, dy=dy)
    Jp_node_x = interpolate_edges_to_nodes_x(Jp_edge_x, N_unk, Nx, dx=dx)
    Jp_node_y = interpolate_edges_to_nodes_y(Jp_edge_y, N_unk, Nx, dy=dy)

    main_diag = np.zeros_like(n, dtype=float)
    b_vec = _eval_impact_generation(
        E_node_x,
        E_node_y,
        Jn_node_x,
        Jn_node_y,
        Jp_node_x,
        Jp_node_y,
        I_crit=I_crit,
        E_min=E_min,
        T=T,
    )

    if contact_nodes is not None:
        b_vec[contact_nodes] = 0.0

    return main_diag, b_vec


def calculate_impact_ionization_newton(E_edge, Jn_edge, Jp_edge):
    """Calculates Impact Ionization rate and its derivatives for a Newton solver."""
    return
