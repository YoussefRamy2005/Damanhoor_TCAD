# physical_models/generation.py

from dataclasses import dataclass
import numpy as np
from Physics import constants
from Physics.materials import silicon
from solver.Mathematical_functions.Bernoulli import Bernoulli as B, dBernoulli as dB


@dataclass
class ImpactIonizationNewtonResult:
    """
    Nodal solver-scaled impact ionization generation rate (q * G, in A/cm^3)
    and its exact analytical derivatives on the 5-point Cartesian stencil
    (main: k, right: k+1, left: k-1, top: k+Nx, bottom: k-Nx).
    """
    G: np.ndarray
    dG_dphi_main: np.ndarray
    dG_dphi_right: np.ndarray
    dG_dphi_left: np.ndarray
    dG_dphi_top: np.ndarray
    dG_dphi_bottom: np.ndarray
    dG_dn_main: np.ndarray
    dG_dn_right: np.ndarray
    dG_dn_left: np.ndarray
    dG_dn_top: np.ndarray
    dG_dn_bottom: np.ndarray
    dG_dp_main: np.ndarray
    dG_dp_right: np.ndarray
    dG_dp_left: np.ndarray
    dG_dp_top: np.ndarray
    dG_dp_bottom: np.ndarray


def _unscale_edge_values(arr, edge_semi_frac):
    """
    Reverts the FVM semiconductor-fraction scaling applied to interface edge
    diffusivities and currents (J_true = J_engine / semi_edge_fraction where
    semi_edge_fraction > 0, and 0 on purely non-semiconductor edges).
    """
    arr = np.asarray(arr, dtype=float)
    if edge_semi_frac is None:
        return arr.copy()
    frac = np.asarray(edge_semi_frac, dtype=float)
    out = np.zeros_like(arr, dtype=float)
    valid = frac > 0.0
    np.divide(arr, frac, out=out, where=valid)
    return out


def _compute_node_total_cv_2d(dx, dy, Nx, Ny):
    """
    Computes each node's total control-volume area (cv_x * cv_y) directly from
    edge spacings dx (len N-1) and dy (len N-Nx), guaranteeing that the 4
    sub-CV fractions around every node sum identically to 1.0 (and to the
    semiconductor FVM fraction when non-semiconductor sub-CVs are excluded).
    """
    dx_2d = np.zeros((Ny, Nx - 1), dtype=float)
    for j in range(Ny):
        row_start = j * Nx
        dx_2d[j, :] = dx[row_start:row_start + Nx - 1]
    dy_2d = dy.reshape((Ny - 1, Nx))

    dx_l = np.zeros((Ny, Nx), dtype=float)
    dx_r = np.zeros((Ny, Nx), dtype=float)
    dx_l[:, 1:] = dx_2d
    dx_r[:, :-1] = dx_2d

    dy_minus = np.zeros((Ny, Nx), dtype=float)
    dy_plus = np.zeros((Ny, Nx), dtype=float)
    dy_minus[1:, :] = dy_2d
    dy_plus[:-1, :] = dy_2d

    cv_x = 0.5 * (dx_l + dx_r)
    cv_y = 0.5 * (dy_minus + dy_plus)
    return (cv_x * cv_y).ravel()


def _selberherr_subcv_kernel(
    Ex,
    Ey,
    Jnx,
    Jny,
    Jpx,
    Jpy,
    I_crit=silicon.I_crit_ii,
    E_min=silicon.E_min_ii,
    T=None,
    need_derivs=False,
):
    """
    Vectorized Selberherr impact ionization kernel (Silvaco ATLAS Manual
    pp. 251-254, Eq. 3-428 to 3-435, Tables 3-102 & 3-103) using 2D E.DIR
    current-aligned effective electric field:

        q * G = alpha_n(E_eff,n) * |J_n| + alpha_p(E_eff,p) * |J_p|

    where E_eff,c = max(0, (E . J_c) / |J_c|) for |J_c| >= I_crit.
    (Continuity assembly already carries the factor q; do NOT divide by q.)

    When need_derivs=True, also returns exact partial derivatives of (q * G)
    with respect to (Ex, Ey, Jnx, Jny, Jpx, Jpy).
    """
    Ex = np.asarray(Ex, dtype=float)
    Ey = np.asarray(Ey, dtype=float)
    Jnx = np.asarray(Jnx, dtype=float)
    Jny = np.asarray(Jny, dtype=float)
    Jpx = np.asarray(Jpx, dtype=float)
    Jpy = np.asarray(Jpy, dtype=float)

    G_sub = np.zeros_like(Ex, dtype=float)
    if need_derivs:
        dG_dEx = np.zeros_like(Ex, dtype=float)
        dG_dEy = np.zeros_like(Ex, dtype=float)
        dG_dJnx = np.zeros_like(Ex, dtype=float)
        dG_dJny = np.zeros_like(Ex, dtype=float)
        dG_dJpx = np.zeros_like(Ex, dtype=float)
        dG_dJpy = np.zeros_like(Ex, dtype=float)

    if Ex.size == 0:
        if need_derivs:
            return G_sub, dG_dEx, dG_dEy, dG_dJnx, dG_dJny, dG_dJpx, dG_dJpy
        return G_sub

    Jn_mag = np.hypot(Jnx, Jny)
    Jp_mag = np.hypot(Jpx, Jpy)

    mask_n = Jn_mag >= I_crit
    mask_p = Jp_mag >= I_crit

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

    # Electron contribution
    active_n = mask_n & (E_eff_n > E_min)
    if np.any(active_n):
        En = E_eff_n[active_n]
        An = np.where(En >= E_gran, silicon.An1_ii, silicon.An2_ii) * f_An
        Bn = np.where(En >= E_gran, silicon.Bn1_ii, silicon.Bn2_ii) * f_Bn
        ratio_n = (Bn / En) ** beta_n
        alpha_n = np.where(ratio_n < 700.0, An * np.exp(-np.minimum(ratio_n, 700.0)), 0.0)
        Jn_act = Jn_mag[active_n]
        G_sub[active_n] += alpha_n * Jn_act

        if need_derivs:
            dalpha_n = np.where(ratio_n < 700.0, alpha_n * (beta_n * ratio_n / En), 0.0)
            Jnx_act = Jnx[active_n]
            Jny_act = Jny[active_n]
            ux = Jnx_act / Jn_act
            uy = Jny_act / Jn_act
            dG_dEx[active_n] += dalpha_n * Jnx_act
            dG_dEy[active_n] += dalpha_n * Jny_act
            dG_dJnx[active_n] = alpha_n * ux + dalpha_n * (Ex[active_n] - En * ux)
            dG_dJny[active_n] = alpha_n * uy + dalpha_n * (Ey[active_n] - En * uy)

    # Hole contribution
    active_p = mask_p & (E_eff_p > E_min)
    if np.any(active_p):
        Ep = E_eff_p[active_p]
        Ap = np.where(Ep >= E_gran, silicon.Ap1_ii, silicon.Ap2_ii) * f_Ap
        Bp = np.where(Ep >= E_gran, silicon.Bp1_ii, silicon.Bp2_ii) * f_Bp
        ratio_p = (Bp / Ep) ** beta_p
        alpha_p = np.where(ratio_p < 700.0, Ap * np.exp(-np.minimum(ratio_p, 700.0)), 0.0)
        Jp_act = Jp_mag[active_p]
        G_sub[active_p] += alpha_p * Jp_act

        if need_derivs:
            dalpha_p = np.where(ratio_p < 700.0, alpha_p * (beta_p * ratio_p / Ep), 0.0)
            Jpx_act = Jpx[active_p]
            Jpy_act = Jpy[active_p]
            vx = Jpx_act / Jp_act
            vy = Jpy_act / Jp_act
            dG_dEx[active_p] += dalpha_p * Jpx_act
            dG_dEy[active_p] += dalpha_p * Jpy_act
            dG_dJpx[active_p] = alpha_p * vx + dalpha_p * (Ex[active_p] - Ep * vx)
            dG_dJpy[active_p] = alpha_p * vy + dalpha_p * (Ey[active_p] - Ep * vy)

    if need_derivs:
        return G_sub, dG_dEx, dG_dEy, dG_dJnx, dG_dJny, dG_dJpx, dG_dJpy
    return G_sub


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
    elem_semi=None,
    edge_semi_frac_x=None,
    edge_semi_frac_y=None,
    Nx=None,
    Ny=None,
    I_crit=silicon.I_crit_ii,
    E_min=silicon.E_min_ii,
    T=None,
):
    """
    Computes nodal Impact Ionization source terms (for Gummel coupling) by
    dividing each node's control volume into 4 corner sub-CVs.

    Each semiconductor sub-CV assumes constant (Ex, Ey, Jn_x, Jn_y, Jp_x, Jp_y)
    taken from the two incident grid edges meeting at that node, with interface
    current scaling reverted via edge_semi_frac_x/y. Generation on each sub-CV
    is evaluated via Silvaco ATLAS Eq. 3-428 (E.DIR Selberherr) and weighted by
    (sub_CV_area / total_node_CV_area).
    """
    N_unk = int(np.size(n))
    E_edge_x = np.asarray(E_edge_x, dtype=float)
    E_edge_y = np.asarray(E_edge_y, dtype=float)

    # Revert FVM interface diffusivity/current scaling before evaluating E.DIR
    Jn_x = _unscale_edge_values(Jn_edge_x, edge_semi_frac_x)
    Jn_y = _unscale_edge_values(Jn_edge_y, edge_semi_frac_y)
    Jp_x = _unscale_edge_values(Jp_edge_x, edge_semi_frac_x)
    Jp_y = _unscale_edge_values(Jp_edge_y, edge_semi_frac_y)

    if Nx is None or Ny is None:
        if E_edge_y.size > 0:
            Nx = N_unk - E_edge_y.size
            Ny = N_unk // Nx
        else:
            Nx = N_unk
            Ny = 1

    main_diag = np.zeros(N_unk, dtype=float)
    b_vec = np.zeros(N_unk, dtype=float)

    if Nx <= 1:
        return main_diag, b_vec

    dx_arr = np.ones(N_unk - 1, dtype=float) if dx is None else np.asarray(dx, dtype=float)

    # 1D fallback (Ny == 1)
    if Ny <= 1 or E_edge_y.size == 0:
        dx_l = np.zeros(Nx, dtype=float)
        dx_r = np.zeros(Nx, dtype=float)
        dx_l[1:] = dx_arr[:Nx - 1]
        dx_r[:-1] = dx_arr[:Nx - 1]
        cv_x = 0.5 * (dx_l + dx_r)
        zeros = np.zeros(Nx - 1, dtype=float)
        if edge_semi_frac_x is not None:
            active_e = np.asarray(edge_semi_frac_x[:Nx - 1], dtype=float) > 0.0
        else:
            active_e = np.ones(Nx - 1, dtype=bool)
        ei = np.flatnonzero(active_e)
        if ei.size > 0:
            g_edge = _selberherr_subcv_kernel(
                E_edge_x[ei], zeros[ei],
                Jn_x[ei], zeros[ei],
                Jp_x[ei], zeros[ei],
                I_crit=I_crit, E_min=E_min, T=T, need_derivs=False,
            )
            half_dx = 0.5 * dx_arr[ei]
            b_vec[ei] += (half_dx / cv_x[ei]) * g_edge
            b_vec[ei + 1] += (half_dx / cv_x[ei + 1]) * g_edge
        if contact_nodes is not None:
            b_vec[contact_nodes] = 0.0
        return main_diag, b_vec

    dy_arr = np.ones(N_unk - Nx, dtype=float) if dy is None else np.asarray(dy, dtype=float)

    if elem_semi is None:
        elem_semi_mask = np.ones((Ny - 1, Nx - 1), dtype=bool)
    else:
        elem_semi_mask = np.asarray(elem_semi, dtype=bool)

    ej, ei = np.nonzero(elem_semi_mask)
    if ej.size == 0:
        return main_diag, b_vec

    total_cv = _compute_node_total_cv_2d(dx_arr, dy_arr, Nx, Ny)
    sub_cv_area = 0.25 * dx_arr[ej * Nx + ei] * dy_arr[ej * Nx + ei]

    # Accumulate all 4 corner sub-CVs of each semiconductor element (ej, ei):
    #   (oy=0, ox=0): node (ej,   ei)   uses right x-edge (ej,   ei) and +y y-edge (ej, ei)
    #   (oy=0, ox=1): node (ej,   ei+1) uses left  x-edge (ej,   ei) and +y y-edge (ej, ei+1)
    #   (oy=1, ox=0): node (ej+1, ei)   uses right x-edge (ej+1, ei) and -y y-edge (ej, ei)
    #   (oy=1, ox=1): node (ej+1, ei+1) uses left  x-edge (ej+1, ei) and -y y-edge (ej, ei+1)
    for oy in (0, 1):
        for ox in (0, 1):
            node_idx = (ej + oy) * Nx + (ei + ox)
            ex_idx = (ej + oy) * Nx + ei
            ey_idx = ej * Nx + (ei + ox)
            w = sub_cv_area / total_cv[node_idx]

            g_sub = _selberherr_subcv_kernel(
                E_edge_x[ex_idx], E_edge_y[ey_idx],
                Jn_x[ex_idx], Jn_y[ey_idx],
                Jp_x[ex_idx], Jp_y[ey_idx],
                I_crit=I_crit, E_min=E_min, T=T, need_derivs=False,
            )
            b_vec[node_idx] += w * g_sub

    if contact_nodes is not None:
        b_vec[contact_nodes] = 0.0

    return main_diag, b_vec


def _edge_current_and_derivatives(
    phi_a,
    phi_b,
    n_a,
    n_b,
    p_a,
    p_b,
    spacing,
    Dn_unscaled,
    Dp_unscaled,
    d_ln_nie,
    VT,
    q,
    dDn_dphi=None,
    dDn_dna=None,
    dDn_dnb=None,
    dDp_dphi=None,
    dDp_dpa=None,
    dDp_dpb=None,
):
    """
    Computes unscaled edge electric field, electron/hole Scharfetter-Gummel
    current densities, and their exact derivatives w.r.t. (phi_b - phi_a,
    n_a, n_b, p_a, p_b) on a set of valid edges (spacing > 0).
    """
    dphi = phi_b - phi_a
    psi = dphi / VT
    psi_n = psi + d_ln_nie
    psi_p = psi - d_ln_nie

    Bn_pos, Bn_neg = B(psi_n), B(-psi_n)
    Bp_pos, Bp_neg = B(psi_p), B(-psi_p)
    dBn_pos, dBn_neg = dB(psi_n), dB(-psi_n)
    dBp_pos, dBp_neg = dB(psi_p), dB(-psi_p)

    inv_h = 1.0 / spacing
    E = -dphi * inv_h

    bal_n = n_b * Bn_pos - n_a * Bn_neg
    bal_p = p_a * Bp_pos - p_b * Bp_neg

    c_n = q * Dn_unscaled * inv_h
    c_p = q * Dp_unscaled * inv_h

    Jn = c_n * bal_n
    Jp = c_p * bal_p

    # Derivatives w.r.t. endpoint carrier densities
    dJn_dna = -c_n * Bn_neg
    dJn_dnb = c_n * Bn_pos
    dJp_dpa = c_p * Bp_pos
    dJp_dpb = -c_p * Bp_neg

    # Derivatives w.r.t. dphi = phi_b - phi_a
    dJn_ddphi = (c_n / VT) * (n_b * dBn_pos + n_a * dBn_neg)
    dJp_ddphi = (c_p / VT) * (p_a * dBp_pos + p_b * dBp_neg)

    # Optional field/carrier-dependent mobility slope terms
    q_bal_n_inv_h = q * bal_n * inv_h
    q_bal_p_inv_h = q * bal_p * inv_h

    if dDn_dphi is not None:
        dJn_ddphi = dJn_ddphi + q_bal_n_inv_h * dDn_dphi
    if dDn_dna is not None:
        dJn_dna = dJn_dna + q_bal_n_inv_h * dDn_dna
    if dDn_dnb is not None:
        dJn_dnb = dJn_dnb + q_bal_n_inv_h * dDn_dnb

    if dDp_dphi is not None:
        dJp_ddphi = dJp_ddphi + q_bal_p_inv_h * dDp_dphi
    if dDp_dpa is not None:
        dJp_dpa = dJp_dpa + q_bal_p_inv_h * dDp_dpa
    if dDp_dpb is not None:
        dJp_dpb = dJp_dpb + q_bal_p_inv_h * dDp_dpb

    return E, Jn, Jp, dJn_ddphi, dJn_dna, dJn_dnb, dJp_ddphi, dJp_dpa, dJp_dpb


def calculate_impact_ionization_newton(
    state,
    electron_slopes=None,
    hole_slopes=None,
    contact_nodes=None,
    I_crit=silicon.I_crit_ii,
    E_min=silicon.E_min_ii,
    T=None,
):
    """
    Computes nodal Impact Ionization generation rate (q * G) and all 15 exact
    analytical 5-point-stencil derivatives w.r.t. (phi, n, p) for the coupled
    Newton solver using the 4-sub-CV formulation and ATLAS Eq. 3-428.

    Reverts the FVM interface scaling on edge diffusivities/currents via
    state.edge_semi_frac_x and state.edge_semi_frac_y, and restricts generation
    to active semiconductor sub-CVs (state.elem_semi).
    """
    N = state.N_unk
    Nx = state.Nx
    Ny = state.Ny
    VT = constants.SimState.VT
    q = constants.q

    G = np.zeros(N, dtype=float)
    dG_dphi_main = np.zeros(N, dtype=float)
    dG_dphi_right = np.zeros(N, dtype=float)
    dG_dphi_left = np.zeros(N, dtype=float)
    dG_dphi_top = np.zeros(N, dtype=float)
    dG_dphi_bottom = np.zeros(N, dtype=float)

    dG_dn_main = np.zeros(N, dtype=float)
    dG_dn_right = np.zeros(N, dtype=float)
    dG_dn_left = np.zeros(N, dtype=float)
    dG_dn_top = np.zeros(N, dtype=float)
    dG_dn_bottom = np.zeros(N, dtype=float)

    dG_dp_main = np.zeros(N, dtype=float)
    dG_dp_right = np.zeros(N, dtype=float)
    dG_dp_left = np.zeros(N, dtype=float)
    dG_dp_top = np.zeros(N, dtype=float)
    dG_dp_bottom = np.zeros(N, dtype=float)

    def _pack():
        if contact_nodes is not None and np.size(contact_nodes) > 0:
            c_idx = np.asarray(contact_nodes, dtype=int)
            G[c_idx] = 0.0
            for arr in (
                dG_dphi_main, dG_dphi_right, dG_dphi_left, dG_dphi_top, dG_dphi_bottom,
                dG_dn_main, dG_dn_right, dG_dn_left, dG_dn_top, dG_dn_bottom,
                dG_dp_main, dG_dp_right, dG_dp_left, dG_dp_top, dG_dp_bottom,
            ):
                arr[c_idx] = 0.0
        return ImpactIonizationNewtonResult(
            G=G,
            dG_dphi_main=dG_dphi_main,
            dG_dphi_right=dG_dphi_right,
            dG_dphi_left=dG_dphi_left,
            dG_dphi_top=dG_dphi_top,
            dG_dphi_bottom=dG_dphi_bottom,
            dG_dn_main=dG_dn_main,
            dG_dn_right=dG_dn_right,
            dG_dn_left=dG_dn_left,
            dG_dn_top=dG_dn_top,
            dG_dn_bottom=dG_dn_bottom,
            dG_dp_main=dG_dp_main,
            dG_dp_right=dG_dp_right,
            dG_dp_left=dG_dp_left,
            dG_dp_top=dG_dp_top,
            dG_dp_bottom=dG_dp_bottom,
        )

    if Nx <= 1:
        return _pack()

    phi = state.phi
    n = state.n
    p = state.p
    dx = state.dx
    dy = state.dy
    frac_x = getattr(state, 'edge_semi_frac_x', None)
    frac_y = getattr(state, 'edge_semi_frac_y', None)
    d_ln_nie_x = getattr(state, 'd_ln_nie_x', np.zeros(N - 1, dtype=float))
    d_ln_nie_y = getattr(state, 'd_ln_nie_y', np.zeros(max(0, N - Nx), dtype=float))

    # ------------------------------------------------------------------
    # 1. Valid X-edge currents & exact endpoint derivatives (unscaled)
    # ------------------------------------------------------------------
    row_breaks = np.arange(Nx - 1, N - 1, Nx)
    valid_x_mask = np.ones(N - 1, dtype=bool)
    valid_x_mask[row_breaks] = False
    valid_x = np.flatnonzero(valid_x_mask)

    Dn_x_unscaled = _unscale_edge_values(state.Dn_x, frac_x)
    Dp_x_unscaled = _unscale_edge_values(state.Dp_x, frac_x)

    dDn_dphi_x = _unscale_edge_values(electron_slopes.dD_dphi_x, frac_x)[valid_x] if (electron_slopes is not None and electron_slopes.dD_dphi_x is not None) else None
    dDn_dna_x = _unscale_edge_values(electron_slopes.dD_dc_start_x, frac_x)[valid_x] if (electron_slopes is not None and electron_slopes.dD_dc_start_x is not None) else None
    dDn_dnb_x = _unscale_edge_values(electron_slopes.dD_dc_end_x, frac_x)[valid_x] if (electron_slopes is not None and electron_slopes.dD_dc_end_x is not None) else None

    dDp_dphi_x = _unscale_edge_values(hole_slopes.dD_dphi_x, frac_x)[valid_x] if (hole_slopes is not None and hole_slopes.dD_dphi_x is not None) else None
    dDp_dpa_x = _unscale_edge_values(hole_slopes.dD_dc_start_x, frac_x)[valid_x] if (hole_slopes is not None and hole_slopes.dD_dc_start_x is not None) else None
    dDp_dpb_x = _unscale_edge_values(hole_slopes.dD_dc_end_x, frac_x)[valid_x] if (hole_slopes is not None and hole_slopes.dD_dc_end_x is not None) else None

    E_x = np.zeros(N - 1, dtype=float)
    Jn_x = np.zeros(N - 1, dtype=float)
    Jp_x = np.zeros(N - 1, dtype=float)
    dJn_ddphi_x = np.zeros(N - 1, dtype=float)
    dJn_dna_x = np.zeros(N - 1, dtype=float)
    dJn_dnb_x = np.zeros(N - 1, dtype=float)
    dJp_ddphi_x = np.zeros(N - 1, dtype=float)
    dJp_dpa_x = np.zeros(N - 1, dtype=float)
    dJp_dpb_x = np.zeros(N - 1, dtype=float)

    (
        E_x[valid_x],
        Jn_x[valid_x],
        Jp_x[valid_x],
        dJn_ddphi_x[valid_x],
        dJn_dna_x[valid_x],
        dJn_dnb_x[valid_x],
        dJp_ddphi_x[valid_x],
        dJp_dpa_x[valid_x],
        dJp_dpb_x[valid_x],
    ) = _edge_current_and_derivatives(
        phi[valid_x], phi[valid_x + 1],
        n[valid_x], n[valid_x + 1],
        p[valid_x], p[valid_x + 1],
        dx[valid_x],
        Dn_x_unscaled[valid_x], Dp_x_unscaled[valid_x],
        d_ln_nie_x[valid_x],
        VT, q,
        dDn_dphi=dDn_dphi_x, dDn_dna=dDn_dna_x, dDn_dnb=dDn_dnb_x,
        dDp_dphi=dDp_dphi_x, dDp_dpa=dDp_dpa_x, dDp_dpb=dDp_dpb_x,
    )

    # 1D fallback (Ny == 1)
    if Ny <= 1:
        dx_l = np.zeros(Nx, dtype=float)
        dx_r = np.zeros(Nx, dtype=float)
        dx_l[1:] = dx[:Nx - 1]
        dx_r[:-1] = dx[:Nx - 1]
        cv_x = 0.5 * (dx_l + dx_r)
        active_e = (frac_x[:Nx - 1] > 0.0) if frac_x is not None else np.ones(Nx - 1, dtype=bool)
        ei = np.flatnonzero(active_e)
        if ei.size > 0:
            zeros = np.zeros(ei.size, dtype=float)
            g_sub, dG_dEx, _, dG_dJnx, _, dG_dJpx, _ = _selberherr_subcv_kernel(
                E_x[ei], zeros, Jn_x[ei], zeros, Jp_x[ei], zeros,
                I_crit=I_crit, E_min=E_min, T=T, need_derivs=True,
            )
            half_dx = 0.5 * dx[ei]
            inv_dx = 1.0 / dx[ei]
            S_phi_unit = dG_dEx * (-inv_dx) + dG_dJnx * dJn_ddphi_x[ei] + dG_dJpx * dJp_ddphi_x[ei]

            # Start node (ei): right sub-CV
            w_a = half_dx / cv_x[ei]
            G[ei] += w_a * g_sub
            S_a = w_a * S_phi_unit
            dG_dphi_right[ei] += S_a
            dG_dphi_main[ei] -= S_a
            dG_dn_main[ei] += w_a * dG_dJnx * dJn_dna_x[ei]
            dG_dn_right[ei] += w_a * dG_dJnx * dJn_dnb_x[ei]
            dG_dp_main[ei] += w_a * dG_dJpx * dJp_dpa_x[ei]
            dG_dp_right[ei] += w_a * dG_dJpx * dJp_dpb_x[ei]

            # End node (ei + 1): left sub-CV
            w_b = half_dx / cv_x[ei + 1]
            G[ei + 1] += w_b * g_sub
            S_b = w_b * S_phi_unit
            dG_dphi_main[ei + 1] += S_b
            dG_dphi_left[ei + 1] -= S_b
            dG_dn_left[ei + 1] += w_b * dG_dJnx * dJn_dna_x[ei]
            dG_dn_main[ei + 1] += w_b * dG_dJnx * dJn_dnb_x[ei]
            dG_dp_left[ei + 1] += w_b * dG_dJpx * dJp_dpa_x[ei]
            dG_dp_main[ei + 1] += w_b * dG_dJpx * dJp_dpb_x[ei]

        return _pack()

    # ------------------------------------------------------------------
    # 2. Y-edge currents & exact endpoint derivatives (unscaled)
    # ------------------------------------------------------------------
    Dn_y_unscaled = _unscale_edge_values(state.Dn_y, frac_y)
    Dp_y_unscaled = _unscale_edge_values(state.Dp_y, frac_y)

    dDn_dphi_y = _unscale_edge_values(electron_slopes.dD_dphi_y, frac_y) if (electron_slopes is not None and electron_slopes.dD_dphi_y is not None) else None
    dDn_dna_y = _unscale_edge_values(electron_slopes.dD_dc_start_y, frac_y) if (electron_slopes is not None and electron_slopes.dD_dc_start_y is not None) else None
    dDn_dnb_y = _unscale_edge_values(electron_slopes.dD_dc_end_y, frac_y) if (electron_slopes is not None and electron_slopes.dD_dc_end_y is not None) else None

    dDp_dphi_y = _unscale_edge_values(hole_slopes.dD_dphi_y, frac_y) if (hole_slopes is not None and hole_slopes.dD_dphi_y is not None) else None
    dDp_dpa_y = _unscale_edge_values(hole_slopes.dD_dc_start_y, frac_y) if (hole_slopes is not None and hole_slopes.dD_dc_start_y is not None) else None
    dDp_dpb_y = _unscale_edge_values(hole_slopes.dD_dc_end_y, frac_y) if (hole_slopes is not None and hole_slopes.dD_dc_end_y is not None) else None

    (
        E_y,
        Jn_y,
        Jp_y,
        dJn_ddphi_y,
        dJn_dna_y,
        dJn_dnb_y,
        dJp_ddphi_y,
        dJp_dpa_y,
        dJp_dpb_y,
    ) = _edge_current_and_derivatives(
        phi[:-Nx], phi[Nx:],
        n[:-Nx], n[Nx:],
        p[:-Nx], p[Nx:],
        dy,
        Dn_y_unscaled, Dp_y_unscaled,
        d_ln_nie_y,
        VT, q,
        dDn_dphi=dDn_dphi_y, dDn_dna=dDn_dna_y, dDn_dnb=dDn_dnb_y,
        dDp_dphi=dDp_dphi_y, dDp_dpa=dDp_dpa_y, dDp_dpb=dDp_dpb_y,
    )

    # ------------------------------------------------------------------
    # 3. 4-Sub-CV Assembly over all Semiconductor Elements
    # ------------------------------------------------------------------
    elem_semi_mask = getattr(state, 'elem_semi', None)
    if elem_semi_mask is None:
        elem_semi_mask = np.ones((Ny - 1, Nx - 1), dtype=bool)
    else:
        elem_semi_mask = np.asarray(elem_semi_mask, dtype=bool)

    ej, ei = np.nonzero(elem_semi_mask)
    if ej.size == 0:
        return _pack()

    total_cv = _compute_node_total_cv_2d(dx, dy, Nx, Ny)
    sub_cv_area = 0.25 * dx[ej * Nx + ei] * dy[ej * Nx + ei]

    for oy in (0, 1):
        for ox in (0, 1):
            node_idx = (ej + oy) * Nx + (ei + ox)
            ex_idx = (ej + oy) * Nx + ei
            ey_idx = ej * Nx + (ei + ox)
            w = sub_cv_area / total_cv[node_idx]

            g_sub, dG_dEx, dG_dEy, dG_dJnx, dG_dJny, dG_dJpx, dG_dJpy = _selberherr_subcv_kernel(
                E_x[ex_idx], E_y[ey_idx],
                Jn_x[ex_idx], Jn_y[ey_idx],
                Jp_x[ex_idx], Jp_y[ey_idx],
                I_crit=I_crit, E_min=E_min, T=T, need_derivs=True,
            )

            G[node_idx] += w * g_sub

            # Weighted sub-CV sensitivities
            c_Ex = w * dG_dEx
            c_Ey = w * dG_dEy
            c_Jnx = w * dG_dJnx
            c_Jny = w * dG_dJny
            c_Jpx = w * dG_dJpx
            c_Jpy = w * dG_dJpy

            # Chain rule through x-edge (ex_idx: a -> b, dphi_x = phi_b - phi_a)
            S_phi_x = (
                c_Ex * (-1.0 / dx[ex_idx])
                + c_Jnx * dJn_ddphi_x[ex_idx]
                + c_Jpx * dJp_ddphi_x[ex_idx]
            )
            if ox == 0:
                # node_idx is start (a), right neighbor (node_idx + 1) is end (b)
                dG_dphi_right[node_idx] += S_phi_x
                dG_dphi_main[node_idx] -= S_phi_x
                dG_dn_main[node_idx] += c_Jnx * dJn_dna_x[ex_idx]
                dG_dn_right[node_idx] += c_Jnx * dJn_dnb_x[ex_idx]
                dG_dp_main[node_idx] += c_Jpx * dJp_dpa_x[ex_idx]
                dG_dp_right[node_idx] += c_Jpx * dJp_dpb_x[ex_idx]
            else:
                # left neighbor (node_idx - 1) is start (a), node_idx is end (b)
                dG_dphi_main[node_idx] += S_phi_x
                dG_dphi_left[node_idx] -= S_phi_x
                dG_dn_left[node_idx] += c_Jnx * dJn_dna_x[ex_idx]
                dG_dn_main[node_idx] += c_Jnx * dJn_dnb_x[ex_idx]
                dG_dp_left[node_idx] += c_Jpx * dJp_dpa_x[ex_idx]
                dG_dp_main[node_idx] += c_Jpx * dJp_dpb_x[ex_idx]

            # Chain rule through y-edge (ey_idx: a -> b, dphi_y = phi_b - phi_a)
            S_phi_y = (
                c_Ey * (-1.0 / dy[ey_idx])
                + c_Jny * dJn_ddphi_y[ey_idx]
                + c_Jpy * dJp_ddphi_y[ey_idx]
            )
            if oy == 0:
                # node_idx is start (a), top (+y) neighbor (node_idx + Nx) is end (b)
                dG_dphi_top[node_idx] += S_phi_y
                dG_dphi_main[node_idx] -= S_phi_y
                dG_dn_main[node_idx] += c_Jny * dJn_dna_y[ey_idx]
                dG_dn_top[node_idx] += c_Jny * dJn_dnb_y[ey_idx]
                dG_dp_main[node_idx] += c_Jpy * dJp_dpa_y[ey_idx]
                dG_dp_top[node_idx] += c_Jpy * dJp_dpb_y[ey_idx]
            else:
                # bottom (-y) neighbor (node_idx - Nx) is start (a), node_idx is end (b)
                dG_dphi_main[node_idx] += S_phi_y
                dG_dphi_bottom[node_idx] -= S_phi_y
                dG_dn_bottom[node_idx] += c_Jny * dJn_dna_y[ey_idx]
                dG_dn_main[node_idx] += c_Jny * dJn_dnb_y[ey_idx]
                dG_dp_bottom[node_idx] += c_Jpy * dJp_dpa_y[ey_idx]
                dG_dp_main[node_idx] += c_Jpy * dJp_dpb_y[ey_idx]

    return _pack()
