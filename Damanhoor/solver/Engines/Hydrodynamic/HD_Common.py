"""
Shared numerics of the hydrodynamic Gummel and Newton engines:
variable transformations, Dirichlet row handling, scaled sparse solves,
damped updates and SILVACO-style logging.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from Physics import constants
from solver.Engines.Hydrodynamic.HD_Assembler import NVAR, PSI, N_, P_, TN, TP

CARRIER_FLOOR = 1e-60


def variable_transform(state, solving_variable):
    """
    Sparse matrix M = d(natural variables)/d(solving variables), 5N x 5N, so that
    the Jacobian in solving variables is J_nat @ M. Temperatures are always
    solved directly (Kelvin).
    """
    N = state.N_unk
    VT = constants.SimState.VT
    sv = solving_variable.upper()
    nodes = np.arange(N)
    rows, cols, vals = [], [], []

    def put(r_k, c_k, v):
        rows.append(NVAR * nodes + r_k); cols.append(NVAR * nodes + c_k); vals.append(v)

    one = np.ones(N)
    put(PSI, PSI, one); put(TN, TN, one); put(TP, TP, one)
    n, p = state.n, state.p
    if sv == 'LINEAR':
        put(N_, N_, one); put(P_, P_, one)
    elif sv == 'LOGARITHMIC':
        put(N_, N_, n); put(P_, P_, p)
    elif sv == 'QUASI_FERMI':
        put(N_, PSI, n / VT); put(N_, N_, -n / VT)
        put(P_, PSI, -p / VT); put(P_, P_, p / VT)
    elif sv == 'SLOTBOOM':
        with np.errstate(over='ignore'):
            put(N_, PSI, n / VT); put(N_, N_, state.nie * np.exp(state.phi / VT))
            put(P_, PSI, -p / VT); put(P_, P_, state.nie * np.exp(-state.phi / VT))
    else:
        raise ValueError(f"Unknown solving variable '{solving_variable}'")
    return sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(NVAR * N, NVAR * N)).tocsr()


def apply_fixed_rows(J, F, fixed_mask):
    """Turn fixed (Dirichlet / inactive) rows into identity rows with zero residual."""
    keep = (~fixed_mask).astype(float)
    J = sp.diags(keep) @ J + sp.diags(fixed_mask.astype(float))
    F = F.copy()
    F[fixed_mask] = 0.0
    return J.tocsr(), F


def row_scaling(J):
    """Inverse row maxima of J (equilibrates rows of very different physical units)."""
    row_max = np.asarray(abs(J.tocsr()).max(axis=1).todense()).ravel()
    row_max[row_max == 0] = 1.0
    return 1.0 / row_max


def scaled_solve(J, rhs, scale=None):
    """Row-equilibrated sparse direct solve."""
    J = J.tocsr()
    if scale is None:
        scale = row_scaling(J)
    D = sp.diags(scale)
    return spsolve((D @ J).tocsc(), D @ rhs)


def damped_newton_update(state, assembler, dx, solving_variable, F0, scale,
                         max_halvings=8, verbose=False):
    """
    Bank-Rose style damping: apply lambda*dx with lambda = 1, 1/2, 1/4, ...
    until the row-scaled residual norm decreases. Returns (errs, lambda).
    """
    base = snapshot(state)
    f0 = np.linalg.norm(scale * F0)
    best = None
    lam = 1.0
    for _ in range(max_halvings + 1):
        restore(state, base)
        errs = apply_newton_update(state, lam * dx, solving_variable)
        F1, _ = assembler.evaluate(state, jacobian=False)
        f1 = np.linalg.norm(scale * F1)
        if np.isfinite(f1) and (best is None or f1 < best[0]):
            best = (f1, lam, snapshot(state), errs)
        if np.isfinite(f1) and f1 <= (1.0 - 1e-4 * lam) * f0:
            return errs, lam
        lam *= 0.5
    if best is None:
        restore(state, base)
        raise FloatingPointError("non-finite residual for every damping factor")
    restore(state, best[2])
    return best[3], best[1]


def clip_temperature_step(T, dT):
    """Limit the carrier temperature update and keep T physical."""
    TL = constants.SimState.T
    lim = np.maximum(0.5 * T, 0.5 * TL)
    T_new = T + np.clip(dT, -lim, 2.0 * lim)
    return np.maximum(T_new, 0.25 * TL)


def apply_newton_update(state, dx, solving_variable, max_dpsi_vt=5.0):
    """Apply a (var-space) Newton step to the state with the same damping rules
    as the drift-diffusion Newton engine. Returns the natural-variable changes."""
    VT = constants.SimState.VT
    sv = solving_variable.upper()
    d_psi = np.clip(dx[PSI::NVAR], -max_dpsi_vt * VT, max_dpsi_vt * VT)
    d_n, d_p = dx[N_::NVAR], dx[P_::NVAR]

    phi_old, n_old, p_old = state.phi.copy(), state.n.copy(), state.p.copy()
    Tn_old, Tp_old = state.Tn.copy(), state.Tp.copy()

    phi_new = phi_old + d_psi
    with np.errstate(over='ignore'):
        if sv == 'LINEAR':
            n_new = n_old + d_n
            p_new = p_old + d_p
        elif sv == 'LOGARITHMIC':
            n_new = n_old * np.exp(np.clip(d_n, -50, 50))
            p_new = p_old * np.exp(np.clip(d_p, -50, 50))
        elif sv == 'QUASI_FERMI':
            n_new = n_old * np.exp(np.clip((d_psi - d_n) / VT, -50, 50))
            p_new = p_old * np.exp(np.clip((d_p - d_psi) / VT, -50, 50))
        elif sv == 'SLOTBOOM':
            n_new = n_old * np.exp(d_psi / VT) + state.nie * d_n * np.exp(phi_new / VT)
            p_new = p_old * np.exp(-d_psi / VT) + state.nie * d_p * np.exp(-phi_new / VT)
    n_new = np.maximum(n_new, CARRIER_FLOOR)
    p_new = np.maximum(p_new, CARRIER_FLOOR)

    state.phi, state.n, state.p = phi_new, n_new, p_new
    state.Tn = clip_temperature_step(Tn_old, dx[TN::NVAR])
    state.Tp = clip_temperature_step(Tp_old, dx[TP::NVAR])

    return {
        'psi': np.max(np.abs(phi_new - phi_old)),
        'n': np.max(np.abs(n_new - n_old) / np.maximum(n_old, 4.5e13)),
        'p': np.max(np.abs(p_new - p_old) / np.maximum(p_old, 4.5e13)),
        'Tn': np.max(np.abs(state.Tn - Tn_old) / Tn_old),
        'Tp': np.max(np.abs(state.Tp - Tp_old) / Tp_old),
    }


def fmt_log(err, tol):
    val = np.log10(err) if err > 1e-30 else -30.0
    mark = "*" if err < tol else " "
    return f"{val:5.1f}{mark}"


def print_header(title, tols):
    print(f"\n{title}")
    print("              psi     n      p      Tn     Tp   ")
    print("               x      x      x      x      x   ")
    heads = " ".join(f"{np.log10(t):6.2f}*" for t in tols)
    print(f"   i    j  m {heads}")
    print("-" * 62)


def snapshot(state):
    return (state.phi.copy(), state.n.copy(), state.p.copy(), state.Tn.copy(), state.Tp.copy())


def restore(state, snap):
    state.phi, state.n, state.p, state.Tn, state.Tp = (a.copy() for a in snap)
