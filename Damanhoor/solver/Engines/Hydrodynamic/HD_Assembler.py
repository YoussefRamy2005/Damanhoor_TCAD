"""
Residual and Jacobian assembly of the full hydrodynamic (energy balance) system.

Unknowns per node i (interleaved ordering, row/column 5*i + k):
    k = 0 : psi   electrostatic potential (V)
    k = 1 : n     electron concentration (cm^-3)
    k = 2 : p     hole concentration (cm^-3)
    k = 3 : Tn    electron temperature (K)
    k = 4 : Tp    hole temperature (K)

Equations per node (box / finite-volume method on the tensor grid, every flux
divided by the node control-volume width in its direction, exactly like the
drift-diffusion engines):
    F_psi = div(eps grad psi) + q [ (p - n) * semi_fraction + C_net ]
    F_n   = -div(J_n) + q (R - G)
    F_p   = +div(J_p) + q (R - G)
    F_Tn  = div(S_n) - J_n.E + W_n          (only if hydrodynamic_electrons)
    F_Tp  = div(S_p) - J_p.E + W_p          (only if hydrodynamic_holes)

Rows of fixed unknowns (Dirichlet contacts, carriers/temperatures inside the
insulator, temperatures of carriers that are not solved hydrodynamically) are
returned in `fixed_mask`; the solvers turn them into identity rows.

Jacobian entries of the edge fluxes and of the node-local energy loss rates are
obtained with the complex-step method (exact to machine precision); Poisson and
recombination derivatives are analytic. Impact ionization is lagged (evaluated
from the current iterate and not differentiated), as in the drift-diffusion
Newton engine.
"""
import numpy as np
from scipy.sparse import coo_matrix

from Physics import constants
from solver.Engines.Hydrodynamic.HD_Discretization import (
    carrier_edge_fluxes, complex_step_jacobian
)

NVAR = 5
PSI, N_, P_, TN, TP = range(NVAR)


class HDAssembler:
    def __init__(self, state, physics_engine, adapter):
        self.physics_engine = physics_engine
        self.config = physics_engine.config
        self.q = constants.q
        self.hd_n = bool(self.config.hydrodynamic_electrons)
        self.hd_p = bool(self.config.hydrodynamic_holes)
        self.xi_n = float(physics_engine.ksn)
        self.xi_p = float(physics_engine.ksp)

        self.Nx = state.Nx
        self.Ny = state.Ny
        self.N = state.N_unk
        self._setup_edges(state)
        self._setup_low_field_mobility(adapter)
        self._setup_fixed_rows(state)

    # ------------------------------------------------------------------
    # Static topology
    # ------------------------------------------------------------------
    def _setup_edges(self, state):
        N, Nx = self.N, self.Nx
        kx = np.arange(N - 1)
        kx = kx[(kx % Nx) != (Nx - 1)]        # drop row-break pseudo edges
        ky = np.arange(N - Nx)

        self.n_x_edges = len(kx)
        self.kx, self.ky = kx, ky
        self.ei = np.concatenate([kx, ky])
        self.ej = np.concatenate([kx + 1, ky + Nx])
        self.h = np.concatenate([state.dx[kx], state.dy[ky]])
        self.cv_i = np.concatenate([state.cv_x[kx], state.cv_y[ky]])
        self.cv_j = np.concatenate([state.cv_x[kx + 1], state.cv_y[ky + Nx]])
        self.eps = np.concatenate([state.eps_x[kx], state.eps_y[ky]])

        self.frac = np.asarray(state.semi_fvm_fraction, dtype=float)
        self.C_net = np.asarray(state.C_net, dtype=float)

    def _setup_low_field_mobility(self, adapter):
        """Low-field edge mobilities, recovered from the mesher diffusivities (mu = D / VT)."""
        VT0 = constants.SimState.VT
        self.mu0_n = np.concatenate([adapter.Dn_x[self.kx], adapter.Dn_y[self.ky]]) / VT0
        self.mu0_p = np.concatenate([adapter.Dp_x[self.kx], adapter.Dp_y[self.ky]]) / VT0
        self.act_n = np.where(self.mu0_n > 0)[0]
        self.act_p = np.where(self.mu0_p > 0)[0]

    def _setup_fixed_rows(self, state):
        N = self.N
        ohmic = np.asarray(state.ohmic_nodes, dtype=int)
        schottky = np.asarray(state.schottky_contact_nodes, dtype=int)
        bnd = np.concatenate([ohmic, schottky])
        ox = np.asarray(state.oxide_idx, dtype=int)
        fixed = np.zeros((N, NVAR), dtype=bool)
        # Ohmic: psi, n, p, Tn, Tp all fixed.
        fixed[ohmic, :] = True
        # Schottky: psi and carrier temperatures fixed; n, p on semiconductor nodes stay
        # unknowns closed by the thermionic-emission terms added in evaluate().
        fixed[schottky, PSI] = True
        fixed[schottky, TN:] = True
        fixed[ox, N_:] = True
        if not self.hd_n:
            fixed[:, TN] = True
        if not self.hd_p:
            fixed[:, TP] = True
        self.fixed_mask = fixed.reshape(-1)
        self.oxide_idx = ox
        self.bnd_idx = bnd
        self.schottky_idx = np.asarray(getattr(state, 'schottky_nodes', ()), dtype=int)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def stamp_fixed_temperatures(self, state):
        """Enforce Tn = Tp = TL at contacts (ATLAS Eq. 3-212), in the insulator and
        for carriers whose temperature equation is not solved."""
        TL = constants.SimState.T
        for T, hd in ((state.Tn, self.hd_n), (state.Tp, self.hd_p)):
            if not hd:
                T[:] = TL
            else:
                T[self.bnd_idx] = TL
                T[self.oxide_idx] = TL

    def _edge_mobility(self, state, carrier):
        """Low-field mobility for hydrodynamic carriers (the temperature model is
        applied inside the flux); lagged field-dependent mobility otherwise."""
        hd = self.hd_n if carrier == 'n' else self.hd_p
        if hd:
            return self.mu0_n if carrier == 'n' else self.mu0_p
        VT = constants.SimState.VT
        if carrier == 'n':
            return np.concatenate([state.Dn_x[self.kx], state.Dn_y[self.ky]]) / VT
        return np.concatenate([state.Dp_x[self.kx], state.Dp_y[self.ky]]) / VT

    def _mobility_fn(self, carrier):
        engine = self.physics_engine
        return lambda mu0, T: engine.get_hd_mobility(mu0, T, carrier)

    def carrier_fluxes(self, state, carrier, wrt=()):
        """Edge fluxes (J, S, H) of one carrier on all edges (zero on inactive edges),
        plus complex-step derivatives w.r.t. the 6 local inputs listed in `wrt`
        (0 psi_i, 1 psi_j, 2 c_i, 3 c_j, 4 T_i, 5 T_j)."""
        act = self.act_n if carrier == 'n' else self.act_p
        c = state.n if carrier == 'n' else state.p
        T = state.Tn if carrier == 'n' else state.Tp
        hd = self.hd_n if carrier == 'n' else self.hd_p
        xi = self.xi_n if carrier == 'n' else self.xi_p
        mu = self._edge_mobility(state, carrier)[act]
        h = self.h[act]
        i, j = self.ei[act], self.ej[act]
        mob_fn = self._mobility_fn(carrier)

        def fn(psi_i, psi_j, c_i, c_j, T_i, T_j):
            return carrier_edge_fluxes(psi_i, psi_j, c_i, c_j, T_i, T_j, mu, h,
                                       carrier, xi, hd, mob_fn)

        inputs = [state.phi[i], state.phi[j], c[i], c[j], T[i], T[j]]
        values, derivs = complex_step_jacobian(fn, inputs, list(wrt))
        return act, values, derivs

    def nodal_field_and_currents(self, state, Jn_e, Jp_e):
        """Average edge quantities onto nodes: |E|, |Jn|, |Jp| (used by impact ionization)."""
        N, nx = self.N, self.n_x_edges
        E_e = -(state.phi[self.ej] - state.phi[self.ei]) / self.h

        def to_node(v):
            out_x = np.zeros(N); cnt_x = np.zeros(N)
            out_y = np.zeros(N); cnt_y = np.zeros(N)
            vx, vy = v[:nx], v[nx:]
            for ends in (self.ei, self.ej):
                np.add.at(out_x, ends[:nx], vx); np.add.at(cnt_x, ends[:nx], 1.0)
                np.add.at(out_y, ends[nx:], vy); np.add.at(cnt_y, ends[nx:], 1.0)
            return np.hypot(out_x / np.maximum(cnt_x, 1), out_y / np.maximum(cnt_y, 1))

        return to_node(E_e), to_node(Jn_e), to_node(Jp_e)

    # ------------------------------------------------------------------
    # Main evaluation
    # ------------------------------------------------------------------
    def evaluate(self, state, rows=(PSI, N_, P_, TN, TP), cols=None, jacobian=True):
        """
        Returns (F, J) for the full 5N system in natural variables.
        rows : equation types to assemble (others left zero)
        cols : variable types to differentiate w.r.t. (default: all)
        """
        q = self.q
        N = self.N
        cols = set(range(NVAR)) if cols is None else set(cols)
        rows = set(rows)
        F = np.zeros((N, NVAR))
        R_list, C_list, V_list = [], [], []

        def add(row_nodes, row_k, col_nodes, col_k, vals):
            if not jacobian or col_k not in cols:
                return
            R_list.append(NVAR * row_nodes + row_k)
            C_list.append(NVAR * col_nodes + col_k)
            V_list.append(vals)

        ei, ej, cv_i, cv_j = self.ei, self.ej, self.cv_i, self.cv_j

        # ---------------- Poisson ----------------
        if PSI in rows:
            a_i = self.eps / (self.h * cv_i)
            a_j = self.eps / (self.h * cv_j)
            dpsi = state.phi[ej] - state.phi[ei]
            np.add.at(F[:, PSI], ei, a_i * dpsi)
            np.add.at(F[:, PSI], ej, -a_j * dpsi)
            F[:, PSI] += q * ((state.p - state.n) * self.frac + self.C_net)
            add(ei, PSI, ei, PSI, -a_i); add(ei, PSI, ej, PSI, a_i)
            add(ej, PSI, ej, PSI, -a_j); add(ej, PSI, ei, PSI, a_j)
            nodes = np.arange(N)
            add(nodes, PSI, nodes, N_, -q * self.frac)
            add(nodes, PSI, nodes, P_, q * self.frac)

        # ---------------- Edge fluxes ----------------
        need = {'n': (N_ in rows) or (TN in rows), 'p': (P_ in rows) or (TP in rows)}
        need_any = need['n'] or need['p']
        fluxes = {}
        for carrier, ck, tk, eq_c, eq_t, sgn in (('n', N_, TN, N_, TN, -1.0),
                                                 ('p', P_, TP, P_, TP, +1.0)):
            if not need[carrier]:
                # Other carrier's current is only needed for impact ionization
                if need_any and self.config.linear_impact_ionization:
                    act, (J, S, H), _ = self.carrier_fluxes(state, carrier, ())
                    fluxes[carrier] = (act, J, S, H)
                continue
            wrt = []
            if jacobian:
                if PSI in cols: wrt += [0, 1]
                if ck in cols: wrt += [2, 3]
                if tk in cols: wrt += [4, 5]
            act, (J, S, H), derivs = self.carrier_fluxes(state, carrier, wrt)
            fluxes[carrier] = (act, J, S, H)
            i, j = ei[act], ej[act]
            ci, cj = cv_i[act], cv_j[act]
            col_of = {0: (i, PSI), 1: (j, PSI), 2: (i, ck), 3: (j, ck), 4: (i, tk), 5: (j, tk)}

            # continuity: electrons F = -div Jn ; holes F = +div Jp
            if eq_c in rows:
                np.add.at(F[:, eq_c], i, sgn * J / ci)
                np.add.at(F[:, eq_c], j, -sgn * J / cj)
                for w, (dJ, dS, dH) in zip(wrt, derivs):
                    cn, ck_ = col_of[w]
                    add(i, eq_c, cn, ck_, sgn * dJ / ci)
                    add(j, eq_c, cn, ck_, -sgn * dJ / cj)

            # energy balance: div S - J.E
            hd = self.hd_n if carrier == 'n' else self.hd_p
            if eq_t in rows and hd:
                np.add.at(F[:, eq_t], i, S / ci - 0.5 * H / ci)
                np.add.at(F[:, eq_t], j, -S / cj - 0.5 * H / cj)
                for w, (dJ, dS, dH) in zip(wrt, derivs):
                    cn, ck_ = col_of[w]
                    add(i, eq_t, cn, ck_, dS / ci - 0.5 * dH / ci)
                    add(j, eq_t, cn, ck_, -dS / cj - 0.5 * dH / cj)

        # ---------------- Node-local generation / recombination ----------------
        nodes = np.arange(N)
        engine = self.physics_engine
        n, p = state.n, state.p
        if need_any:
            rec = engine.get_hd_recombination(n, p, state.nie, state.tau_n, state.tau_p)
            R_tot = rec['R_srh'] + rec['R_aug_n'] + rec['R_aug_p']
            dR_dn = rec['dRsrh_dn'] + rec['dRaugn_dn'] + rec['dRaugp_dn']
            dR_dp = rec['dRsrh_dp'] + rec['dRaugn_dp'] + rec['dRaugp_dp']

            if self.config.linear_impact_ionization:
                Jn_e = np.zeros(len(ei)); Jp_e = np.zeros(len(ei))
                Jn_e[fluxes['n'][0]] = fluxes['n'][1]
                Jp_e[fluxes['p'][0]] = fluxes['p'][1]
                E_mag, Jn_mag, Jp_mag = self.nodal_field_and_currents(state, Jn_e, Jp_e)
                G_n, G_p = engine.get_hd_impact_ionization(state.Tn, state.Tp, Jn_mag, Jp_mag, E_mag)
                G_n[self.oxide_idx] = 0.0; G_p[self.oxide_idx] = 0.0
            else:
                G_n = np.zeros(N); G_p = np.zeros(N)
            self.last_generation = (G_n, G_p)
            G_tot = G_n + G_p

            for eq in (N_, P_):
                if eq in rows:
                    F[:, eq] += q * (R_tot - G_tot)
                    add(nodes, eq, nodes, N_, q * dR_dn)
                    add(nodes, eq, nodes, P_, q * dR_dp)
        else:
            G_n = G_p = np.zeros(N)

        # ---------------- Schottky thermionic emission (Robin terms) ----------------
        # Same form as the drift-diffusion engines: F_n += q s_n (n - n_eq),
        # F_p += q s_p (p - p_eq) on the semiconductor nodes of Schottky contacts.
        if self.schottky_idx.size:
            s_idx = self.schottky_idx
            for eq, c, s_rate, c_eq in ((N_, n, state.schottky_s_n, state.schottky_n_bnd),
                                        (P_, p, state.schottky_s_p, state.schottky_p_bnd)):
                if eq in rows:
                    F[s_idx, eq] += q * s_rate * (c[s_idx] - c_eq)
                    add(s_idx, eq, s_idx, eq, q * s_rate)

        # ---------------- Energy loss rates W_n, W_p ----------------
        for carrier, eq_t, hd, G_c, aug_key in (('n', TN, self.hd_n, G_n, 'R_aug_n'),
                                                ('p', TP, self.hd_p, G_p, 'R_aug_p')):
            if not (hd and eq_t in rows):
                continue
            Tc_col = TN if carrier == 'n' else TP

            def W_fn(n_, p_, T_, carrier=carrier, G_c=G_c, aug_key=aug_key):
                r = engine.get_hd_recombination(n_, p_, state.nie, state.tau_n, state.tau_p)
                c_ = n_ if carrier == 'n' else p_
                return (engine.get_energy_loss_rate(c_, T_, r['R_srh'], G_c, r[aug_key], carrier),)

            T_c = state.Tn if carrier == 'n' else state.Tp
            wrt = [k for k, col in enumerate((N_, P_, Tc_col)) if jacobian and col in cols]
            (W,), dW = complex_step_jacobian(W_fn, [n, p, T_c], wrt)
            F[:, eq_t] += W
            for k, (dWk,) in zip(wrt, dW):
                add(nodes, eq_t, nodes, (N_, P_, Tc_col)[k], dWk)

        F = F.reshape(-1)
        F[self.fixed_mask] = 0.0
        if not jacobian:
            return F, None
        Rr = np.concatenate(R_list) if R_list else np.zeros(0, dtype=int)
        Cc = np.concatenate(C_list) if C_list else np.zeros(0, dtype=int)
        Vv = np.concatenate(V_list) if V_list else np.zeros(0)
        J = coo_matrix((Vv, (Rr, Cc)), shape=(NVAR * N, NVAR * N)).tocsr()
        return F, J

    # ------------------------------------------------------------------
    # Post-processing
    # ------------------------------------------------------------------
    def edge_currents(self, state):
        """
        Hydrodynamic current densities on the grid edges, shaped like
        PostProcessor.calculate_currents: x-edges (Ny, Nx-1), y-edges (Ny-1, Nx).
        Also returns the energy fluxes.
        """
        Ny, Nx, nx = self.Ny, self.Nx, self.n_x_edges
        out = {}
        for carrier in ('n', 'p'):
            act, (J, S, H), _ = self.carrier_fluxes(state, carrier, ())
            Je = np.zeros(len(self.ei)); Se = np.zeros(len(self.ei))
            Je[act] = J; Se[act] = S
            out['J' + carrier + '_x'] = Je[:nx].reshape(Ny, Nx - 1)
            out['J' + carrier + '_y'] = Je[nx:].reshape(Ny - 1, Nx) if Ny > 1 else np.zeros((1, Nx))
            out['S' + carrier + '_x'] = Se[:nx].reshape(Ny, Nx - 1)
            out['S' + carrier + '_y'] = Se[nx:].reshape(Ny - 1, Nx) if Ny > 1 else np.zeros((1, Nx))
        out['J_tot_x'] = out['Jn_x'] + out['Jp_x']
        out['J_tot_y'] = out['Jn_y'] + out['Jp_y']
        return out
