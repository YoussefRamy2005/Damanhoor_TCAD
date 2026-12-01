"""
Gummel-type (nonlinear block relaxation) solver for the hydrodynamic /
energy balance model (ATLAS METHOD GUMMEL / BLOCK with HCTE).

Two decoupling strategies are available:

  'MEINERZHAGEN' (default)
        Meinerzhagen, Bach, Bork & Engl, "A New Highly Efficient Nonlinear
        Relaxation Scheme for Hydrodynamic MOS Simulations", NUPAD IV (1992).
        Each relaxation cycle solves
            1) Poisson's equation (nonlinear, quasi-Fermi levels frozen)
            2) electron continuity + electron energy balance SIMULTANEOUSLY
            3) hole continuity + hole energy balance SIMULTANEOUSLY
        Solving the continuity and energy equations of a carrier together
        resolves the strong CE-ETE coupling introduced by mu(T) and the
        thermal-diffusion terms, which is what makes the classical fully
        decoupled scheme converge in hundreds of cycles.

  'DECOUPLED'
        Classical fully decoupled Gummel extension (Fukuma & Uebbing 1984,
        Forghieri et al. 1988): Poisson -> n -> p -> Tn -> Tp, each solved
        separately. Kept for comparison / robustness studies.

Every block is solved with a few Newton steps on the corresponding sub-block of
the exact hydrodynamic Jacobian assembled by HDAssembler, so a converged Gummel
solution is identical to the fully coupled Newton solution.
"""
import numpy as np
import scipy.sparse as sp

from Physics import constants
from Physics.state_dependent_models import StateDependentModels
from solver.Engines.Hydrodynamic.HD_Assembler import HDAssembler, NVAR, PSI, N_, P_, TN, TP
from solver.Engines.Hydrodynamic.HD_Common import (
    scaled_solve, clip_temperature_step, fmt_log, print_header, snapshot, restore, CARRIER_FLOOR
)


class HDGummelOrchestrator:
    def __init__(self, device_state, physics_engine, solving_variable, adapter,
                 decoupling='MEINERZHAGEN', assembler=None):
        self.iterations_lim_reached = False
        self.state = device_state
        self.physics_engine = physics_engine
        self.config = physics_engine.config
        self.solving_variable = solving_variable.upper()
        self.adapter = adapter
        self.decoupling = decoupling.upper()
        self.assembler = assembler or HDAssembler(device_state, physics_engine, adapter)
        self.state_dependent_physics = StateDependentModels(self.state, self.config, adapter)
        self.assembler.stamp_fixed_temperatures(self.state)

        asm = self.assembler
        N = self.state.N_unk
        fixed = asm.fixed_mask.reshape(N, NVAR)
        # Free (solved) global indices for every variable type
        self.free = {k: NVAR * np.where(~fixed[:, k])[0] + k for k in range(NVAR)}

    # ------------------------------------------------------------------
    def _blocks(self):
        hd_n, hd_p = self.assembler.hd_n, self.assembler.hd_p
        if self.decoupling == 'MEINERZHAGEN':
            return [(N_, TN) if hd_n else (N_,), (P_, TP) if hd_p else (P_,)]
        if self.decoupling == 'DECOUPLED':
            blocks = [(N_,), (P_,)]
            if hd_n: blocks.append((TN,))
            if hd_p: blocks.append((TP,))
            return blocks
        raise ValueError(f"Unknown Gummel decoupling '{self.decoupling}'")

    # ------------------------------------------------------------------
    def _poisson_step(self, max_iter, tol):
        """Nonlinear Poisson with frozen quasi-Fermi levels: n ~ exp(psi/VT), p ~ exp(-psi/VT)."""
        state, asm = self.state, self.assembler
        VT = constants.SimState.VT
        idx = self.free[PSI]
        nodes = idx // NVAR
        err = np.inf
        for _ in range(max_iter):
            F, J = asm.evaluate(state, rows=(PSI,), cols=(PSI, N_, P_))
            Jrows = J[idx]
            # chain rule of the quasi-Fermi transform restricted to psi:
            # dF/dpsi += dF/dn * n/VT - dF/dp * p/VT  (dF/dn, dF/dp are node-diagonal)
            qf_diag = (Jrows[:, NVAR * nodes + N_].diagonal() * state.n[nodes] / VT
                       - Jrows[:, NVAR * nodes + P_].diagonal() * state.p[nodes] / VT)
            Jpp = Jrows[:, idx] + sp.diags(qf_diag)
            d = scaled_solve(Jpp, -F[idx])
            d = np.clip(d, -5 * VT, 5 * VT)
            err = np.max(np.abs(d)) if d.size else 0.0
            state.phi[nodes] += d
            state.n[nodes] = np.maximum(state.n[nodes] * np.exp(d / VT), CARRIER_FLOOR)
            state.p[nodes] = np.maximum(state.p[nodes] * np.exp(-d / VT), CARRIER_FLOOR)
            if err < tol:
                break
        return err

    def _carrier_block(self, block, max_iter, tol):
        """Newton iterations on one carrier block (continuity and/or energy) with psi fixed."""
        state, asm = self.state, self.assembler
        idx = np.concatenate([self.free[k] for k in block])
        if idx.size == 0:
            return 0.0
        cols = set(block)
        err = np.inf
        for _ in range(max_iter):
            self.state_dependent_physics.update_all_state_dependent_models(state.phi, state.n, state.p)
            F, J = asm.evaluate(state, rows=block, cols=cols)
            d = scaled_solve(J[idx][:, idx], -F[idx])
            if not np.all(np.isfinite(d)):
                raise FloatingPointError("non-finite update in hydrodynamic Gummel block")
            err = 0.0
            offset = 0
            for k in block:
                nk = self.free[k].size
                dk = d[offset:offset + nk]
                nodes = self.free[k] // NVAR
                offset += nk
                if k in (N_, P_):
                    arr = state.n if k == N_ else state.p
                    old = arr[nodes].copy()
                    arr[nodes] = np.maximum(old + dk, CARRIER_FLOOR)
                    if np.any(old + dk <= 0):
                        # keep positivity: fall back to a multiplicative update where needed
                        neg = old + dk <= 0
                        arr[nodes[neg]] = old[neg] * 0.1
                    err = max(err, np.max(np.abs(arr[nodes] - old) / np.maximum(old, 4.5e13)))
                else:
                    arr = state.Tn if k == TN else state.Tp
                    old = arr[nodes].copy()
                    arr[nodes] = clip_temperature_step(old, dk)
                    err = max(err, np.max(np.abs(arr[nodes] - old) / old))
            if err < tol:
                break
        return err

    # ------------------------------------------------------------------
    def solve_gummel_loop(self, max_iter=200, tol_phi=1e-5, tol_n=1e-4, tol_p=1e-4, tol_T=1e-4,
                          poisson_iter=7, block_iter=10, verbose=True):
        state = self.state
        tols = (tol_phi, tol_n, tol_p, tol_T, tol_T)
        if verbose:
            print_header(f"Hydrodynamic GUMMEL ({self.decoupling}) "
                         f"blocks: psi | " + " | ".join(
                             ",".join(['psi', 'n', 'p', 'Tn', 'Tp'][k] for k in b) for b in self._blocks()), tols)
        start = snapshot(state)
        converged = False
        try:
            for it in range(1, max_iter + 1):
                prev = snapshot(state)
                self._poisson_step(poisson_iter, tol_phi)
                for block in self._blocks():
                    self._carrier_block(block, block_iter, min(tol_n, tol_T) * 0.1)

                errs = {
                    'psi': np.max(np.abs(state.phi - prev[0])),
                    'n': np.max(np.abs(state.n - prev[1]) / np.maximum(prev[1], 4.5e13)),
                    'p': np.max(np.abs(state.p - prev[2]) / np.maximum(prev[2], 4.5e13)),
                    'Tn': np.max(np.abs(state.Tn - prev[3]) / prev[3]),
                    'Tp': np.max(np.abs(state.Tp - prev[4]) / prev[4]),
                }
                if verbose:
                    print(f"{it:4d}       G  " + " ".join(
                        fmt_log(errs[k], t) for k, t in zip(('psi', 'n', 'p', 'Tn', 'Tp'), tols)))
                if (errs['psi'] < tol_phi and errs['n'] < tol_n and errs['p'] < tol_p
                        and errs['Tn'] < tol_T and errs['Tp'] < tol_T):
                    converged = True
                    if verbose:
                        print("-" * 62)
                    break
        except (FloatingPointError, RuntimeError) as e:
            print(f"HD Gummel failed: {e}")

        if not converged:
            self.iterations_lim_reached = True
            self.unconverged_state = snapshot(state)
            restore(state, start)

        self.state_dependent_physics.update_all_state_dependent_models(state.phi, state.n, state.p)
        state.hd_assembler = self.assembler
        return converged
