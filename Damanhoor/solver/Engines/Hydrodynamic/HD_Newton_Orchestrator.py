"""
Fully coupled Newton solver for the hydrodynamic / energy balance model
(ATLAS METHOD NEWTON with HCTE): psi, n, p, Tn, Tp are solved simultaneously.
"""
import numpy as np

from Physics import constants
from Physics.state_dependent_models import StateDependentModels
from solver.Engines.Hydrodynamic.HD_Assembler import HDAssembler, NVAR
from solver.Engines.Hydrodynamic.HD_Common import (
    variable_transform, apply_fixed_rows, scaled_solve, row_scaling, damped_newton_update,
    fmt_log, print_header, snapshot, restore
)


class HDNewtonOrchestrator:
    def __init__(self, device_state, physics_engine, solving_variable, adapter, assembler=None):
        self.iterations_lim_reached = False
        self.state = device_state
        self.physics_engine = physics_engine
        self.solving_variable = solving_variable.upper()
        self.adapter = adapter
        self.assembler = assembler or HDAssembler(device_state, physics_engine, adapter)
        self.state_dependent_physics = StateDependentModels(self.state, physics_engine.config, adapter)
        self.assembler.stamp_fixed_temperatures(self.state)

    def solve_newton_loop(self, max_iter=30, tol_phi=1e-5, tol_n_var=1e-5, tol_p_var=1e-5, tol_T=1e-5,
                          verbose=True):
        state, asm = self.state, self.assembler
        tols = (tol_phi, tol_n_var, tol_p_var, tol_T, tol_T)
        if verbose:
            print_header("Hydrodynamic NEWTON (psi, n, p, Tn, Tp fully coupled)", tols)
        start = snapshot(state)
        converged = False

        for it in range(1, max_iter + 1):
            # Lagged field-dependent mobility of non-hydrodynamic carriers
            self.state_dependent_physics.update_all_state_dependent_models(state.phi, state.n, state.p)

            F, J = asm.evaluate(state)
            M = variable_transform(state, self.solving_variable)
            Jv, Fv = apply_fixed_rows(J @ M, F, asm.fixed_mask)

            scale = row_scaling(Jv)
            try:
                with np.errstate(all='ignore'):
                    dx = scaled_solve(Jv, -Fv, scale)
            except RuntimeError as e:
                print(f"HD Newton failed: Jacobian factorization error: {e}")
                break
            if not np.all(np.isfinite(dx)):
                print("HD Newton failed: non-finite update")
                break

            try:
                with np.errstate(all='ignore'):
                    errs, lam = damped_newton_update(state, asm, dx, self.solving_variable, Fv, scale)
            except FloatingPointError as e:
                print(f"HD Newton failed: {e}")
                break
            if verbose:
                damp = "" if lam == 1.0 else f"   (damping {lam:.3g})"
                print(f"{it:4d}       N  " + " ".join(
                    fmt_log(errs[k], t) for k, t in zip(('psi', 'n', 'p', 'Tn', 'Tp'), tols)) + damp)

            if (errs['psi'] < tol_phi and errs['n'] < tol_n_var and errs['p'] < tol_p_var
                    and errs['Tn'] < tol_T and errs['Tp'] < tol_T):
                converged = True
                if verbose:
                    print("-" * 62)
                break

        if not converged:
            self.iterations_lim_reached = True
            restore(state, start)

        self.state_dependent_physics.update_all_state_dependent_models(state.phi, state.n, state.p)
        state.hd_assembler = asm
        return converged
