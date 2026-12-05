import math
import warnings

import numpy as np
from scipy.sparse import bmat, diags
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from Solver_FVM.Engines.Gummel.Continuity_Engine import DEFAULT_CARRIER_TOLERANCE
from Solver_FVM.Engines.Gummel.Poisson_Engine import DEFAULT_CHARGE_TOLERANCE
from Solver_FVM.Engines.Newton.Continuity_Newton import ContinuityNewton
from Solver_FVM.Engines.Newton.Poisson_Newton import PoissonNewton
from Solver_FVM.Solver_Log import SolverLog


class NewtonOrchestrator:
    """Solve Poisson and both carrier balances in one sparse correction."""

    def __init__(self, gummel_solver, solving_variable="QUASI_FERMI"):
        self.transport_solver = gummel_solver
        self.physics_engine = gummel_solver.physics_engine
        self.thermal_voltage = gummel_solver.thermal_voltage

        # Choose the variables used for the carrier corrections while retaining physical densities
        # in the state.
        self.solving_variable = solving_variable.upper()

        if self.solving_variable not in ("LINEAR", "LOGARITHMIC", "QUASI_FERMI", "SLOTBOOM"):
            raise ValueError(f"Unknown Newton solving variable '{solving_variable}'.")

        # Use the same assembled Poisson matrix and mesh as the Gummel engine.
        self.poisson_engine = PoissonNewton(gummel_solver.state, gummel_solver.poisson_engine)
        self.electron_engine = ContinuityNewton("electron", self.thermal_voltage, gummel_solver.transport.endpoints)
        self.hole_engine = ContinuityNewton("hole", self.thermal_voltage, gummel_solver.transport.endpoints)

    def solve_newton_loop(self, state, max_iterations=25, potential_tolerance=1e-10,
                          carrier_tolerance=DEFAULT_CARRIER_TOLERANCE, charge_tolerance=DEFAULT_CHARGE_TOLERANCE,
                          verbose=False):
        """Converge a trial bias without replacing the input state on failure."""

        # Check the requested convergence tolerances before preparing a trial copy.
        tolerances = (potential_tolerance, carrier_tolerance, charge_tolerance)

        if max_iterations < 1 or not all(math.isfinite(value) and value > 0 for value in tolerances):
            raise ValueError("Newton requires a positive iteration limit and finite, positive tolerances.")

        # Boundary values have already been stamped by BoundaryManager.
        # Free potential rows include dielectric nodes. Free carrier rows do not.
        working_state = state.copy_solution()
        free_potential, free_electrons, free_holes = self._free_rows(state)
        free = np.concatenate((free_potential, free_electrons, free_holes))
        semiconductor = state.semiconductor_area > 0

        # The transformed carrier variables require positive semiconductor densities.
        if np.any(state.n[semiconductor] <= 0) or np.any(state.p[semiconductor] <= 0):
            raise ValueError("Initialize positive semiconductor densities before using Newton.")

        log = SolverLog("prev / Newton", potential_tolerance, carrier_tolerance, charge_tolerance) if verbose else None

        for iteration in range(1, max_iterations + 1):

            # Form the coupled system and solve only for variables without a Dirichlet target.
            residual, scale, jacobian = self._evaluate(working_state, linearize=True)
            correction = np.zeros(3 * state.num_nodes)

            if np.any(free):
                correction[free] = self._solve_correction(jacobian, residual, scale, free)

            # Convert the Newton correction to a voltage change and relative carrier changes for the
            # convergence check.
            potential_step, log_step_n, log_step_p = self._physical_updates(correction)
            potential_error = np.max(np.abs(potential_step), initial=0.0)
            # Below one carrier per cm^3, use the absolute density update.
            electron_error = np.max(np.abs(log_step_n[free_electrons])
                                    * np.minimum(working_state.n[free_electrons], 1.0), initial=0.0)
            hole_error = np.max(np.abs(log_step_p[free_holes])
                                * np.minimum(working_state.p[free_holes], 1.0), initial=0.0)

            # Read the Poisson and carrier residuals in equation order and check the free rows only.
            poisson = residual[:state.num_nodes]
            scaled_electrons, scaled_holes = np.split(np.abs(residual) / scale, 3)[1:]
            charge_error = np.max(np.abs(poisson[free_potential]), initial=0.0)
            electron_residual = np.max(scaled_electrons[free_electrons], initial=0.0)
            hole_residual = np.max(scaled_holes[free_holes], initial=0.0)

            if log:
                log.row(iteration, "N", potential=potential_error, electron=electron_error, hole=hole_error,
                        charge=charge_error, electron_rhs=electron_residual, hole_rhs=hole_residual)

            # Check the equations and the remaining correction before committing the solution.
            if (potential_error <= potential_tolerance and max(electron_error, hole_error) <= carrier_tolerance
                    and charge_error <= charge_tolerance
                    and max(electron_residual, hole_residual) <= carrier_tolerance):
                state.potential[:] = working_state.potential
                state.n[:] = working_state.n
                state.p[:] = working_state.p
                return {"iterations": iteration, "charge_residual": charge_error,
                        "electron_residual": electron_residual, "hole_residual": hole_residual}

            # Cap the entire Newton direction, then backtrack if the trial residual increases.
            log_error = max(np.max(np.abs(log_step_n), initial=0.0), np.max(np.abs(log_step_p), initial=0.0))
            step_size = 1.0 / max(1.0, potential_error / (5.0 * self.thermal_voltage), log_error / 5.0)
            working_state = self._take_step(
                working_state, correction, free, residual, scale, step_size
            )

        raise RuntimeError(f"Newton iteration did not converge after {max_iterations} iterations.")

    def _evaluate(self, state, linearize=False):
        # Transport coefficients follow the current potential when mobility is field-dependent.
        if linearize and self.physics_engine.config.field_dependent_mobility:
            dn, dp, dn_slope, dp_slope = self.transport_solver.transport.calculate(
                self.physics_engine, state.potential, linearize=True
            )
        else:
            dn, dp = self.transport_solver.get_transport_coefficients(state.potential)
            dn_slope, dp_slope = None, None

        # The same recombination rate removes an electron-hole pair from both balances.
        source, source_n, source_p = self.physics_engine.get_newton_recombination(state)

        impact_partials = None
        if self.transport_solver.impact is not None:
            generation, impact_partials = self.transport_solver.impact.evaluate(
                state, dn, dp, dn_slope, dp_slope, linearize=linearize
            )
            source -= generation

        # Evaluate Poisson and both continuity equations at the same trial state.
        poisson, poisson_scale = self.poisson_engine.compute_equation(state)
        electrons, electron_scale, electron_phi, electron_n = self.electron_engine.compute_equation(
            state, dn, dn_slope, source, linearize
        )
        holes, hole_scale, hole_phi, hole_p = self.hole_engine.compute_equation(
            state, dp, dp_slope, source, linearize
        )

        # Stack the three residuals and their row scales to match the block matrix.
        residual = np.concatenate((poisson, electrons, holes))
        row_scale = np.maximum(np.concatenate((poisson_scale, electron_scale, hole_scale)), np.finfo(float).tiny)

        if not linearize:
            return residual, row_scale, None

        # Each block initially differentiates with respect to phi, n or p.
        source_dn = diags(source_n, format="csr")
        source_dp = diags(source_p, format="csr")

        # Place the pair-loss derivatives in both continuity rows because recombination removes one
        # electron and one hole.
        blocks = [
            self.poisson_engine.get_partials(),
            (electron_phi, electron_n + source_dn, source_dp),
            (hole_phi, source_dn, hole_p + source_dp)
        ]
        if impact_partials is not None:
            # Generation enters both balances with the same minus sign.
            for row in (1, 2):
                blocks[row] = tuple(block - partial for block, partial in zip(blocks[row], impact_partials))

        return residual, row_scale, self._apply_chain_rule(state, blocks)

    def _apply_chain_rule(self, state, blocks):

        # Apply the chain rule to each equation's carrier columns for the selected variables.
        if self.solving_variable in ("LINEAR", "LOGARITHMIC"):
            # Density increments in LINEAR are scaled by the current density.
            # LOGARITHMIC has the same local derivative through the exponential.
            return bmat([(phi, dn.multiply(state.n), dp.multiply(state.p)) for phi, dn, dp in blocks], format="csr")

        # n = ni*exp((phi - phi_n)/VT), p = ni*exp((phi_p - phi)/VT).
        # A potential correction therefore affects both density terms as well.
        n_scale = state.n / self.thermal_voltage
        p_scale = state.p / self.thermal_voltage
        transformed = []

        for phi, dn, dp in blocks:
            electron = dn.multiply(n_scale)
            hole = dp.multiply(p_scale)

            if self.solving_variable == "QUASI_FERMI":
                transformed.append((phi + electron - hole, -electron, hole))
            else:
                # For Slotboom, the carrier increments are relative changes in
                # u and v. Holding u and v fixed gives the same phi derivative.
                transformed.append((phi + electron - hole, dn.multiply(state.n), dp.multiply(state.p)))

        return bmat(transformed, format="csr")

    def _physical_updates(self, correction):

        # Separate the three parts of the increment before applying the carrier transformation.
        potential, electron, hole = np.split(correction, 3)

        if self.solving_variable == "QUASI_FERMI":
            electron = (potential - electron) / self.thermal_voltage
            hole = (hole - potential) / self.thermal_voltage
        elif self.solving_variable == "SLOTBOOM":
            electron = electron + potential / self.thermal_voltage
            hole = hole - potential / self.thermal_voltage

        return potential, electron, hole

    @staticmethod
    def _free_rows(state):

        # Exclude prescribed potentials, fixed ohmic densities and dielectric carrier rows from the
        # coupled solve.
        free_potential = np.ones(state.num_nodes, dtype=bool)
        free_potential[list(state.potential_bc)] = False
        free_electrons = state.semiconductor_area > 0
        free_holes = free_electrons.copy()
        free_electrons[list(state.n_bc)] = False
        free_holes[list(state.p_bc)] = False
        return free_potential, free_electrons, free_holes

    @staticmethod
    def _solve_correction(jacobian, residual, scale, free):

        # Solve the row-scaled sparse system over the free unknowns only.
        matrix = jacobian[free, :][:, free].multiply(1.0 / scale[free, np.newaxis]).tocsr()

        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)

            try:
                correction = spsolve(matrix, -residual[free] / scale[free])
            except MatrixRankWarning as error:
                raise RuntimeError("The coupled Newton system is singular.") from error

        if not np.all(np.isfinite(correction)):
            raise FloatingPointError("The coupled Newton correction is not finite.")

        return correction

    def _take_step(self, state, correction, free, residual, scale, step_size):
        # Hold the row scales fixed during line search so trial norms are comparable.
        scaled_residual = residual[free] / scale[free]
        old_norm = np.linalg.norm(scaled_residual)

        # Retry with a shorter step if the trial is invalid or does not reduce the residual norm.
        for _ in range(16):
            trial = self._apply_correction(state, correction, step_size)

            if trial is not None:
                trial_residual, _, _ = self._evaluate(trial)
                trial_norm = np.linalg.norm(trial_residual[free] / scale[free])

                if np.isfinite(trial_norm) and trial_norm < old_norm:
                    return trial

            step_size *= 0.5

        raise RuntimeError("Newton line search could not reduce the coupled residual.")

    def _apply_correction(self, state, correction, step_size):
        potential, electron, hole = np.split(step_size * correction, 3)

        if self.solving_variable in ("LINEAR", "SLOTBOOM"):
            factor_n, factor_p = 1 + electron, 1 + hole

            # Reject additive density or Slotboom updates that would produce nonpositive carriers.
            if np.any(factor_n <= 0) or np.any(factor_p <= 0):
                return None

            if self.solving_variable == "SLOTBOOM":
                # u and v change additively. The Boltzmann factors follow
                # the new potential exactly, even for a damped trial.
                factor_n *= np.exp(potential / self.thermal_voltage)
                factor_p *= np.exp(-potential / self.thermal_voltage)
        else:
            _, log_n, log_p = self._physical_updates(step_size * correction)
            factor_n, factor_p = np.exp(log_n), np.exp(log_p)

        # Apply the accepted form of the correction to a temporary state for residual evaluation.
        trial = state.copy_solution()
        trial.potential += potential
        trial.n *= factor_n
        trial.p *= factor_p
        return trial
