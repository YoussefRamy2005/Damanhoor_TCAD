import math

import numpy as np

from Solver_FVM.Engines.Gummel.Continuity_Engine import DEFAULT_CARRIER_TOLERANCE, ContinuityEngine
from Solver_FVM.Engines.Gummel.Poisson_Engine import DEFAULT_CHARGE_TOLERANCE, PoissonEngine
from Solver_FVM.Engines.Transport_Assembly import EdgeTransport
from Solver_FVM.Engines.Impact_Ionization import ImpactIonization
from Solver_FVM.Solver_Log import SolverLog


class GummelOrchestrator:
    """Couple the Poisson and continuity engines on a fixed FVM mesh."""

    def __init__(self, state, electron_diffusivity=None, hole_diffusivity=None, temperature=300.0, *, physics_engine=None):
        self.state = state
        self.physics_engine = physics_engine

        # The material model gives one low-field diffusivity for each triangle.
        # A fixed diffusivity remains available for the original reference case.
        if physics_engine is not None:
            if electron_diffusivity is not None or hole_diffusivity is not None:
                raise ValueError("Set the diffusivity overrides through PhysicsConfig when using a physics engine.")

            temperature = physics_engine.temperature
            electron_diffusivity, hole_diffusivity = physics_engine.get_element_diffusivities(state.mesher)

        # Prepare the matrices and coefficients that depend only on the mesh.
        self.poisson_engine = PoissonEngine(state.mesher, temperature)
        self.thermal_voltage = self.poisson_engine.thermal_voltage

        # Cache the edge geometry and low-field SG coefficients for reuse at every bias.
        self.transport = EdgeTransport(state.mesher, electron_diffusivity, hole_diffusivity)
        self.impact = None
        if physics_engine is not None and physics_engine.config.linear_impact_ionization:
            self.impact = ImpactIonization(state.mesher, self.transport, self.thermal_voltage)

        self.continuity_engine = ContinuityEngine(physics_engine, self.transport.endpoints, self.impact)
        self.electron_coefficients, self.hole_coefficients = self.transport.calculate()[:2]

    def get_transport_coefficients(self, potential):
        # Only the high-field model needs to refresh the SG coefficients during a solve.
        if self.physics_engine is not None and self.physics_engine.config.field_dependent_mobility:
            return self.transport.calculate(self.physics_engine, potential)[:2]

        return self.electron_coefficients, self.hole_coefficients

    def solve_gummel_loop(self, max_iterations=100, potential_tolerance=1e-10, carrier_tolerance=DEFAULT_CARRIER_TOLERANCE,
                          charge_tolerance=DEFAULT_CHARGE_TOLERANCE, verbose=False, *, prepare_newton=False):
        """Solve the current bias point or prepare a bounded Newton starting point."""

        if max_iterations < 1:
            raise ValueError("The Gummel loop requires at least one iteration.")

        for tolerance in (potential_tolerance, carrier_tolerance, charge_tolerance):
            if not math.isfinite(tolerance) or tolerance <= 0.0:
                raise ValueError("Gummel tolerances must be finite and positive.")

        # The potential needs a reference, and active carrier equations need reservoirs.
        if not self.state.potential_bc:
            raise ValueError("Initialize the prescribed potentials before solving a bias point.")

        semiconductor_nodes = self.state.semiconductor_area > 0

        if np.any(semiconductor_nodes) and not (self.state.n_bc or self.state.schottky_n):
            raise ValueError("Initialize a carrier contact in each semiconductor component.")

        # Keep the input bias point available until all three equations converge.
        working_state = self.state.copy_solution()

        # Check the semiconductor seed before applying a Boltzmann response.
        if np.any(working_state.n[semiconductor_nodes] <= 0.0) or np.any(working_state.p[semiconductor_nodes] <= 0.0):
            raise ValueError("Initialize positive semiconductor densities from equilibrium or a converged bias point.")

        # Track the free Poisson rows separately from rows that enforce contact voltages.
        free_potential = np.ones(working_state.num_nodes, dtype=bool)
        free_potential[list(working_state.potential_bc)] = False
        log = SolverLog("prev / Gummel", potential_tolerance, carrier_tolerance, charge_tolerance) if verbose else None

        for iteration in range(1, max_iterations + 1):

            # Save the fields at the start of this outer iteration to measure the combined update.
            previous_potential = working_state.potential.copy()
            previous_n = working_state.n.copy()
            previous_p = working_state.p.copy()

            # First update potential and the carrier response at fixed quasi-Fermi levels.
            self.poisson_engine.solve_gummel_step(working_state, charge_tolerance=charge_tolerance,
                                                 log=log, iteration=iteration)

            # Then solve both particle balances at the new potential.
            electron_coefficients, hole_coefficients = self.get_transport_coefficients(working_state.potential)
            # Freeze one pair-generation source for both carrier solves in this iteration.
            generation = None
            if self.impact is not None:
                generation, _ = self.impact.evaluate(working_state, electron_coefficients, hole_coefficients)

            working_state.n = self.continuity_engine.solve_electrons(
                working_state, electron_coefficients, self.thermal_voltage, generation
            )

            # Use the freshly solved electron density in the hole balance.
            working_state.p = self.continuity_engine.solve_holes(
                working_state, hole_coefficients, self.thermal_voltage, generation
            )

            if np.any(working_state.n[semiconductor_nodes] <= 0.0) or np.any(working_state.p[semiconductor_nodes] <= 0.0):
                raise FloatingPointError("The Gummel step produced non-positive semiconductor densities.")

            # Measure changes across the complete decoupled iteration.
            potential_error = np.max(np.abs(working_state.potential - previous_potential))

            # Scale carrier updates using the local density, with a floor at one per cubic
            # centimetre.
            n_scale = np.maximum(np.maximum(working_state.n, previous_n), 1.0)
            p_scale = np.maximum(np.maximum(working_state.p, previous_p), 1.0)
            electron_error = np.max(np.abs(working_state.n - previous_n) / n_scale)
            hole_error = np.max(np.abs(working_state.p - previous_p) / p_scale)

            # Recheck Poisson with the actual densities returned by continuity.
            residual = self.poisson_engine.calculate_residual(working_state)
            charge_error = np.max(np.abs(residual[free_potential]), initial=0.0)
            contact_error = np.max(np.abs(residual[~free_potential]), initial=0.0)

            # Check Poisson and the field updates before accepting the carrier residuals.
            small_updates = (potential_error <= potential_tolerance and contact_error <= potential_tolerance
                             and max(electron_error, hole_error) <= carrier_tolerance and charge_error <= charge_tolerance)

            if log or small_updates:
                electron_residual, hole_residual = self.continuity_engine.calculate_carrier_residuals(
                    working_state, electron_coefficients, hole_coefficients, self.thermal_voltage
                )

                if not all(map(math.isfinite, (electron_residual, hole_residual))):
                    raise FloatingPointError("The carrier residual is not finite.")

                if log:
                    log.row(iteration, "G", electron=electron_error, electron_rhs=electron_residual)
                    log.row(iteration, "G", hole=hole_error, hole_rhs=hole_residual)

            # Publish the new bias point once the continuity equations also meet their tolerances.
            if small_updates:
                if max(electron_residual, hole_residual) > carrier_tolerance:
                    continue

                self.state.potential[:] = working_state.potential
                self.state.n[:] = working_state.n
                self.state.p[:] = working_state.p
                return {
                    "converged": True,
                    "iterations": iteration,
                    "potential_error": potential_error,
                    "electron_error": electron_error,
                    "hole_error": hole_error,
                    "charge_residual": charge_error,
                    "electron_residual": electron_residual,
                    "hole_residual": hole_residual,
                }

        if prepare_newton:
            # Only the hybrid solver requests this predictor. The sweep still
            # owns a separate trial state and records it after convergence.
            self.state.potential[:] = working_state.potential
            self.state.n[:] = working_state.n
            self.state.p[:] = working_state.p
            return {"converged": False, "iterations": max_iterations}

        raise RuntimeError(f"Gummel iteration did not converge after {max_iterations} iterations. "
                           f"Potential update {potential_error:.3e} V, carrier update "
                           f"{max(electron_error, hole_error):.3e}, Poisson residual {charge_error:.3e} C/cm.")

    def calculate_terminal_currents(self):
        """Return conventional currents flowing out of the device, in A/cm of depth."""

        # Use the converged potential to recover any field-dependent edge coefficients before
        # integrating current.
        coefficients = self.get_transport_coefficients(self.state.potential)
        return self.continuity_engine.calculate_terminal_currents(
            self.state, *coefficients, self.thermal_voltage
        )
