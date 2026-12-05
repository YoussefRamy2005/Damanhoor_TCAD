from collections import deque
import math
from numbers import Integral

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from Physics.constants import current_depth_factor
from Solver_FVM.Boundaries.Boundary_Manager import BoundaryManager
from Solver_FVM.Device_State import DeviceState
from Solver_FVM.Engines.Gummel.Continuity_Engine import DEFAULT_CARRIER_TOLERANCE
from Solver_FVM.Engines.Gummel.Poisson_Engine import DEFAULT_CHARGE_TOLERANCE
from Solver_FVM.Engines.Solver_Director import SolverDirector
from Solver_FVM.Initial_Guess.Guess_Manager import GuessManager
from Solver_FVM.Thermal_Equilibrium import solve_thermal_equilibrium


class DCSweep:
    """Continue a converged FVM solution through successive contact voltages."""

    def __init__(self, mesher, physics_engine, solving_method="GUMMEL", solving_variable="QUASI_FERMI"):
        self.mesher = mesher
        self.physics_engine = physics_engine
        self.solving_method = solving_method
        self.solving_variable = solving_variable
        self.failed_target = None

        # Build contact models from the same temperature and silicon parameters as the transport
        # solver.
        self.boundary_manager = BoundaryManager(
            mesher, physics_engine.intrinsic_concentration, physics_engine.temperature,
            density_of_states=physics_engine.density_of_states, electron_affinity=physics_engine.config.electron_affinity,
            richardson=(physics_engine.config.richardson_n, physics_engine.config.richardson_p)
        )

    def run_sweep(self, contact_name, v_start, v_stop, num_steps, *, initial_state=None, max_cutbacks=4,
                  cutback_config=True, cutback_ratio=2.0, max_steps=None, guess_strategy="ZERO_ORDER",
                  return_partial=False, solve_initial=False, verbose=False):
        """Return the converged bias points, including inserted cutback points."""

        # Read the contact settings once. A continued sweep uses the previous
        # solution's biases on every contact it is holding fixed.
        self.failed_target = None
        contact_name = contact_name.upper()
        voltage_targets = {contact["name"]: contact["voltage"] for contact in self.mesher.contacts}

        if contact_name not in voltage_targets:
            raise ValueError(f"Contact '{contact_name}' is not defined.")

        if not all(map(math.isfinite, (v_start, v_stop))):
            raise ValueError("Sweep voltages must be finite.")

        if not isinstance(num_steps, Integral) or not isinstance(max_cutbacks, Integral):
            raise ValueError("The step and cutback counts must be integers.")

        if num_steps < 0 or max_cutbacks < 0 or (num_steps == 0 and v_start != v_stop):
            raise ValueError("A nonzero sweep span requires at least one step. Cutbacks cannot be negative.")

        if not math.isfinite(cutback_ratio) or cutback_ratio <= 1:
            raise ValueError("The cutback ratio must exceed one.")

        if max_steps is not None and (not isinstance(max_steps, Integral) or max_steps < 1):
            raise ValueError("The point limit must be a positive integer.")

        # Keep one prediction history per sweep so extrapolation uses this sweep's bias axis.
        guess_manager = GuessManager(contact_name, guess_strategy)

        if verbose:
            print(f"Starting DC sweep on {contact_name} from {v_start:g} to {v_stop:g} V.", flush=True)

        if initial_state is None:

            # For a new sweep, begin with all external contact voltages at zero.
            state = DeviceState(self.mesher)
            starting_voltages = dict.fromkeys(voltage_targets, 0.0)

        else:
            if initial_state.mesher is not self.mesher or initial_state.applied_voltages is None:
                raise ValueError("The initial solution must be a biased state on this mesh.")

            # Preserve the supplied solution and carry over the terminal voltages it has already
            # established.
            state = initial_state.copy_solution()
            starting_voltages = state.applied_voltages.copy()

            if set(starting_voltages) != set(voltage_targets):
                raise ValueError("The initial solution uses a different set of contacts.")

            if state.physics_config is not None and state.physics_config != self.physics_engine.config:
                raise ValueError("The initial solution uses a different set of physics models.")

            voltage_targets = starting_voltages.copy()

        # Prepare the boundary and geometry once for the whole sweep.
        state.physics_config = self.physics_engine.config
        state.bandgap_shift = self.physics_engine.carrier_potential_shift(state)
        self.boundary_manager.apply_bias(state, starting_voltages)
        director = SolverDirector(state, self.physics_engine, self.solving_method, self.solving_variable)
        transport_solver = director.gummel
        self._check_reference_components(transport_solver, state)

        # Choose between a fresh equilibrium start and continuation from a supplied bias.
        if initial_state is None:
            diagnostics = self._solve_equilibrium(state, transport_solver, verbose)
        elif solve_initial:
            # An interpolated adaptive-mesh state is an initial guess at its
            # listed bias. Rebalance the equations before recording that point.
            diagnostics = self._solve_bias(state, director, verbose)
        else:
            # A supplied bias only counts as a converged point if its fields still
            # solve the same equations. Boundary stamping alone cannot ensure that.
            active = state.semiconductor_area > 0

            if (not all(np.all(np.isfinite(field)) for field in (state.potential, state.n, state.p))
                    or np.any(state.n[active] <= 0) or np.any(state.p[active] <= 0)):
                raise ValueError("The initial solution has invalid fields. Supply a converged state or solve the seed first.")

            diagnostics = self._diagnostics(state, transport_solver, 0, "REUSED")
            charge, electron, hole = (diagnostics[key] for key in ("charge_residual", "electron_residual", "hole_residual"))

            if (not all(map(math.isfinite, (charge, electron, hole))) or charge > DEFAULT_CHARGE_TOLERANCE
                    or max(electron, hole) > DEFAULT_CARRIER_TOLERANCE):
                raise ValueError("The initial solution does not satisfy the equations at its saved bias. Use solve_initial=True to rebalance it.")

        guess_manager.remember(state)

        # Each target holds a complete bias vector so cutback can interpolate
        # the other contact voltages when they also change at the first point.
        pending = deque()
        voltages = [v_start] if v_start == v_stop else np.linspace(v_start, v_stop, num_steps + 1)

        for voltage in voltages:
            target = voltage_targets.copy()
            target[contact_name] = float(voltage)
            pending.append((target, max_cutbacks, True))

        # Process requested biases in order and insert smaller steps ahead of failed targets.
        results = []

        while pending:
            target, cutbacks_left, requested = pending.popleft()

            if max_steps is not None and len(results) == max_steps:
                self.failed_target = target.copy()

                if return_partial:
                    break

                raise RuntimeError(f"Sweep reached the limit of {max_steps} converged points.")

            if verbose:
                status = "" if requested else " (cutback)"
                print(f"\n{'=' * 42}\n Step {len(results) + 1}  {contact_name} = {target[contact_name]:.4f} V{status}\n"
                      f"{'=' * 42}", flush=True)

            if target != state.applied_voltages:

                # Work from the last converged point. The old state is still valid
                # if an iteration fails or the sweep needs a smaller voltage step.
                trial = state.copy_solution()
                predicted = guess_manager.predict(trial, target)
                self.boundary_manager.apply_bias(trial, target)

                # Use the predicted state first. If extrapolation fails, retry from the last
                # converged solution.
                try:
                    try:
                        diagnostics = self._solve_bias(trial, director, verbose)
                    except (RuntimeError, FloatingPointError):
                        if not predicted:
                            raise

                        if verbose:
                            print("Retrying this point from the last converged solution.", flush=True)

                        trial = state.copy_solution()
                        self.boundary_manager.apply_bias(trial, target)
                        diagnostics = self._solve_bias(trial, director, verbose)
                except (RuntimeError, FloatingPointError) as error:

                    # Reduce the voltage increment between the last accepted point and the failed
                    # target.
                    previous = state.applied_voltages
                    midpoint = {name: previous[name] + (target[name] - previous[name]) / cutback_ratio for name in target}

                    if not cutback_config or cutbacks_left == 0 or midpoint in (previous, target):
                        self.failed_target = target.copy()

                        if return_partial and results:
                            if verbose:
                                print(f"Stopping at the last converged point. {error}", flush=True)

                            break

                        raise RuntimeError(f"Sweep failed at {contact_name} = {target[contact_name]:g} V.") from error

                    # Solve at the midpoint before retrying the requested bias.
                    if verbose:
                        print(f"Non-convergence. Inserting {contact_name} = {midpoint[contact_name]:.6g} V.", flush=True)

                    pending.appendleft((target, cutbacks_left - 1, requested))
                    pending.appendleft((midpoint, cutbacks_left - 1, False))
                    continue

                # Commit the trial fields only after the selected solver accepts them.
                state = trial
                guess_manager.remember(state)

            # Store an independent solution and report conventional current into the device.
            transport_solver.state = state

            # At carrier equilibrium there is no net terminal carrier current. Other points use the
            # contact SG balances.
            # A single reservoir voltage gives zero DC current, including on replayed seeds.
            reservoir_voltages = {target[contact["name"]] for contact in self.mesher.contacts
                                  if contact["type"] != "GATE"}
            if len(reservoir_voltages) <= 1:
                currents = dict.fromkeys(state.applied_voltages, 0.0)
            else:
                currents = {name: -current for name, current in transport_solver.calculate_terminal_currents().items()}

            results.append({
                "voltage": target[contact_name],
                "requested": requested,
                "state_data": state.copy_solution(),
                "terminal_currents": currents,
                "terminal_charge": transport_solver.poisson_engine.calculate_terminal_charge(state),
                **diagnostics
            })

        return results

    def _solve_bias(self, state, director, verbose):
        # With a common carrier reservoir voltage, the two SG fluxes vanish
        # identically. A dielectric gate can still drive Poisson out of zero bias.
        reservoir_voltages = {state.applied_voltages[contact["name"]] for contact in self.mesher.contacts
                              if contact["type"] != "GATE"}

        if len(reservoir_voltages) > 1:
            return director.solve(state, verbose=verbose)

        solver = director.gummel

        # Solve carrier equilibrium using the common reservoir voltage as the Boltzmann reference.
        equilibrium = solve_thermal_equilibrium(
            self.mesher, state, self.physics_engine.intrinsic_concentration, self.physics_engine.temperature,
            charge_tolerance=DEFAULT_CHARGE_TOLERANCE, verbose=verbose, reference_voltage=next(iter(reservoir_voltages), 0.0),
            poisson_matrix=solver.poisson_engine.poisson_matrix
        )
        return self._diagnostics(state, solver, equilibrium["iterations"], "CARRIER_EQUILIBRIUM")

    def _solve_equilibrium(self, state, solver, verbose):
        # Start the semiconductor near local neutrality and give the dielectric
        # a bounded starting potential. Restore the contact targets after seeding.
        silicon = state.semiconductor_area > 0.0
        intrinsic = self.physics_engine.intrinsic_concentration
        local_intrinsic = self.physics_engine.get_intrinsic_density(state)
        state.potential[:] = np.mean(list(state.potential_bc.values()))
        state.potential[silicon] = solver.thermal_voltage * np.arcsinh(
            state.net_doping[silicon] / (2 * local_intrinsic[silicon])
        )

        # Restore the exact contact values after seeding the interior potential.
        self.boundary_manager.apply_bias(state, state.applied_voltages)

        equilibrium = solve_thermal_equilibrium(
            self.mesher, state, intrinsic, self.physics_engine.temperature, charge_tolerance=DEFAULT_CHARGE_TOLERANCE, verbose=verbose,
            poisson_matrix=solver.poisson_engine.poisson_matrix
        )
        return self._diagnostics(state, solver, equilibrium["iterations"], "EQUILIBRIUM")

    @staticmethod
    def _diagnostics(state, solver, iterations, method):
        # Even the initial point gets residuals in the same units as the bias points.
        free_potential = np.ones(state.num_nodes, dtype=bool)
        free_potential[list(state.potential_bc)] = False
        poisson_residual = solver.poisson_engine.calculate_residual(state)
        coefficients = solver.get_transport_coefficients(state.potential)
        electron_residual, hole_residual = solver.continuity_engine.calculate_carrier_residuals(
            state, *coefficients, solver.thermal_voltage
        )
        charge_residual = np.max(np.abs(poisson_residual[free_potential]), initial=0.0)
        if method != "REUSED":
            errors = (charge_residual, electron_residual, hole_residual)
            if (not all(map(math.isfinite, errors)) or charge_residual > DEFAULT_CHARGE_TOLERANCE
                    or max(electron_residual, hole_residual) > DEFAULT_CARRIER_TOLERANCE):
                raise RuntimeError("Equilibrium failed the final Poisson or carrier residual check.")

        return {
            "solver": method,
            "iterations": iterations,
            "charge_residual": charge_residual,
            "electron_residual": electron_residual,
            "hole_residual": hole_residual
        }

    @staticmethod
    def extract_iv_data(sweep_results, contact_name, *, current_units="A/cm", depth_um=None):
        """Return conventional current entering the device, per depth or in A for a supplied depth."""

        contact_name = contact_name.upper()
        voltages = [point["voltage"] for point in sweep_results]
        currents = [point["terminal_currents"][contact_name] for point in sweep_results]

        # Convert the selected terminal's integrated current only for the returned curve.
        if current_units == "A":
            if depth_um is None or not math.isfinite(depth_um) or depth_um <= 0:
                raise ValueError("Total current in A requires a positive device depth in micrometres.")
            scale = depth_um * current_depth_factor("A/um")
        else:
            scale = current_depth_factor(current_units)

        return np.array(voltages), scale * np.array(currents)

    def _check_reference_components(self, solver, state):
        # A disconnected potential component needs its own Dirichlet reference.
        _, components = connected_components(solver.poisson_engine.poisson_matrix, directed=False)
        anchored = {components[node_id] for node_id in state.potential_bc}

        if set(components) - anchored:
            raise ValueError("Every potential component requires a voltage reference.")

        # The carrier graph contains only edges with positive semiconductor transport.
        endpoints = np.array([edge["nodes"] for edge in self.mesher.edges])

        for coefficients, fixed, exchange in ((solver.electron_coefficients, state.n_bc, state.schottky_n),
                                               (solver.hole_coefficients, state.p_bc, state.schottky_p)):
            # A reflecting contact with zero exchange cannot set the carrier scale.
            boundary = fixed.keys() | {node for node, (rate, _) in exchange.items() if rate > 0}
            left, right = endpoints[coefficients > 0].T
            graph = coo_matrix((np.ones(len(left)), (left, right)), shape=(state.num_nodes, state.num_nodes)).tocsr()
            _, components = connected_components(graph, directed=False)

            # Require an ohmic or Schottky reservoir in each connected semiconductor component.
            active = set(components[state.semiconductor_area > 0])
            anchored = {components[node_id] for node_id in boundary}

            if active - anchored:
                raise ValueError("Every semiconductor transport component requires a carrier contact.")
