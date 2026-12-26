from dataclasses import dataclass

from solver.Boundaries.Boundary_Manager import BoundaryManager
from solver.Device_State import DeviceState
from solver.Engines.Solver_Director import SolverDirector
from solver.Initial_Guess.Thermal_Equilibrium import ThermalEquilibrium


@dataclass(frozen=True)
class SolveResult:
    """Outcome of a single operating-point solve."""
    converged: bool
    state: DeviceState
    reason: str | None = None
    stop_sweep: bool = False

    @property
    def has_failed(self):
        return not self.converged


class DeviceSolver:
    """
    Single-operating-point TCAD solver facade.
    Orchestrates the per-point pipeline:
    DeviceState -> BoundaryManager -> initial guess/ThermalEquilibrium -> apply_bias -> SolverDirector.
    """

    def __init__(self, adapter, physics_engine, solving_method='NEWTON', solving_variable='LINEAR'):
        self.adapter = adapter
        self.physics_engine = physics_engine
        self.solving_method = solving_method.upper()
        self.solving_variable = solving_variable.upper()

    def _build_payload(self, contact_voltages=None):
        """Return a solver payload with optional voltage overrides without mutating adapter contacts."""
        base_payload = self.adapter.get_solver_payload()
        if contact_voltages is None:
            return base_payload

        overrides = {str(name).upper(): float(v) for name, v in contact_voltages.items()}
        known = {name.upper() for name in base_payload['contacts']}
        for name in overrides:
            if name not in known:
                raise ValueError(f"Error: Contact '{name}' not found!")

        contacts = {}
        for name, contact in base_payload['contacts'].items():
            contact_copy = dict(contact)
            if name.upper() in overrides:
                contact_copy['voltage'] = overrides[name.upper()]
            contacts[name] = contact_copy

        return {**base_payload, 'contacts': contacts}

    def solve(
        self,
        contact_voltages=None,
        *,
        initial_guess=None,
        guess_manager=None,
        target_voltage=None,
        solving_method=None,
        solving_variable=None,
        initial_guess_only=False,
    ):
        """Run a single-point solve (thermal equilibrium only or full steady-state)."""
        if initial_guess_only:
            print(f"\n{'='*40}")
            print(" Solving Initial Guess (Thermal Equilibrium Only) ")
            print(f"{'='*40}")
            contact_voltages = {name: 0.0 for name in self.adapter.contacts}

        # 1. Payload, state, and zero-bias boundary initialization
        payload = self._build_payload(contact_voltages)
        state = DeviceState(payload)
        boundary_manager = BoundaryManager(payload, self.physics_engine)
        boundary_manager.initialize_device_boundaries(state)

        # 2. Initial guess / thermal equilibrium
        if initial_guess_only:
            converged = bool(ThermalEquilibrium(self.physics_engine).solve_equilibrium(state))
            if converged:
                print("Initial guess converged. Storing state and exiting.")
            else:
                print("Initial guess failed to converge. Exiting without storing state.")
            return SolveResult(
                converged=converged,
                state=state,
                reason=None if converged else 'equilibrium_failed',
                stop_sweep=True,
            )

        if initial_guess is not None:
            state.load_initial_guess(initial_guess)
        elif guess_manager is not None:
            if not guess_manager.prepare_initial_state(state, target_voltage):
                return SolveResult(converged=False, state=state, reason='initial_guess_failed')
        else:
            if not ThermalEquilibrium(self.physics_engine).solve_equilibrium(state):
                return SolveResult(converged=False, state=state, reason='initial_guess_failed')

        # 3. Apply bias boundary conditions
        boundary_manager.apply_bias(state)

        # 4. Run nonlinear solver
        method = self.solving_method if solving_method is None else solving_method.upper()
        variable = self.solving_variable if solving_variable is None else solving_variable.upper()
        solver_director = SolverDirector(method, self.physics_engine, variable, self.adapter)
        has_failed = bool(solver_director.solve(state))

        return SolveResult(
            converged=not has_failed,
            state=state,
            reason=None if not has_failed else 'solver_failed',
        )
