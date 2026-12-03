from Solver_FVM.Engines.Gummel.Gummel_Orchestrator import GummelOrchestrator
from Solver_FVM.Engines.Newton.Newton_Orchestrator import NewtonOrchestrator


class SolverDirector:
    """Route each bias point to Gummel, Newton, or a Gummel-started Newton solve."""

    def __init__(self, state, physics_engine, solving_method="GUMMEL", solving_variable="QUASI_FERMI"):

        # Choose the nonlinear driver from the sweep configuration.
        self.solving_method = solving_method.upper()

        if self.solving_method not in ("GUMMEL", "NEWTON", "GUMMEL_NEWTON"):
            raise ValueError(f"Unknown solving method '{solving_method}'.")

        # Both engines share the same mesh geometry and assembled SG coefficients.
        self.gummel = GummelOrchestrator(state, physics_engine=physics_engine)
        self.newton = None

        if self.solving_method != "GUMMEL":
            self.newton = NewtonOrchestrator(self.gummel, solving_variable)

    def solve(self, state, verbose=False):

        # Bind the transport engines to this trial bias before any iteration starts.
        self.gummel.state = state

        if self.solving_method == "GUMMEL":
            result = self.gummel.solve_gummel_loop(verbose=verbose)
            return {**result, "solver": "GUMMEL"}

        # In hybrid mode, record how many Gummel steps prepared the Newton trial.
        predictor_iterations = 0

        if self.solving_method == "GUMMEL_NEWTON":
            # A few decoupled iterations bring the state closer to a solution.
            try:
                predictor = self.gummel.solve_gummel_loop(max_iterations=4, verbose=verbose, prepare_newton=True)
            except (RuntimeError, FloatingPointError) as error:
                if verbose:
                    print(f"Gummel predictor stopped. Starting Newton from the previous valid state. {error}", flush=True)
            else:
                if predictor["converged"]:
                    return {**predictor, "solver": "GUMMEL"}

                predictor_iterations = predictor["iterations"]

                if verbose:
                    print("Switching from Gummel to coupled Newton.", flush=True)

        # Finish the coupled solve and report the total iterations, including a predictor if one
        # ran.
        result = self.newton.solve_newton_loop(state, verbose=verbose)
        result["iterations"] += predictor_iterations
        result["solver"] = "GUMMEL_NEWTON" if predictor_iterations else "NEWTON"
        return result
