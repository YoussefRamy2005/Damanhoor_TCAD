from solver.Engines.Newton.Newton_Orchestrator import NewtonOrchestrator
from solver.Engines.Gummel.Gummel_Orchestrator import GummelOrchestrator

class SolverDirector:
    """
    The main TCAD execution facade. Manages the lifecycle of a single bias point,
    from memory allocation and boundary physics to non-linear solving and history tracking.
    """
    def __init__(self, method, physics_engine, solving_variable, adapter):
        self.method = method.upper()
        self.physics_engine = physics_engine
        self.solving_variable = solving_variable.upper()
        self.adapter = adapter

        
    def solve(self, state):
        """Executes the complete setup and solve pipeline for a requested voltage."""
        
        # 5. Math: Route to the requested non-linear solver strategy
        has_failed = False

        if self.method == 'GUMMEL':
            gummel_solver = GummelOrchestrator(state, self.physics_engine, self.solving_variable, self.adapter)
            gummel_solver.solve_gummel_loop(max_iter=1000)
            has_failed = gummel_solver.iterations_lim_reached
        
        elif self.method == 'NEWTON':
            newton_solver = NewtonOrchestrator(state, self.physics_engine, self.solving_variable, self.adapter)
            newton_solver.solve_newton_loop()
            has_failed = newton_solver.iterations_lim_reached
            
        elif self.method == 'GUMMEL_NEWTON':
            # Example implementation for future strategy
            gummel = GummelOrchestrator(state, self.physics_engine, self.solving_variable, self.adapter)
            gummel.solve_gummel_loop(max_iter=15)
            if gummel.iterations_lim_reached:
                has_failed = True
                newton = NewtonOrchestrator(state, self.physics_engine, self.solving_variable, self.adapter)
                newton.solve_newton_loop()
                has_failed = newton.iterations_lim_reached
            
        else:
            raise ValueError(f"Unknown solving method: {self.method}")
            
            
        return has_failed