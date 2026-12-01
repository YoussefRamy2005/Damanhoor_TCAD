from solver.Engines.Newton.Newton_Orchestrator import NewtonOrchestrator
from solver.Engines.Gummel.Gummel_Orchestrator import GummelOrchestrator
from solver.Engines.Hydrodynamic.HD_Newton_Orchestrator import HDNewtonOrchestrator
from solver.Engines.Hydrodynamic.HD_Gummel_Orchestrator import HDGummelOrchestrator
from solver.Engines.Hydrodynamic.HD_Common import restore

class SolverDirector:
    """
    The main TCAD execution facade. Manages the lifecycle of a single bias point,
    from memory allocation and boundary physics to non-linear solving and history tracking.

    Transport model is selected from the physics configuration:
      * drift-diffusion (default)
      * hydrodynamic / energy balance when PhysicsConfig.hydrodynamic_electrons
        and/or hydrodynamic_holes is True (ATLAS MODELS HCTE.EL / HCTE.HO)

    Methods (ATLAS METHOD statement analogues):
      GUMMEL         decoupled solution (for hydrodynamic: Meinerzhagen block relaxation
                     psi | (n,Tn) | (p,Tp) by default, see hd_gummel_decoupling)
      NEWTON         fully coupled solution of all equations
      GUMMEL_NEWTON  a few Gummel iterations, then Newton if not yet converged
                     (equivalent of METHOD GUMMEL NEWTON / BLOCK NEWTON)
    """
    def __init__(self, method, physics_engine, solving_variable, adapter, hd_gummel_decoupling='MEINERZHAGEN'):
        self.method = method.upper()
        self.physics_engine = physics_engine
        self.solving_variable = solving_variable.upper()
        self.adapter = adapter
        self.hd_gummel_decoupling = hd_gummel_decoupling
        self.hydrodynamic = bool(getattr(physics_engine.config, 'hydrodynamic', False))

        
    def solve(self, state):
        """Executes the complete setup and solve pipeline for a requested voltage."""
        if self.hydrodynamic:
            return self._solve_hydrodynamic(state)
        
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

    def _solve_hydrodynamic(self, state):
        """Routes the bias point to the hydrodynamic (energy balance) engines."""
        if self.method == 'GUMMEL':
            gummel = HDGummelOrchestrator(state, self.physics_engine, self.solving_variable, self.adapter,
                                          decoupling=self.hd_gummel_decoupling)
            gummel.solve_gummel_loop(max_iter=200)
            return gummel.iterations_lim_reached

        if self.method == 'NEWTON':
            newton = HDNewtonOrchestrator(state, self.physics_engine, self.solving_variable, self.adapter)
            newton.solve_newton_loop()
            return newton.iterations_lim_reached

        if self.method == 'GUMMEL_NEWTON':
            gummel = HDGummelOrchestrator(state, self.physics_engine, self.solving_variable, self.adapter,
                                          decoupling=self.hd_gummel_decoupling)
            gummel.solve_gummel_loop(max_iter=15)
            if not gummel.iterations_lim_reached:
                return False
            # Continue from the partially relaxed Gummel iterate with full Newton
            if getattr(gummel, 'unconverged_state', None) is not None:
                restore(state, gummel.unconverged_state)
            newton = HDNewtonOrchestrator(state, self.physics_engine, self.solving_variable, self.adapter,
                                          assembler=gummel.assembler)
            newton.solve_newton_loop()
            return newton.iterations_lim_reached

        raise ValueError(f"Unknown solving method: {self.method}")
