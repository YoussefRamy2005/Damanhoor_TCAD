import numpy as np
from solver.Initial_Guess.Extrapolators import zero_order_predictor, first_order_predictor, second_order_predictor
from solver.Initial_Guess.Thermal_Equilibrium import ThermalEquilibrium

class GuessManager:
    def __init__(self, method='FIRST_ORDER', physics_engine=None):
        self.method = method.upper()
        self.history = []  
        self.max_history = 3 
        self.equilibrium_solver = ThermalEquilibrium(physics_engine)

    def update_history(self, voltage, converged_solution):
        """Pushes a successful solution into the history buffer."""
        safe_copy = {
            'psi': np.copy(converged_solution['psi']),
            'n'  : np.copy(converged_solution['n']),
            'p'  : np.copy(converged_solution['p'])
        }
        # Carrier temperatures (hydrodynamic runs) are carried along unchanged
        for key in ('Tn', 'Tp'):
            if converged_solution.get(key) is not None:
                safe_copy[key] = np.copy(converged_solution[key])
        self.history.append((voltage, safe_copy))
        
        if len(self.history) > self.max_history:
            self.history.pop(0)

    def prepare_initial_state(self, state, target_voltage):
        """
        The main entry point. Either solves equilibrium directly into the state,
        or extrapolates a guess and injects it into the state.
        """
        if not self.history:
            # No history exists (First point of the sweep). Run Equilibrium!
            self.equilibrium_solver.solve_equilibrium(state)
            return

        # History exists. Generate a guess via extrapolation.
        extrapolated_guess = None
        if self.method == 'SECOND_ORDER':
            if len(self.history) == 3:
                extrapolated_guess = second_order_predictor(self.history, target_voltage)
            elif len(self.history) == 2:
                extrapolated_guess = first_order_predictor(self.history, target_voltage)
            else:
                extrapolated_guess = zero_order_predictor(self.history)
                
        elif self.method == 'FIRST_ORDER':
            if len(self.history) >= 2:
                extrapolated_guess = first_order_predictor(self.history, target_voltage)
            else:
                extrapolated_guess = zero_order_predictor(self.history)
                
        else: # ZERO_ORDER
            extrapolated_guess = zero_order_predictor(self.history)

        # Carrier temperatures are not extrapolated: reuse the last converged ones
        _, last_sol = self.history[-1]
        for key in ('Tn', 'Tp'):
            if key in last_sol:
                extrapolated_guess[key] = np.copy(last_sol[key])

        # Inject the generated guess directly into the state object
        state.load_initial_guess(extrapolated_guess)