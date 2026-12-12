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
            return self.equilibrium_solver.solve_equilibrium(state)

        # History exists. Generate a guess via extrapolation.
        oxide_idx = getattr(state, 'oxide_idx', None)
        extrapolated_guess = None
        if self.method == 'SECOND_ORDER':
            if len(self.history) == 3:
                extrapolated_guess = second_order_predictor(self.history, target_voltage, oxide_idx=oxide_idx)
            elif len(self.history) == 2:
                extrapolated_guess = first_order_predictor(self.history, target_voltage, oxide_idx=oxide_idx)
            else:
                extrapolated_guess = zero_order_predictor(self.history, oxide_idx=oxide_idx)
                
        elif self.method == 'FIRST_ORDER':
            if len(self.history) >= 2:
                extrapolated_guess = first_order_predictor(self.history, target_voltage, oxide_idx=oxide_idx)
            else:
                extrapolated_guess = zero_order_predictor(self.history, oxide_idx=oxide_idx)
                
        else: # ZERO_ORDER
            extrapolated_guess = zero_order_predictor(self.history, oxide_idx=oxide_idx)

        # Inject the generated guess directly into the state object
        state.load_initial_guess(extrapolated_guess)
        return True