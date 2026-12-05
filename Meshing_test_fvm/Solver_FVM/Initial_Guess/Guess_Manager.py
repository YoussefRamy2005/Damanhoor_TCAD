import numpy as np


class GuessManager:
    """Predict a bias point from converged states on the same sweep."""

    def __init__(self, contact_name, strategy):
        self.contact_name = contact_name

        # Choose how many previous converged points the predictor can use.
        self.order = {"ZERO_ORDER": 0, "FIRST_ORDER": 1, "SECOND_ORDER": 2}.get(strategy.upper())

        if self.order is None:
            raise ValueError(f"Unknown bias guess strategy '{strategy}'.")

        self.history = []

    def remember(self, state):
        # Only states that passed the solver checks are recorded here.
        self.history.append(state.copy_solution())

        # Retain only the states required by the selected extrapolation order.
        self.history = self.history[-(self.order + 1):]

    def predict(self, trial, target):

        # With zero-order continuation, leave the last converged fields as the trial guess.
        if self.order == 0:
            return False

        # A single-axis interpolation is meaningful only at the same fixed biases.
        compatible = [
            state for state in self.history
            if all(state.applied_voltages[name] == voltage for name, voltage in target.items()
                   if name != self.contact_name)
        ]

        # Remove repeated voltages before forming the interpolation weights.
        by_voltage = {state.applied_voltages[self.contact_name]: state for state in compatible}

        if len(by_voltage) < 2:
            return False

        voltage = target[self.contact_name]
        values = list(by_voltage)

        # Use Lagrange weights to evaluate the voltage polynomial at the new target.
        weights = []

        for current in values:
            weight = 1.0

            for other in values:
                if current != other:
                    weight *= (voltage - other) / (current - other)

            weights.append(weight)

        # Interpolate log densities at semiconductor nodes to preserve positivity.
        active = trial.semiconductor_area > 0
        states = list(by_voltage.values())
        potential = sum(weight * state.potential for weight, state in zip(weights, states))

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            n = np.exp(sum(weight * np.log(state.n[active]) for weight, state in zip(weights, states)))
            p = np.exp(sum(weight * np.log(state.p[active]) for weight, state in zip(weights, states)))

        # Discard the prediction if it produces nonfinite fields or nonpositive densities.
        if not (np.all(np.isfinite(potential)) and np.all(np.isfinite(n) & (n > 0))
                and np.all(np.isfinite(p) & (p > 0))):
            return False

        # Fill the trial only after passing the checks. Boundary conditions will be applied for the
        # new bias.
        trial.potential[:] = potential
        trial.n[active], trial.p[active] = n, p
        return True
