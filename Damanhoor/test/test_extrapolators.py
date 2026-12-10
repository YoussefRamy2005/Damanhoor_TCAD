import unittest

import numpy as np

from Physics import constants
from solver.Initial_Guess.Extrapolators import first_order_predictor, zero_order_predictor
from solver.Initial_Guess.Guess_Manager import GuessManager


class ExtrapolatorsTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def test_first_order_predictor_uses_latest_two_history_entries(self):
        # Slope changes between (0.0 -> 0.02) and (0.02 -> 0.04) so reading [0],[1] vs [-2],[-1] differs clearly.
        history = [
            (0.00, {"psi": np.array([0.00, 0.00]), "n": np.array([1e10, 1e10]), "p": np.array([1e10, 1e10])}),
            (0.02, {"psi": np.array([0.01, 0.01]), "n": np.array([2e10, 2e10]), "p": np.array([2e10, 2e10])}),
            (0.04, {"psi": np.array([0.04, 0.04]), "n": np.array([3e10, 3e10]), "p": np.array([3e10, 3e10])}),
        ]

        guess = first_order_predictor(history, target_voltage=0.06)

        # Latest slope = (0.04 - 0.01) / (0.04 - 0.02) = 1.5 -> 0.04 + 1.5 * 0.02 = 0.07
        np.testing.assert_allclose(guess["psi"], [0.07, 0.07], atol=1e-12)
        np.testing.assert_array_equal(guess["n"], [3e10, 3e10])
        np.testing.assert_array_equal(guess["p"], [3e10, 3e10])

    def test_first_order_overshoot_falls_back_to_latest_state(self):
        history = [
            (0.0, {"psi": np.array([0.0]), "n": np.array([1e10]), "p": np.array([1e10])}),
            (0.1, {"psi": np.array([0.0]), "n": np.array([2e10]), "p": np.array([2e10])}),
            (0.2, {"psi": np.array([0.2]), "n": np.array([5e10]), "p": np.array([5e10])}),
        ]

        guess = first_order_predictor(history, target_voltage=0.3)
        expected = zero_order_predictor(history)

        np.testing.assert_array_equal(guess["psi"], expected["psi"])
        np.testing.assert_array_equal(guess["n"], expected["n"])
        np.testing.assert_array_equal(guess["p"], expected["p"])

    def test_guess_manager_first_order_extrapolates_from_newest_steps(self):
        class DummyState:
            def __init__(self):
                self.loaded = None

            def load_initial_guess(self, guess):
                self.loaded = guess

        gm = GuessManager(method="FIRST_ORDER")
        gm.update_history(0.00, {"psi": np.array([0.00]), "n": np.array([1e10]), "p": np.array([1e10])})
        gm.update_history(0.02, {"psi": np.array([0.01]), "n": np.array([2e10]), "p": np.array([2e10])})
        gm.update_history(0.04, {"psi": np.array([0.03]), "n": np.array([4e10]), "p": np.array([4e10])})

        state = DummyState()
        self.assertTrue(gm.prepare_initial_state(state, target_voltage=0.06))
        np.testing.assert_allclose(state.loaded["psi"], [0.05], atol=1e-12)
        np.testing.assert_array_equal(state.loaded["n"], [4e10])


if __name__ == "__main__":
    unittest.main()
