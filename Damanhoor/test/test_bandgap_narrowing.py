import os
import sys
import unittest
import warnings
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Physics import constants
from Physics.materials import silicon
from Physics.models_config import PhysicsConfig
from Physics.physical_models.bandgap_narrowing import calculate_nie_node
from Physics.physics_engine import PhysicsEngine


class BandgapNarrowingTests(unittest.TestCase):
    """Regression tests for scalar and NumPy-array support in calculate_nie_node (ECE-37)."""

    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def test_scalar_and_vector_inputs_match_without_warnings(self):
        ni_base = 1.45e10
        dopings = np.array([0.0, -1e16, 1e16, 1e19, -5e20])

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            scalar_results = [
                calculate_nie_node(ni_base, float(d), silicon.KLAASSEN) for d in dopings
            ]
            vec_result = calculate_nie_node(ni_base, dopings, silicon.KLAASSEN)
            list_result = calculate_nie_node(ni_base, dopings.tolist(), silicon.KLAASSEN)

        self.assertIsInstance(scalar_results[0], float)
        self.assertEqual(scalar_results[0], ni_base)
        self.assertIsInstance(vec_result, np.ndarray)
        self.assertEqual(vec_result.shape, dopings.shape)
        np.testing.assert_allclose(vec_result, scalar_results, rtol=1e-13, atol=0.0)
        np.testing.assert_allclose(list_result, scalar_results, rtol=1e-13, atol=0.0)

    def test_2d_and_broadcasted_ni_base_work_with_physics_engine(self):
        doping_2d = np.array([[0.0, 1e15], [1e18, -1e20]])
        ni_col = np.array([[1.45e10], [1.0e10]])

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            res_2d = calculate_nie_node(ni_col, doping_2d, silicon.SLOOTBOOM)

        self.assertEqual(res_2d.shape, (2, 2))
        self.assertEqual(res_2d[0, 0], 1.45e10)
        self.assertGreater(res_2d[1, 0], 1.0e10)

        engine = PhysicsEngine(PhysicsConfig(bgn_KLAASSEN=True, bgn_SLOOTBOOM=False))
        nie_vec = engine.get_nie_node(np.array([0.0, 1e19]))
        self.assertIsInstance(nie_vec, np.ndarray)
        self.assertEqual(nie_vec[0], float(engine.ni_base))
        self.assertGreater(nie_vec[1], float(engine.ni_base))


if __name__ == "__main__":
    unittest.main()
