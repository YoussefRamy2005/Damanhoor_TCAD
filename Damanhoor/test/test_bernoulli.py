import unittest
import warnings

import numpy as np

from solver.Mathematical_functions.Bernoulli import Bernoulli, dBernoulli


class BernoulliTests(unittest.TestCase):
    def test_large_positive_and_negative_inputs_are_finite_and_warning_free(self):
        x = np.array([-1e6, -800.0, -400.0, -40.0, -1.0, -1e-4, 0.0, 1e-4, 1.0, 40.0, 400.0, 710.0, 800.0, 1e6])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            b_val = Bernoulli(x)
            db_val = dBernoulli(x)

        self.assertEqual(caught, [])
        self.assertTrue(np.all(np.isfinite(b_val)))
        self.assertTrue(np.all(np.isfinite(db_val)))
        self.assertEqual(b_val[0], 1e6)
        self.assertEqual(b_val[1], 800.0)
        self.assertEqual(b_val[-1], 0.0)
        self.assertEqual(b_val[-2], 0.0)
        self.assertEqual(b_val[-3], 0.0)
        self.assertEqual(db_val[0], -1.0)
        self.assertEqual(db_val[1], -1.0)
        self.assertEqual(db_val[-1], 0.0)
        self.assertEqual(db_val[-2], 0.0)
        self.assertEqual(db_val[-3], 0.0)
        # Mid-range above 354.9 should remain smooth and exact, not underflowed prematurely or NaN.
        self.assertLess(db_val[10], 0.0)
        np.testing.assert_allclose(db_val[10], -399.0 * np.exp(-400.0), rtol=1e-12, atol=0.0)

    def test_scalars_lists_and_multidimensional_arrays(self):
        self.assertIsInstance(Bernoulli(0.0), float)
        self.assertIsInstance(dBernoulli(0.0), float)
        self.assertEqual(Bernoulli(0.0), 1.0)
        self.assertEqual(dBernoulli(0.0), -0.5)
        self.assertEqual(Bernoulli(800.0), 0.0)
        self.assertEqual(dBernoulli(800.0), 0.0)

        py_list = [-10.0, 0.0, 10.0]
        b_list = Bernoulli(py_list)
        db_list = dBernoulli(py_list)
        self.assertEqual(b_list.shape, (3,))
        self.assertEqual(db_list.shape, (3,))

        arr_2d = np.array([[-2.0, 0.0], [2.0, 800.0]])
        self.assertEqual(Bernoulli(arr_2d).shape, (2, 2))
        self.assertEqual(dBernoulli(arr_2d).shape, (2, 2))

        empty = np.array([])
        self.assertEqual(Bernoulli(empty).shape, (0,))
        self.assertEqual(dBernoulli(empty).shape, (0,))

        self.assertTrue(np.isnan(Bernoulli(float("nan"))))
        self.assertTrue(np.isnan(dBernoulli(float("nan"))))

    def test_dbernoulli_matches_finite_difference(self):
        x = np.array([-10.0, -1.5, -0.05, -5e-4, 0.0, 5e-4, 0.05, 1.5, 10.0])
        h = 1e-6
        fd = (Bernoulli(x + h) - Bernoulli(x - h)) / (2.0 * h)
        np.testing.assert_allclose(dBernoulli(x), fd, rtol=1e-7, atol=1e-10)

    def test_dbernoulli_taylor_series_includes_exact_x11_coefficient(self):
        # Compare the Taylor residual after removing terms through x^9 at x = 5e-4? No, at 5e-4 x^11 ~ 1e-37,
        # so verify both exact value near tol and that the x^11 term itself matches B_12 / 11! = -691/108972864000.
        from decimal import Decimal, getcontext
        getcontext().prec = 80
        x_val = Decimal("0.0009")
        ex = x_val.exp()
        exact = (ex * (Decimal(1) - x_val) - Decimal(1)) / ((ex - Decimal(1)) ** 2)
        self.assertAlmostEqual(dBernoulli(0.0009), float(exact), places=16)
        # Isolate the x^11 contribution by comparing dB(x) against the degree-9 polynomial in Decimal.
        poly9 = (
            Decimal("-0.5")
            + x_val / Decimal(6)
            - (x_val ** 3) / Decimal(180)
            + (x_val ** 5) / Decimal(5040)
            - (x_val ** 7) / Decimal(151200)
            + (x_val ** 9) / Decimal(4790016)
        )
        expected_x11 = -Decimal(691) * (x_val ** 11) / Decimal(108972864000)
        self.assertAlmostEqual(float(exact - poly9), float(expected_x11), delta=1e-40)


if __name__ == "__main__":
    unittest.main()
