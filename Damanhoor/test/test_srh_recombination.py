import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Physics import constants
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from Physics.physical_models.recombination import (
    SRH_DENOM_FLOOR,
    calculate_SRH_recombination_newton,
    calculate_srh_recombination,
)


class SRHRecombinationTests(unittest.TestCase):
    """Regression tests for consistent Gummel/Newton SRH flooring (ECE-48)."""

    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def test_cryogenic_77k_avoids_1e20_distortion_and_matches_gummel_and_newton(self):
        constants.SimState.update_temperature(77.0)
        engine = PhysicsEngine(PhysicsConfig(srh_recombination=True, con_srh_recombination=False))
        ni_77 = float(engine.ni_base)

        n = np.array([1e-22, 1e-18, 1e10])
        p = np.array([1e-22, 1e-20, 1e-30])
        nie = np.full_like(n, ni_77)
        tau_n = np.full_like(n, 1e-7)
        tau_p = np.full_like(n, 1e-7)

        diag_n, b_n = engine.get_recombination(n, p, nie, tau_n, tau_p, carrier_type="n")
        diag_p, b_p = engine.get_recombination(n, p, nie, tau_n, tau_p, carrier_type="p")
        R_gummel_n = (diag_n * n - b_n) / constants.q
        R_gummel_p = (diag_p * p - b_p) / constants.q

        R_newton, dR_dn, dR_dp = engine.get_newton_recombination(n, p, nie, tau_n, tau_p)

        np.testing.assert_allclose(R_gummel_n, R_newton, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(R_gummel_p, R_newton, rtol=1e-12, atol=0.0)

        # At 77 K, true denominator at n=p=1e-22 is ~2e-27 << 1e-20; verify exact rate is preserved.
        expected_denom_0 = 1e-7 * (1e-22 + ni_77) + 1e-7 * (1e-22 + ni_77)
        expected_R_0 = (1e-22 * 1e-22 - ni_77**2) / expected_denom_0
        self.assertAlmostEqual(R_newton[0], expected_R_0, delta=abs(expected_R_0) * 1e-12)

        # Verify Newton analytical derivatives match finite differences in non-clamped 77 K regime.
        eps = n[1] * 1e-6
        R_n_plus, _, _ = calculate_SRH_recombination_newton(n + np.array([0.0, eps, 0.0]), p, nie, tau_n, tau_p)
        R_n_minus, _, _ = calculate_SRH_recombination_newton(n - np.array([0.0, eps, 0.0]), p, nie, tau_n, tau_p)
        fd_dR_dn = (R_n_plus[1] - R_n_minus[1]) / (2.0 * eps)
        self.assertAlmostEqual(dR_dn[1], fd_dR_dn, delta=max(abs(fd_dR_dn) * 1e-6, 1e-30))

        eps_p = p[1] * 1e-6
        R_p_plus, _, _ = calculate_SRH_recombination_newton(n, p + np.array([0.0, eps_p, 0.0]), nie, tau_n, tau_p)
        R_p_minus, _, _ = calculate_SRH_recombination_newton(n, p - np.array([0.0, eps_p, 0.0]), nie, tau_n, tau_p)
        fd_dR_dp = (R_p_plus[1] - R_p_minus[1]) / (2.0 * eps_p)
        self.assertAlmostEqual(dR_dp[1], fd_dR_dp, delta=max(abs(fd_dR_dp) * 1e-6, 1e-30))

    def test_clamped_regime_keeps_finite_rates_and_exact_clamped_derivatives(self):
        tau = np.array([1e-7, 1e-7])
        # Choose nie just below SRH_DENOM_FLOOR / tau so raw denom < SRH_DENOM_FLOOR when n=p=0
        nie_sub = 0.2 * (SRH_DENOM_FLOOR / 1e-7)
        n = np.array([0.0, 0.0])
        p = np.array([0.0, 1e-95])
        nie = np.array([nie_sub, 0.0])

        diag_n, b_n = calculate_srh_recombination(n, p, nie, tau, tau, carrier_type="n")
        R_newton, dR_dn, dR_dp = calculate_SRH_recombination_newton(n, p, nie, tau, tau)

        np.testing.assert_allclose((diag_n * n - b_n) / constants.q, R_newton, rtol=1e-12, atol=0.0)
        self.assertTrue(np.all(np.isfinite(R_newton)))
        self.assertTrue(np.all(np.isfinite(dR_dn)))
        self.assertTrue(np.all(np.isfinite(dR_dp)))
        # Clamped derivative w.r.t. n must be p / SRH_DENOM_FLOOR (0 at p=0), not O(1/tau).
        np.testing.assert_allclose(dR_dn, p / SRH_DENOM_FLOOR, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(dR_dp, n / SRH_DENOM_FLOOR, rtol=1e-12, atol=0.0)


if __name__ == "__main__":
    unittest.main()
