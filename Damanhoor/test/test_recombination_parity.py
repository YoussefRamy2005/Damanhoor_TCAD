import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from DC_Suite.DC_Sweep import DCSweep
from Mesh.Interface_handling import InterfaceHandler
from Mesh.Property_Assigner import PropertyAssigner
from Mesh.mesher import DeviceMesher
from Physics import constants
from Physics.materials import silicon
from Physics.models_config import PhysicsConfig
from Physics.physical_models.recombination import (
    calculate_Auger_recombination_newton,
    calculate_auger_recombination,
    calculate_direct_recombination,
    calculate_direct_recombination_newton,
    calculate_srh_recombination,
)
from Physics.physics_engine import PhysicsEngine
from solver.tcad_adapter import TCADDataAdapter


class RecombinationParityTests(unittest.TestCase):
    """Tests for Gummel/Newton recombination model parity and unscaled particle-rate contract."""

    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def test_direct_auger_and_combined_rates_are_unscaled_and_match_gummel_newton(self):
        n = np.array([1.0e14, 2.5e17, 8.0e18])
        p = np.array([5.0e15, 4.0e16, 3.0e18])
        nie = np.array([1.0e10, 1.45e10, 2.0e10])
        tau_n = np.full_like(n, 1.0e-7)
        tau_p = np.full_like(p, 2.0e-7)

        configs = [
            PhysicsConfig(
                con_srh_recombination=False,
                srh_recombination=False,
                direct_recombination=True,
                auger_recombination=False,
            ),
            PhysicsConfig(
                con_srh_recombination=False,
                srh_recombination=False,
                direct_recombination=False,
                auger_recombination=True,
            ),
            PhysicsConfig(
                con_srh_recombination=False,
                srh_recombination=True,
                direct_recombination=True,
                auger_recombination=True,
            ),
        ]

        for cfg in configs:
            with self.subTest(
                srh=cfg.srh_recombination,
                direct=cfg.direct_recombination,
                auger=cfg.auger_recombination,
            ):
                engine = PhysicsEngine(cfg)
                diag_n, b_n = engine.get_recombination(n, p, nie, tau_n, tau_p, carrier_type="n")
                diag_p, b_p = engine.get_recombination(n, p, nie, tau_n, tau_p, carrier_type="p")
                R_newton, dR_dn, dR_dp = engine.get_newton_recombination(n, p, nie, tau_n, tau_p)

                # Unscaled positivity of Gummel matrix/RHS split for non-negative carrier densities
                self.assertTrue(np.all(diag_n >= 0.0))
                self.assertTrue(np.all(diag_p >= 0.0))
                self.assertTrue(np.all(b_n >= 0.0))
                self.assertTrue(np.all(b_p >= 0.0))

                # Exact unscaled particle-rate parity (no factor of q in physics engine)
                np.testing.assert_allclose(diag_n * n - b_n, R_newton, rtol=1e-12, atol=0.0)
                np.testing.assert_allclose(diag_p * p - b_p, R_newton, rtol=1e-12, atol=0.0)

                # Finite-difference check on analytical Newton derivatives
                for idx in range(n.size):
                    eps_n = n[idx] * 1e-6
                    dn_vec = np.zeros_like(n)
                    dn_vec[idx] = eps_n
                    R_np, _, _ = engine.get_newton_recombination(n + dn_vec, p, nie, tau_n, tau_p)
                    R_nm, _, _ = engine.get_newton_recombination(n - dn_vec, p, nie, tau_n, tau_p)
                    fd_dn = (R_np[idx] - R_nm[idx]) / (2.0 * eps_n)
                    self.assertAlmostEqual(dR_dn[idx], fd_dn, delta=abs(fd_dn) * 1e-6)

                    eps_p = p[idx] * 1e-6
                    dp_vec = np.zeros_like(p)
                    dp_vec[idx] = eps_p
                    R_pp, _, _ = engine.get_newton_recombination(n, p + dp_vec, nie, tau_n, tau_p)
                    R_pm, _, _ = engine.get_newton_recombination(n, p - dp_vec, nie, tau_n, tau_p)
                    fd_dp = (R_pp[idx] - R_pm[idx]) / (2.0 * eps_p)
                    self.assertAlmostEqual(dR_dp[idx], fd_dp, delta=abs(fd_dp) * 1e-6)

        # Verify exact unscaled closed-form values against material constants
        expected_direct = silicon.C_direct * (n * p - nie**2)
        R_dir, _, _ = calculate_direct_recombination_newton(n, p, nie)
        np.testing.assert_allclose(R_dir, expected_direct, rtol=1e-14, atol=0.0)

        expected_auger = (silicon.Cn_auger * n + silicon.Cp_auger * p) * (n * p - nie**2)
        R_aug, _, _ = calculate_Auger_recombination_newton(n, p, nie)
        np.testing.assert_allclose(R_aug, expected_auger, rtol=1e-14, atol=0.0)

    def test_integer_inputs_and_invalid_carrier_type_handling(self):
        n_int = np.array([1000, 2000], dtype=int)
        p_int = np.array([3000, 4000], dtype=int)
        nie_int = np.array([100, 100], dtype=int)
        tau_int = np.array([1, 1], dtype=int)

        engine = PhysicsEngine(
            PhysicsConfig(
                con_srh_recombination=False,
                srh_recombination=True,
                direct_recombination=True,
                auger_recombination=True,
            )
        )
        diag_n, b_n = engine.get_recombination(n_int, p_int, nie_int, tau_int, tau_int, "n")
        R_tot, dR_dn, dR_dp = engine.get_newton_recombination(n_int, p_int, nie_int, tau_int, tau_int)
        self.assertEqual(diag_n.dtype, np.dtype(float))
        self.assertEqual(b_n.dtype, np.dtype(float))
        self.assertEqual(R_tot.dtype, np.dtype(float))
        np.testing.assert_allclose(diag_n * n_int - b_n, R_tot, rtol=1e-12)

        for helper, args in (
            (calculate_srh_recombination, (n_int, p_int, nie_int, tau_int, tau_int, "invalid")),
            (calculate_direct_recombination, (n_int, p_int, nie_int, "invalid")),
            (calculate_auger_recombination, (n_int, p_int, nie_int, "invalid")),
        ):
            with self.assertRaises(ValueError):
                helper(*args)

    def _run_pn_diode(self, method, *, direct=False, auger=False, doping=1e18):
        config = PhysicsConfig(
            field_dependent_mobility=False,
            con_srh_recombination=False,
            srh_recombination=False,
            direct_recombination=direct,
            auger_recombination=auger,
            bgn_KLAASSEN=False,
        )
        physics = PhysicsEngine(config)
        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 1.0, 0.05, 1.0)
        mesh.add_y_region(0.0, 0.2, 0.1, 1.0)
        mesh.add_device_region("silicon", 0.0, 1.0, 0.0, 0.2)
        mesh.add_doping_region("p", doping, 0.0, 0.5, 0.0, 0.2)
        mesh.add_doping_region("n", doping, 0.5, 1.0, 0.0, 0.2)
        mesh.add_contact("anode", 0.0, 0.0, 0.0, 0.2, type="ohmic")
        mesh.add_contact("cathode", 1.0, 1.0, 0.0, 0.2, type="ohmic")
        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh).process_interfaces()
            adapter = TCADDataAdapter(mesh)
            sweeper = DCSweep(adapter=adapter, solving_method=method, physics_engine=physics)
            points = sweeper.run_sweep("anode", 0.0, 0.8, 8, solving_variable="logarithmic")
            _, current = sweeper.extract_iv_data(points, "anode")
        return points, current

    def test_pn_diode_direct_recombination_agrees_between_gummel_and_newton(self):
        _, j_off_newton = self._run_pn_diode("newton", direct=False, auger=False)
        _, j_dir_newton = self._run_pn_diode("newton", direct=True, auger=False)
        _, j_dir_gummel = self._run_pn_diode("gummel", direct=True, auger=False)

        # Direct recombination must noticeably increase forward current in Newton (previously omitted)
        self.assertGreater(j_dir_newton[-1], j_off_newton[-1])
        np.testing.assert_allclose(j_dir_newton[4:], j_dir_gummel[4:], rtol=1e-4, atol=1e-18)

    def test_pn_diode_auger_recombination_agrees_between_gummel_and_newton(self):
        _, j_off_newton = self._run_pn_diode("newton", direct=False, auger=False, doping=5e18)
        points_newton, j_aug_newton = self._run_pn_diode("newton", direct=False, auger=True, doping=5e18)
        _, j_aug_gummel = self._run_pn_diode("gummel", direct=False, auger=True, doping=5e18)

        # Auger recombination must run in Gummel without ValueError, increase forward current, and match Newton
        self.assertGreater(j_aug_newton[-1], j_off_newton[-1])
        np.testing.assert_allclose(j_aug_newton[4:], j_aug_gummel[4:], rtol=1e-4, atol=5e-18)

        # Verify solver-level q-scaling parity on continuity residuals at the converged bias state
        from solver.Engines.Gummel.Continuity_Engine import ContinuityEngine
        from solver.Engines.Newton.Electron_Newton import ElectronNewton
        from solver.Engines.Newton.Hole_Newton import HoleNewton

        combined_engine = PhysicsEngine(
            PhysicsConfig(
                field_dependent_mobility=False,
                con_srh_recombination=False,
                srh_recombination=True,
                direct_recombination=True,
                auger_recombination=True,
                bgn_KLAASSEN=False,
            )
        )
        state = points_newton[-1]["state_data"]
        cont = ContinuityEngine(combined_engine)
        e_newton = ElectronNewton(combined_engine, "LOGARITHMIC", state)
        h_newton = HoleNewton(combined_engine, "LOGARITHMIC", state)

        fn_gummel, scale_n_gum = cont.compute_electron_residual(state, state.phi, state.n, state.p)
        fp_gummel, scale_p_gum = cont.compute_hole_residual(state, state.phi, state.n, state.p)
        fn_newton, scale_n_newt = e_newton.compute_residual(state)
        fp_newton, scale_p_newt = h_newton.compute_residual(state)

        # CSR matvec vs vectorized sum order differs only at machine-epsilon * transport term scale
        self.assertTrue(np.all(np.abs(fn_gummel - fn_newton) <= 1e-12 * np.maximum(scale_n_newt, 1e-30)))
        self.assertTrue(np.all(np.abs(fp_gummel - fp_newton) <= 1e-12 * np.maximum(scale_p_newt, 1e-30)))
        np.testing.assert_allclose(fn_gummel, fn_newton, rtol=1e-6, atol=1e-12)
        np.testing.assert_allclose(fp_gummel, fp_newton, rtol=1e-6, atol=1e-12)
        self.assertTrue(np.all(scale_n_gum >= 0.0))
        self.assertTrue(np.all(scale_p_gum >= 0.0))


if __name__ == "__main__":
    unittest.main()
