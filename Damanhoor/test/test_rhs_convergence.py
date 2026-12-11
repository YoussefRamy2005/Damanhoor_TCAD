import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from DC_Suite.DC_Sweep import DCSweep
from Mesh.Interface_handling import InterfaceHandler
from Mesh.Property_Assigner import PropertyAssigner
from Mesh.mesher import DeviceMesher
from Physics import constants
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from solver.Boundaries.Boundary_Manager import BoundaryManager
from solver.Device_State import DeviceState
from solver.Engines.Gummel.Gummel_Orchestrator import GummelOrchestrator
from solver.Engines.Gummel.Poisson_Engine import PoissonEngine
from solver.Engines.Newton.Electron_Newton import ElectronNewton
from solver.Engines.Newton.Hole_Newton import HoleNewton
from solver.Engines.Newton.Newton_Orchestrator import NewtonOrchestrator
from solver.Engines.Newton.Poisson_Newton import PoissonNewton
from solver.Engines.rhs_utils import (
    DEFAULT_CLIMIT,
    compute_carrier_floor,
    compute_carrier_x_errors,
    cv_area_um,
    evaluate_rhs_residual,
    format_silvaco_log,
    resolve_rhs_tolerance,
)
from solver.Initial_Guess.Thermal_Equilibrium import ThermalEquilibrium
from solver.tcad_adapter import TCADDataAdapter


class RHSConvergenceTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def _build_pn_diode(
        self,
        *,
        linear_impact_ionization=False,
        srh_recombination=True,
        schottky_anode=False,
    ):
        mesh = DeviceMesher()
        mesh.add_x_region(start=0.0, end=1.0, h1=0.1, ratio=1.0)
        mesh.add_y_region(start=0.0, end=0.4, h1=0.1, ratio=1.0)
        mesh.add_device_region("Silicon", 0.0, 1.0, 0.0, 0.4)
        if schottky_anode:
            mesh.add_doping_region("N", 1e16, 0.0, 1.0, 0.0, 0.4)
            mesh.add_contact(
                "Anode", 0.0, 0.0, 0.0, 0.4, type="schottky", workfunction=4.87, v_surf_config=True
            )
        else:
            mesh.add_doping_region("P", 1e16, 0.0, 0.5, 0.0, 0.4)
            mesh.add_doping_region("N", 1e16, 0.5, 1.0, 0.0, 0.4)
            mesh.add_contact("Anode", 0.0, 0.0, 0.0, 0.4, type="ohmic")
        mesh.add_contact("Cathode", 1.0, 1.0, 0.0, 0.4, type="ohmic")

        physics = PhysicsEngine(
            PhysicsConfig(
                field_dependent_mobility=False,
                srh_recombination=srh_recombination,
                con_srh_recombination=False,
                linear_impact_ionization=linear_impact_ionization,
            )
        )
        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh).process_interfaces()
            adapter = TCADDataAdapter(mesh)

        payload = adapter.get_solver_payload()
        state = DeviceState(payload)
        boundaries = BoundaryManager(payload, physics)
        boundaries.initialize_device_boundaries(state)
        with redirect_stdout(StringIO()):
            ThermalEquilibrium(physics).solve_equilibrium(state)
        return adapter, physics, state, boundaries

    def test_rhs_utils_tolerance_area_and_evaluation(self):
        lin_neg, log_neg = resolve_rhs_tolerance(-26.0)
        self.assertAlmostEqual(lin_neg, 1e-26)
        self.assertEqual(log_neg, -26.0)

        lin_pos, log_pos = resolve_rhs_tolerance(1e-18)
        self.assertEqual(lin_pos, 1e-18)
        self.assertAlmostEqual(log_pos, -18.0)

        class DummyState:
            cv_x = np.array([1e-4, 0.0])
            cv_y = np.array([2e-4, 2e-4])

        np.testing.assert_allclose(cv_area_um(DummyState()), [2e-12, 2e-12])

        area = np.array([1e-12, 1e-12])
        err, ok = evaluate_rhs_residual([1e-8, 0.0], area, 1e-18, scale=None, rtol=0.0)
        self.assertAlmostEqual(err, 1e-20)
        self.assertTrue(ok)

        err, ok = evaluate_rhs_residual([1e-5, 0.0], area, 1e-18, scale=None, rtol=0.0)
        self.assertAlmostEqual(err, 1e-17)
        self.assertFalse(ok)

        # Hybrid relative guard allows float64 roundoff proportional to local equation scale
        err, ok = evaluate_rhs_residual(
            [1e-2, 0.0], area, 1e-18, scale=np.array([1e10, 1.0]), rtol=1e-11
        )
        self.assertAlmostEqual(err, 1e-14)
        self.assertTrue(ok)

        # Non-finite residual is rejected cleanly
        err_inf, ok_inf = evaluate_rhs_residual([np.nan, 0.0], area, 1e-18)
        self.assertEqual(err_inf, float("inf"))
        self.assertFalse(ok_inf)
        self.assertEqual(format_silvaco_log(err_inf, 1e-18), "  inf ")
        self.assertEqual(format_silvaco_log(1e-20, 1e-25, converged=True), "-20.0*")

    def test_atlas_carrier_floor_formula_temperature_and_schottky(self):
        # 1. Exact ATLAS Manual p. 1088 Eqs. 20-2 & 20-3: C0 = CLIMIT * (Nc * Nv)^(1/4)
        _, physics, state, _ = self._build_pn_diode()
        expected_c0 = DEFAULT_CLIMIT * (physics.Nc * physics.Nv) ** 0.25
        floor = compute_carrier_floor(state, physics)
        self.assertEqual(floor.shape, (state.non_oxide_idx.size,))
        np.testing.assert_allclose(floor, expected_c0, rtol=1e-12)

        # Custom climit and explicit clim_dd override
        np.testing.assert_allclose(
            compute_carrier_floor(state, physics, climit=1.0),
            (physics.Nc * physics.Nv) ** 0.25,
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            compute_carrier_floor(state, physics, clim_dd=1.0e8),
            1.0e8,
            rtol=0.0,
        )
        with self.assertRaises(ValueError):
            compute_carrier_floor(state, physics, climit=0.0)
        with self.assertRaises(ValueError):
            compute_carrier_floor(state, physics, clim_dd=-1.0)

        # 2. Temperature scaling: at 77 K, Nc and Nv scale by (T/300)^1.5 so c* scales by (T/300)^0.75
        constants.SimState.update_temperature(77.0)
        _, physics_77, state_77, _ = self._build_pn_diode()
        floor_77 = compute_carrier_floor(state_77, physics_77)
        expected_77 = DEFAULT_CLIMIT * (physics_77.Nc * physics_77.Nv) ** 0.25
        np.testing.assert_allclose(floor_77, expected_77, rtol=1e-12)
        self.assertAlmostEqual(
            float(floor_77[0] / floor[0]), (77.0 / 300.0) ** 0.75, places=10
        )
        constants.SimState.update_temperature(300.0)

        # 3. Legacy payload (Nc=None, Nv=None) falls back cleanly to physics_engine.Nc/Nv,
        #    and oxide nodes (Nc=Nv=0) never cause NaN in carrier X-norm.
        class DummyMOSState:
            non_oxide_idx = np.array([1, 2])
            Nc = np.array([0.0, 2.8e19, 1.0e18])
            Nv = np.array([0.0, 1.04e19, 2.0e18])
            schottky_vsurf_true_nodes = np.array([], dtype=int)
            schottky_vsurf_mask = np.array([], dtype=bool)

        mos = DummyMOSState()
        mos_floor = compute_carrier_floor(mos)
        expected_mos = DEFAULT_CLIMIT * (mos.Nc[1:] * mos.Nv[1:]) ** 0.25
        np.testing.assert_allclose(mos_floor, expected_mos, rtol=1e-12)

        n_curr = np.array([0.0, 1.0e5, 1.0e16])
        n_new = np.array([0.0, 1.0e5 + 1.0e10, 1.0e16 * 1.001])
        p_curr = np.array([0.0, 1.0e15, 1.0e5])
        p_new = np.array([0.0, 1.0e15, 1.0e5 + 2.0e10])
        err_n, err_p = compute_carrier_x_errors(mos, n_curr, p_curr, n_new, p_new, mos_floor)
        self.assertTrue(np.isfinite(err_n) and np.isfinite(err_p))
        self.assertAlmostEqual(err_n, 1e-3, places=12)
        self.assertAlmostEqual(err_p, 2.0e10 / expected_mos[1], places=12)

        mos.Nc = None
        mos.Nv = None
        np.testing.assert_allclose(compute_carrier_floor(mos, physics), expected_c0, rtol=1e-12)

        # 4. Active Schottky thermionic-emission nodes still enforce exact relative scaling below CLIM.DD
        _, physics_s, state_s, _ = self._build_pn_diode(schottky_anode=True)
        floor_s = compute_carrier_floor(state_s, physics_s)
        s_idx = state_s.schottky_vsurf_true_nodes
        self.assertGreater(s_idx.size, 0)
        n0 = state_s.n.copy()
        n1 = state_s.n.copy()
        # Perturb only a low-density active Schottky node by 50% (well below CLIM.DD ~4e13)
        n0[s_idx] = 1.0e6
        n1[s_idx] = 1.5e6
        state_s.schottky_n_bnd[:] = 1.0e6
        err_n_s, _ = compute_carrier_x_errors(state_s, n0, state_s.p, n1, state_s.p, floor_s)
        self.assertAlmostEqual(err_n_s, 0.5, places=12)

    def test_newton_and_continuity_residual_parity(self):
        for schottky in (False, True):
            with self.subTest(schottky=schottky):
                adapter, physics, state, boundaries = self._build_pn_diode(
                    linear_impact_ionization=not schottky,
                    srh_recombination=True,
                    schottky_anode=schottky,
                )
                adapter.contacts["ANODE"]["voltage"] = 0.25
                boundaries.apply_bias(state)
                state.phi += np.linspace(0.0, 0.15, state.N_unk)
                state.phi[state.ohmic_nodes] = state.ohmic_phi_bnd
                if state.schottky_contact_nodes.size:
                    state.phi[state.schottky_contact_nodes] = state.schottky_phi_bnd + 0.25
                state.n *= 1.15
                state.p *= 0.85

                pn = PoissonNewton(physics, "QUASI_FERMI", state)
                en = ElectronNewton(physics, "QUASI_FERMI", state)
                hn = HoleNewton(physics, "QUASI_FERMI", state)

                F_psi_eq, _ = pn.compute_equation(state)
                F_n_eq, _ = en.compute_equation(state)
                F_p_eq, _ = hn.compute_equation(state)

                F_psi_res, scale_psi = pn.compute_residual(state)
                F_n_res, scale_n = en.compute_residual(state)
                F_p_res, scale_p = hn.compute_residual(state)

                np.testing.assert_array_equal(F_psi_res, F_psi_eq)
                np.testing.assert_array_equal(F_n_res, F_n_eq)
                np.testing.assert_array_equal(F_p_res, F_p_eq)
                self.assertTrue(np.all(scale_psi >= 0.0))
                self.assertTrue(np.all(scale_n >= 0.0))
                self.assertTrue(np.all(scale_p >= 0.0))

                gummel = GummelOrchestrator(state, physics, "LINEAR", adapter)
                F_n_gum, _ = gummel.continuity_engine.compute_electron_residual(
                    state, state.phi, state.n, state.p
                )
                F_p_gum, _ = gummel.continuity_engine.compute_hole_residual(
                    state, state.phi, state.n, state.p
                )
                np.testing.assert_allclose(F_n_gum, F_n_eq, rtol=1e-9, atol=1e-25)
                np.testing.assert_allclose(F_p_gum, F_p_eq, rtol=1e-9, atol=1e-25)

    def test_poisson_gummel_step_requires_rhs_convergence(self):
        adapter, physics, state, boundaries = self._build_pn_diode()
        adapter.contacts["ANODE"]["voltage"] = 0.5
        boundaries.apply_bias(state)

        poisson = PoissonEngine(physics)
        # Loosen tol_x so inner_err_phi passes immediately on iter 1, while impossible tol_rhs forces all max_iter.
        with redirect_stdout(StringIO()):
            poisson.solve_gummel_step(
                state,
                state.phi.copy(),
                state.n.copy(),
                state.p.copy(),
                max_iter=3,
                tol_x=10.0,
                tol_rhs=-60.0,
                tol_rhs_rel=0.0,
            )

        self.assertEqual(poisson.print_counter, 4)
        self.assertFalse(poisson.last_rhs_converged)

    def test_gummel_loop_does_not_stop_when_rhs_residual_is_unconverged(self):
        adapter, physics, state, boundaries = self._build_pn_diode()
        adapter.contacts["ANODE"]["voltage"] = 0.2
        boundaries.apply_bias(state)

        gummel = GummelOrchestrator(state, physics, "LINEAR", adapter)
        orig_res = gummel.continuity_engine.compute_electron_residual
        calls = []

        def persistent_bad_res(st, phi, n, p):
            calls.append(1)
            F_n, scale = orig_res(st, phi, n, p)
            return F_n + 1e2, scale

        with patch.object(
            gummel.continuity_engine, "compute_electron_residual", side_effect=persistent_bad_res
        ):
            with redirect_stdout(StringIO()):
                gummel.solve_gummel_loop(max_iter=3, tol_phi=10.0, tol_n=10.0, tol_p=10.0)

        self.assertTrue(gummel.iterations_lim_reached)
        self.assertEqual(len(calls), 3)

        # Fail RHS on iter 1 only, then return real residual on iter 2 -> forces extra iteration
        adapter2, physics2, state2, boundaries2 = self._build_pn_diode()
        adapter2.contacts["ANODE"]["voltage"] = 0.2
        boundaries2.apply_bias(state2)
        gummel2 = GummelOrchestrator(state2, physics2, "LINEAR", adapter2)
        orig_res2 = gummel2.continuity_engine.compute_electron_residual
        iter_calls = []

        def bad_once(st, phi, n, p):
            iter_calls.append(1)
            F_n, scale = orig_res2(st, phi, n, p)
            if len(iter_calls) == 1:
                return F_n + 1e2, scale
            return F_n, scale

        with patch.object(
            gummel2.continuity_engine, "compute_electron_residual", side_effect=bad_once
        ):
            with redirect_stdout(StringIO()):
                gummel2.solve_gummel_loop(max_iter=10, tol_phi=10.0, tol_n=10.0, tol_p=10.0)

        self.assertFalse(gummel2.iterations_lim_reached)
        self.assertGreaterEqual(len(iter_calls), 2)

    def test_newton_loop_does_not_stop_when_rhs_residual_is_unconverged(self):
        adapter, physics, state, boundaries = self._build_pn_diode()
        adapter.contacts["ANODE"]["voltage"] = 0.2
        boundaries.apply_bias(state)

        newton = NewtonOrchestrator(state, physics, "QUASI_FERMI", adapter)
        orig_res = newton.electron_engine.compute_residual
        calls = []

        def persistent_bad_res(st):
            calls.append(1)
            F_n, scale = orig_res(st)
            return F_n + 1e2, scale

        with patch.object(
            newton.electron_engine, "compute_residual", side_effect=persistent_bad_res
        ):
            with redirect_stdout(StringIO()):
                newton.solve_newton_loop(max_iter=3, tol_phi=10.0, tol_n_var=10.0, tol_p_var=10.0)

        self.assertTrue(newton.iterations_lim_reached)
        self.assertEqual(len(calls), 3)

        # Fail RHS on iter 1 only, then return real residual on iter 2 -> forces extra iteration
        adapter2, physics2, state2, boundaries2 = self._build_pn_diode()
        adapter2.contacts["ANODE"]["voltage"] = 0.2
        boundaries2.apply_bias(state2)
        newton2 = NewtonOrchestrator(state2, physics2, "QUASI_FERMI", adapter2)
        orig_res2 = newton2.electron_engine.compute_residual
        iter_calls = []

        def bad_once(st):
            iter_calls.append(1)
            F_n, scale = orig_res2(st)
            if len(iter_calls) == 1:
                return F_n + 1e2, scale
            return F_n, scale

        with patch.object(
            newton2.electron_engine, "compute_residual", side_effect=bad_once
        ):
            with redirect_stdout(StringIO()):
                newton2.solve_newton_loop(max_iter=10, tol_phi=10.0, tol_n_var=10.0, tol_p_var=10.0)

        self.assertFalse(newton2.iterations_lim_reached)
        self.assertGreaterEqual(len(iter_calls), 2)

    def test_pn_diode_and_high_doping_mosfet_converge_with_rhs_checks(self):
        # 1. PN diode in Gummel and Newton
        for method, var in (("gummel", "LINEAR"), ("newton", "QUASI_FERMI")):
            with self.subTest(method=method, var=var):
                adapter, physics, _, _ = self._build_pn_diode()
                sweeper = DCSweep(adapter=adapter, solving_method=method, physics_engine=physics)
                with redirect_stdout(StringIO()):
                    pts = sweeper.run_sweep("Anode", 0.0, 0.5, num_steps=2, solving_variable=var)
                self.assertEqual(len(pts), 3)
                final_state = pts[-1]["state_data"]
                pn = PoissonNewton(physics, "LINEAR", final_state)
                en = ElectronNewton(physics, "LINEAR", final_state)
                hn = HoleNewton(physics, "LINEAR", final_state)
                area = cv_area_um(final_state)
                for eng in (pn, en, hn):
                    F, _ = eng.compute_residual(final_state)
                    self.assertLess(np.max(np.abs(F) * area), 1e-18)

        # 2. High-doping (Nd=1e22) MOSFET with field-dependent mobility
        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 1.0, 0.1, 1.0)
        mesh.add_x_region(1.0, 2.0, 0.1, 1.0)
        mesh.add_x_region(2.0, 3.0, 0.1, 1.0)
        mesh.add_y_region(-0.025, 0.0, 0.005, 1.0)
        mesh.add_y_region(0.0, 1.0, 0.005, method="erfc", center=0.0, h_max=0.2, encroach=3.0)
        mesh.add_device_region("Oxide", 1.0, 2.0, -0.025, 0.0)
        mesh.add_device_region("Silicon", 0.0, 3.0, 0.0, 1.0)
        mesh.add_doping_region("P", 1e16, 0.0, 3.0, 0.0, 1.0)
        mesh.add_doping_region("N", 1e22, 0.0, 1.0, 0.0, 0.2)
        mesh.add_doping_region("N", 1e22, 2.0, 3.0, 0.0, 0.2)
        mesh.add_contact("Source", 0.0, 1.0, 0.0, 0.0, type="ohmic")
        mesh.add_contact("Drain", 2.0, 3.0, 0.0, 0.0, type="ohmic")
        mesh.add_contact("Gate", 1.0, 2.0, -0.025, -0.025, type="ohmic")
        mesh.add_contact("Bulk", 0.0, 3.0, 1.0, 1.0, type="ohmic")

        physics = PhysicsEngine(
            PhysicsConfig(
                doping_dependent_mobility=True,
                field_dependent_mobility=True,
                con_srh_recombination=True,
            )
        )
        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh).process_interfaces()
            adapter = TCADDataAdapter(mesh)

        payload = adapter.get_solver_payload()
        state = DeviceState(payload)
        bm = BoundaryManager(payload, physics)
        bm.initialize_device_boundaries(state)
        with redirect_stdout(StringIO()):
            ThermalEquilibrium(physics).solve_equilibrium(state)
        adapter.contacts["DRAIN"]["voltage"] = 0.05
        adapter.contacts["GATE"]["voltage"] = 1.0
        bm.apply_bias(state)

        newton = NewtonOrchestrator(state, physics, "QUASI_FERMI", adapter)
        with redirect_stdout(StringIO()):
            newton.solve_newton_loop(max_iter=25)

        self.assertFalse(newton.iterations_lim_reached)
        self.assertTrue(all(np.isfinite(err) for err in newton.last_rhs_errors))
        self.assertLess(newton.last_rhs_errors[0], 1e-25)
        self.assertLess(newton.last_rhs_errors[1], 1e-11)
        self.assertLess(newton.last_rhs_errors[2], 1e-17)


if __name__ == "__main__":
    unittest.main()
