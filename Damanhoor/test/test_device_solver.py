import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np

from DC_Suite.DC_Sweep import DCSweep
from Mesh.Interface_handling import InterfaceHandler
from Mesh.Property_Assigner import PropertyAssigner
from Mesh.mesher import DeviceMesher
from Physics import constants
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from solver.Device_Solver import DeviceSolver, SolveResult
from solver.Initial_Guess.Thermal_Equilibrium import ThermalEquilibrium
from solver.tcad_adapter import TCADDataAdapter


class DeviceSolverTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def _build_pn_device(self, carrier_statistics="boltzmann"):
        config = PhysicsConfig(
            carrier_statistics=carrier_statistics,
            field_dependent_mobility=False,
        )
        physics = PhysicsEngine(config)

        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 2.0, 0.2, 1.0)
        mesh.add_y_region(0.0, 0.5, 0.25, 1.0)
        mesh.add_device_region("Silicon", 0.0, 2.0, 0.0, 0.5)
        mesh.add_doping_region("P", 1e17, 0.0, 1.0, 0.0, 0.5)
        mesh.add_doping_region("N", 1e17, 1.0, 2.0, 0.0, 0.5)
        mesh.add_contact("Anode", 0.0, 0.0, 0.0, 0.5, type="ohmic")
        mesh.add_contact("Cathode", 2.0, 2.0, 0.0, 0.5, type="ohmic")

        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh).process_interfaces()
            adapter = TCADDataAdapter(mesh)

        return adapter, physics

    def test_solve_initial_guess_only_boltzmann_and_fermi_and_failure(self):
        for stats in ("boltzmann", "fermi"):
            with self.subTest(carrier_statistics=stats):
                adapter, physics = self._build_pn_device(carrier_statistics=stats)
                adapter.contacts["ANODE"]["voltage"] = 0.75
                solver = DeviceSolver(adapter, physics)

                with patch("solver.Device_Solver.SolverDirector") as mock_director:
                    with redirect_stdout(StringIO()):
                        result = solver.solve(initial_guess_only=True)

                mock_director.assert_not_called()
                self.assertIsInstance(result, SolveResult)
                self.assertTrue(result.converged)
                self.assertFalse(result.has_failed)
                self.assertIsNone(result.reason)
                self.assertEqual(result.state.contact_voltages, {"ANODE": 0.0, "CATHODE": 0.0})
                self.assertTrue(np.all(np.isfinite(result.state.phi)))
                self.assertTrue(np.all(result.state.n > 0.0))
                self.assertTrue(np.all(result.state.p > 0.0))
                self.assertEqual(adapter.contacts["ANODE"]["voltage"], 0.75)

        adapter, physics = self._build_pn_device()
        solver = DeviceSolver(adapter, physics)
        with patch.object(ThermalEquilibrium, "solve_equilibrium", return_value=False):
            with redirect_stdout(StringIO()):
                result = solver.solve(initial_guess_only=True)
        self.assertFalse(result.converged)
        self.assertTrue(result.stop_sweep)
        self.assertEqual(result.reason, "equilibrium_failed")

    def test_solve_steady_state_never_mutates_adapter_and_validates_contacts(self):
        adapter, physics = self._build_pn_device()
        adapter.contacts["ANODE"]["voltage"] = 0.15
        solver = DeviceSolver(adapter, physics, solving_method="newton", solving_variable="quasi_fermi")

        with self.assertRaises(ValueError):
            solver.solve(contact_voltages={"NONEXISTENT": 0.5})

        with redirect_stdout(StringIO()):
            eq_res = solver.solve(initial_guess_only=True)
            res_ok = solver.solve(
                contact_voltages={"anode": 0.3},
                initial_guess=eq_res.state,
            )

        self.assertTrue(res_ok.converged)
        self.assertEqual(res_ok.state.contact_voltages["ANODE"], 0.3)
        self.assertEqual(adapter.contacts["ANODE"]["voltage"], 0.15)

        with patch("solver.Device_Solver.SolverDirector") as mock_director:
            mock_director.return_value.solve.return_value = True
            with redirect_stdout(StringIO()):
                res_fail = solver.solve(
                    contact_voltages={"anode": 1.2},
                    initial_guess=res_ok.state,
                )

        self.assertFalse(res_fail.converged)
        self.assertEqual(res_fail.reason, "solver_failed")
        self.assertEqual(adapter.contacts["ANODE"]["voltage"], 0.15)

    def test_direct_device_solver_matches_dc_sweep_for_newton_and_gummel(self):
        for method, var in (("newton", "QUASI_FERMI"), ("gummel", "LINEAR")):
            with self.subTest(method=method, var=var):
                adapter_a, physics_a = self._build_pn_device()
                adapter_b, physics_b = self._build_pn_device()

                sweeper = DCSweep(adapter=adapter_a, solving_method=method, physics_engine=physics_a)
                solver = DeviceSolver(adapter_b, physics_b, solving_method=method, solving_variable=var)

                with redirect_stdout(StringIO()):
                    sweep_pts = sweeper.run_sweep("Anode", 0.0, 0.4, num_steps=2, solving_variable=var)

                    guess = None
                    direct_states = []
                    for v in (0.0, 0.2, 0.4):
                        res = solver.solve(
                            contact_voltages={"ANODE": v},
                            initial_guess=guess,
                        )
                        self.assertTrue(res.converged)
                        direct_states.append(res.state)
                        guess = res.state

                for pt, direct_state in zip(sweep_pts, direct_states):
                    np.testing.assert_allclose(direct_state.phi, pt["state_data"].phi, rtol=1e-12, atol=1e-12)
                    np.testing.assert_allclose(direct_state.n, pt["state_data"].n, rtol=1e-10, atol=1e-12)
                    np.testing.assert_allclose(direct_state.p, pt["state_data"].p, rtol=1e-10, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
