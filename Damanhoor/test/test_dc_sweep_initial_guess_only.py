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
from solver.Initial_Guess.Thermal_Equilibrium import ThermalEquilibrium
from solver.tcad_adapter import TCADDataAdapter


class DCSweepInitialGuessOnlyTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def _build_pn_sweeper(self, carrier_statistics="boltzmann"):
        config = PhysicsConfig(carrier_statistics=carrier_statistics)
        physics = PhysicsEngine(config)

        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 2.0, 0.1, 1.0)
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

        sweeper = DCSweep(adapter=adapter, solving_method="newton", physics_engine=physics)
        return sweeper

    def test_initial_guess_only_converges_and_skips_dd_solver(self):
        for stats in ("boltzmann", "fermi"):
            with self.subTest(carrier_statistics=stats):
                sweeper = self._build_pn_sweeper(carrier_statistics=stats)

                with patch("solver.Device_Solver.SolverDirector") as mock_director:
                    with redirect_stdout(StringIO()):
                        results = sweeper.run_sweep(initial_guess_only=True)

                mock_director.assert_not_called()
                self.assertEqual(len(results), 1)
                self.assertEqual(results[0]["voltage"], 0.0)
                state = results[0]["state_data"]
                self.assertTrue(np.all(np.isfinite(state.phi)))
                self.assertTrue(np.all(state.n > 0))
                self.assertTrue(np.all(state.p > 0))

    def test_initial_guess_only_with_sweep_arguments_ignores_bias_loop(self):
        sweeper = self._build_pn_sweeper(carrier_statistics="fermi")

        with patch("solver.Device_Solver.SolverDirector") as mock_director:
            with redirect_stdout(StringIO()):
                results = sweeper.run_sweep(
                    contact_name="Anode",
                    v_start=0.0,
                    v_stop=0.5,
                    num_steps=5,
                    initial_guess_only=True,
                )

        mock_director.assert_not_called()
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["voltage"], 0.0)

    def test_initial_guess_only_does_not_store_state_when_not_converged(self):
        sweeper = self._build_pn_sweeper(carrier_statistics="boltzmann")

        with patch.object(ThermalEquilibrium, "solve_equilibrium", return_value=False) as mock_eq:
            with redirect_stdout(StringIO()):
                results = sweeper.run_sweep(initial_guess_only=True)

        mock_eq.assert_called_once()
        self.assertEqual(results, [])

    def test_validation_when_initial_guess_only_is_false(self):
        sweeper = self._build_pn_sweeper(carrier_statistics="boltzmann")

        with self.assertRaises(ValueError):
            sweeper.run_sweep(contact_name=None, v_start=0.0, v_stop=0.0, num_steps=0)

        with self.assertRaises(ValueError):
            sweeper.run_sweep(contact_name="Anode", v_start=0.0, v_stop=0.0, num_steps=-1)

    def test_normal_sweep_still_runs_dd_solver(self):
        sweeper = self._build_pn_sweeper(carrier_statistics="boltzmann")

        with redirect_stdout(StringIO()):
            results = sweeper.run_sweep(
                contact_name="Anode",
                v_start=0.0,
                v_stop=0.0,
                num_steps=0,
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["voltage"], 0.0)


if __name__ == "__main__":
    unittest.main()
