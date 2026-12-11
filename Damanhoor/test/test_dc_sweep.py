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


class DCSweepRobustnessTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def _build_pn_sweeper(self):
        config = PhysicsConfig(carrier_statistics="boltzmann")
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

        return DCSweep(adapter=adapter, solving_method="newton", physics_engine=physics)

    def test_invalid_num_steps_and_cutback_ratio_raise_without_mutating_contact(self):
        sweeper = self._build_pn_sweeper()
        sweeper.adapter.contacts["ANODE"]["voltage"] = 0.25

        with self.assertRaises(ValueError):
            sweeper.run_sweep(contact_name="Anode", v_start=0.0, v_stop=0.5, num_steps=-1)
        self.assertEqual(sweeper.adapter.contacts["ANODE"]["voltage"], 0.25)

        with self.assertRaises(ValueError):
            sweeper.run_sweep(
                contact_name="Anode",
                v_start=0.0,
                v_stop=0.5,
                num_steps=1,
                cutback_config=True,
                cutback_ratio=1,
            )
        self.assertEqual(sweeper.adapter.contacts["ANODE"]["voltage"], 0.25)

    def test_prepare_initial_state_failure_aborts_without_solving_and_restores_voltage(self):
        sweeper = self._build_pn_sweeper()
        sweeper.adapter.contacts["ANODE"]["voltage"] = 0.3

        with patch.object(ThermalEquilibrium, "solve_equilibrium", return_value=False) as mock_eq, \
                patch("DC_Suite.DC_Sweep.SolverDirector") as mock_director:
            with redirect_stdout(StringIO()):
                results = sweeper.run_sweep(
                    contact_name="Anode",
                    v_start=0.5,
                    v_stop=1.0,
                    num_steps=2,
                    cutback_config=True,
                    max_cutback=4,
                )

        self.assertEqual(results, [])
        mock_eq.assert_called_once()
        mock_director.return_value.solve.assert_not_called()
        self.assertEqual(sweeper.adapter.contacts["ANODE"]["voltage"], 0.3)

    def test_cutback_idx0_at_zero_volts_does_not_repeat_identical_voltage(self):
        sweeper = self._build_pn_sweeper()
        sweeper.adapter.contacts["ANODE"]["voltage"] = 0.2
        attempted = []

        def fake_solve(state):
            attempted.append(sweeper.adapter.contacts["ANODE"]["voltage"])
            return True

        with patch("DC_Suite.DC_Sweep.SolverDirector") as mock_director:
            mock_director.return_value.solve.side_effect = fake_solve
            with redirect_stdout(StringIO()):
                results = sweeper.run_sweep(
                    contact_name="Anode",
                    v_start=0.0,
                    v_stop=0.5,
                    num_steps=1,
                    cutback_config=True,
                    max_cutback=4,
                )

        self.assertEqual(results, [])
        self.assertEqual(attempted, [0.0])
        self.assertEqual(sweeper.adapter.contacts["ANODE"]["voltage"], 0.2)

    def test_cutback_idx0_uses_ext_initial_guess_bias_when_jumping_forward(self):
        sweeper = self._build_pn_sweeper()

        with redirect_stdout(StringIO()):
            base_results = sweeper.run_sweep(
                contact_name="Anode",
                v_start=0.0,
                v_stop=0.2,
                num_steps=2,
            )
        guess_at_02 = base_results[-1]["state_data"]
        self.assertAlmostEqual(guess_at_02.contact_voltages["ANODE"], 0.2)

        attempted = []

        def fake_solve(state):
            v = sweeper.adapter.contacts["ANODE"]["voltage"]
            attempted.append(v)
            # Fail the initial jump to 0.6 V, then succeed once cut back toward 0.2 V.
            return len(attempted) == 1

        with patch("DC_Suite.DC_Sweep.SolverDirector") as mock_director:
            mock_director.return_value.solve.side_effect = fake_solve
            with redirect_stdout(StringIO()):
                results = sweeper.run_sweep(
                    contact_name="Anode",
                    v_start=0.6,
                    v_stop=0.8,
                    num_steps=1,
                    cutback_config=True,
                    cutback_ratio=2,
                    max_cutback=4,
                    ext_initial_guess=guess_at_02,
                )

        # Midpoint between ext_initial_guess bias (0.2 V) and v_start (0.6 V) is 0.4 V, not 0.3 V.
        self.assertEqual(attempted, [0.6, 0.4, 0.6, 0.8])
        self.assertEqual([r["voltage"] for r in results], [0.4, 0.6, 0.8])
        self.assertAlmostEqual(sweeper.adapter.contacts["ANODE"]["voltage"], 0.8)

    def test_cutback_idx0_aborts_when_ext_initial_guess_matches_v_start(self):
        sweeper = self._build_pn_sweeper()

        with redirect_stdout(StringIO()):
            base_results = sweeper.run_sweep(
                contact_name="Anode",
                v_start=0.0,
                v_stop=0.2,
                num_steps=2,
            )
        guess_at_02 = base_results[-1]["state_data"]
        attempted = []

        def fake_solve(state):
            attempted.append(sweeper.adapter.contacts["ANODE"]["voltage"])
            return True

        with patch("DC_Suite.DC_Sweep.SolverDirector") as mock_director:
            mock_director.return_value.solve.side_effect = fake_solve
            with redirect_stdout(StringIO()):
                results = sweeper.run_sweep(
                    contact_name="Anode",
                    v_start=0.2,
                    v_stop=0.6,
                    num_steps=2,
                    cutback_config=True,
                    max_cutback=4,
                    ext_initial_guess=guess_at_02,
                )

        self.assertEqual(results, [])
        self.assertEqual(attempted, [0.2])
        self.assertAlmostEqual(sweeper.adapter.contacts["ANODE"]["voltage"], 0.2)

    def test_cutback_idx0_uses_ext_initial_guess_bias_over_stale_adapter_voltage(self):
        sweeper = self._build_pn_sweeper()
        with redirect_stdout(StringIO()):
            eq_results = sweeper.run_sweep(initial_guess_only=True)
        eq_state = eq_results[0]["state_data"]

        # Simulate another sweep leaving a stale voltage on the adapter contact.
        sweeper.adapter.contacts["ANODE"]["voltage"] = 4.0
        attempted = []

        def fake_solve(state):
            attempted.append(sweeper.adapter.contacts["ANODE"]["voltage"])
            return True

        with patch("DC_Suite.DC_Sweep.SolverDirector") as mock_director:
            mock_director.return_value.solve.side_effect = fake_solve
            with redirect_stdout(StringIO()):
                results = sweeper.run_sweep(
                    contact_name="Anode",
                    v_start=0.0,
                    v_stop=1.0,
                    num_steps=2,
                    cutback_config=True,
                    max_cutback=4,
                    ext_initial_guess=eq_state,
                )

        self.assertEqual(results, [])
        self.assertEqual(attempted, [0.0])
        self.assertAlmostEqual(sweeper.adapter.contacts["ANODE"]["voltage"], 4.0)

    def test_cutback_idx0_dict_guess_falls_back_to_adapter_voltage(self):
        sweeper = self._build_pn_sweeper()
        sweeper.adapter.contacts["ANODE"]["voltage"] = 1.0
        n_unk = sweeper.adapter.N_unk
        dict_guess = {
            "psi": np.zeros(n_unk),
            "n": np.full(n_unk, 1e10),
            "p": np.full(n_unk, 1e10),
        }
        attempted = []

        def fake_solve(state):
            v = sweeper.adapter.contacts["ANODE"]["voltage"]
            attempted.append(v)
            return len(attempted) == 1

        with patch("DC_Suite.DC_Sweep.SolverDirector") as mock_director:
            mock_director.return_value.solve.side_effect = fake_solve
            with redirect_stdout(StringIO()):
                results = sweeper.run_sweep(
                    contact_name="Anode",
                    v_start=2.0,
                    v_stop=2.0,
                    num_steps=0,
                    cutback_config=True,
                    cutback_ratio=2,
                    max_cutback=4,
                    ext_initial_guess=dict_guess,
                )

        self.assertEqual(attempted, [2.0, 1.5, 2.0])
        self.assertEqual([r["voltage"] for r in results], [1.5, 2.0])

    def test_cutback_counter_not_reset_by_intermediate_convergence_prevents_zeno_loop(self):
        sweeper = self._build_pn_sweeper()
        attempted = []

        def fake_solve(state):
            v = sweeper.adapter.contacts["ANODE"]["voltage"]
            attempted.append(v)
            # Hard non-convergence barrier above 0.6 V.
            return v > 0.6

        with patch("DC_Suite.DC_Sweep.SolverDirector") as mock_director:
            mock_director.return_value.solve.side_effect = fake_solve
            with redirect_stdout(StringIO()):
                results = sweeper.run_sweep(
                    contact_name="Anode",
                    v_start=0.0,
                    v_stop=1.0,
                    num_steps=1,
                    max_steps=100,
                    cutback_config=True,
                    cutback_ratio=2,
                    max_cutback=4,
                )

        # 0.0 ok; 1.0 fail (#1 -> 0.5); 0.5 ok; 1.0 fail (#2 -> 0.75);
        # 0.75 fail (#3 -> 0.625); 0.625 fail (#4 -> 0.5625); 0.5625 ok;
        # 0.625 fail (cutbacks == 4 -> abort).
        self.assertEqual(attempted, [0.0, 1.0, 0.5, 1.0, 0.75, 0.625, 0.5625, 0.625])
        self.assertEqual([r["voltage"] for r in results], [0.0, 0.5, 0.5625])
        # Restored to last converged voltage (0.5625), not failed voltage (0.625).
        self.assertAlmostEqual(sweeper.adapter.contacts["ANODE"]["voltage"], 0.5625)

    def test_cutback_counter_resets_when_original_target_converges(self):
        sweeper = self._build_pn_sweeper()
        failed_once = set()
        attempted = []

        def fake_solve(state):
            v = sweeper.adapter.contacts["ANODE"]["voltage"]
            attempted.append(v)
            if v in (0.5, 1.0) and v not in failed_once:
                failed_once.add(v)
                return True
            return False

        with patch("DC_Suite.DC_Sweep.SolverDirector") as mock_director:
            mock_director.return_value.solve.side_effect = fake_solve
            with redirect_stdout(StringIO()):
                results = sweeper.run_sweep(
                    contact_name="Anode",
                    v_start=0.0,
                    v_stop=1.0,
                    num_steps=2,
                    cutback_config=True,
                    cutback_ratio=2,
                    max_cutback=1,
                )

        self.assertEqual(attempted, [0.0, 0.5, 0.25, 0.5, 1.0, 0.75, 1.0])
        self.assertEqual([r["voltage"] for r in results], [0.0, 0.25, 0.5, 0.75, 1.0])
        self.assertAlmostEqual(sweeper.adapter.contacts["ANODE"]["voltage"], 1.0)

    def test_partial_failure_restores_last_converged_voltage_and_exception_restores_initial(self):
        sweeper = self._build_pn_sweeper()
        sweeper.adapter.contacts["ANODE"]["voltage"] = 0.1

        def fail_at_1v(state):
            return sweeper.adapter.contacts["ANODE"]["voltage"] >= 0.9

        with patch("DC_Suite.DC_Sweep.SolverDirector") as mock_director:
            mock_director.return_value.solve.side_effect = fail_at_1v
            with redirect_stdout(StringIO()):
                results = sweeper.run_sweep(
                    contact_name="Anode",
                    v_start=0.0,
                    v_stop=1.0,
                    num_steps=2,
                    cutback_config=False,
                )

        self.assertEqual([r["voltage"] for r in results], [0.0, 0.5])
        self.assertAlmostEqual(sweeper.adapter.contacts["ANODE"]["voltage"], 0.5)

        def boom_at_1v(state):
            if sweeper.adapter.contacts["ANODE"]["voltage"] >= 0.9:
                raise RuntimeError("solver exploded")
            return False

        with patch("DC_Suite.DC_Sweep.SolverDirector") as mock_director:
            mock_director.return_value.solve.side_effect = boom_at_1v
            with redirect_stdout(StringIO()):
                with self.assertRaises(RuntimeError):
                    sweeper.run_sweep(
                        contact_name="Anode",
                        v_start=0.5,
                        v_stop=1.0,
                        num_steps=1,
                        cutback_config=False,
                    )

        self.assertAlmostEqual(sweeper.adapter.contacts["ANODE"]["voltage"], 0.5)


if __name__ == "__main__":
    unittest.main()
