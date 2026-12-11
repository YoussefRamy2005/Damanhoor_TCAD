import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np

from DC_Suite.DC_Sweep import DCSweep
from Mesh.Interface_handling import InterfaceHandler
from Mesh.Property_Assigner import PropertyAssigner
from Mesh.mesher import DeviceMesher
from Physics import constants
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from solver.Device_State import DeviceState
from solver.Initial_Guess.Extrapolators import (
    first_order_predictor,
    second_order_predictor,
    zero_order_predictor,
)
from solver.Initial_Guess.Guess_Manager import GuessManager
from solver.tcad_adapter import TCADDataAdapter


class OxideCarriersTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def _build_moscap(self):
        config = PhysicsConfig(field_dependent_mobility=False)
        physics = PhysicsEngine(config)
        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 0.5, 0.25, 1.0)
        mesh.add_y_region(0.0, 0.6, 0.1, 1.0)
        mesh.add_device_region("Silicon", 0.0, 0.5, 0.0, 0.6)
        mesh.add_device_region("Oxide", 0.0, 0.5, 0.0, 0.2)
        mesh.add_doping_region("P", 1e16, 0.0, 0.5, 0.2, 0.6)
        mesh.add_contact("Gate", 0.0, 0.5, 0.0, 0.0, type="ohmic")
        mesh.add_contact("Body", 0.0, 0.5, 0.6, 0.6, type="ohmic")

        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh).process_interfaces()
            adapter = TCADDataAdapter(mesh)
        return physics, adapter

    def test_device_state_init_and_load_initial_guess_zero_oxide_carriers(self):
        _, adapter = self._build_moscap()
        state = DeviceState(adapter.get_solver_payload())
        self.assertGreater(state.oxide_idx.size, 0)
        np.testing.assert_array_equal(state.n[state.oxide_idx], 0.0)
        np.testing.assert_array_equal(state.p[state.oxide_idx], 0.0)
        np.testing.assert_array_equal(state.n[state.non_oxide_idx], constants.CARRIER_FLOOR)
        np.testing.assert_array_equal(state.p[state.non_oxide_idx], constants.CARRIER_FLOOR)

        contaminated = {
            "psi": np.ones(state.N_unk),
            "n": np.full(state.N_unk, 1e10),
            "p": np.full(state.N_unk, 1e10),
        }
        with redirect_stdout(StringIO()):
            state.load_initial_guess(contaminated)
        np.testing.assert_array_equal(state.n[state.oxide_idx], 0.0)
        np.testing.assert_array_equal(state.p[state.oxide_idx], 0.0)
        np.testing.assert_array_equal(state.n[state.non_oxide_idx], 1e10)

    def test_extrapolators_and_guess_manager_keep_oxide_carriers_zero(self):
        oxide_idx = np.array([0, 1])
        history = [
            (0.0, {"psi": np.array([0.0, 0.0, 0.0]), "n": np.array([0.0, 0.0, 1e10]), "p": np.array([0.0, 0.0, 1e10])}),
            (0.01, {"psi": np.array([0.01, 0.01, 0.005]), "n": np.array([0.0, 0.0, 1e10]), "p": np.array([0.0, 0.0, 1e10])}),
            (0.02, {"psi": np.array([0.02, 0.02, 0.01]), "n": np.array([0.0, 0.0, 1e10]), "p": np.array([0.0, 0.0, 1e10])}),
        ]

        for guess in (
            zero_order_predictor(history, oxide_idx=oxide_idx),
            first_order_predictor(history, 0.03, oxide_idx=oxide_idx),
            second_order_predictor(history, 0.03, oxide_idx=oxide_idx),
        ):
            np.testing.assert_array_equal(guess["n"][oxide_idx], 0.0)
            np.testing.assert_array_equal(guess["p"][oxide_idx], 0.0)
            self.assertGreater(guess["n"][2], 0.0)

        class DummyState:
            def __init__(self):
                self.oxide_idx = np.array([0, 1])
                self.loaded = None

            def load_initial_guess(self, guess):
                self.loaded = guess

        gm = GuessManager(method="SECOND_ORDER")
        for v, sol in history:
            gm.update_history(v, sol)
        dummy = DummyState()
        gm.prepare_initial_state(dummy, 0.03)
        np.testing.assert_array_equal(dummy.loaded["n"][oxide_idx], 0.0)
        np.testing.assert_array_equal(dummy.loaded["p"][oxide_idx], 0.0)

    def test_high_gate_bias_quasi_fermi_slotboom_and_gummel_keep_oxide_zero(self):
        for method, solving_var, extrap in (
            ("newton", "QUASI_FERMI", "SECOND_ORDER"),
            ("newton", "SLOTBOOM", "FIRST_ORDER"),
            ("gummel", "LOGARITHMIC", "SECOND_ORDER"),
        ):
            with self.subTest(method=method, solving_variable=solving_var, extrapolation=extrap):
                physics, adapter = self._build_moscap()
                sweeper = DCSweep(adapter=adapter, solving_method=method, physics_engine=physics)
                with redirect_stdout(StringIO()):
                    points = sweeper.run_sweep(
                        "Gate",
                        0.0,
                        5.0,
                        num_steps=10,
                        solving_variable=solving_var,
                        guess_strategy=extrap,
                    )
                self.assertEqual(len(points), 11)
                for pt in points:
                    state = pt["state_data"]
                    self.assertTrue(np.all(np.isfinite(state.phi)))
                    self.assertTrue(np.all(np.isfinite(state.n)))
                    self.assertTrue(np.all(np.isfinite(state.p)))
                    np.testing.assert_array_equal(state.n[state.oxide_idx], 0.0)
                    np.testing.assert_array_equal(state.p[state.oxide_idx], 0.0)


if __name__ == "__main__":
    unittest.main()
