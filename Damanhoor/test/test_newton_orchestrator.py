import os
import sys
import unittest
import warnings
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
import numpy as np
from scipy.sparse.linalg import MatrixRankWarning

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Mesh.Interface_handling import InterfaceHandler
from Mesh.Property_Assigner import PropertyAssigner
from Mesh.mesher import DeviceMesher
from Physics import constants
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from solver.Boundaries.Boundary_Manager import BoundaryManager
from solver.Device_State import DeviceState
from solver.Engines.Newton.Newton_Orchestrator import NewtonOrchestrator
from solver.Initial_Guess.Thermal_Equilibrium import ThermalEquilibrium
from solver.tcad_adapter import TCADDataAdapter


class NewtonOrchestratorTests(unittest.TestCase):
    """Regression tests for ECE-39 (rollback on failure & catching MatrixRankWarning)."""

    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def _build_diode(self, **config_kwargs):
        mesh = DeviceMesher()
        mesh.add_x_region(start=0.0, end=1.0, h1=0.1, ratio=1.0)
        mesh.add_y_region(start=0.0, end=0.4, h1=0.1, ratio=1.0)
        mesh.add_device_region("Silicon", 0.0, 1.0, 0.0, 0.4)
        mesh.add_doping_region("P", 1e16, 0.0, 0.5, 0.0, 0.4)
        mesh.add_doping_region("N", 1e16, 0.5, 1.0, 0.0, 0.4)
        mesh.add_contact("Anode", 0.0, 0.0, 0.0, 0.4, type="ohmic")
        mesh.add_contact("Cathode", 1.0, 1.0, 0.0, 0.4, type="ohmic")

        defaults = dict(field_dependent_mobility=False, linearize_field_mobility=False)
        defaults.update(config_kwargs)
        physics = PhysicsEngine(PhysicsConfig(**defaults))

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

    def test_failed_newton_restores_initial_state_without_leaking_trial_arrays(self):
        adapter, physics, state, boundaries = self._build_diode()
        adapter.contacts["CATHODE"]["voltage"] = 0.5
        boundaries.apply_bias(state)

        phi_before = state.phi.copy()
        n_before = state.n.copy()
        p_before = state.p.copy()

        newton = NewtonOrchestrator(state, physics, "quasi_fermi", adapter)
        # Force failure by reaching max_iter=1 with unrealistically strict tolerances
        with redirect_stdout(StringIO()):
            newton.solve_newton_loop(max_iter=1, tol_phi=1e-30, tol_n_var=1e-30, tol_p_var=1e-30)

        self.assertTrue(newton.iterations_lim_reached)
        np.testing.assert_array_equal(state.phi, phi_before)
        np.testing.assert_array_equal(state.n, n_before)
        np.testing.assert_array_equal(state.p, p_before)

    def test_matrix_rank_warning_triggers_except_retry_and_restores_on_failure(self):
        # 1. With adaptive field mobility derivatives, MatrixRankWarning triggers mob_d=OFF(fb) retry
        adapter, physics, state, boundaries = self._build_diode(
            field_dependent_mobility=False,
            field_dependent_mobility_quasi=True,
            linearize_field_mobility=True,
            field_mobility_adaptive_derivatives=True,
            field_mobility_skip_derivative_iters=0,
        )
        adapter.contacts["CATHODE"]["voltage"] = 0.005
        boundaries.apply_bias(state)

        newton = NewtonOrchestrator(state, physics, "quasi_fermi", adapter)
        from scipy.sparse.linalg import spsolve as real_spsolve

        call_count = 0

        def flaky_spsolve(A, b):
            nonlocal call_count
            call_count += 1
            # With V=0.005 V, iteration 1 calms down (err < 0.1) so iteration 2 has mob_d=ON.
            if call_count == 2:
                warnings.warn("Matrix is exactly singular", MatrixRankWarning)
                return np.zeros(A.shape[0])  # Even if spsolve returns finite zeros, must still be caught!
            return real_spsolve(A, b)

        buf = StringIO()
        with patch("solver.Engines.Newton.Newton_Orchestrator.spsolve", side_effect=flaky_spsolve):
            with redirect_stdout(buf):
                newton.solve_newton_loop(max_iter=25)

        self.assertFalse(newton.iterations_lim_reached, msg=buf.getvalue())
        self.assertGreater(call_count, 1)
        self.assertIn("RETRY (factorization error:", buf.getvalue())
        self.assertIn("mob_d=OFF(fb)", buf.getvalue())

        # 2. Without adaptive fallback, MatrixRankWarning aborts cleanly and rolls back state
        adapter2, physics2, state2, boundaries2 = self._build_diode()
        adapter2.contacts["CATHODE"]["voltage"] = 0.2
        boundaries2.apply_bias(state2)
        phi_before = state2.phi.copy()
        n_before = state2.n.copy()
        p_before = state2.p.copy()

        newton2 = NewtonOrchestrator(state2, physics2, "quasi_fermi", adapter2)

        def always_rank_warn(A, b):
            warnings.warn("Matrix is exactly singular", MatrixRankWarning)
            return np.zeros(A.shape[0])

        buf2 = StringIO()
        with patch("solver.Engines.Newton.Newton_Orchestrator.spsolve", side_effect=always_rank_warn):
            with redirect_stdout(buf2):
                newton2.solve_newton_loop(max_iter=5)

        self.assertTrue(newton2.iterations_lim_reached)
        self.assertIn("Jacobian factorization error:", buf2.getvalue())
        np.testing.assert_array_equal(state2.phi, phi_before)
        np.testing.assert_array_equal(state2.n, n_before)
        np.testing.assert_array_equal(state2.p, p_before)


if __name__ == "__main__":
    unittest.main()
