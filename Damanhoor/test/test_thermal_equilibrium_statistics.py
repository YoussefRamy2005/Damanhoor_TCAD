import unittest
import warnings
from contextlib import redirect_stdout
from io import StringIO
from math import gamma
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad
from scipy.sparse.linalg import MatrixRankWarning
from scipy.special import expit

from Mesh.Interface_handling import InterfaceHandler
from Mesh.Property_Assigner import PropertyAssigner
from Mesh.mesher import DeviceMesher
from Physics import constants
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from solver.Boundaries.Boundary_Manager import BoundaryManager
from solver.Device_State import DeviceState
from solver.Initial_Guess.Guess_Manager import GuessManager
from solver.Initial_Guess.Thermal_Equilibrium import ThermalEquilibrium
from solver.tcad_adapter import TCADDataAdapter


class ThermalEquilibriumStatisticsTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def _build_state(self, config, carrier_type="n", doping=1e14, *, legacy_payload=False):
        physics = PhysicsEngine(config)
        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 1.0, 0.1, 1.0)
        mesh.add_y_region(0.0, 1.0, 0.1, 1.0)
        mesh.add_device_region("silicon", 0.0, 1.0, 0.0, 1.0)
        mesh.add_device_region("oxide", 0.3, 0.7, 0.0, 0.2)
        mesh.add_doping_region(carrier_type, doping, 0.0, 1.0, 0.0, 1.0)
        mesh.add_contact("left", 0.0, 0.0, 0.0, 1.0)
        mesh.add_contact("right", 1.0, 1.0, 0.0, 1.0)
        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh).process_interfaces()
            payload = TCADDataAdapter(mesh).get_solver_payload()
            if legacy_payload:
                del payload["physics"]["Nc_col"]
                del payload["physics"]["Nv_col"]
            state = DeviceState(payload)
            BoundaryManager(payload, physics).initialize_device_boundaries(state)
        return physics, state

    def solve_equilibrium(self, config, carrier_type, doping, *, legacy_payload=False):
        physics, state = self._build_state(
            config, carrier_type, doping, legacy_payload=legacy_payload
        )
        with redirect_stdout(StringIO()):
            GuessManager(physics_engine=physics).prepare_initial_state(state, 0.0)
        return state

    def test_fermi_recovers_boltzmann_at_low_density(self):
        boltzmann = self.solve_equilibrium(PhysicsConfig(), "n", 1e14)
        fermi = self.solve_equilibrium(PhysicsConfig(carrier_statistics="FERMI"), "n", 1e14, legacy_payload=True)
        np.testing.assert_allclose(fermi.phi, boltzmann.phi, atol=1e-6)
        np.testing.assert_allclose(fermi.n, boltzmann.n, rtol=1e-5)
        np.testing.assert_allclose(fermi.p, boltzmann.p, rtol=1e-5)

    def test_degenerate_bulk_and_contacts_are_charge_neutral(self):
        doping = 1e20
        config = PhysicsConfig(carrier_statistics="fermi")
        for carrier_type, sign in (("n", 1), ("p", -1)):
            with self.subTest(carrier=carrier_type):
                state = self.solve_equilibrium(config, carrier_type, doping)
                self.assertGreater(state.oxide_idx.size, 0)
                np.testing.assert_array_equal(state.n[state.oxide_idx], 0.0)
                np.testing.assert_array_equal(state.p[state.oxide_idx], 0.0)
                np.testing.assert_allclose((state.n - state.p)[state.non_oxide_idx], sign * doping, rtol=1e-7)

                node = state.ohmic_nodes[0]
                dos = state.Nc[node] if carrier_type == "n" else state.Nv[node]
                eta = np.log(state.nie[node] / dos) + sign * state.phi[node] / constants.SimState.VT
                integral = quad(lambda energy: np.sqrt(energy) * expit(eta - energy), 0, np.inf)[0]
                self.assertAlmostEqual(dos * integral / (gamma(1.5) * doping), 1.0, places=7)

    def test_boltzmann_skips_oxide_exp_overflow(self):
        physics, state = self._build_state(PhysicsConfig(), "n", 1e14)
        self.assertGreater(state.oxide_idx.size, 0)
        # Exceed 709.78 * VT (~18.35 V at 300 K) so unmasked exp(phi/VT) overflows to inf.
        state.phi[state.oxide_idx] = 20.0

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            n, p, slope = ThermalEquilibrium._carrier_terms(state, constants.SimState.VT, None)
        self.assertEqual(caught, [])
        np.testing.assert_array_equal(n[state.oxide_idx], 0.0)
        np.testing.assert_array_equal(p[state.oxide_idx], 0.0)
        np.testing.assert_array_equal(slope[state.oxide_idx], 0.0)
        self.assertTrue(np.isfinite(n).all() and np.isfinite(p).all() and np.isfinite(slope).all())

        with redirect_stdout(StringIO()):
            converged = ThermalEquilibrium(physics).solve_equilibrium(state)
        self.assertTrue(converged)
        self.assertTrue(np.isfinite(state.phi).all())
        np.testing.assert_array_equal(state.n[state.oxide_idx], 0.0)
        np.testing.assert_array_equal(state.p[state.oxide_idx], 0.0)

    def test_solve_equilibrium_rolls_back_on_nonconvergence(self):
        physics, state = self._build_state(PhysicsConfig(), "n", 1e16)
        state.phi[:] = 0.25
        state.n[:] = 1.23e12
        state.p[:] = 4.56e11
        phi_before = state.phi.copy()
        n_before = state.n.copy()
        p_before = state.p.copy()

        with redirect_stdout(StringIO()):
            converged = ThermalEquilibrium(physics).solve_equilibrium(state, max_iter=1, tol=1e-30)

        self.assertFalse(converged)
        np.testing.assert_array_equal(state.phi, phi_before)
        np.testing.assert_array_equal(state.n, n_before)
        np.testing.assert_array_equal(state.p, p_before)

    def test_solve_equilibrium_rolls_back_on_spsolve_or_nonfinite_failures(self):
        def warn_rank(*args, **kwargs):
            warnings.warn("Matrix is exactly singular", MatrixRankWarning)
            return np.zeros(args[0].shape[0])

        cases = [
            ("matrix_rank_warning", warn_rank),
            ("runtime_error", RuntimeError("singular")),
            ("nonfinite_dphi", lambda A, b: np.full(A.shape[0], np.nan)),
        ]
        for name, behavior in cases:
            with self.subTest(case=name):
                physics, state = self._build_state(PhysicsConfig(), "n", 1e16)
                state.phi[:] = 0.15
                state.n[:] = 2.5e13
                state.p[:] = 1.5e9
                phi_before = state.phi.copy()
                n_before = state.n.copy()
                p_before = state.p.copy()

                with patch("solver.Initial_Guess.Thermal_Equilibrium.spsolve", side_effect=behavior):
                    with redirect_stdout(StringIO()):
                        converged = ThermalEquilibrium(physics).solve_equilibrium(state)

                self.assertFalse(converged)
                np.testing.assert_array_equal(state.phi, phi_before)
                np.testing.assert_array_equal(state.n, n_before)
                np.testing.assert_array_equal(state.p, p_before)

    def test_solve_equilibrium_rolls_back_on_nonfinite_semiconductor_carriers(self):
        physics, state = self._build_state(PhysicsConfig(), "n", 1e16)
        state.phi[state.non_oxide_idx[0]] = 100.0
        state.n[:] = 2.5e13
        state.p[:] = 1.5e9
        phi_before = state.phi.copy()
        n_before = state.n.copy()
        p_before = state.p.copy()

        with np.errstate(over="ignore"):
            with redirect_stdout(StringIO()):
                converged = ThermalEquilibrium(physics).solve_equilibrium(state)

        self.assertFalse(converged)
        np.testing.assert_array_equal(state.phi, phi_before)
        np.testing.assert_array_equal(state.n, n_before)
        np.testing.assert_array_equal(state.p, p_before)
