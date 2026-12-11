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
from Physics.physical_models.carrier_statistics import (
    equilibrium_carriers_and_slope,
    resolve_semiconductor_dos,
)
from Physics.physics_engine import PhysicsEngine
from solver.Boundaries.Boundary_Manager import BoundaryManager
from solver.Device_State import DeviceState
from solver.Initial_Guess.Guess_Manager import GuessManager
from solver.Initial_Guess.Thermal_Equilibrium import ThermalEquilibrium
from solver.Mathematical_functions.Fermi_Dirac import (
    Fermi_Dirac_integral,
    normalized_fermi_dirac_integral,
)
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

    def test_boundary_manager_owns_fermi_ohmic_and_schottky_contacts(self):
        doping = 1e20
        config = PhysicsConfig(carrier_statistics="fermi")
        physics = PhysicsEngine(config)
        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 1.0, 0.1, 1.0)
        mesh.add_y_region(0.0, 0.4, 0.2, 1.0)
        mesh.add_device_region("silicon", 0.0, 1.0, 0.0, 0.4)
        mesh.add_doping_region("n", doping, 0.0, 1.0, 0.0, 0.4)
        mesh.add_contact("anode", 0.0, 0.0, 0.0, 0.4, type="schottky", workfunction=4.15, v_surf_config=True)
        mesh.add_contact("cathode", 1.0, 1.0, 0.0, 0.4, type="ohmic")

        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh).process_interfaces()
            payload = TCADDataAdapter(mesh).get_solver_payload()
            state = DeviceState(payload)
            BoundaryManager(payload, physics).initialize_device_boundaries(state)

        # BoundaryManager initializes exact Fermi ohmic neutrality before ThermalEquilibrium runs.
        ohmic_phi_before = state.ohmic_phi_bnd.copy()
        ohmic_n_before = state.ohmic_n_bnd.copy()
        ohmic_p_before = state.ohmic_p_bnd.copy()
        np.testing.assert_allclose(
            (state.ohmic_n_bnd - state.ohmic_p_bnd),
            doping,
            rtol=1e-10,
        )

        # Schottky boundary densities use Fermi statistics at psi_m (smaller than Boltzmann in degeneracy).
        VT = constants.SimState.VT
        s_node = state.schottky_nodes[0]
        psi_m = state.schottky_phi_bnd[0]
        expected_n, expected_p, _ = equilibrium_carriers_and_slope(
            psi_m,
            VT,
            state.nie[s_node],
            statistics="fermi",
            Nc=state.Nc[s_node],
            Nv=state.Nv[s_node],
        )
        self.assertAlmostEqual(state.schottky_n_bnd[0], float(expected_n), delta=1e-10 * float(expected_n))
        self.assertAlmostEqual(
            state.schottky_p_bnd[0],
            max(float(expected_p), constants.CARRIER_FLOOR),
            delta=1e-10 * max(float(expected_p), constants.CARRIER_FLOOR),
        )

        # ThermalEquilibrium keeps contact potentials fixed to BoundaryManager values.
        with redirect_stdout(StringIO()):
            converged = ThermalEquilibrium(physics).solve_equilibrium(state)
        self.assertTrue(converged)
        np.testing.assert_array_equal(state.phi[state.ohmic_nodes], ohmic_phi_before)
        np.testing.assert_allclose(state.n[state.ohmic_nodes], ohmic_n_before, rtol=1e-12)
        np.testing.assert_allclose(state.p[state.ohmic_nodes], ohmic_p_before, rtol=1e-12)

    def test_degenerate_fermi_pn_junction_equilibrium(self):
        doping = 1e20
        config = PhysicsConfig(carrier_statistics="fermi", bgn_KLAASSEN=True)
        physics = PhysicsEngine(config)
        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 1.0, 0.02, 1.0)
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
            payload = TCADDataAdapter(mesh).get_solver_payload()
            state = DeviceState(payload)
            BoundaryManager(payload, physics).initialize_device_boundaries(state)
            converged = ThermalEquilibrium(physics).solve_equilibrium(state)

        self.assertTrue(converged)
        np.testing.assert_array_equal(state.phi[state.ohmic_nodes], state.ohmic_phi_bnd)
        # Built-in potential under Fermi-Dirac exceeds Boltzmann built-in potential at 1e20 cm^-3.
        v_bi_fermi = np.max(state.phi) - np.min(state.phi)
        v_bi_boltz = 2.0 * constants.SimState.VT * np.log(doping / state.nie[0])
        self.assertGreater(v_bi_fermi, v_bi_boltz + 0.05)


class FermiDiracKernelAndModelTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def test_fermi_dirac_integral_accuracy_across_orders_and_tiers(self):
        def quad_fd(order, eta):
            if order == -0.5:
                return quad(lambda t: 2.0 * expit(eta - t * t), 0.0, np.inf, epsabs=0, epsrel=1e-13, limit=200)[0]
            return quad(lambda x: (x ** order) * expit(eta - x), 0.0, np.inf, epsabs=0, epsrel=1e-13, limit=200)[0]

        etas = [-5.0, 0.0, 1.9999, 2.0, 2.0001, 10.0, 50.0]
        for accuracy, bound in ((1e-4, 1e-4), (1e-8, 1e-8), (1e-12, 1e-11)):
            for order in (-0.5, 0.5, 1.5, 2.5):
                with self.subTest(order=order, accuracy=accuracy):
                    values = Fermi_Dirac_integral(order, etas, accuracy=accuracy)
                    refs = np.array([quad_fd(order, e) for e in etas])
                    np.testing.assert_allclose(values, refs, rtol=bound, atol=0.0)

    def test_fermi_dirac_scalar_single_branch_and_validation(self):
        scalar_low = Fermi_Dirac_integral(0.5, -1.0, accuracy=1e-12)
        scalar_high = Fermi_Dirac_integral(0.5, 5.0, accuracy=1e-12)
        self.assertIsInstance(scalar_low, float)
        self.assertIsInstance(scalar_high, float)

        # Single-domain and empty array calls.
        np.testing.assert_equal(Fermi_Dirac_integral(0.5, np.array([]), accuracy=1e-12).shape, (0,))
        self.assertEqual(Fermi_Dirac_integral(0.5, np.array([-3.0, 0.5]), accuracy=1e-12).shape, (2,))
        self.assertEqual(Fermi_Dirac_integral(0.5, np.array([3.0, 8.0]), accuracy=1e-12).shape, (2,))

        # Derivative identity: d/deta F_{1/2}(eta) == F_{-1/2}(eta) (normalized).
        etas = np.array([-4.0, 0.0, 1.5, 2.5, 15.0])
        h = 1e-6
        fd_deriv = (
            normalized_fermi_dirac_integral(0.5, etas + h)
            - normalized_fermi_dirac_integral(0.5, etas - h)
        ) / (2.0 * h)
        analytic = normalized_fermi_dirac_integral(-0.5, etas)
        np.testing.assert_allclose(fd_deriv, analytic, rtol=1e-8)

        with self.assertRaises(ValueError):
            Fermi_Dirac_integral(0.5, 0.0, accuracy=1e-6)
        with self.assertRaises(ValueError):
            Fermi_Dirac_integral(1.0, 0.0, accuracy=1e-12)

    def test_carrier_statistics_slope_and_charge_neutrality(self):
        VT = constants.SimState.VT
        physics = PhysicsEngine(PhysicsConfig(carrier_statistics="fermi"))
        nie = np.full(5, physics.ni_base)
        Nc = np.full(5, physics.Nc)
        Nv = np.full(5, physics.Nv)
        phi = np.array([-0.8, -0.3, 0.0, 0.4, 0.9])

        # Verify analytic screening slope matches central finite differences.
        for stats in ("boltzmann", "fermi"):
            with self.subTest(statistics=stats):
                _, _, slope = equilibrium_carriers_and_slope(phi, VT, nie, statistics=stats, Nc=Nc, Nv=Nv)
                h = 1e-7
                n_p, p_p, _ = equilibrium_carriers_and_slope(phi + h, VT, nie, statistics=stats, Nc=Nc, Nv=Nv)
                n_m, p_m, _ = equilibrium_carriers_and_slope(phi - h, VT, nie, statistics=stats, Nc=Nc, Nv=Nv)
                fd_slope = VT * ((n_p - p_p) - (n_m - p_m)) / (2.0 * h)
                np.testing.assert_allclose(slope, fd_slope, rtol=1e-7)

        # Verify BoundaryManager 1D Fermi charge-neutrality solve across intrinsic, moderate, and extreme doping.
        dopings = np.array([-1e22, -1e20, 0.0, 1e14, 1e20, 1e22])
        nie_v = np.full_like(dopings, physics.ni_base)
        Nc_v = np.full_like(dopings, physics.Nc)
        Nv_v = np.full_like(dopings, physics.Nv)
        phi_eq, n_eq, p_eq = BoundaryManager._solve_fermi_ohmic_neutrality(
            dopings, nie_v, VT, Nc_v, Nv_v
        )
        self.assertTrue(np.all(np.isfinite(phi_eq)))
        scale = np.maximum(np.abs(dopings), n_eq + p_eq)
        self.assertTrue(np.all(np.abs((n_eq - p_eq) - dopings) <= 1e-10 * scale))

        # Cryogenic (30 K) Fermi ohmic initialization and equilibrium enforce matching CARRIER_FLOOR.
        constants.SimState.update_temperature(30.0)
        physics_cryo = PhysicsEngine(PhysicsConfig(carrier_statistics="fermi", bgn_KLAASSEN=False))
        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 1.0, 0.25, 1.0)
        mesh.add_y_region(0.0, 0.5, 0.25, 1.0)
        mesh.add_device_region("silicon", 0.0, 1.0, 0.0, 0.5)
        mesh.add_device_region("oxide", 0.25, 0.75, 0.0, 0.25)
        mesh.add_doping_region("n", 1e20, 0.0, 1.0, 0.0, 0.5)
        mesh.add_contact("anode", 0.0, 0.0, 0.0, 0.5, type="ohmic")
        mesh.add_contact("cathode", 1.0, 1.0, 0.0, 0.5, type="ohmic")
        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics_cryo).assign_properties()
            InterfaceHandler(mesh).process_interfaces()
            payload = TCADDataAdapter(mesh).get_solver_payload()
            state = DeviceState(payload)
            BoundaryManager(payload, physics_cryo).initialize_device_boundaries(state)
            converged = ThermalEquilibrium(physics_cryo).solve_equilibrium(state)
        self.assertTrue(converged)
        self.assertTrue(np.all(np.isfinite(state.ohmic_phi_bnd)))
        np.testing.assert_allclose(state.ohmic_n_bnd, 1e20, rtol=1e-10)
        np.testing.assert_array_equal(state.ohmic_p_bnd, constants.CARRIER_FLOOR)
        np.testing.assert_array_equal(state.p[state.ohmic_nodes], state.ohmic_p_bnd)
        self.assertTrue(np.all(state.p[state.non_oxide_idx] >= constants.CARRIER_FLOOR))
        np.testing.assert_array_equal(state.n[state.oxide_idx], 0.0)
        np.testing.assert_array_equal(state.p[state.oxide_idx], 0.0)

    def test_resolve_semiconductor_dos_refreshes_legacy_temperature(self):
        physics = PhysicsEngine(PhysicsConfig(carrier_statistics="fermi"))
        Nc_300 = physics.Nc

        class DummyState:
            phi = np.zeros(2)
            nie = np.array([physics.ni_base, physics.ni_base])
            Nc = None
            Nv = None
            non_oxide_idx = np.array([0, 1])

        constants.SimState.update_temperature(400.0)
        Nc_400, Nv_400 = resolve_semiconductor_dos(DummyState(), physics)
        self.assertGreater(Nc_400[0], Nc_300)
        self.assertGreater(Nv_400[0], 0.0)
