import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
from scipy.sparse import coo_matrix

from Mesh.Interface_handling import InterfaceHandler
from Mesh.Property_Assigner import PropertyAssigner
from Mesh.mesher import DeviceMesher
from Physics import constants
from Physics.materials import silicon
from Physics.models_config import PhysicsConfig
from Physics.physical_models.generation import (
    _selberherr_subcv_kernel,
    calculate_impact_ionization,
    calculate_impact_ionization_newton,
)
from Physics.physics_engine import PhysicsEngine
from Physics.state_dependent_models import StateDependentModels
from solver.Boundaries.Boundary_Manager import BoundaryManager
from solver.Current_Density_Engine import CurrentDensityEngine
from solver.Device_State import DeviceState
from solver.Engines.Newton.Electron_Newton import ElectronNewton
from solver.Engines.Newton.Helpers.Newton_Step_Control import (
    UNDERFLOW_CARRIER_FLOOR,
    apply_variable_update,
    limit_newton_step,
)
from solver.Engines.Newton.Hole_Newton import HoleNewton
from solver.Engines.Newton.Newton_Orchestrator import NewtonOrchestrator
from solver.Engines.Newton.Poisson_Newton import PoissonNewton
from solver.Initial_Guess.Thermal_Equilibrium import ThermalEquilibrium
from solver.tcad_adapter import TCADDataAdapter


def _build_graded_si_oxide_device(
    *,
    linear_impact_ionization=True,
    mobility_mode="none",
    bgn_klaassen=True,
    schottky_right=False,
    schottky_vsurf=False,
):
    """Builds a graded 2D SiO2-on-Silicon device with two contacts."""
    mesh = DeviceMesher()
    mesh.add_x_region(start=0.0, end=0.25, h1=0.05, ratio=1.2)
    mesh.add_x_region(start=0.25, end=0.60, h1=0.08, ratio=1.1)
    mesh.add_y_region(start=0.0, end=0.05, h1=0.02, ratio=1.2)   # Oxide
    mesh.add_y_region(start=0.05, end=0.40, h1=0.06, ratio=1.2)  # Silicon

    mesh.add_device_region("SiO2", 0.0, 0.60, 0.0, 0.05)
    mesh.add_device_region("Silicon", 0.0, 0.60, 0.05, 0.40)
    mesh.add_doping_region("N", 5e17, 0.0, 0.30, 0.05, 0.40)
    mesh.add_doping_region("P", 1e16, 0.30, 0.60, 0.05, 0.40)

    mesh.add_contact("Left", 0.0, 0.0, 0.05, 0.40, type="ohmic")
    if schottky_right:
        mesh.add_contact(
            "Right",
            0.60,
            0.60,
            0.05,
            0.40,
            type="schottky",
            workfunction=4.9,
            v_surf_config=schottky_vsurf,
        )
    else:
        mesh.add_contact("Right", 0.60, 0.60, 0.05, 0.40, type="ohmic")

    config = PhysicsConfig(
        linear_impact_ionization=linear_impact_ionization,
        field_dependent_mobility=(mobility_mode == "ct"),
        field_dependent_mobility_quasi=(mobility_mode == "quasi"),
        field_dependent_mobility_zak=(mobility_mode == "zak"),
        bgn_KLAASSEN=bgn_klaassen,
    )
    physics = PhysicsEngine(config)

    with redirect_stdout(StringIO()):
        mesh.generate_nodes()
        mesh.generate_elements()
        mesh.generate_edges()
        PropertyAssigner(mesh, physics).assign_properties()
        InterfaceHandler(mesh, physics).process_interfaces()
        adapter = TCADDataAdapter(mesh)

    payload = adapter.get_solver_payload()
    state = DeviceState(payload)
    boundaries = BoundaryManager(payload, physics)
    boundaries.initialize_device_boundaries(state)
    return mesh, adapter, physics, state


def _assemble_stencil_matrix(N, Nx, main, right, left, top, bottom):
    """Expands 5-point stencil arrays into a dense (N, N) Jacobian matrix."""
    J = np.zeros((N, N), dtype=float)
    for k in range(N):
        J[k, k] = main[k]
        if (k % Nx) < Nx - 1:
            J[k, k + 1] = right[k]
        if (k % Nx) > 0:
            J[k, k - 1] = left[k]
        if k + Nx < N:
            J[k, k + Nx] = top[k]
        if k - Nx >= 0:
            J[k, k - Nx] = bottom[k]
    return J


class ImpactIonizationConfigAndPlumbingTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def test_warmup_iters_config_validation(self):
        self.assertEqual(PhysicsConfig().impact_ionization_warmup_iters, 3)
        self.assertEqual(PhysicsConfig(impact_ionization_warmup_iters=0).impact_ionization_warmup_iters, 0)
        for bad in (-1, True, False, 1.5, "3"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "impact_ionization_warmup_iters"):
                    PhysicsConfig(impact_ionization_warmup_iters=bad)

    def test_disabled_impact_ionization_returns_none_and_zeros(self):
        _, _, physics, state = _build_graded_si_oxide_device(linear_impact_ionization=False)
        X, Y = np.meshgrid(state.x, state.y)
        state.phi = (20.0 * (X / X.max())).ravel()
        state.n[state.non_oxide_idx] = 1e16
        state.p[state.non_oxide_idx] = 1e16

        self.assertIsNone(physics.get_newton_generation(state))

        cur = CurrentDensityEngine().calculate_edge_currents(state)
        E_x = -np.diff(state.phi) / state.dx
        E_y = -(state.phi[state.Nx:] - state.phi[:-state.Nx]) / state.dy
        diag, b_vec = physics.get_generation(
            state.n, state.p, E_x, E_y,
            cur["Jn_x"], cur["Jn_y"], cur["Jp_x"], cur["Jp_y"],
            dx=state.dx, dy=state.dy,
            elem_semi=state.elem_semi,
            edge_semi_frac_x=state.edge_semi_frac_x,
            edge_semi_frac_y=state.edge_semi_frac_y,
            Nx=state.Nx, Ny=state.Ny,
        )
        np.testing.assert_array_equal(diag, np.zeros(state.N_unk))
        np.testing.assert_array_equal(b_vec, np.zeros(state.N_unk))

    def test_elem_semi_and_edge_semi_frac_handle_thin_buried_oxide(self):
        # 1-element-thick SiO2 sandwiched between two Silicon regions:
        # every corner node of the oxide layer touches silicon (semiconductor_mask=True),
        # so elem_semi MUST still identify the middle element row as non-semiconductor.
        mesh = DeviceMesher()
        mesh.add_x_region(start=0.0, end=0.4, h1=0.2, ratio=1.0)
        mesh.add_y_region(start=0.0, end=0.1, h1=0.1, ratio=1.0)   # y row 0: Si (dy = 0.1)
        mesh.add_y_region(start=0.1, end=0.15, h1=0.05, ratio=1.0) # y row 1: SiO2 (dy = 0.05)
        mesh.add_y_region(start=0.15, end=0.35, h1=0.2, ratio=1.0) # y row 2: Si (dy = 0.2)

        mesh.add_device_region("Silicon", 0.0, 0.4, 0.0, 0.1)
        mesh.add_device_region("SiO2", 0.0, 0.4, 0.1, 0.15)
        mesh.add_device_region("Silicon", 0.0, 0.4, 0.15, 0.35)
        mesh.add_doping_region("N", 1e16, 0.0, 0.4, 0.0, 0.1)
        mesh.add_doping_region("N", 1e16, 0.0, 0.4, 0.15, 0.35)
        mesh.add_contact("Left", 0.0, 0.0, 0.0, 0.1, type="ohmic")

        physics = PhysicsEngine(PhysicsConfig(field_dependent_mobility=False))
        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh, physics).process_interfaces()
            adapter = TCADDataAdapter(mesh)

        state = DeviceState(adapter.get_solver_payload())

        # All nodes touch silicon, yet the middle element row is oxide.
        self.assertTrue(np.all(state.semiconductor_mask))
        self.assertEqual(state.elem_semi.shape, (3, 2))
        np.testing.assert_array_equal(state.elem_semi[0, :], [True, True])
        np.testing.assert_array_equal(state.elem_semi[1, :], [False, False])
        np.testing.assert_array_equal(state.elem_semi[2, :], [True, True])

        # Check horizontal interface edge fractions:
        # row j=1 sits between dy_si=0.1 and dy_ox=0.05 -> 0.1 / (0.1 + 0.05) = 2/3
        # row j=2 sits between dy_ox=0.05 and dy_si=0.2 -> 0.2 / (0.05 + 0.2) = 4/5
        Nx = state.Nx
        np.testing.assert_allclose(state.edge_semi_frac_x[0:Nx - 1], 1.0, rtol=1e-12)
        np.testing.assert_allclose(state.edge_semi_frac_x[Nx:2 * Nx - 1], 0.1 / 0.15, rtol=1e-12)
        np.testing.assert_allclose(state.edge_semi_frac_x[2 * Nx:3 * Nx - 1], 0.2 / 0.25, rtol=1e-12)
        np.testing.assert_allclose(state.edge_semi_frac_x[3 * Nx:4 * Nx - 1], 1.0, rtol=1e-12)

        # Vertical edges spanning the middle oxide row (j=1) must have fraction 0.0
        np.testing.assert_allclose(state.edge_semi_frac_y[0:Nx], 1.0, rtol=1e-12)
        np.testing.assert_allclose(state.edge_semi_frac_y[Nx:2 * Nx], 0.0, atol=1e-15)
        np.testing.assert_allclose(state.edge_semi_frac_y[2 * Nx:3 * Nx], 1.0, rtol=1e-12)


class ImpactIonizationKernelTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def test_selberherr_formula_thresholds_and_temperature_scaling(self):
        # 1. Exact analytical values below and above E_gran = 4e5 V/cm at 300 K
        Ex = np.array([2.5e5, 5.5e5])
        Ey = np.array([0.0, 0.0])
        Jnx = np.array([10.0, 10.0])
        Jny = np.array([0.0, 0.0])
        Jpx = np.array([4.0, 4.0])
        Jpy = np.array([0.0, 0.0])

        G_300 = _selberherr_subcv_kernel(Ex, Ey, Jnx, Jny, Jpx, Jpy, T=300.0, need_derivs=False)
        exp_low = (
            silicon.An2_ii * np.exp(-((silicon.Bn2_ii / 2.5e5) ** silicon.beta_n_ii)) * 10.0
            + silicon.Ap2_ii * np.exp(-((silicon.Bp2_ii / 2.5e5) ** silicon.beta_p_ii)) * 4.0
        )
        exp_high = (
            silicon.An1_ii * np.exp(-((silicon.Bn1_ii / 5.5e5) ** silicon.beta_n_ii)) * 10.0
            + silicon.Ap1_ii * np.exp(-((silicon.Bp1_ii / 5.5e5) ** silicon.beta_p_ii)) * 4.0
        )
        np.testing.assert_allclose(G_300, [exp_low, exp_high], rtol=1e-13)

        # Higher lattice temperature increases phonon scattering -> lower impact ionization
        G_400 = _selberherr_subcv_kernel(Ex, Ey, Jnx, Jny, Jpx, Jpy, T=400.0, need_derivs=False)
        self.assertTrue(np.all(G_400 > 0.0))
        self.assertTrue(np.all(G_400 < G_300))

        # 2. Thresholds & E.DIR gating:
        #    [0]: anti-aligned E . J < 0 -> 0
        #    [1]: |J| < I_crit -> 0
        #    [2]: E_eff <= E_min -> 0
        #    [3]: tiny E_eff > E_min triggering exp(-700) guard -> exact finite 0
        Ex_g = np.array([3.0e5, 3.0e5, 5.0e2, 1.5e3])
        Ey_g = np.zeros(4)
        Jnx_g = np.array([-10.0, 1e-30, 10.0, 10.0])
        Jny_g = np.zeros(4)
        Jpx_g = np.array([-5.0, 1e-30, 5.0, 5.0])
        Jpy_g = np.zeros(4)
        G_g, dEx, dEy, dJnx, dJny, dJpx, dJpy = _selberherr_subcv_kernel(
            Ex_g, Ey_g, Jnx_g, Jny_g, Jpx_g, Jpy_g, T=300.0, need_derivs=True
        )
        for arr in (G_g, dEx, dEy, dJnx, dJny, dJpx, dJpy):
            self.assertTrue(np.all(np.isfinite(arr)))
            np.testing.assert_array_equal(arr, np.zeros(4))

    def test_selberherr_kernel_derivatives_match_finite_differences(self):
        # Oblique 2D fields and currents spanning both below and above E_gran
        inputs = [
            np.array([2.8e5, 5.2e5]),   # Ex
            np.array([1.7e5, -2.1e5]),  # Ey
            np.array([12.0, 8.5]),      # Jnx
            np.array([5.5, -2.0]),      # Jny
            np.array([6.0, 4.2]),       # Jpx
            np.array([3.1, -1.8]),      # Jpy
        ]
        _, *ana_derivs = _selberherr_subcv_kernel(*inputs, T=350.0, need_derivs=True)

        for idx, ana in enumerate(ana_derivs):
            h = 1e-6 * np.maximum(1.0, np.abs(inputs[idx]))
            plus = [arr.copy() for arr in inputs]
            minus = [arr.copy() for arr in inputs]
            plus[idx] += h
            minus[idx] -= h
            fd = (
                _selberherr_subcv_kernel(*plus, T=350.0, need_derivs=False)
                - _selberherr_subcv_kernel(*minus, T=350.0, need_derivs=False)
            ) / (2.0 * h)
            np.testing.assert_allclose(ana, fd, rtol=1e-7, atol=1e-12)


class ImpactIonizationSubCVTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def test_interface_unscaling_and_oxide_field_isolation(self):
        # Uniform doping in Silicon so low-field mobility is identical everywhere in Si.
        mesh = DeviceMesher()
        mesh.add_x_region(start=0.0, end=0.50, h1=0.10, ratio=1.0)
        mesh.add_y_region(start=0.0, end=0.04, h1=0.02, ratio=1.0)   # Oxide (dy = 0.02)
        mesh.add_y_region(start=0.04, end=0.24, h1=0.05, ratio=1.0)  # Silicon (dy = 0.05)
        mesh.add_device_region("SiO2", 0.0, 0.50, 0.0, 0.04)
        mesh.add_device_region("Silicon", 0.0, 0.50, 0.04, 0.24)
        mesh.add_doping_region("N", 1e16, 0.0, 0.50, 0.04, 0.24)
        mesh.add_contact("Left", 0.0, 0.0, 0.04, 0.24, type="ohmic")
        mesh.add_contact("Right", 0.50, 0.50, 0.04, 0.24, type="ohmic")

        physics = PhysicsEngine(
            PhysicsConfig(
                linear_impact_ionization=True,
                field_dependent_mobility=False,
                bgn_KLAASSEN=False,
            )
        )
        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh, physics).process_interfaces()
            adapter = TCADDataAdapter(mesh)

        payload = adapter.get_solver_payload()
        state = DeviceState(payload)
        BoundaryManager(payload, physics).initialize_device_boundaries(state)

        # Purely horizontal uniform electric field E_x = -3e5 V/cm and uniform n, p in Silicon
        X, Y = np.meshgrid(state.x, state.y)
        state.phi = (3.0e5 * X).ravel()
        state.n = np.where(state.semiconductor_mask, 1e15, 0.0)
        state.p = np.where(state.semiconductor_mask, 2e14, 0.0)

        res_base = physics.get_newton_generation(state)

        # Locate an interior Si/SiO2 interface node (0 < semi_fvm_fraction < 1) and an interior bulk Si node
        interior_x = (np.arange(state.N_unk) % state.Nx > 0) & (np.arange(state.N_unk) % state.Nx < state.Nx - 1)
        iface_nodes = np.flatnonzero(interior_x & (state.semi_fvm_fraction > 0.0) & (state.semi_fvm_fraction < 1.0))
        bulk_nodes = np.flatnonzero(interior_x & (state.semi_fvm_fraction == 1.0))
        self.assertGreater(iface_nodes.size, 0)
        self.assertGreater(bulk_nodes.size, 0)

        # Verify exact FVM volume weighting: G_iface == semi_fvm_fraction * G_bulk
        # (proves edge_semi_frac_x unscaling prevents double-counting the interface fraction!)
        expected_iface_G = state.semi_fvm_fraction[iface_nodes] * res_base["G"][bulk_nodes[0]]
        self.assertGreater(res_base["G"][bulk_nodes[0]], 1.0)
        np.testing.assert_allclose(res_base["G"][iface_nodes], expected_iface_G, rtol=1e-12)

        # Inject a massive 50 V potential spike strictly inside pure oxide nodes (~1.25e7 V/cm oxide E_y!)
        state.phi[state.oxide_idx] += 50.0
        res_high_ox = physics.get_newton_generation(state)

        # Pure oxide field must NOT leak into silicon or Si/SiO2 interface generation or derivatives
        for key in res_base:
            np.testing.assert_allclose(res_high_ox[key], res_base[key], rtol=1e-13, atol=1e-15)

    def test_gummel_newton_parity_and_contact_masking(self):
        # Includes an ohmic contact AND a Schottky contact (both v_surf=False and v_surf=True)
        for v_surf in (False, True):
            with self.subTest(schottky_vsurf=v_surf):
                _, _, physics, state = _build_graded_si_oxide_device(
                    linear_impact_ionization=True,
                    mobility_mode="none",
                    schottky_right=True,
                    schottky_vsurf=v_surf,
                )
                X, Y = np.meshgrid(state.x, state.y)
                state.phi = (18.0 * (X / X.max()) + 3.0 * (Y / Y.max())).ravel()
                state.n = np.where(state.semiconductor_mask, (1e15 * (1.0 + X / X.max())).ravel(), 0.0)
                state.p = np.where(state.semiconductor_mask, (5e14 * (2.0 - X / X.max())).ravel(), 0.0)

                res = physics.get_newton_generation(state)
                cur = CurrentDensityEngine().calculate_edge_currents(state)
                E_x = -np.diff(state.phi) / state.dx
                E_x[np.arange(state.Nx - 1, state.N_unk - 1, state.Nx)] = 0.0
                E_y = -(state.phi[state.Nx:] - state.phi[:-state.Nx]) / state.dy
                dirichlet_contacts = np.concatenate([state.ohmic_nodes, state.schottky_vsurf_false_nodes])

                _, g_gummel = physics.get_generation(
                    state.n, state.p, E_x, E_y,
                    cur["Jn_x"], cur["Jn_y"], cur["Jp_x"], cur["Jp_y"],
                    dx=state.dx, dy=state.dy,
                    contact_nodes=dirichlet_contacts,
                    elem_semi=state.elem_semi,
                    edge_semi_frac_x=state.edge_semi_frac_x,
                    edge_semi_frac_y=state.edge_semi_frac_y,
                    Nx=state.Nx, Ny=state.Ny,
                )

                self.assertGreater(np.max(res["G"]), 1.0)
                np.testing.assert_allclose(res["G"], g_gummel, rtol=1e-13, atol=1e-15)

                # Oxide & Dirichlet contacts must be zero across G and all 15 derivatives
                for arr in res.values():
                    np.testing.assert_array_equal(arr[state.oxide_idx], 0.0)
                    np.testing.assert_array_equal(arr[dirichlet_contacts], 0.0)

                # Active v_surf=True Schottky semiconductor nodes keep generation (not Dirichlet)
                if v_surf:
                    self.assertGreater(np.max(res["G"][state.schottky_vsurf_true_nodes]), 0.0)


class ImpactIonizationNewtonJacobianTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def test_2d_graded_si_oxide_jacobian_across_all_mobility_models(self):
        for mode in ("none", "ct", "quasi", "zak"):
            with self.subTest(mobility_mode=mode):
                _, adapter, physics, state = _build_graded_si_oxide_device(
                    linear_impact_ionization=True,
                    mobility_mode=mode,
                    bgn_klaassen=True,
                )
                X, Y = np.meshgrid(state.x, state.y)
                x_n = X / X.max()
                y_n = Y / Y.max()

                # Strong non-uniform phi, n, p so drift, diffusion, BGN, and carrier-dependent
                # mobility slopes (dD_dc_start / dD_dc_end) are all simultaneously active.
                state.phi = (16.0 * x_n + 4.5 * y_n + 2.0 * x_n * y_n).ravel()
                state.n = np.where(
                    state.semiconductor_mask,
                    (1e15 * np.exp(4.0 * x_n - 2.0 * y_n)).ravel(),
                    0.0,
                )
                state.p = np.where(
                    state.semiconductor_mask,
                    (1e15 * np.exp(-3.5 * x_n + 2.5 * y_n)).ravel(),
                    0.0,
                )

                sdm = StateDependentModels(state, physics.config, adapter)
                derivs = sdm.update_all_state_dependent_models(
                    state.phi, state.n, state.p, linearize=(mode != "none")
                )
                e_slopes, h_slopes = (None, None) if derivs is None else derivs

                # Confirm mobility derivatives are genuinely non-zero when expected
                if mode in ("ct", "quasi", "zak"):
                    self.assertGreater(np.max(np.abs(e_slopes.dD_dphi_x)), 0.0)
                    self.assertGreater(np.max(np.abs(h_slopes.dD_dphi_x)), 0.0)
                if mode in ("quasi", "zak"):
                    self.assertGreater(np.max(np.abs(e_slopes.dD_dc_start_x)), 0.0)
                    self.assertGreater(np.max(np.abs(h_slopes.dD_dc_start_x)), 0.0)

                res = physics.get_newton_generation(state, electron_slopes=e_slopes, hole_slopes=h_slopes)
                self.assertIsInstance(res, dict)
                self.assertGreater(np.max(res["G"]), 1.0)

                N, Nx = state.N_unk, state.Nx
                J_ana = {
                    "phi": _assemble_stencil_matrix(
                        N, Nx,
                        res["dG_dpsi_main"], res["dG_dpsi_right"], res["dG_dpsi_left"],
                        res["dG_dpsi_top"], res["dG_dpsi_bottom"],
                    ),
                    "n": _assemble_stencil_matrix(
                        N, Nx,
                        res["dG_dn_main"], res["dG_dn_right"], res["dG_dn_left"],
                        res["dG_dn_top"], res["dG_dn_bottom"],
                    ),
                    "p": _assemble_stencil_matrix(
                        N, Nx,
                        res["dG_dp_main"], res["dG_dp_right"], res["dG_dp_left"],
                        res["dG_dp_top"], res["dG_dp_bottom"],
                    ),
                }

                phi0, n0, p0 = state.phi.copy(), state.n.copy(), state.p.copy()

                def eval_G(phi_v, n_v, p_v):
                    state.phi, state.n, state.p = phi_v, n_v, p_v
                    sdm.update_all_state_dependent_models(phi_v, n_v, p_v, linearize=False)
                    return physics.get_newton_generation(state)["G"].copy()

                # Build 5-point stencil mask to also prove zero leakage outside the stencil
                stencil_mask = np.zeros((N, N), dtype=bool)
                for k in range(N):
                    stencil_mask[k, k] = True
                    if (k % Nx) < Nx - 1:
                        stencil_mask[k, k + 1] = True
                    if (k % Nx) > 0:
                        stencil_mask[k, k - 1] = True
                    if k + Nx < N:
                        stencil_mask[k, k + Nx] = True
                    if k - Nx >= 0:
                        stencil_mask[k, k - Nx] = True

                for var_name, base_v in (("phi", phi0), ("n", n0), ("p", p0)):
                    J_fd = np.zeros((N, N), dtype=float)
                    for j in range(N):
                        if var_name != "phi" and not state.semiconductor_mask[j]:
                            continue
                        h = 1e-6 * max(1.0, abs(base_v[j]))
                        vp = base_v.copy()
                        vm = base_v.copy()
                        vp[j] += h
                        vm[j] -= h
                        if var_name == "phi":
                            gp, gm = eval_G(vp, n0, p0), eval_G(vm, n0, p0)
                        elif var_name == "n":
                            gp, gm = eval_G(phi0, vp, p0), eval_G(phi0, vm, p0)
                        else:
                            gp, gm = eval_G(phi0, n0, vp), eval_G(phi0, n0, vm)
                        J_fd[:, j] = (gp - gm) / (2.0 * h)

                    # 1. Exact zero outside 5-point stencil
                    np.testing.assert_array_equal(J_fd[~stencil_mask], 0.0)
                    # 2. Exact match inside 5-point stencil
                    scale = max(1.0, float(np.max(np.abs(J_ana[var_name]))))
                    rel_err = float(np.max(np.abs(J_ana[var_name] - J_fd))) / scale
                    self.assertLess(rel_err, 1e-6, f"FD mismatch for mode={mode}, var={var_name}: {rel_err}")

    def test_1d_gummel_parity_and_newton_jacobian_finite_difference(self):
        # Construct a minimal 1D (Ny=1) DeviceState payload directly
        Nx = 8
        x = np.array([0.0, 0.05, 0.12, 0.20, 0.30, 0.42, 0.56, 0.72]) * 1e-4
        dx = np.diff(x)
        cv_x = np.zeros(Nx)
        cv_x[0] = 0.5 * dx[0]
        cv_x[-1] = 0.5 * dx[-1]
        cv_x[1:-1] = 0.5 * (dx[:-1] + dx[1:])

        VT = constants.SimState.VT
        payload = {
            "grid": {
                "Nx": Nx,
                "Ny": 1,
                "N_unk": Nx,
                "x": x,
                "y": np.array([0.0]),
                "dx": dx,
                "dy": np.array([], dtype=float),
                "cv_x": cv_x,
                "cv_y": np.ones(Nx),
            },
            "physics": {
                "C_net_col": np.zeros(Nx),
                "N_D_col": np.full(Nx, 1e16),
                "N_A_col": np.zeros(Nx),
                "eps_x": np.full(Nx - 1, 11.7 * 8.854e-14),
                "eps_y": np.array([], dtype=float),
                "nie_col": np.full(Nx, 1e10),
                "tau_n_col": np.full(Nx, 1e-6),
                "tau_p_col": np.full(Nx, 1e-6),
                "Dn_x": np.full(Nx - 1, 1000.0 * VT),
                "Dn_y": np.array([], dtype=float),
                "Dp_x": np.full(Nx - 1, 400.0 * VT),
                "Dp_y": np.array([], dtype=float),
                "semiconductor_mask": np.ones(Nx, dtype=bool),
                "elem_semi": np.empty((0, Nx - 1), dtype=bool),
                "edge_semi_frac_x": np.ones(Nx - 1, dtype=float),
                "edge_semi_frac_y": np.array([], dtype=float),
            },
            "interface_fractions": np.ones(Nx, dtype=float),
            "contacts": {},
        }
        state = DeviceState(payload)
        state.ohmic_nodes = np.array([0, Nx - 1], dtype=int)
        state.phi = np.linspace(0.0, 22.0, Nx)
        state.n = np.linspace(1e15, 3e15, Nx)
        state.p = np.linspace(2e15, 5e14, Nx)

        physics = PhysicsEngine(PhysicsConfig(linear_impact_ionization=True, field_dependent_mobility=False))
        res = physics.get_newton_generation(state)

        # 1D Gummel vs Newton parity
        cur = CurrentDensityEngine().calculate_edge_currents(state)
        E_x = -np.diff(state.phi) / state.dx
        _, g_gummel = physics.get_generation(
            state.n, state.p, E_x, np.array([]),
            cur["Jn_x"], np.array([]), cur["Jp_x"], np.array([]),
            dx=state.dx, dy=state.dy,
            contact_nodes=state.ohmic_nodes,
            edge_semi_frac_x=state.edge_semi_frac_x,
            Nx=Nx, Ny=1,
        )
        self.assertGreater(np.max(res["G"]), 1.0)
        np.testing.assert_allclose(res["G"], g_gummel, rtol=1e-13, atol=1e-15)

        # Top/bottom derivatives must be strictly zero in 1D
        for k in ("dG_dpsi_top", "dG_dpsi_bottom", "dG_dn_top", "dG_dn_bottom", "dG_dp_top", "dG_dp_bottom"):
            np.testing.assert_array_equal(res[k], 0.0)

        # Finite-difference check for 1D derivatives
        J_ana = {
            "phi": _assemble_stencil_matrix(Nx, Nx, res["dG_dpsi_main"], res["dG_dpsi_right"], res["dG_dpsi_left"], np.zeros(Nx), np.zeros(Nx)),
            "n": _assemble_stencil_matrix(Nx, Nx, res["dG_dn_main"], res["dG_dn_right"], res["dG_dn_left"], np.zeros(Nx), np.zeros(Nx)),
            "p": _assemble_stencil_matrix(Nx, Nx, res["dG_dp_main"], res["dG_dp_right"], res["dG_dp_left"], np.zeros(Nx), np.zeros(Nx)),
        }
        phi0, n0, p0 = state.phi.copy(), state.n.copy(), state.p.copy()
        for var_name, base_v in (("phi", phi0), ("n", n0), ("p", p0)):
            J_fd = np.zeros((Nx, Nx), dtype=float)
            for j in range(Nx):
                h = 1e-6 * max(1.0, abs(base_v[j]))
                vp, vm = base_v.copy(), base_v.copy()
                vp[j] += h
                vm[j] -= h
                for arr, val in ((state.phi, phi0), (state.n, n0), (state.p, p0)):
                    arr[:] = val
                if var_name == "phi":
                    state.phi = vp
                    gp = physics.get_newton_generation(state)["G"].copy()
                    state.phi = vm
                    gm = physics.get_newton_generation(state)["G"].copy()
                elif var_name == "n":
                    state.n = vp
                    gp = physics.get_newton_generation(state)["G"].copy()
                    state.n = vm
                    gm = physics.get_newton_generation(state)["G"].copy()
                else:
                    state.p = vp
                    gp = physics.get_newton_generation(state)["G"].copy()
                    state.p = vm
                    gm = physics.get_newton_generation(state)["G"].copy()
                J_fd[:, j] = (gp - gm) / (2.0 * h)
            state.phi, state.n, state.p = phi0.copy(), n0.copy(), p0.copy()
            scale = max(1.0, float(np.max(np.abs(J_ana[var_name]))))
            self.assertLess(float(np.max(np.abs(J_ana[var_name] - J_fd))) / scale, 1e-6)


class ImpactIonizationNewtonIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def test_full_coupled_3N_newton_jacobian_all_variables_with_impact_ionization(self):
        # Verify the full assembled 3N x 3N Newton Jacobian (Poisson + Electron + Hole)
        # with coupled impact ionization AND field-dependent mobility across all 4 variable modes.
        # Use a compact graded SiO2/Si mesh so cell-to-cell dphi ~ 0.15-0.25 V gives strong
        # E ~ 3e5 V/cm (active impact ionization) while keeping B(+dpsi)/B(-dpsi) well above
        # float64 machine epsilon for clean central finite differences even in SLOTBOOM.
        for var_mode in ("LINEAR", "LOGARITHMIC", "QUASI_FERMI", "SLOTBOOM"):
            with self.subTest(solving_variable=var_mode):
                mesh = DeviceMesher()
                mesh.add_x_region(start=0.0, end=0.03, h1=0.0045, ratio=1.12)
                mesh.add_y_region(start=0.0, end=0.008, h1=0.004, ratio=1.0)
                mesh.add_y_region(start=0.008, end=0.028, h1=0.0045, ratio=1.12)
                mesh.add_device_region("SiO2", 0.0, 0.03, 0.0, 0.008)
                mesh.add_device_region("Silicon", 0.0, 0.03, 0.008, 0.028)
                mesh.add_doping_region("N", 5e17, 0.0, 0.015, 0.008, 0.028)
                mesh.add_doping_region("P", 1e16, 0.015, 0.03, 0.008, 0.028)
                mesh.add_contact("Left", 0.0, 0.0, 0.008, 0.028, type="ohmic")
                mesh.add_contact("Right", 0.03, 0.03, 0.008, 0.028, type="ohmic")

                physics = PhysicsEngine(
                    PhysicsConfig(
                        linear_impact_ionization=True,
                        field_dependent_mobility=True,
                        bgn_KLAASSEN=True,
                    )
                )
                with redirect_stdout(StringIO()):
                    mesh.generate_nodes()
                    mesh.generate_elements()
                    mesh.generate_edges()
                    PropertyAssigner(mesh, physics).assign_properties()
                    InterfaceHandler(mesh, physics).process_interfaces()
                    adapter = TCADDataAdapter(mesh)
                payload = adapter.get_solver_payload()
                state = DeviceState(payload)
                BoundaryManager(payload, physics).initialize_device_boundaries(state)

                X, Y = np.meshgrid(state.x, state.y)
                x_n = X / X.max()
                y_n = Y / Y.max()
                VT = constants.SimState.VT

                # E_x ~ 3.0e5 V/cm, E_y ~ 1.0e5 V/cm with dphi/cell ~ 0.14 V (~5.5 VT)
                state.phi = (0.9 * (x_n - 0.5) + 0.28 * (y_n - 0.5)).ravel()
                state.n = np.where(state.semiconductor_mask, (1e15 * (1.0 + 0.8 * x_n + 0.4 * y_n)).ravel(), 0.0)
                state.p = np.where(state.semiconductor_mask, (8e14 * (1.6 - 0.5 * x_n + 0.3 * y_n)).ravel(), 0.0)

                pn = PoissonNewton(physics, var_mode, state)
                en = ElectronNewton(physics, var_mode, state)
                hn = HoleNewton(physics, var_mode, state)
                sdm = StateDependentModels(state, physics.config, adapter)

                e_slopes, h_slopes = sdm.update_all_state_dependent_models(
                    state.phi, state.n, state.p, linearize=True
                )

                # Confirm impact ionization is genuinely active on this state
                gen = physics.get_newton_generation(state, electron_slopes=e_slopes, hole_slopes=h_slopes)
                self.assertGreater(np.max(gen["G"]), 1.0)

                N = state.N_unk
                F_psi, V_psi = pn.compute_equation(state)
                F_n, V_n = en.compute_equation(state, e_slopes, h_slopes)
                F_p, V_p = hn.compute_equation(state, h_slopes, e_slopes)

                I_g = np.concatenate([pn.I_cached, en.I_cached, hn.I_cached])
                J_g = np.concatenate([pn.J_cached, en.J_cached, hn.J_cached])
                V_g = np.concatenate([V_psi, V_n, V_p])
                J_ana = coo_matrix((V_g, (I_g, J_g)), shape=(3 * N, 3 * N)).toarray()

                phi0, n0, p0 = state.phi.copy(), state.n.copy(), state.p.copy()
                semi = state.semiconductor_mask

                def eval_F_from_delta(idx, delta):
                    # Perturb solving coordinate `idx` (3*k + eq) by `delta` and evaluate F_sys
                    k = idx // 3
                    comp = idx % 3
                    phi_t, n_t, p_t = phi0.copy(), n0.copy(), p0.copy()
                    if comp == 0:
                        phi_t[k] += delta
                        if var_mode in ("QUASI_FERMI", "SLOTBOOM") and semi[k]:
                            n_t[k] = n0[k] * np.exp(delta / VT)
                            p_t[k] = p0[k] * np.exp(-delta / VT)
                    elif comp == 1 and semi[k]:
                        if var_mode == "LINEAR":
                            n_t[k] = n0[k] + delta
                        elif var_mode == "LOGARITHMIC":
                            n_t[k] = n0[k] * np.exp(delta)
                        elif var_mode == "QUASI_FERMI":
                            n_t[k] = n0[k] * np.exp(-delta / VT)
                        elif var_mode == "SLOTBOOM":
                            n_t[k] = n0[k] + state.nie[k] * delta * np.exp(phi0[k] / VT)
                    elif comp == 2 and semi[k]:
                        if var_mode == "LINEAR":
                            p_t[k] = p0[k] + delta
                        elif var_mode == "LOGARITHMIC":
                            p_t[k] = p0[k] * np.exp(delta)
                        elif var_mode == "QUASI_FERMI":
                            p_t[k] = p0[k] * np.exp(delta / VT)
                        elif var_mode == "SLOTBOOM":
                            p_t[k] = p0[k] + state.nie[k] * delta * np.exp(-phi0[k] / VT)

                    state.phi, state.n, state.p = phi_t, n_t, p_t
                    sdm.update_all_state_dependent_models(phi_t, n_t, p_t, linearize=False)
                    fp_r, _ = pn.compute_equation(state)
                    fn_r, _ = en.compute_equation(state)
                    fh_r, _ = hn.compute_equation(state)
                    F_sys = np.zeros(3 * N)
                    F_sys[0::3] = fp_r
                    F_sys[1::3] = fn_r
                    F_sys[2::3] = fh_r
                    return F_sys

                # Check continuity rows (1::3 and 2::3) against FD across all interior & interface nodes
                bnd_set = set(state.ohmic_nodes.tolist()) | set(state.schottky_vsurf_false_nodes.tolist())
                active_rows = np.array(
                    [
                        3 * k + r
                        for k in state.non_oxide_idx
                        if k not in bnd_set
                        for r in (1, 2)
                    ],
                    dtype=int,
                )

                for col in range(3 * N):
                    k = col // 3
                    comp = col % 3
                    if comp != 0 and not semi[k]:
                        continue
                    if comp == 0:
                        h = 1e-6
                    elif var_mode == "LINEAR":
                        h = 1e-6 * max(1.0, abs(n0[k] if comp == 1 else p0[k]))
                    elif var_mode in ("LOGARITHMIC", "QUASI_FERMI"):
                        h = 1e-6
                    else:  # SLOTBOOM
                        exp_fac = np.exp(phi0[k] / VT) if comp == 1 else np.exp(-phi0[k] / VT)
                        u0 = (n0[k] if comp == 1 else p0[k]) / (state.nie[k] * exp_fac)
                        h = 1e-6 * abs(u0)

                    fp = eval_F_from_delta(col, h)
                    fm = eval_F_from_delta(col, -h)
                    col_fd = (fp - fm) / (2.0 * h)
                    col_ana = J_ana[:, col]

                    scale = max(1.0, float(np.max(np.abs(col_ana[active_rows]))))
                    rel_err = float(np.max(np.abs(col_ana[active_rows] - col_fd[active_rows]))) / scale
                    self.assertLess(
                        rel_err,
                        1e-5,
                        f"3N Jacobian mismatch in {var_mode}, col={col} (node={k}, comp={comp}): rel_err={rel_err}",
                    )

    def test_newton_orchestrator_warmup_and_config_restore(self):
        # Verify warmup progression (OFF(warm) -> ON), convergence with II active,
        # and guaranteed restoration of config.linear_impact_ionization on exception.
        mesh = DeviceMesher()
        mesh.add_x_region(start=0.0, end=0.5, h1=0.05, ratio=1.0)
        mesh.add_y_region(start=0.0, end=0.2, h1=0.1, ratio=1.0)
        mesh.add_device_region("Silicon", 0.0, 0.5, 0.0, 0.2)
        mesh.add_doping_region("P", 5e16, 0.0, 0.25, 0.0, 0.2)
        mesh.add_doping_region("N", 5e16, 0.25, 0.5, 0.0, 0.2)
        mesh.add_contact("Anode", 0.0, 0.0, 0.0, 0.2, type="ohmic")
        mesh.add_contact("Cathode", 0.5, 0.5, 0.0, 0.2, type="ohmic")

        physics = PhysicsEngine(
            PhysicsConfig(
                field_dependent_mobility=True,
                linear_impact_ionization=True,
                impact_ionization_warmup_iters=2,
            )
        )
        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh, physics).process_interfaces()
            adapter = TCADDataAdapter(mesh)

        payload = adapter.get_solver_payload()
        state = DeviceState(payload)
        boundaries = BoundaryManager(payload, physics)
        boundaries.initialize_device_boundaries(state)
        with redirect_stdout(StringIO()):
            ThermalEquilibrium(physics).solve_equilibrium(state)

        # Apply reverse bias where impact ionization is active
        adapter.contacts["CATHODE"]["voltage"] = 0.5
        boundaries.apply_bias(state)

        newton = NewtonOrchestrator(state, physics, "quasi_fermi", adapter)
        buf = StringIO()
        with redirect_stdout(buf):
            newton.solve_newton_loop(max_iter=25)
        log = buf.getvalue()

        self.assertFalse(newton.iterations_lim_reached, f"Newton failed to converge:\n{log}")
        self.assertGreater(float(np.max(physics.get_newton_generation(state)["G"])), 0.0)
        self.assertIn("ii=ON(warm=2)", log)
        self.assertIn("OFF(warm)", log)
        self.assertTrue(physics.config.linear_impact_ionization)

        # Even if spsolve raises during warmup, config.linear_impact_ionization must be restored
        with patch("solver.Engines.Newton.Helpers.Newton_Linear_Solver.spsolve", side_effect=ZeroDivisionError("boom")):
            with self.assertRaises(ZeroDivisionError):
                with redirect_stdout(StringIO()):
                    newton.solve_newton_loop(max_iter=5)
        self.assertTrue(physics.config.linear_impact_ionization)

    def test_quasi_fermi_preserves_density_on_large_clipped_phi_step(self):
        # Rigid shift dx_phi = dx_var_n = dx_var_p = 50 V means d_ln_n = d_ln_p = 0;
        # clipping dx_phi to 5*VT must NOT leak into exp((dx_phi - dx_var_n) / VT),
        # both with II OFF (coupled limiter) and II ON (element-wise clamping).
        for ii_enabled in (False, True):
            with self.subTest(linear_impact_ionization=ii_enabled):
                _, adapter, physics, state = _build_graded_si_oxide_device(
                    linear_impact_ionization=ii_enabled,
                    mobility_mode="none",
                )
                with redirect_stdout(StringIO()):
                    ThermalEquilibrium(physics).solve_equilibrium(state)
                n_before = state.n.copy()
                p_before = state.p.copy()

                newton = NewtonOrchestrator(state, physics, "quasi_fermi", adapter)
                dx_rigid = np.full(3 * state.N_unk, 50.0, dtype=float)
                zero_step = np.zeros(3 * state.N_unk, dtype=float)
                calls = 0

                def rigid_then_converge(A, b):
                    nonlocal calls
                    calls += 1
                    return dx_rigid if calls == 1 else zero_step

                buf = StringIO()
                with patch("solver.Engines.Newton.Helpers.Newton_Linear_Solver.spsolve", side_effect=rigid_then_converge):
                    with redirect_stdout(buf):
                        newton.solve_newton_loop(max_iter=3, tol_phi=1e-6, tol_n_var=1e-6, tol_p_var=1e-6)

                self.assertNotIn("nonfinite trial state", buf.getvalue())
                np.testing.assert_allclose(state.n, n_before, rtol=1e-12, atol=1e-30)
                np.testing.assert_allclose(state.p, p_before, rtol=1e-12, atol=1e-30)

    def test_exponential_update_uses_deep_fermi_underflow_floor(self):
        _, adapter, physics, state = _build_graded_si_oxide_device(linear_impact_ionization=True)
        VT = constants.SimState.VT

        for var_mode in ("LOGARITHMIC", "QUASI_FERMI"):
            with self.subTest(solving_variable=var_mode):
                phi_curr = np.zeros(state.N_unk)
                n_curr = np.where(state.semiconductor_mask, 1e-220, 0.0)
                p_curr = np.where(state.semiconductor_mask, 1e-295, 0.0)
                dx_phi = np.zeros(state.N_unk)

                # Zero step on n keeps 1e-220 intact (not lifted to 1e-100);
                # huge negative step on p clamps cleanly to UNDERFLOW_CARRIER_FLOOR (1e-300).
                if var_mode == "LOGARITHMIC":
                    dx_var_n = np.zeros(state.N_unk)
                    dx_var_p = np.full(state.N_unk, -50.0)
                else:
                    dx_var_n = np.zeros(state.N_unk)
                    dx_var_p = np.full(state.N_unk, -50.0 * VT)

                _, n_new, p_new = apply_variable_update(
                    state, var_mode, phi_curr, n_curr, p_curr, dx_phi, dx_var_n, dx_var_p, VT
                )
                np.testing.assert_allclose(n_new[state.non_oxide_idx], 1e-220, rtol=1e-12)
                np.testing.assert_array_equal(p_new[state.non_oxide_idx], UNDERFLOW_CARRIER_FLOOR)
                np.testing.assert_array_equal(n_new[state.oxide_idx], 0.0)
                np.testing.assert_array_equal(p_new[state.oxide_idx], 0.0)

    def test_step_control_routing_across_damping_and_clamping_modes(self):
        _, _, _, state = _build_graded_si_oxide_device(linear_impact_ionization=True)
        VT = constants.SimState.VT
        N = state.N_unk
        dx = np.zeros(3 * N)
        semi0 = state.non_oxide_idx[0]
        dx[0::3] = 0.01
        dx[3 * semi0 + 2] = 20.0  # large log_p jump on one node

        # 1. Coupled directional damping (II off) scales entire step uniformly
        coupled = limit_newton_step(dx, state, "LOGARITHMIC", VT, has_field_mobility=True, use_elementwise_clamp=False)
        self.assertEqual(coupled["limit_reason"], "dln_p")
        self.assertAlmostEqual(coupled["step_fraction"], 2.0 / 20.0, places=12)
        self.assertAlmostEqual(coupled["dx_phi"][semi0], 0.01 * 0.1, places=12)

        # 2. Element-wise log clamping (II on) clamps only the hot node, leaving dx_phi unscaled
        clamped = limit_newton_step(dx, state, "LOGARITHMIC", VT, has_field_mobility=True, use_elementwise_clamp=True)
        self.assertEqual(clamped["limit_reason"], "clip_ln")
        self.assertEqual(clamped["step_fraction"], 1.0)
        self.assertAlmostEqual(clamped["dx_phi"][semi0], 0.01, places=12)
        self.assertAlmostEqual(clamped["dx_var_p"][semi0], 5.0, places=12)

        # 3. Potential-only clamp (LINEAR / SLOTBOOM) leaves carrier step untouched
        dx_lin = np.zeros(3 * N)
        dx_lin[0::3] = 1.0
        dx_lin[1::3] = 1e14
        pot_only = limit_newton_step(dx_lin, state, "LINEAR", VT, has_field_mobility=False, use_elementwise_clamp=False)
        self.assertEqual(pot_only["limit_reason"], "clip_phi")
        self.assertEqual(pot_only["step_fraction"], 1.0)
        np.testing.assert_allclose(pot_only["dx_phi"], 5.0 * VT, rtol=1e-12)
        np.testing.assert_array_equal(pot_only["dx_var_n"], 1e14)


if __name__ == "__main__":
    unittest.main()
