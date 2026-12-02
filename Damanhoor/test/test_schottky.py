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
from solver.Boundaries.Boundary_Manager import BoundaryManager
from solver.Device_State import DeviceState
from solver.tcad_adapter import TCADDataAdapter


class SchottkyContactTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def make_diode(self, contact_bounds=(0.0, 0.0, 0.0, 1.0), with_oxide=False, **contact_options):
        mesh = DeviceMesher()
        mesh.add_x_region(start=0.0, end=1.0, h1=0.1, ratio=1.0)
        mesh.add_y_region(start=0.0, end=1.0, h1=0.1, ratio=1.0)
        mesh.add_device_region("silicon", 0.0, 1.0, 0.0, 1.0)
        mesh.add_doping_region("n", 1e16, 0.0, 1.0, 0.0, 1.0)
        mesh.add_contact("anode", *contact_bounds, type="schottky", barrier_height=0.7, **contact_options)
        mesh.add_contact("cathode", 1.0, 1.0, 0.0, 1.0)
        if with_oxide:
            mesh.add_device_region("oxide", 0.3, 0.7, 0.0, 0.2)
            mesh.add_contact("gate", 0.3, 0.7, 0.0, 0.0, type="schottky")

        physics = PhysicsEngine(PhysicsConfig(
            field_dependent_mobility=False,
            con_srh_recombination=False,
            bgn_KLAASSEN=False,
        ))
        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh).process_interfaces()
            adapter = TCADDataAdapter(mesh)
        return physics, adapter

    def initialize(self, physics, adapter):
        payload = adapter.get_solver_payload()
        state = DeviceState(payload)
        BoundaryManager(payload, physics).initialize_device_boundaries(state)
        return state

    def test_box_uses_its_longer_axis_for_all_contact_nodes(self):
        physics, adapter = self.make_diode((0.2, 0.6, 0.1, 0.9), v_surf_n=100.0)
        state = self.initialize(physics, adapter)
        contact_nodes = adapter.contacts["ANODE"]["nodes"]
        np.testing.assert_array_equal(state.schottky_nodes, contact_nodes)
        np.testing.assert_array_equal(state.schottky_contact_nodes, contact_nodes)
        area = state.cv_x[contact_nodes] * state.cv_y[contact_nodes]
        np.testing.assert_allclose(state.schottky_s_n * area, 100.0 * state.cv_y[contact_nodes])

    def test_contact_vectors_apply_distinct_bias_and_carrier_conditions(self):
        physics, adapter = self.make_diode(with_oxide=True)
        payload = adapter.get_solver_payload()
        state = DeviceState(payload)
        boundaries = BoundaryManager(payload, physics)
        boundaries.initialize_device_boundaries(state)

        contacts = adapter.contacts
        np.testing.assert_array_equal(state.ohmic_nodes, contacts["CATHODE"]["nodes"])
        np.testing.assert_array_equal(
            state.schottky_contact_nodes, contacts["ANODE"]["nodes"] + contacts["GATE"]["nodes"],
        )
        seed_n, seed_p = state.n.copy(), state.p.copy()
        ohmic_phi, schottky_phi = state.ohmic_phi_bnd.copy(), state.schottky_phi_bnd.copy()
        state.phi.fill(0.0)
        state.n.fill(123.0)
        state.p.fill(456.0)
        invalid_nodes = contacts["ANODE"]["nodes"][:3]
        state.n[invalid_nodes] = [0.0, np.nan, np.inf]
        state.p[invalid_nodes] = [0.0, np.inf, np.nan]
        state.load_initial_guess({"psi": state.phi, "n": state.n, "p": state.p})

        voltages = {"ANODE": 0.1, "CATHODE": -0.2, "GATE": 0.3}
        for name, voltage in voltages.items():
            contacts[name]["voltage"] = voltage
        boundaries.apply_bias(state)

        np.testing.assert_array_equal(state.ohmic_phi_bnd, ohmic_phi)
        np.testing.assert_array_equal(state.schottky_phi_bnd, schottky_phi)
        np.testing.assert_allclose(state.phi[state.ohmic_nodes], ohmic_phi + voltages["CATHODE"])
        anode_count = len(contacts["ANODE"]["nodes"])
        np.testing.assert_allclose(state.phi[contacts["ANODE"]["nodes"]], schottky_phi[:anode_count] + 0.1)
        np.testing.assert_allclose(state.phi[contacts["GATE"]["nodes"]], schottky_phi[anode_count:] + 0.3)
        np.testing.assert_array_equal(state.n[state.ohmic_nodes], state.ohmic_n_bnd)
        np.testing.assert_array_equal(state.p[state.ohmic_nodes], state.ohmic_p_bnd)
        np.testing.assert_array_equal(state.n[invalid_nodes], seed_n[invalid_nodes])
        np.testing.assert_array_equal(state.p[invalid_nodes], seed_p[invalid_nodes])
        other_anode_nodes = contacts["ANODE"]["nodes"][3:]
        np.testing.assert_array_equal(state.n[other_anode_nodes], 123.0)
        np.testing.assert_array_equal(state.p[other_anode_nodes], 456.0)
        gate = np.asarray(contacts["GATE"]["nodes"])
        np.testing.assert_array_equal(state.n[gate[~state.semiconductor_mask[gate]]], 0.0)
        np.testing.assert_array_equal(state.p[gate[~state.semiconductor_mask[gate]]], 0.0)

        biased_phi = state.phi.copy()
        # A solved Schottky density is free even when it lies below the initial-guess floor.
        node = contacts["ANODE"]["nodes"][0]
        state.n[node] = 1e-55
        boundaries.apply_bias(state)
        np.testing.assert_array_equal(state.phi, biased_phi)
        self.assertEqual(state.n[node], 1e-55)
        np.testing.assert_array_equal(state.schottky_n_bnd, seed_n[state.schottky_nodes])
        np.testing.assert_array_equal(state.schottky_p_bnd, seed_p[state.schottky_nodes])

    def test_cold_silicon_and_oxide_contacts_use_material(self):
        constants.SimState.update_temperature(77.0)
        physics, adapter = self.make_diode(with_oxide=True)
        state = self.initialize(physics, adapter)
        anode = np.asarray(adapter.contacts["ANODE"]["nodes"])
        gate_center = np.argmin(np.abs(state.x - 0.5e-4))

        self.assertTrue(np.all((0 < state.nie[anode]) & (state.nie[anode] < 1e-10)))
        gate = np.asarray(adapter.contacts["GATE"]["nodes"])
        gate_corners = gate[state.semiconductor_mask[gate]]
        self.assertTrue(len(gate_corners))
        self.assertEqual(set(state.schottky_nodes), set(anode) | set(gate_corners))
        self.assertFalse(set(anode) & set(state.oxide_idx))
        self.assertFalse(set(gate) & set(state.ohmic_nodes))
        # One metal, one Fermi level: oxide and silicon nodes of the gate share one potential.
        np.testing.assert_allclose(state.phi[gate], state.phi[gate[0]], rtol=0, atol=1e-12)
        self.assertIn(gate_center, state.oxide_idx)
        self.assertIn(gate_center, state.schottky_contact_nodes)
        self.assertEqual(state.n[gate_center], 0.0)

    def test_surface_velocity_validation(self):
        mesh = DeviceMesher()
        for parameter in ("v_surf_n", "v_surf_p"):
            for invalid in (-1.0, float("nan"), float("inf"), "invalid"):
                with self.subTest(parameter=parameter, invalid=invalid):
                    with self.assertRaisesRegex(ValueError, parameter):
                        mesh.add_contact("anode", 0, 0, 0, 1, type="schottky", **{parameter: invalid})
        self.assertEqual(mesh.contacts, [])

        for direction, bounds in (("vertical", (0, 0, 0, 1)), ("horizontal", (0.1, 0.9, 0, 0))):
            with self.subTest(direction=direction):
                physics, adapter = self.make_diode(bounds, v_surf_n="0", v_surf_p=123.0)
                state = self.initialize(physics, adapter)
                nodes = state.schottky_nodes
                cv_x, cv_y = state.cv_x[nodes], state.cv_y[nodes]
                width = cv_x if direction == "horizontal" else cv_y
                np.testing.assert_array_equal(state.schottky_s_n, 0.0)
                np.testing.assert_allclose(state.schottky_s_p * cv_x * cv_y, 123.0 * width)

        adapter.contacts["ANODE"]["v_surf_p"] = float("nan")
        with self.assertRaisesRegex(ValueError, "v_surf_p"):
            self.initialize(physics, adapter)

    def test_cold_diode_runs_with_slotboom_newton(self):
        constants.SimState.update_temperature(77.0)
        physics, adapter = self.make_diode()
        with redirect_stdout(StringIO()):
            sweep = DCSweep(adapter, "newton", physics)
            points = sweep.run_sweep("anode", 0.0, 0.05, 2, solving_variable="slotboom")
        np.testing.assert_allclose([point["voltage"] for point in points], [0.0, 0.025, 0.05])
        for point in points:
            state = point["state_data"]
            self.assertTrue(np.all(np.isfinite(state.n) & (state.n > 0.0)))
            self.assertTrue(np.all(np.isfinite(state.p) & (state.p > 0.0)))

    def test_quasi_fermi_newton_converges_without_cutback(self):
        physics, adapter = self.make_diode()
        sweep = DCSweep(adapter, "newton", physics)
        currents = []
        for steps in (1, 3):
            with redirect_stdout(StringIO()):
                points = sweep.run_sweep("anode", 0, 0.06, steps, solving_variable="quasi_fermi",
                                         cutback_config=False)
                _, current = sweep.extract_iv_data(points, "anode")
            self.assertEqual(len(points), steps + 1)
            self.assertTrue(np.isfinite(current).all())
            currents.append(current[-1])
        np.testing.assert_allclose(currents[0], currents[1], rtol=1e-5, atol=1e-18)

    def test_planar_diode_current_agrees_in_both_solvers(self):
        physics, adapter = self.make_diode()
        currents = {}
        for method in ("newton", "gummel"):
            with redirect_stdout(StringIO()):
                sweep = DCSweep(adapter, method, physics)
                points = sweep.run_sweep("anode", -0.1, 0.1, 4, solving_variable="logarithmic")
                voltage, anode_current = sweep.extract_iv_data(points, "anode")
                _, cathode_current = sweep.extract_iv_data(points, "cathode")
            np.testing.assert_allclose(voltage, [-0.1, -0.05, 0.0, 0.05, 0.1], atol=1e-12)
            np.testing.assert_allclose(anode_current, -np.asarray(cathode_current), atol=1e-18, rtol=1e-4)
            self.assertLess(anode_current[0], 0.0)
            self.assertLess(abs(anode_current[2]), 1e-18)
            self.assertGreater(anode_current[-1], 0.0)
            for point in points:
                state = point["state_data"]
                np.testing.assert_allclose(state.phi[state.ohmic_nodes], state.ohmic_phi_bnd, atol=1e-12)
                np.testing.assert_allclose(state.n[state.ohmic_nodes], state.ohmic_n_bnd, rtol=1e-10)
                np.testing.assert_allclose(state.p[state.ohmic_nodes], state.ohmic_p_bnd, rtol=1e-10)
                np.testing.assert_allclose(
                    state.phi[state.schottky_contact_nodes],
                    state.schottky_phi_bnd + point["voltage"], atol=1e-12,
                )
            currents[method] = anode_current

        np.testing.assert_allclose(currents["newton"], currents["gummel"], atol=1e-18, rtol=1e-4)


class MultiContactSchottkyOhmicTests(unittest.TestCase):
    """Several ohmic and several Schottky contacts in one structure."""

    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def make_device(self, bgn=False):
        mesh = DeviceMesher()
        mesh.add_x_region(start=0.0, end=2.0, h1=0.1, ratio=1.0)
        mesh.add_y_region(start=0.0, end=1.0, h1=0.1, ratio=1.0)
        mesh.add_device_region("silicon", 0.0, 2.0, 0.0, 1.0)
        mesh.add_doping_region("n", 1e16, 0.0, 2.0, 0.0, 1.0)
        # Schottky: barrier only, work function only, both (conflicting -> barrier wins)
        mesh.add_contact("s1", 0.2, 0.6, 0.0, 0.0, type="schottky", barrier_height=0.6)
        mesh.add_contact("s2", 1.2, 1.6, 0.0, 0.0, type="schottky", workfunction=4.97)
        mesh.add_contact("s3", 0.0, 0.0, 0.2, 0.8, type="schottky", barrier_height=0.7, workfunction=5.5)
        # Ohmic: two separate contacts
        mesh.add_contact("o1", 2.0, 2.0, 0.0, 0.4, type="ohmic")
        mesh.add_contact("o2", 2.0, 2.0, 0.6, 1.0, type="ohmic")

        physics = PhysicsEngine(PhysicsConfig(
            field_dependent_mobility=False,
            con_srh_recombination=False,
            bgn_KLAASSEN=bgn,
        ))
        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh).process_interfaces()
            adapter = TCADDataAdapter(mesh)
        return physics, adapter

    def initialize(self, physics, adapter):
        payload = adapter.get_solver_payload()
        state = DeviceState(payload)
        with self.assertWarnsRegex(UserWarning, "S3.*Using barrier_height"):
            manager = BoundaryManager(payload, physics)
        manager.initialize_device_boundaries(state)
        return state, manager

    def test_each_contact_gets_its_own_barrier_and_bias(self):
        from Physics.materials import silicon
        physics, adapter = self.make_device()
        state, manager = self.initialize(physics, adapter)
        c = adapter.contacts
        VT = constants.SimState.VT
        phi_i = physics.get_intrinsic_workfunction()

        self.assertEqual(set(manager.ohmic), {"O1", "O2"})
        self.assertEqual(set(manager.schottky), {"S1", "S2", "S3"})
        np.testing.assert_array_equal(state.ohmic_nodes, c["O1"]["nodes"] + c["O2"]["nodes"])
        np.testing.assert_array_equal(
            state.schottky_contact_nodes, c["S1"]["nodes"] + c["S2"]["nodes"] + c["S3"]["nodes"])
        np.testing.assert_array_equal(state.schottky_nodes, state.schottky_contact_nodes)
        self.assertEqual(state.schottky_s_n.shape, state.schottky_nodes.shape)

        barriers = {"S1": 0.6, "S2": 4.97 - silicon.affinity, "S3": 0.7}
        offset = 0
        for name, barrier in barriers.items():
            nodes = np.asarray(c[name]["nodes"])
            sl = slice(offset, offset + nodes.size)
            offset += nodes.size
            np.testing.assert_allclose(state.phi[nodes], phi_i - silicon.affinity - barrier, atol=1e-12)
            # n_eq = Nc exp(-phi_B / VT) without bandgap narrowing
            np.testing.assert_allclose(state.schottky_n_bnd[sl], physics.Nc * np.exp(-barrier / VT), rtol=1e-6)
            np.testing.assert_allclose(state.schottky_n_bnd[sl] * state.schottky_p_bnd[sl],
                                       state.nie[nodes] ** 2, rtol=1e-10)

        # Both ohmic contacts sit on the same 1e16 n-type silicon
        np.testing.assert_allclose(state.ohmic_n_bnd, 1e16, rtol=1e-6)
        np.testing.assert_allclose(state.ohmic_phi_bnd, state.ohmic_phi_bnd[0], atol=1e-12)

        volts = {"S1": 0.1, "S2": -0.2, "S3": 0.3, "O1": 0.4, "O2": -0.5}
        for name, v in volts.items():
            c[name]["voltage"] = v
        manager.apply_bias(state)
        for name, v in volts.items():
            nodes = np.asarray(c[name]["nodes"])
            ref = (state.ohmic_phi_bnd[np.isin(state.ohmic_nodes, nodes)] if name.startswith("O")
                   else state.schottky_phi_bnd[np.isin(state.schottky_contact_nodes, nodes)])
            np.testing.assert_allclose(state.phi[nodes], ref + v, atol=1e-12)

    def test_barrier_height_has_priority_for_every_contact(self):
        from Physics.materials import silicon
        wf = BoundaryManager.metal_workfunction
        self.assertAlmostEqual(wf({"barrier_height": 0.8, "workfunction": 4.5}), silicon.affinity + 0.8)
        self.assertAlmostEqual(wf({"workfunction": 4.5}), 4.5)
        self.assertIsNone(wf({}))   # -> midgap metal, psi = 0, for every contact type

        # Same rule for an ohmic metal-only gate and a Schottky gate on oxide.
        mesh = DeviceMesher()
        mesh.add_x_region(start=0.0, end=1.0, h1=0.1, ratio=1.0)
        mesh.add_y_region(start=-0.1, end=1.0, h1=0.05, ratio=1.0)
        mesh.add_device_region("oxide", 0.0, 1.0, -0.1, 0.0)
        mesh.add_device_region("silicon", 0.0, 1.0, 0.0, 1.0)
        mesh.add_doping_region("p", 1e16, 0.0, 1.0, 0.0, 1.0)
        mesh.add_contact("g_ohm", 0.0, 0.4, -0.1, -0.1, type="ohmic", barrier_height=0.5, workfunction=4.1)
        mesh.add_contact("g_sch", 0.6, 1.0, -0.1, -0.1, type="schottky", barrier_height=0.5, workfunction=4.1)
        mesh.add_contact("bulk", 0.0, 1.0, 1.0, 1.0, type="ohmic")
        physics = PhysicsEngine(PhysicsConfig(field_dependent_mobility=False, con_srh_recombination=False,
                                              bgn_KLAASSEN=False))
        with redirect_stdout(StringIO()):
            mesh.generate_nodes(); mesh.generate_elements(); mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh).process_interfaces()
            adapter = TCADDataAdapter(mesh)
        payload = adapter.get_solver_payload()
        state = DeviceState(payload)
        with self.assertWarns(UserWarning):
            manager = BoundaryManager(payload, physics)
        manager.initialize_device_boundaries(state)
        expected = physics.get_intrinsic_workfunction() - (silicon.affinity + 0.5)
        for name in ("G_OHM", "G_SCH"):
            np.testing.assert_allclose(state.phi[adapter.contacts[name]["nodes"]], expected, atol=1e-12)

    def sweep_and_currents(self, physics, adapter, method, variable, contact="S1", v_stop=0.2, steps=4):
        sweep = DCSweep(adapter, method, physics)
        with redirect_stdout(StringIO()):
            points = sweep.run_sweep(contact, 0.0, v_stop, steps, solving_variable=variable,
                                     cutback_config=False)
            currents = {name: np.asarray(sweep.extract_iv_data(points, name)[1])
                        for name in ("S1", "S2", "S3", "O1", "O2")}
        for name in adapter.contacts:
            adapter.contacts[name]["voltage"] = 0.0
        return points, currents

    def test_sweep_after_equilibrium_is_current_free_at_zero_bias_and_converges(self):
        for bgn in (False, True):
            physics, adapter = self.make_device(bgn=bgn)
            for method, variable in (("newton", "logarithmic"), ("newton", "quasi_fermi"),
                                     ("gummel", "logarithmic")):
                with self.subTest(bgn=bgn, method=method, variable=variable):
                    points, I = self.sweep_and_currents(physics, adapter, method, variable)
                    self.assertEqual(len(points), 5)          # no step failed
                    scale = np.max(np.abs(I["S1"]))
                    self.assertGreater(I["S1"][-1], 0.0)      # forward-biased Schottky on n-Si
                    for name in I:                            # equilibrium: no terminal current
                        self.assertLess(abs(I[name][0]), 1e-6 * scale)
                    total = sum(I.values())                    # Kirchhoff at every bias
                    np.testing.assert_allclose(total, 0.0, atol=1e-3 * scale)
                    state = points[0]["state_data"]
                    np.testing.assert_allclose(state.n[state.schottky_nodes], state.schottky_n_bnd, rtol=1e-6)
                    np.testing.assert_allclose(state.p[state.schottky_nodes], state.schottky_p_bnd, rtol=1e-6)

    def test_single_large_bias_step_on_schottky_converges(self):
        physics, adapter = self.make_device()
        for variable in ("logarithmic", "quasi_fermi"):
            for v in (0.3, -1.0):
                with self.subTest(variable=variable, v=v):
                    points, _ = self.sweep_and_currents(physics, adapter, "newton", variable,
                                                        v_stop=v, steps=1)
                    self.assertEqual(len(points), 2)
