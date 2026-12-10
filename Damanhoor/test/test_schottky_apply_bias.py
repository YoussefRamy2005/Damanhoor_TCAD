import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Mesh.Interface_handling import InterfaceHandler
from Mesh.Property_Assigner import PropertyAssigner
from Mesh.mesher import DeviceMesher
from Physics import constants
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from solver.Boundaries.Boundary_Manager import BoundaryManager
from solver.Device_State import DeviceState
from solver.tcad_adapter import TCADDataAdapter


class SchottkyApplyBiasTests(unittest.TestCase):
    """Regression tests for BoundaryManager.apply_bias (ECE-33, Option B)."""

    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def _build_schottky_device(self, v_surf_config=True):
        mesh = DeviceMesher()
        mesh.add_x_region(start=0.0, end=1.0, h1=0.1, ratio=1.0)
        mesh.add_y_region(start=0.0, end=1.0, h1=0.1, ratio=1.0)
        mesh.add_device_region("Silicon", 0.0, 1.0, 0.0, 1.0)
        mesh.add_device_region("Oxide", 0.3, 0.7, 0.0, 0.2)
        mesh.add_doping_region("N", 1e16, 0.0, 1.0, 0.0, 1.0)
        mesh.add_contact(
            "anode",
            0.0,
            0.0,
            0.0,
            1.0,
            type="schottky",
            workfunction=4.8,
            v_surf_config=v_surf_config,
        )
        mesh.add_contact("cathode", 1.0, 1.0, 0.0, 1.0, type="ohmic")
        mesh.add_contact(
            "gate",
            0.3,
            0.7,
            0.0,
            0.0,
            type="schottky",
            workfunction=4.6,
            v_surf_config=True,
        )

        physics = PhysicsEngine(
            PhysicsConfig(
                field_dependent_mobility=False,
                con_srh_recombination=False,
                bgn_KLAASSEN=False,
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
        return adapter, state, boundaries

    def test_clears_schottky_oxide_nodes_and_repairs_only_non_positive_guesses(self):
        adapter, state, boundaries = self._build_schottky_device(v_surf_config=True)
        contacts = adapter.contacts
        eq_n = state.n.copy()
        eq_p = state.p.copy()
        schottky_phi = state.schottky_phi_bnd.copy()

        # Contaminate all Schottky nodes including oxide gate nodes and active exchange nodes
        state.phi.fill(0.0)
        state.n.fill(123.0)
        state.p.fill(456.0)
        anode_nodes = np.asarray(contacts["ANODE"]["nodes"], dtype=int)
        state.n[anode_nodes[:2]] = [0.0, -5.0]
        state.p[anode_nodes[:2]] = [-1.0, 0.0]
        state.n[anode_nodes[2]] = 1e-55

        contacts["ANODE"]["voltage"] = 0.25
        contacts["GATE"]["voltage"] = 0.4
        boundaries.apply_bias(state)

        # Oxide nodes under Schottky gate must be reset to 0.0
        gate_nodes = np.asarray(contacts["GATE"]["nodes"], dtype=int)
        gate_oxide = gate_nodes[~state.semiconductor_mask[gate_nodes]]
        self.assertTrue(gate_oxide.size > 0)
        np.testing.assert_array_equal(state.n[gate_oxide], 0.0)
        np.testing.assert_array_equal(state.p[gate_oxide], 0.0)

        # Non-positive entries return to equilibrium while positive finite entries stay free
        np.testing.assert_array_equal(state.n[anode_nodes[:2]], eq_n[anode_nodes[:2]])
        np.testing.assert_array_equal(state.p[anode_nodes[:2]], eq_p[anode_nodes[:2]])
        self.assertEqual(state.n[anode_nodes[2]], 1e-55)
        np.testing.assert_array_equal(state.n[anode_nodes[3:]], 123.0)
        np.testing.assert_array_equal(state.p[anode_nodes[2:]], 456.0)

        # Applied voltage offsets equilibrium Schottky boundary potentials
        np.testing.assert_allclose(
            state.phi[anode_nodes],
            schottky_phi[: anode_nodes.size] + 0.25,
        )

    def test_raises_value_error_on_nan_or_inf_schottky_exchange_guess(self):
        adapter, state, boundaries = self._build_schottky_device(v_surf_config=True)
        anode_nodes = np.asarray(adapter.contacts["ANODE"]["nodes"], dtype=int)

        for field_name in ("n", "p"):
            for bad_val in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(field=field_name, bad_val=bad_val):
                    state.n[:] = 1e10
                    state.p[:] = 1e4
                    getattr(state, field_name)[anode_nodes[0]] = bad_val
                    with self.assertRaisesRegex(ValueError, "Non-finite"):
                        boundaries.apply_bias(state)

    def test_fixed_vsurf_false_schottky_clamps_to_equilibrium(self):
        adapter, state, boundaries = self._build_schottky_device(v_surf_config=False)
        anode_nodes = np.asarray(adapter.contacts["ANODE"]["nodes"], dtype=int)
        eq_n = state.n[anode_nodes].copy()
        eq_p = state.p[anode_nodes].copy()

        # Even if bad values exist on v_surf_config=False nodes, they are overwritten deterministically
        state.n[anode_nodes] = [0.0, float("nan")] + [123.0] * (len(anode_nodes) - 2)
        state.p[anode_nodes] = [float("inf"), -1.0] + [456.0] * (len(anode_nodes) - 2)
        boundaries.apply_bias(state)

        np.testing.assert_array_equal(state.n[anode_nodes], eq_n)
        np.testing.assert_array_equal(state.p[anode_nodes], eq_p)

    def test_vsurf_config_defaults_consistently_to_false(self):
        mesh = DeviceMesher()
        mesh.add_x_region(start=0.0, end=1.0, h1=0.25, ratio=1.0)
        mesh.add_y_region(start=0.0, end=0.5, h1=0.25, ratio=1.0)
        mesh.add_device_region("Silicon", 0.0, 1.0, 0.0, 0.5)
        mesh.add_doping_region("N", 1e16, 0.0, 1.0, 0.0, 0.5)
        mesh.add_contact("anode", 0.0, 0.0, 0.0, 0.5, type="schottky", workfunction=4.8)
        mesh.add_contact("cathode", 1.0, 1.0, 0.0, 0.5, type="schottky", workfunction=4.8, v_surf_config=None)

        physics = PhysicsEngine(PhysicsConfig(field_dependent_mobility=False, bgn_KLAASSEN=False))
        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh).process_interfaces()
            adapter = TCADDataAdapter(mesh)

        # Device_Manager normalizes omitted and None v_surf_config to False
        self.assertIs(adapter.contacts["ANODE"]["v_surf_config"], False)
        self.assertIs(adapter.contacts["CATHODE"]["v_surf_config"], False)

        # BoundaryManager also defaults missing / None v_surf_config to False on raw payloads
        payload = adapter.get_solver_payload()
        del payload["contacts"]["ANODE"]["v_surf_config"]
        payload["contacts"]["CATHODE"]["v_surf_config"] = None
        state = DeviceState(payload)
        BoundaryManager(payload, physics).initialize_device_boundaries(state)

        self.assertFalse(np.any(state.schottky_vsurf_mask))
        np.testing.assert_array_equal(state.schottky_s_n, 0.0)
        np.testing.assert_array_equal(state.schottky_s_p, 0.0)


if __name__ == "__main__":
    unittest.main()
