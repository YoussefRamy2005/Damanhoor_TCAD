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


class OhmicContactTests(unittest.TestCase):
    """Regression tests for ohmic low-density underflow floor and workfunction exclusion (ECE-41)."""

    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def test_device_manager_rejects_workfunction_on_ohmic_contact(self):
        mesh = DeviceMesher()
        mesh.add_x_region(start=0.0, end=1.0, h1=0.5, ratio=1.0)
        mesh.add_y_region(start=0.0, end=1.0, h1=0.5, ratio=1.0)
        with self.assertRaisesRegex(ValueError, "workfunction"):
            mesh.add_contact("Gate", 0.0, 1.0, 0.0, 0.0, type="ohmic", workfunction=4.7)

    def test_cryogenic_ohmic_enforces_carrier_floor_and_finite_potential(self):
        # At 30 K with high doping, ni**2 underflows below CARRIER_FLOOR; minority must clamp cleanly.
        constants.SimState.update_temperature(30.0)
        mesh = DeviceMesher()
        mesh.add_x_region(start=0.0, end=1.0, h1=0.25, ratio=1.0)
        mesh.add_y_region(start=0.0, end=0.5, h1=0.25, ratio=1.0)
        mesh.add_device_region("Silicon", 0.0, 1.0, 0.0, 0.5)
        mesh.add_doping_region("N", 1e20, 0.0, 1.0, 0.0, 0.5)
        mesh.add_contact("Anode", 0.0, 0.0, 0.0, 0.5, type="ohmic")

        physics = PhysicsEngine(PhysicsConfig(field_dependent_mobility=False, bgn_KLAASSEN=False))
        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh).process_interfaces()
            adapter = TCADDataAdapter(mesh)

        payload = adapter.get_solver_payload()
        state = DeviceState(payload)
        BoundaryManager(payload, physics).initialize_device_boundaries(state)

        anode = np.asarray(adapter.contacts["ANODE"]["nodes"], dtype=int)
        self.assertTrue(np.all(np.isfinite(state.phi[anode])))
        self.assertTrue(np.all(state.n[anode] >= constants.CARRIER_FLOOR))
        self.assertTrue(np.all(state.p[anode] >= constants.CARRIER_FLOOR))
        np.testing.assert_array_equal(state.p[anode], constants.CARRIER_FLOOR)

    def test_ohmic_overlapping_oxide_and_silicon_ignores_payload_workfunction(self):
        mesh = DeviceMesher()
        mesh.add_x_region(start=0.0, end=1.0, h1=0.2, ratio=1.0)
        mesh.add_y_region(start=0.0, end=0.4, h1=0.2, ratio=1.0)
        mesh.add_device_region("Silicon", 0.0, 1.0, 0.0, 0.4)
        mesh.add_device_region("Oxide", 0.2, 0.8, 0.0, 0.2)
        mesh.add_doping_region("N", 1e16, 0.0, 1.0, 0.0, 0.4)
        mesh.add_contact("Gate", 0.2, 0.8, 0.0, 0.0, type="ohmic")

        physics = PhysicsEngine(PhysicsConfig(field_dependent_mobility=False, bgn_KLAASSEN=False))
        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh).process_interfaces()
            adapter = TCADDataAdapter(mesh)

        # Even if a raw/legacy payload includes workfunction on an ohmic contact, BoundaryManager ignores it.
        payload = adapter.get_solver_payload()
        payload["contacts"]["GATE"]["workfunction"] = 4.9
        state = DeviceState(payload)
        BoundaryManager(payload, physics).initialize_device_boundaries(state)

        gate = np.asarray(adapter.contacts["GATE"]["nodes"], dtype=int)
        gate_oxide = gate[~state.semiconductor_mask[gate]]
        gate_semi = gate[state.semiconductor_mask[gate]]
        self.assertTrue(gate_oxide.size > 0 and gate_semi.size > 0)

        np.testing.assert_array_equal(state.phi[gate_oxide], 0.0)
        np.testing.assert_array_equal(state.n[gate_oxide], 0.0)
        np.testing.assert_array_equal(state.p[gate_oxide], 0.0)
        self.assertTrue(np.all(state.phi[gate_semi] > 0.0))


if __name__ == "__main__":
    unittest.main()
