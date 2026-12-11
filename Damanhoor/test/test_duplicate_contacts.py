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


class DuplicateContactNamesTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def test_mismatched_duplicate_contact_settings_raise(self):
        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 1.0, 0.5, 1.0)
        mesh.add_y_region(0.0, 1.0, 0.5, 1.0)
        mesh.add_contact("Gate", 0.0, 1.0, 0.0, 0.0, type="ohmic")

        with self.assertRaisesRegex(ValueError, "type"):
            mesh.add_contact("Gate", 0.0, 1.0, 1.0, 1.0, type="schottky", workfunction=4.7)

        mesh.add_contact("Anode", 0.0, 0.0, 0.0, 0.5, type="schottky", workfunction=4.7)
        with self.assertRaisesRegex(ValueError, "workfunction"):
            mesh.add_contact("Anode", 0.0, 0.5, 0.0, 0.0, type="schottky", workfunction=4.9)

    def test_multi_segment_contact_updates_all_voltages_and_merges_adapter_metadata(self):
        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 1.0, 0.5, 1.0)
        mesh.add_y_region(0.0, 1.0, 0.5, 1.0)
        mesh.add_device_region("Silicon", 0.0, 1.0, 0.0, 1.0)
        mesh.add_doping_region("P", 1e16, 0.0, 1.0, 0.0, 1.0)
        # Split gate into top and bottom segments sharing the same name "Gate".
        mesh.add_contact("Gate", 0.0, 1.0, 0.0, 0.0, type="ohmic")
        mesh.add_contact("Gate", 0.0, 1.0, 1.0, 1.0, type="ohmic")
        mesh.add_contact("Body", 1.0, 1.0, 0.5, 0.5, type="ohmic")

        mesh.set_contact_voltage("Gate", 1.25)
        self.assertEqual([c["voltage"] for c in mesh.contacts if c["name"] == "GATE"], [1.25, 1.25])

        physics = PhysicsEngine(PhysicsConfig())
        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh).process_interfaces()
            adapter = TCADDataAdapter(mesh)

        # Updating voltage after generate_nodes also updates all nodes on both segments.
        mesh.set_contact_voltage("Gate", 2.0)
        gate_mesh_nodes = [n for n in mesh.nodes if n.contact == "GATE"]
        self.assertEqual(len(gate_mesh_nodes), 6)
        self.assertTrue(all(n.voltage == 2.0 for n in gate_mesh_nodes))

        gate_info = adapter.contacts["GATE"]
        self.assertEqual(len(gate_info["segments"]), 2)
        self.assertAlmostEqual(gate_info["y_min"], -1e-5, places=12)
        self.assertAlmostEqual(gate_info["y_max"], 1.0 + 1e-5, places=12)
        self.assertEqual(len(gate_info["nodes"]), 6)

        # Sweeping "Gate" applies bias uniformly to both top and bottom segments.
        sweeper = DCSweep(adapter, "newton", physics)
        with redirect_stdout(StringIO()):
            points = sweeper.run_sweep("Gate", 0.0, 1.0, num_steps=2, solving_variable="logarithmic")

        state_last = points[-1]["state_data"]
        gate_nodes = np.asarray(gate_info["nodes"], dtype=int)
        np.testing.assert_allclose(
            state_last.phi[gate_nodes],
            points[0]["state_data"].phi[gate_nodes] + 1.0,
            atol=1e-12,
        )


if __name__ == "__main__":
    unittest.main()
