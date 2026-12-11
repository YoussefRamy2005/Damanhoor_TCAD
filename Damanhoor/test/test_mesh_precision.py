import unittest
from contextlib import redirect_stdout
from io import StringIO

from Mesh.Interface_handling import InterfaceHandler
from Mesh.Property_Assigner import PropertyAssigner
from Mesh.mesher import DeviceMesher
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine


class MeshPrecisionTests(unittest.TestCase):
    def test_device_manager_preserves_fine_grid_lines_and_deduplicates_float_noise(self):
        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 1e-6, h1=2.5e-7, ratio=1.0)
        mesh.add_x_region(1e-6, 0.3, h1=0.1, ratio=1.0)
        mesh.add_y_region(0.0, 2e-7, h1=1e-7, ratio=1.0)

        expected_fine_x = [0.0, 2.5e-7, 5e-7, 7.5e-7, 1e-6]
        for pt in expected_fine_x:
            self.assertIn(pt, mesh.x_lines)

        mesh.add_device_region("Silicon", 0.0, 0.1 + 0.2, 0.0, 2e-7)
        mesh.add_doping_region("P", 1e15, 0.0, 0.1 + 0.2, 0.0, 2e-7)
        mesh.add_doping_region("N", 1e16, 0.0, 0.1 + 0.2, 0.0, 0.0, profile="GAUSSIAN", junc=1.5e-7)
        mesh.add_contact("Anode", 0.0, 0.0, 0.0, 2e-7)

        for pt in expected_fine_x + [1.5e-7]:
            self.assertIn(pt, mesh.x_lines if pt != 1.5e-7 else mesh.y_lines)

        # 0.1 + 0.2 and 0.3 must merge into a single line (no zero-width elements).
        near_03 = [x for x in mesh.x_lines if abs(x - 0.3) < 1e-9]
        self.assertEqual(len(near_03), 1)

    def test_fine_element_area_and_cv_spacing_do_not_truncate_to_zero(self):
        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 1e-6, h1=5e-7, ratio=1.0)
        mesh.add_y_region(0.0, 2e-7, h1=1e-7, ratio=1.0)
        mesh.add_device_region("Silicon", 0.0, 1e-6, 0.0, 2e-7)
        mesh.add_doping_region("N", 1e16, 0.0, 1e-6, 0.0, 2e-7)

        physics = PhysicsEngine(PhysicsConfig())
        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh).process_interfaces()

        self.assertTrue(all(el.area > 0.0 for el in mesh.elements))
        self.assertAlmostEqual(mesh.elements[0].dx, 5e-7, places=18)
        self.assertAlmostEqual(mesh.elements[0].dy, 1e-7, places=18)
        self.assertAlmostEqual(mesh.elements[0].area, 5e-14, places=24)
        self.assertTrue(all(node.cv_dx > 0.0 and node.cv_dy > 0.0 for node in mesh.nodes))
        self.assertTrue(all(abs(frac - 1.0) < 1e-12 for frac in mesh.semi_fvm_fraction))


if __name__ == "__main__":
    unittest.main()
