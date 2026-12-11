import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Mesh.Property_Assigner import PropertyAssigner
from Mesh.mesher import DeviceMesher
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine


class EdgeClassificationTests(unittest.TestCase):
    """Regression tests for order-independent edge boundary classification (ECE-50)."""

    def _build_layered_mesh(self, bottom_mat, top_mat, contact_name="Gate"):
        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 1.0, h1=0.25)
        mesh.add_y_region(0.0, 1.0, h1=0.25)
        if bottom_mat != "VACUUM":
            mesh.add_device_region(bottom_mat, 0.0, 1.0, 0.0, 0.5)
        if top_mat != "VACUUM":
            mesh.add_device_region(top_mat, 0.0, 1.0, 0.5, 1.0)
        if contact_name is not None:
            mesh.add_contact(contact_name, 0.25, 0.75, 0.5, 0.5, type="ohmic")
        mesh.generate_nodes()
        mesh.generate_elements()
        mesh.generate_edges()
        return mesh

    def test_contact_on_material_border_is_order_independent(self):
        # Silicon/Vacuum border with contact: always METAL/SEMICONDUCTOR (code 2), regardless of orientation
        m_si_bot = self._build_layered_mesh("Silicon", "VACUUM")
        m_si_top = self._build_layered_mesh("VACUUM", "Silicon")
        codes_bot = [
            e.boundary_code
            for e in m_si_bot.edges
            if m_si_bot.nodes[e.node1].contact == "GATE" and m_si_bot.nodes[e.node2].contact == "GATE"
        ]
        codes_top = [
            e.boundary_code
            for e in m_si_top.edges
            if m_si_top.nodes[e.node1].contact == "GATE" and m_si_top.nodes[e.node2].contact == "GATE"
        ]
        self.assertEqual(codes_bot, [2, 2])
        self.assertEqual(codes_top, [2, 2])

        # Oxide/Vacuum border with contact: always METAL/OXIDE (code 3)
        m_ox_bot = self._build_layered_mesh("Oxide", "VACUUM")
        m_ox_top = self._build_layered_mesh("VACUUM", "Oxide")
        self.assertEqual(
            [e.boundary_code for e in m_ox_bot.edges if m_ox_bot.nodes[e.node1].contact == "GATE" and m_ox_bot.nodes[e.node2].contact == "GATE"],
            [3, 3],
        )
        self.assertEqual(
            [e.boundary_code for e in m_ox_top.edges if m_ox_top.nodes[e.node1].contact == "GATE" and m_ox_top.nodes[e.node2].contact == "GATE"],
            [3, 3],
        )

        # Reversing element traversal order gives identical boundary_code on every edge
        expected = {(e.node1, e.node2): e.boundary_code for e in m_si_bot.edges}
        m_si_bot.elements.reverse()
        m_si_bot.generate_edges()
        reversed_codes = {(e.node1, e.node2): e.boundary_code for e in m_si_bot.edges}
        self.assertEqual(reversed_codes, expected)

    def test_2d_box_contact_interior_edges_are_not_interfaces(self):
        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 2.0, h1=0.5)
        mesh.add_y_region(0.0, 2.0, h1=0.5)
        mesh.add_device_region("Silicon", 0.0, 2.0, 0.0, 2.0)
        # 2D box spanning x=[0.5, 1.5], y=[0.5, 1.5] (has 4 interior cross edges + 8 perimeter edges)
        mesh.add_contact("Pad", 0.5, 1.5, 0.5, 1.5, type="ohmic")
        mesh.generate_nodes()
        mesh.generate_elements()
        mesh.generate_edges()

        interior_box_edges = []
        perimeter_box_edges = []
        for e in mesh.edges:
            n1, n2 = mesh.nodes[e.node1], mesh.nodes[e.node2]
            if n1.contact != "PAD" or n2.contact != "PAD":
                continue
            on_perimeter = (
                (abs(n1.x - n2.x) < 1e-9 and n1.x in (0.5, 1.5))
                or (abs(n1.y - n2.y) < 1e-9 and n1.y in (0.5, 1.5))
            )
            if on_perimeter:
                perimeter_box_edges.append(e)
            else:
                interior_box_edges.append(e)

        self.assertEqual(len(interior_box_edges), 4)
        self.assertEqual(len(perimeter_box_edges), 8)
        self.assertTrue(all(e.boundary_code == 0 and not e.is_interface for e in interior_box_edges))
        self.assertTrue(all(e.boundary_code == 2 and e.is_interface for e in perimeter_box_edges))

    def test_same_category_distinct_materials_mark_interface_without_surface_recomb(self):
        mesh = self._build_layered_mesh("Oxide", "SiO2", contact_name=None)
        border_edges = [
            e
            for e in mesh.edges
            if e.is_horizontal == "H" and abs(mesh.nodes[e.node1].y - 0.5) < 1e-9
        ]
        self.assertEqual(len(border_edges), 4)
        self.assertTrue(all(e.boundary_code == 8 and e.is_interface for e in border_edges))

        engine = PhysicsEngine(PhysicsConfig(surface_recombination=True, Sn_surface=1e4, Sp_surface=1e4))
        assigner = PropertyAssigner(mesh=mesh, physics_engine=engine)
        assigner.assign_properties()
        self.assertTrue(all(n.surface_interface_length == 0.0 for n in mesh.nodes))


if __name__ == "__main__":
    unittest.main()
