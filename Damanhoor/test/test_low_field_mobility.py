import unittest
from contextlib import redirect_stdout
from io import StringIO

from Mesh.Interface_handling import InterfaceHandler
from Mesh.Property_Assigner import PropertyAssigner
from Mesh.mesher import DeviceMesher
from Physics import constants
from Physics.materials import silicon
from Physics.models_config import PhysicsConfig
from Physics.physical_models.mobility import (
    calculate_constant_low_field_mobility,
    calculate_node_Low_Field_mobility,
)
from Physics.physics_engine import PhysicsEngine


class LowFieldMobilityTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def test_constant_low_field_mobility_scales_with_lattice_temperature(self):
        engine = PhysicsEngine(PhysicsConfig(doping_dependent_mobility=False))

        for temp in (77.0, 300.0, 450.0):
            with self.subTest(T=temp):
                constants.SimState.update_temperature(temp)
                t_ratio = temp / 300.0
                expected_n = silicon.mun_const * (t_ratio ** (-silicon.tmun))
                expected_p = silicon.mup_const * (t_ratio ** (-silicon.tmup))

                self.assertAlmostEqual(engine.get_low_field_mobility(1e14, "n"), expected_n, places=12)
                self.assertAlmostEqual(engine.get_low_field_mobility(1e19, "n"), expected_n, places=12)
                self.assertAlmostEqual(engine.get_low_field_mobility(1e14, "p"), expected_p, places=12)
                self.assertAlmostEqual(engine.get_low_field_mobility(1e19, "p"), expected_p, places=12)

        with self.assertRaises(ValueError):
            calculate_constant_low_field_mobility("x")
        with self.assertRaises(ValueError):
            calculate_node_Low_Field_mobility(1e16, "x")

    def test_all_doping_and_temperature_mobility_flag_combinations(self):
        constants.SimState.update_temperature(400.0)
        dop = 1e17

        # 1. Both True: Arora at T = 400 K (varies with both doping and T).
        eng_both = PhysicsEngine(PhysicsConfig(doping_dependent_mobility=True, temperature_dependent_mobility=True))
        self.assertAlmostEqual(
            eng_both.get_low_field_mobility(dop, "n"),
            calculate_node_Low_Field_mobility(dop, "n", temperature_dependent=True),
            places=12,
        )

        # 2. Doping True, Temp False: Arora locked at 300 K reference.
        eng_dop_only = PhysicsEngine(PhysicsConfig(doping_dependent_mobility=True, temperature_dependent_mobility=False))
        mu_dop_400 = eng_dop_only.get_low_field_mobility(dop, "n")
        constants.SimState.update_temperature(300.0)
        mu_dop_300 = eng_dop_only.get_low_field_mobility(dop, "n")
        self.assertAlmostEqual(mu_dop_400, mu_dop_300, places=12)
        self.assertLess(mu_dop_400, eng_dop_only.get_low_field_mobility(1e14, "n"))

        # 3. Doping False, Temp False: fixed 300 K MUN/MUP regardless of T or doping.
        constants.SimState.update_temperature(77.0)
        eng_none = PhysicsEngine(PhysicsConfig(doping_dependent_mobility=False, temperature_dependent_mobility=False))
        self.assertEqual(eng_none.get_low_field_mobility(1e14, "n"), silicon.mun_const)
        self.assertEqual(eng_none.get_low_field_mobility(1e19, "n"), silicon.mun_const)
        self.assertEqual(eng_none.get_low_field_mobility(1e19, "p"), silicon.mup_const)

    def test_property_assigner_propagates_temperature_dependent_constant_mobility(self):
        constants.SimState.update_temperature(400.0)
        physics = PhysicsEngine(PhysicsConfig(doping_dependent_mobility=False))

        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 1.0, 0.5, 1.0)
        mesh.add_y_region(0.0, 1.0, 0.5, 1.0)
        mesh.add_device_region("Silicon", 0.0, 1.0, 0.0, 1.0)
        mesh.add_device_region("Oxide", 0.0, 1.0, 0.0, 0.5)
        mesh.add_doping_region("N", 1e18, 0.0, 1.0, 0.5, 1.0)

        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh).process_interfaces()

        expected_n = silicon.mun_const * ((400.0 / 300.0) ** (-silicon.tmun))
        expected_p = silicon.mup_const * ((400.0 / 300.0) ** (-silicon.tmup))

        si_node = next(n for n in mesh.nodes if abs(n.x - 0.5) < 1e-9 and abs(n.y - 1.0) < 1e-9)
        ox_node = next(n for n in mesh.nodes if abs(n.x - 0.5) < 1e-9 and abs(n.y - 0.0) < 1e-9)

        self.assertAlmostEqual(si_node.mobility_n, expected_n, places=12)
        self.assertAlmostEqual(si_node.mobility_p, expected_p, places=12)
        self.assertEqual(ox_node.mobility_n, 0.0)
        self.assertEqual(ox_node.mobility_p, 0.0)


if __name__ == "__main__":
    unittest.main()
