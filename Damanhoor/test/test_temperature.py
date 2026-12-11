import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Physics import constants
from Physics.materials import silicon
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine


class TemperatureValidationTests(unittest.TestCase):
    """Tests for SimState.update_temperature input validation and state updates."""

    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def test_valid_temperature_updates_t_and_vt_as_float(self):
        constants.SimState.update_temperature(77)
        self.assertIsInstance(constants.SimState.T, float)
        self.assertEqual(constants.SimState.T, 77.0)
        self.assertAlmostEqual(constants.SimState.VT, constants.K_B * 77.0)

    def test_invalid_temperatures_raise_without_mutating_simstate(self):
        constants.SimState.update_temperature(350.0)
        invalid_values = (
            0.0,
            -10.0,
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            False,
            None,
            "invalid",
            [300.0],
        )
        for bad_temp in invalid_values:
            with self.subTest(bad_temp=bad_temp):
                with self.assertRaises(ValueError):
                    constants.SimState.update_temperature(bad_temp)
                self.assertEqual(constants.SimState.T, 350.0)
                self.assertAlmostEqual(constants.SimState.VT, constants.K_B * 350.0)

    def test_schottky_surface_velocities_scale_with_sqrt_t_regardless_of_dos_flag(self):
        engine_dos_on = PhysicsEngine(PhysicsConfig(DOS_temperature_dependence=True))
        engine_dos_off = PhysicsEngine(PhysicsConfig(DOS_temperature_dependence=False))

        v_sn_300, v_sp_300 = engine_dos_on.get_schottky_surface_velocities()

        for temp in (77.0, 400.0):
            with self.subTest(temp=temp):
                constants.SimState.update_temperature(temp)
                engine_dos_on.update_temperature_dependent_parameters()
                engine_dos_off.update_temperature_dependent_parameters()

                # When DOS temperature dependence is off, self.Nc/Nv remain pinned at 300 K,
                # but Schottky thermionic velocities must still scale as T^(1/2).
                self.assertEqual(engine_dos_off.Nc, silicon.Nc_300)
                self.assertEqual(engine_dos_off.Nv, silicon.Nv_300)

                v_sn_on, v_sp_on = engine_dos_on.get_schottky_surface_velocities()
                v_sn_off, v_sp_off = engine_dos_off.get_schottky_surface_velocities()

                self.assertAlmostEqual(v_sn_off, v_sn_on, places=12)
                self.assertAlmostEqual(v_sp_off, v_sp_on, places=12)
                self.assertAlmostEqual(v_sn_off / v_sn_300, math.sqrt(temp / 300.0), places=12)
                self.assertAlmostEqual(v_sp_off / v_sp_300, math.sqrt(temp / 300.0), places=12)


if __name__ == "__main__":
    unittest.main()
