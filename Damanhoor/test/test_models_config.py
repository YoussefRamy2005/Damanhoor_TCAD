import unittest

from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine


class PhysicsConfigValidationTests(unittest.TestCase):
    def test_mutually_exclusive_bandgap_models_raise(self):
        with self.assertRaisesRegex(ValueError, "Eg_universal_model_temperature_dependence"):
            PhysicsConfig(Eg_Passler_model_temperature_dependence=True)

        with self.assertRaisesRegex(ValueError, "Eg_Passler_model_temperature_dependence"):
            PhysicsConfig(
                Eg_universal_model_temperature_dependence=True,
                Eg_Passler_model_temperature_dependence=True,
            )

        cfg_passler = PhysicsConfig(
            Eg_universal_model_temperature_dependence=False,
            Eg_Passler_model_temperature_dependence=True,
        )
        self.assertTrue(cfg_passler.Eg_Passler_model_temperature_dependence)

        cfg_const = PhysicsConfig(
            Eg_universal_model_temperature_dependence=False,
            Eg_Passler_model_temperature_dependence=False,
        )
        self.assertFalse(cfg_const.Eg_universal_model_temperature_dependence)

    def test_mutually_exclusive_bgn_models_raise(self):
        with self.assertRaisesRegex(ValueError, "bgn_KLAASSEN"):
            PhysicsConfig(bgn_SLOOTBOOM=True)

        with self.assertRaisesRegex(ValueError, "bgn_SLOOTBOOM"):
            PhysicsConfig(bgn_KLAASSEN=True, bgn_SLOOTBOOM=True)

        cfg_slootboom = PhysicsConfig(bgn_KLAASSEN=False, bgn_SLOOTBOOM=True)
        engine = PhysicsEngine(cfg_slootboom)
        self.assertEqual(engine.bgn_model_name, "SLOOTBOOM")

        cfg_none = PhysicsConfig(bgn_KLAASSEN=False, bgn_SLOOTBOOM=False)
        self.assertIsNone(PhysicsEngine(cfg_none).bgn_model_name)


if __name__ == "__main__":
    unittest.main()
