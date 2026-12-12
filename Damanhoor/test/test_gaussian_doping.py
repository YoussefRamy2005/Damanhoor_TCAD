import unittest

from Mesh.mesh_helper import calculate_gaussian_params, get_doping_at
from Mesh.mesher import DeviceMesher


class GaussianDopingTests(unittest.TestCase):
    def test_junc_inside_or_on_plateau_raises_value_error(self):
        for box_min, box_max, junc in (
            (0.0, 0.5, 0.0),
            (0.0, 0.5, 0.25),
            (0.0, 0.5, 0.5),
            (-1.0, 0.5, -0.2),
            (-1.0, 0.5, 0.0),
        ):
            with self.subTest(box_min=box_min, box_max=box_max, junc=junc):
                with self.assertRaisesRegex(ValueError, "plateau"):
                    calculate_gaussian_params(
                        peak_conc=1e20,
                        bulk_conc=1e16,
                        char=None,
                        junc=junc,
                        ratio_lat=0.7,
                        direction="Y",
                        box_min=box_min,
                        box_max=box_max,
                    )

    def test_invalid_char_or_lateral_params_raise(self):
        with self.assertRaises(ValueError):
            calculate_gaussian_params(1e20, 1e16, char=0.0, junc=None, ratio_lat=0.7, direction="Y")
        with self.assertRaises(ValueError):
            calculate_gaussian_params(1e20, 1e16, char=-0.1, junc=None, ratio_lat=0.7, direction="Y")
        with self.assertRaises(ValueError):
            calculate_gaussian_params(1e20, 1e16, char=0.1, junc=None, ratio_lat=-0.5, direction="Y")
        with self.assertRaises(ValueError):
            calculate_gaussian_params(1e20, 1e16, char=0.1, junc=None, ratio_lat=0.7, direction="Y", lat_char=-0.1)

    def test_add_doping_region_rejects_junc_in_box_without_mutating_state(self):
        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 1.0, 0.5, 1.0)
        mesh.add_y_region(0.0, 1.0, 0.5, 1.0)
        mesh.add_doping_region("P", 1e16, 0.0, 1.0, 0.0, 1.0)

        with self.assertRaises(ValueError):
            mesh.add_doping_region(
                "N", 1e20, 0.0, 1.0, 0.0, 0.4, profile="GAUSSIAN", direction="Y", junc=0.2
            )
        self.assertEqual(len(mesh.doping_regions), 1)

        # Valid junction strictly outside [0.0, 0.1] succeeds and evaluates to bulk_conc at y=junc.
        mesh.add_doping_region(
            "N", 1e20, 0.0, 1.0, 0.0, 0.1, profile="GAUSSIAN", direction="Y", junc=0.3
        )
        nd_at_junc, na_at_junc = get_doping_at(0.5, 0.3, mesh.doping_regions)
        self.assertAlmostEqual(nd_at_junc, na_at_junc, delta=1e8)


if __name__ == "__main__":
    unittest.main()
