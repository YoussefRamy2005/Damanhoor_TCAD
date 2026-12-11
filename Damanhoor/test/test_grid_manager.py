import unittest

import numpy as np

from Mesh.Grid_Manager import GridManager


class GridManagerTests(unittest.TestCase):
    def test_calculate_segment_validation_and_near_unit_ratio(self):
        gm = GridManager()

        for kwargs in (
            {"start": 1.0, "end": 1.0, "h1": 0.1},
            {"start": 2.0, "end": 1.0, "h1": 0.1},
            {"start": 0.0, "end": 1.0, "h1": 0.0},
            {"start": 0.0, "end": 1.0, "h1": -0.1},
            {"start": 0.0, "end": 1.0, "h1": 0.1, "ratio": 0.0},
            {"start": 0.0, "end": 1.0, "h1": 0.1, "ratio": -1.0},
            {"start": 0.0, "end": 1.0, "h1": float("nan")},
            {"start": 0.0, "end": 1.0, "h1": 0.1, "ratio": float("inf")},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    gm._calculate_segment(**kwargs)

        pts_exact = gm._calculate_segment(0.0, 1.0, 0.25, ratio=1.0)
        pts_near = gm._calculate_segment(0.0, 1.0, 0.25, ratio=1.0 + 1e-14)
        np.testing.assert_allclose(pts_near, pts_exact, rtol=1e-12, atol=1e-15)

        pts_graded = gm._calculate_segment(0.0, 1.0, 0.1, ratio=1.2)
        self.assertEqual(pts_graded[0], 0.0)
        self.assertEqual(pts_graded[-1], 1.0)
        self.assertTrue(np.all(np.diff(pts_graded) > 0.0))

    def test_calculate_erfc_segment_handles_outside_center_and_validation(self):
        gm = GridManager()

        for kwargs in (
            {"start": 1.0, "end": 1.0, "center": 1.0, "h_min": 0.01, "h_max": 0.1, "encroach": 1.0},
            {"start": 0.0, "end": 1.0, "center": 0.5, "h_min": 0.0, "h_max": 0.1, "encroach": 1.0},
            {"start": 0.0, "end": 1.0, "center": 0.5, "h_min": 0.01, "h_max": 0.0, "encroach": 1.0},
            {"start": 0.0, "end": 1.0, "center": 0.5, "h_min": 0.01, "h_max": 0.1, "encroach": -1.0},
            {"start": 0.0, "end": 1.0, "center": float("nan"), "h_min": 0.01, "h_max": 0.1, "encroach": 1.0},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    gm._calculate_erfc_segment(**kwargs)

        for center in (-0.5, 0.0, 0.4, 1.0, 1.5):
            with self.subTest(center=center):
                pts = gm._calculate_erfc_segment(0.0, 1.0, center=center, h_min=0.02, h_max=0.2, encroach=2.0)
                self.assertEqual(pts[0], 0.0)
                self.assertEqual(pts[-1], 1.0)
                self.assertTrue(all(0.0 <= p <= 1.0 for p in pts))
                self.assertTrue(np.all(np.diff(pts) > 0.0))

        left_pts = gm._calculate_erfc_segment(0.0, 1.0, center=-0.2, h_min=0.02, h_max=0.2, encroach=2.0)
        # Compare unclipped interior steps (the final step is clipped to land on the boundary).
        self.assertLess(left_pts[1] - left_pts[0], left_pts[-2] - left_pts[-3])

        right_pts = gm._calculate_erfc_segment(0.0, 1.0, center=1.2, h_min=0.02, h_max=0.2, encroach=2.0)
        self.assertGreater(right_pts[2] - right_pts[1], right_pts[-1] - right_pts[-2])


if __name__ == "__main__":
    unittest.main()
