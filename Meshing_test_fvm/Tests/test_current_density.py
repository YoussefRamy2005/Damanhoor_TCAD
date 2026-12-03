import unittest

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Meshing_FVM.Device_Mesher import DeviceMesher
from Physics.constants import ELEMENTARY_CHARGE, UM_TO_CM
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from Plot.currents_1D import plot_currents_1d
from Solver_FVM.Current_Density_Engine import CurrentDensityEngine
from Solver_FVM.Device_State import DeviceState


class CurrentDensityTests(unittest.TestCase):

    def test_diagonals_do_not_create_jumps_on_a_horizontal_cut(self):
        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 3.0, 1.0)
        mesh.add_y_region(0.0, 1.0, 1.0)
        mesh.add_device_region("BODY", "SILICON", 0.0, 3.0, 0.0, 1.0)
        mesh.build_mesh()

        # A bilinear electron density gives Jx proportional to y at zero field.
        # It has the same Jx along a whole horizontal cut, across either triangle.
        state = DeviceState(mesh)
        x, y = np.array([(node["x"], node["y"]) for node in mesh.nodes]).T
        density_factor = 1e15
        diffusivity = 10.0
        state.n[:] = 1e16 + density_factor * x * y
        state.p[:] = 1e16
        physics = PhysicsEngine(PhysicsConfig(electron_diffusivity=diffusivity))

        # Use the same plotter and nodal data as a saved MOSFET cutline.
        currents = CurrentDensityEngine(mesh, physics).calculate_currents(state, at_nodes=True)
        cut_y = 0.4
        figure = plot_currents_1d(mesh, currents, "y", cut_y, at_nodes=True)
        self.addCleanup(plt.close, figure)

        expected = ELEMENTARY_CHARGE * diffusivity * density_factor * cut_y / UM_TO_CM
        np.testing.assert_allclose(figure.axes[0].lines[-1].get_ydata(), expected, rtol=1e-12)

    def test_skewed_triangles_recover_a_uniform_current_and_mask_oxide(self):
        mesh = DeviceMesher()
        mesh.add_device_region("BODY", "SILICON", region_id=1)
        mesh.add_device_region("OXIDE", "SIO2", region_id=2)
        points = np.array([(0.0, 0.0), (1.0, 0.08), (0.3, 0.84), (1.36, 0.93), (2.0, 0.06), (0.65, -0.7)])
        triangles = [(0, 1, 2), (1, 3, 2), (1, 4, 3), (1, 0, 5)]
        mesh.load_triangular_mesh(points, triangles, [1, 1, 1, 2])

        # Constant density gradients make both conventional current vectors known.
        electron_gradient = np.array([2e20, 1e20])
        hole_gradient = np.array([1e20, -3e20])
        electron_diffusivity, hole_diffusivity = 10.0, 4.0
        physics = PhysicsEngine(PhysicsConfig(electron_diffusivity=electron_diffusivity, hole_diffusivity=hole_diffusivity))
        state = DeviceState(mesh)
        silicon = state.semiconductor_area > 0
        state.n[silicon] = 1e17 + (points[silicon] * UM_TO_CM) @ electron_gradient
        state.p[silicon] = 2e17 + (points[silicon] * UM_TO_CM) @ hole_gradient

        engine = CurrentDensityEngine(mesh, physics)
        currents = engine.calculate_currents(state, at_nodes=True)
        expected_n = ELEMENTARY_CHARGE * electron_diffusivity * electron_gradient
        expected_p = -ELEMENTARY_CHARGE * hole_diffusivity * hole_gradient

        for carrier, expected in (("n", expected_n), ("p", expected_p), ("total", expected_n + expected_p)):
            np.testing.assert_allclose(currents[carrier][silicon], np.tile(expected, (np.count_nonzero(silicon), 1)), rtol=1e-12)
            self.assertTrue(np.isnan(currents[carrier][~silicon]).all())

        # The element form keeps the original indexing and leaves the oxide undefined.
        element_currents = engine.calculate_currents(state)["total"]
        self.assertEqual(element_currents.shape, (len(triangles), 2))
        self.assertTrue(np.isnan(element_currents[-1]).all())

    def test_cutline_breaks_across_a_gap_narrower_than_uniform_sampling(self):
        mesh = DeviceMesher()
        mesh.add_device_region("BODY", "SILICON", region_id=1)
        points = [(0, 0), (0.4997, 0), (0.4997, 0.5), (0, 0.5), (0.5003, 0), (1, 0), (1, 0.5), (0.5003, 0.5)]
        mesh.load_triangular_mesh(points, [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7)], [1] * 4)

        # The plotted line must terminate on each separate silicon island.
        vectors = np.zeros((len(points), 2))
        vectors[4:, 0] = 1
        figure = plot_currents_1d(mesh, dict.fromkeys(("n", "p", "total"), vectors), "y", 0.25, at_nodes=True)
        self.addCleanup(plt.close, figure)
        x, current = figure.axes[0].lines[-1].get_data()
        gap = (x > 0.4997) & (x < 0.5003)
        self.assertTrue(gap.any())
        self.assertTrue(np.isnan(current[gap]).all())
