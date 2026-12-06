import math
import unittest

import numpy as np

from DC_Suite.DC_Sweep import DCSweep
from Examples.MOSFET import run_mosfet
from Meshing_FVM.Device_Mesher import DeviceMesher
from Physics.models_config import PhysicsConfig
from Physics.physical_models.doping import gaussian_concentration
from Physics.physics_engine import PhysicsEngine
from Solver_FVM.Engines.Solver_Director import SolverDirector
from Tests.mesh_fixtures import build_irregular_pn_mesh


class GaussianProfileTests(unittest.TestCase):

    def test_input_junction_depth_gives_background_concentration(self):
        mesh = DeviceMesher()
        mesh.add_doping_region("N", 1e19, 0, 1, 0, 0, profile="GAUSS", junc=0.2, bulk_conc=1e15)

        # Compare the surface peak, the junction depth and the lateral Gaussian tail.
        profile = mesh.doping_regions[0]
        self.assertEqual(gaussian_concentration(0.5, 0.0, profile), 1e19)
        self.assertAlmostEqual(gaussian_concentration(0.5, 0.2, profile) / 1e15, 1.0, places=12)
        self.assertLess(gaussian_concentration(1.1, 0.0, profile), 1e19)

    def test_quadrature_conserves_gaussian_dose_and_keeps_oxide_undoped(self):
        mesh = DeviceMesher()
        mesh.add_x_mesh(0, 1, 0.1)
        mesh.add_y_mesh(-0.05, 0.5, 0.02)
        mesh.add_device_region("OXIDE", "SIO2", 0, 1, -0.05, 0)
        mesh.add_device_region("BODY", "SILICON", 0, 1, 0, 0.5)

        # Apply a surface implant over the silicon and add a uniform acceptor background.
        peak, length = 1e18, 0.12
        mesh.add_doping_region("N", peak, 0, 1, 0, 0, profile="GAUSSIAN", char=length)
        mesh.add_doping_region("P", 1e15, 0, 1, 0, 0.5)
        mesh.build_mesh()

        # The analytic area integral is the x width times the integrated y profile.
        expected_dose = peak * length * math.sqrt(math.pi) / 2 * math.erf(0.5 / length)
        dose = sum(node["donor_doping_integral"] for node in mesh.nodes)
        self.assertAlmostEqual(dose / expected_dose, 1.0, delta=2e-5)
        self.assertAlmostEqual(sum(node["acceptor_doping_integral"] for node in mesh.nodes) / 5e14, 1.0, places=11)
        self.assertTrue(all(element["donor_concentration"] == 0 for element in mesh.elements
                            if element["material"] == "SIO2"))

    def test_narrow_implant_cannot_produce_negative_ionized_donors(self):
        mesh = build_irregular_pn_mesh()
        _, triangle_id = min((area, triangle["id"]) for triangle in mesh.elements
                             for area in triangle["cv_area_contributions"].values())
        triangle = mesh.elements[triangle_id]
        vertices = np.array([(mesh.nodes[i]["x"], mesh.nodes[i]["y"]) for i in triangle["nodes"]])
        x, y = (vertices[0] + vertices.mean(axis=0)) / 2

        # An implant centred inside a negative signed portion must be resolved on a finer mesh.
        mesh.doping_regions.clear()
        mesh.add_doping_region("N", 1e19, x, x, y, y, profile="GAUSSIAN", char=0.002)

        with self.assertRaisesRegex(ValueError, "negative donor integral"):
            mesh._calculate_doping_integrals()


class CoupledNewtonTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        # Create a converged decoupled solution as the common reference for every Newton variable.
        cls.mesh = build_irregular_pn_mesh()
        config = PhysicsConfig(intrinsic_concentration=1e10, doping_dependent_mobility=True,
                               field_dependent_mobility=True, con_srh_recombination=True, direct_recombination=True)
        cls.physics = PhysicsEngine(config)
        cls.reference = DCSweep(cls.mesh, cls.physics).run_sweep("ANODE", 0.0, 0.05, 2)[-1]

    def test_jacobian_matches_finite_differences_on_the_irregular_mesh(self):
        state = self.reference["state_data"].copy_solution()
        random = np.random.default_rng(39)

        # Hole mobility depends on |E| and has a corner at zero. Probe nearby
        # potentials on smooth branches instead of crossing that corner.
        free_potential = np.ones(state.num_nodes, dtype=bool)
        free_potential[list(state.potential_bc)] = False
        state.potential[free_potential] += random.normal(0.0, 0.003, np.count_nonzero(free_potential))
        left, right = np.array([edge["nodes"] for edge in self.mesh.edges]).T
        drops = np.abs(state.potential[right] - state.potential[left])

        for variable in ("QUASI_FERMI", "LOGARITHMIC", "LINEAR", "SLOTBOOM"):
            with self.subTest(variable=variable):
                engine = SolverDirector(state, self.physics, "NEWTON", variable).newton
                free = np.concatenate(engine._free_rows(state))

                # Perturb only the free variables so the Jacobian comparison uses the same boundary
                # constraints.
                direction = random.normal(0.0, 0.02, 3 * state.num_nodes)
                direction[~free] = 0.0

                # Compare a central finite difference with the assembled J*v.
                phi_step, _, _ = engine._physical_updates(direction)
                drop_steps = np.abs(phi_step[right] - phi_step[left])
                changing = (drops > 0) & (drop_steps > 0)
                epsilon = min(1e-5, 0.25 * np.min(drops[changing] / drop_steps[changing]))

                # Evaluate the residual on either side of the reference state using the same
                # perturbation size.
                perturbed = []

                for sign in (1, -1):
                    trial = engine._apply_correction(state, direction, sign * epsilon)
                    perturbed.append(engine._evaluate(trial)[0])

                # Compare the numerical derivative to the matrix in scaled equation units.
                _, scale, jacobian = engine._evaluate(state, linearize=True)
                finite_difference = (perturbed[0] - perturbed[1]) / (2 * epsilon)
                np.testing.assert_allclose(
                    (jacobian @ direction)[free] / scale[free], finite_difference[free] / scale[free],
                    rtol=3e-5, atol=4e-8
                )

    def test_coupled_newton_matches_gummel_at_the_same_bias(self):
        for variable in ("QUASI_FERMI", "LOGARITHMIC", "LINEAR", "SLOTBOOM"):
            with self.subTest(variable=variable):
                sweep = DCSweep(self.mesh, self.physics, solving_method="NEWTON", solving_variable=variable)
                point = sweep.run_sweep("ANODE", 0.0, 0.05, 2)[-1]
                state, reference = point["state_data"], self.reference["state_data"]

                # Verify that the coupled solution reproduces the reference fields and satisfies
                # Poisson.
                self.assertEqual(point["solver"], "NEWTON")
                np.testing.assert_allclose(state.potential, reference.potential, atol=3e-10, rtol=0)
                np.testing.assert_allclose(state.n, reference.n, rtol=3e-7)
                np.testing.assert_allclose(state.p, reference.p, rtol=3e-7)
                self.assertLess(point["charge_residual"], 1e-23)


class MOSFETRegressionTests(unittest.TestCase):

    def test_drain_to_gate_sweep_preserves_bias_and_conserves_current(self):
        mesh, drain, gate = run_mosfet(drain_voltage=0.05, gate_voltage=0.8, drain_steps=2, gate_steps=8,
                                       mesh_scale=4, solving_method="GUMMEL_NEWTON", output_dir=None)

        # The gate sweep starts at the exact final state of the drain ramp.
        final_drain = drain[-1]["state_data"]
        self.assertEqual(gate[0]["solver"], "REUSED")
        np.testing.assert_array_equal(gate[0]["state_data"].potential, final_drain.potential)
        self.assertEqual(final_drain.applied_voltages["GATE"], 0.0)
        self.assertTrue(any(point["solver"] == "GUMMEL_NEWTON" for point in gate))

        # An ideal MOS gate draws no carrier current. Inversion raises I_D.
        self.assertTrue(all(point["state_data"].applied_voltages["DRAIN"] == 0.05 for point in gate))
        self.assertTrue(all(point["terminal_currents"]["GATE"] == 0 for point in gate))
        drain_current = [point["terminal_currents"]["DRAIN"] for point in gate]
        self.assertTrue(np.all(np.diff(drain_current) > 0))
        self.assertGreater(drain_current[-1], 1e4 * drain_current[0])

        # Check terminal conservation and the Poisson residual at each converged gate point.
        for point in gate:
            self.assertLess(abs(sum(point["terminal_currents"].values())), 1e-11)
            self.assertLess(point["charge_residual"], 1e-23)

        # Check that the gate is on dielectric and that the source tag follows its internal
        # interface.
        gate_contact = next(contact for contact in mesh.contacts if contact["name"] == "GATE")
        source_contact = next(contact for contact in mesh.contacts if contact["name"] == "SOURCE")
        self.assertTrue(all("SEMICONDUCTOR" not in mesh.edges[index]["categories"] for index in gate_contact["edge_ids"]))
        self.assertTrue(all(mesh.edges[index]["topology"] == "INTERNAL" for index in source_contact["edge_ids"]))


if __name__ == "__main__":
    unittest.main()
