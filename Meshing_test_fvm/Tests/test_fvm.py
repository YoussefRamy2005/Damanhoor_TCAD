import unittest
from unittest.mock import patch

import numpy as np

from DC_Suite.DC_Sweep import DCSweep
from Examples.MOSCAP import run_moscap
from Examples.PN import build_pn_mesh, run_biased_pn_junction
from Meshing_FVM.Device_Mesher import DeviceMesher
from Meshing_FVM.Material_DB import MaterialDB
from Meshing_FVM.Poisson_Solver import PoissonSolver
from Physics.constants import ELEMENTARY_CHARGE
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from Solver_FVM.Device_State import DeviceState
from Solver_FVM.Engines.Gummel.Gummel_Orchestrator import GummelOrchestrator
from Solver_FVM.Engines.Transport_Assembly import calculate_edge_transport_coefficients
from Solver_FVM.Poisson_Assembly import assemble_poisson_charge, calculate_edge_transmissibilities
from Solver_FVM.Post_Processor import PostProcessor
from Tests.mesh_fixtures import build_irregular_pn_mesh, load_irregular_layers


# Check the topology and geometry before testing the device equations.
class MeshTests(unittest.TestCase):
    def test_import_maps_external_ids_and_labelled_edges(self):
        mesh = DeviceMesher()
        mesh.add_device_region("BODY", "SILICON", region_id=17)
        mesh.add_doping_region("N", 2e15, region_id=17)
        mesh.add_contact("ANODE")

        # Import the vertices in point-row order with external IDs that do not follow that order.
        mesh.load_triangular_mesh([(0, 0), (1, 0), (0.4, 0.8)], [(32, 84, 16)], [17],
                                  {"anode": [(32, 16)]}, node_ids=[16, 32, 84])
        self.assertEqual([node["external_id"] for node in mesh.nodes], [16, 32, 84])
        self.assertEqual(mesh.contacts[0]["node_ids"], [0, 1])
        self.assertEqual(mesh.elements[0]["region_id"], 17)
        self.assertAlmostEqual(mesh.elements[0]["area"], 0.4)
        self.assertAlmostEqual(sum(node["control_volume_area"] for node in mesh.nodes), 0.4)
        np.testing.assert_allclose(DeviceState(mesh).net_doping, 2e15)

        # A failed second import must leave the first valid mesh and its contacts usable.
        with self.assertRaisesRegex(ValueError, "duplicates another element"):
            mesh.load_triangular_mesh([(0, 0), (1, 0), (0.4, 0.8)], [(0, 1, 2), (2, 1, 0)], [17, 17])

        self.assertEqual(mesh.contacts[0]["node_ids"], [0, 1])
        self.assertEqual(len(mesh.elements), 1)

    def test_coordinate_segment_can_tag_an_internal_slanted_edge(self):
        mesh = DeviceMesher()
        mesh.add_device_region("BODY", "SILICON", region_id=1)

        # Use the shared diagonal as a slanted interior contact to exercise edge matching.
        mesh.add_contact("INTERNAL", segment=((0, 0), (1, 1)))
        mesh.load_triangular_mesh([(0, 0), (1, 0), (1, 1), (0, 1)], [(0, 1, 2), (0, 2, 3)], [1, 1])
        contact = mesh.contacts[0]
        self.assertEqual(contact["node_ids"], [0, 2])
        self.assertEqual(mesh.edges[contact["edge_ids"][0]]["topology"], "INTERNAL")

    def test_structured_diagonals_match_tonyplot_and_preserve_slanted_contacts(self):
        for with_contact, left_diagonal in ((False, (1, 3)), (True, (0, 4))):
            with self.subTest(with_contact=with_contact):
                mesh = DeviceMesher()
                mesh.add_x_region(0.0, 2.0, 1.0)
                mesh.add_y_region(0.0, 1.0, 1.0)
                mesh.add_device_region("BODY", "SILICON", 0.0, 2.0, 0.0, 1.0)

                if with_contact:
                    mesh.add_contact("SLANTED", segment=((0.0, 0.0), (1.0, 1.0)))

                mesh.build_mesh()

                # Only the diagonals have zero dual length inside this grid.
                diagonals = {tuple(edge["nodes"]) for edge in mesh.edges
                             if edge["topology"] == "INTERNAL" and edge["dual_length"] == 0.0}
                self.assertEqual(diagonals, {left_diagonal, (1, 5)})
                self.assertEqual(mesh.flip_x, 1.0)

                if with_contact:
                    self.assertEqual(mesh.contacts[0]["node_ids"], list(left_diagonal))

    def test_non_monotone_boundary_edge_is_rejected(self):
        mesh = DeviceMesher()
        mesh.add_device_region("BODY", "SILICON", region_id=1)
        mesh.load_triangular_mesh([(0, 0), (2, 0), (1, 0.8)], [(0, 1, 2)], [1])

        # Check that both discretizations reject this negative boundary-face coefficient.
        with self.assertRaisesRegex(ValueError, "negative Poisson transmissibility"):
            calculate_edge_transmissibilities(mesh)

        with self.assertRaisesRegex(ValueError, "negative SG transmissibility"):
            calculate_edge_transport_coefficients(mesh, 24.0, 12.0)

    def test_import_rejects_nonpositive_regional_control_volumes(self):
        mesh = DeviceMesher()
        mesh.add_device_region("BODY", "SILICON", region_id=1)

        # Reject a triangle whose signed areas give an invalid nodal control volume.
        with self.assertRaisesRegex(ValueError, "invalid regional control-volume areas"):
            mesh.load_triangular_mesh([(0, 0), (2, 0), (1, 0.15)], [(0, 1, 2)], [1])

    def test_import_rejects_overlapping_triangles_and_hanging_vertices(self):
        mesh = DeviceMesher()
        mesh.add_device_region("BODY", "SILICON", region_id=1)
        overlap = [(0, 0), (2, 0), (1, 1.8), (0.5, -0.4), (2.5, -0.4), (1.5, 1.4)]
        hanging = [(0, 0), (2, 0), (1, 1.8), (1, 0), (0.5, -0.866), (1.5, -0.866)]

        for points, triangles in ((overlap, [(0, 1, 2), (3, 4, 5)]),
                                  (hanging, [(0, 1, 2), (0, 4, 3), (3, 4, 5), (3, 5, 1)])):
            with self.assertRaisesRegex(ValueError, "conforming mesh"):
                mesh.load_triangular_mesh(points, triangles, [1] * len(triangles))

    def test_prescribed_charge_solver_accepts_valid_signed_dual_faces(self):
        mesh = build_irregular_pn_mesh()
        self.assertTrue(any(side["length"] < 0 for edge in mesh.edges for side in edge["dual_contributions"]))

        # A charge-free rectangle with prescribed end voltages has a linear potential.
        x = np.array([node["x"] for node in mesh.nodes])
        fixed = {node: voltage for contact, voltage in zip(mesh.contacts, (0.0, 1.0)) for node in contact["node_ids"]}
        result = PoissonSolver(mesh).solve(fixed)
        np.testing.assert_allclose(result.potential_v, x / x.max(), rtol=0, atol=2e-12)

    def test_grid_grading_keeps_feature_coordinates(self):
        mesh = DeviceMesher()
        mesh.add_x_region(0, 1, 0.02, ratio=1.2)
        mesh.add_y_region(0, 0.2, 0.01, method="erfc", center=0.04, h_max=0.025, encroach=10.0)

        # Check both endpoints, the exact erfc feature line and the geometric interval ratio.
        self.assertEqual((mesh.x_lines[0], mesh.x_lines[-1]), (0, 1))
        self.assertEqual((mesh.y_lines[0], mesh.y_lines[-1]), (0, 0.2))
        self.assertIn(0.04, mesh.y_lines)
        np.testing.assert_allclose(np.diff(mesh.x_lines)[1:] / np.diff(mesh.x_lines)[:-1], 1.2)


class FVMRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):

        # Reuse solved regular and irregular device cases across the physical checks.
        _, cls.structured_pn = run_biased_pn_junction(structured=True)
        cls.pn_mesh = build_irregular_pn_mesh()
        config = cls.structured_pn[0]["state_data"].physics_config
        cls.pn = DCSweep(cls.pn_mesh, PhysicsEngine(config)).run_sweep("ANODE", 0.0, 0.10, 4)
        cls.mos_mesh, cls.moscap = run_moscap()

    def test_pn_bias_is_conservative_and_matches_regular_grid(self):

        # Confirm this case exercises imported connectivity and has nodes with more than four
        # neighbours.
        self.assertFalse(self.pn_mesh.x_lines)
        self.assertTrue(any(node["external_id"] != node["id"] for node in self.pn_mesh.nodes))
        self.assertTrue(any(sum(node["id"] in edge["nodes"] for edge in self.pn_mesh.edges) > 4
                            for node in self.pn_mesh.nodes[::8]))

        # Compare the forward current with the regular-grid result and check balance at every bias.
        currents = [point["terminal_currents"]["ANODE"] for point in self.pn]
        self.assertTrue(np.all(np.diff(currents) > 0))
        self.assertLess(abs(currents[0]), 2e-15)
        self.assertAlmostEqual(currents[-1] / 6.70e-13, 1.0, delta=0.02)
        reference_current = self.structured_pn[-1]["terminal_currents"]["ANODE"]
        self.assertAlmostEqual(currents[-1] / reference_current, 1.0, delta=0.01)

        for point in self.pn:
            self.assertLess(abs(sum(point["terminal_currents"].values())), 2e-15)
            self.assertLess(point["charge_residual"], 1e-23)
            self.assertLess(point["electron_residual"], 1e-9)
            self.assertLess(point["hole_residual"], 1e-9)

        # Check positive carriers, prescribed voltages and non-equilibrium carrier populations at
        # forward bias.
        state = self.pn[-1]["state_data"]
        self.assertTrue(np.all(state.n > 0) and np.all(state.p > 0))

        for node_id, voltage in state.potential_bc.items():
            self.assertEqual(state.potential[node_id], voltage)

        self.assertFalse(np.allclose(state.n * state.p, 1e20, rtol=1e-2))
        self.assertEqual(self.pn[0]["state_data"].applied_voltages["ANODE"], 0.0)

    def test_reverse_bias_reverses_current(self):

        # Reverse the applied voltage and check the conventional current direction at both contacts.
        _, results = run_biased_pn_junction(v_stop=-0.05, num_steps=2)
        self.assertLess(results[-1]["terminal_currents"]["ANODE"], 0)
        self.assertGreater(results[-1]["terminal_currents"]["CATHODE"], 0)

    def test_mixed_node_uses_silicon_for_charge_and_both_materials_for_poisson(self):
        mesh = self.mos_mesh
        state = self.moscap[-1]["state_data"]

        # Use a node whose area is split between silicon and oxide to check the integrated charge.
        node = next(node for node in mesh.nodes if {"OXIDE", "SEMICONDUCTOR"} <= set(node["categories"]))
        node_id = node["id"]
        silicon_area = node["region_areas"][20] * 1e-8
        expected_charge = ELEMENTARY_CHARGE * (state.p[node_id] - state.n[node_id] - 1e16) * silicon_area
        self.assertAlmostEqual(assemble_poisson_charge(mesh, state)[node_id] / expected_charge, 1.0, delta=1e-12)
        self.assertLess(state.semiconductor_area[node_id], node["control_volume_area"] * 1e-8)

        # Independently sum the Poisson weights from both materials and the carrier weights from
        # silicon.
        edge = next(edge for edge in mesh.edges if edge["interface"] == "MATERIAL")
        poisson_weight, semiconductor_weight = 0.0, 0.0

        for contribution in edge["dual_contributions"]:
            triangle = mesh.elements[contribution["triangle_id"]]
            fraction = contribution["length"] / edge["primal_length"]
            poisson_weight += triangle["epsilon"] * 1e-2 * fraction

            if triangle["category"] == "SEMICONDUCTOR":
                semiconductor_weight += fraction

        dn, dp = calculate_edge_transport_coefficients(mesh, 24.0, 12.0)
        np.testing.assert_allclose(calculate_edge_transmissibilities(mesh)[edge["id"]], poisson_weight, atol=0)
        np.testing.assert_allclose([dn[edge["id"]], dp[edge["id"]]], [24 * semiconductor_weight, 12 * semiconductor_weight])

    def test_moscap_gate_charge_and_carrier_mask(self):

        # Track displacement charge as the gate is biased and verify the insulated terminal carries
        # no DC current.
        charges = [point["terminal_charge"]["GATE"] for point in self.moscap]
        self.assertTrue(np.all(np.diff(charges) > 0))

        for point in self.moscap:
            self.assertEqual(point["terminal_currents"]["GATE"], 0.0)
            self.assertLess(abs(point["terminal_currents"]["BULK"]), 2e-15)

        state = self.moscap[-1]["state_data"]

        # Confirm that dielectric-only nodes keep zero carrier density even when the potential
        # changes.
        oxide_nodes = state.semiconductor_area == 0
        np.testing.assert_array_equal(state.n[oxide_nodes], 0.0)
        np.testing.assert_array_equal(state.p[oxide_nodes], 0.0)

        for node_id in self.mos_mesh.contacts[0]["node_ids"]:
            self.assertNotIn(node_id, state.n_bc)
            self.assertEqual(state.potential[node_id], 0.10)

        # Check that a carrier cut leaves a plot gap in the oxide and shows positive values in the
        # silicon.
        post_processor = PostProcessor(self.mos_mesh)
        line, sampled = post_processor.sample_line(state.n, (0.0, 0.1), (0.4, 0.1), semiconductor_only=True)
        self.assertTrue(np.all(np.isnan(sampled[line[:, 0] < 0.04])))
        self.assertTrue(np.all(sampled[line[:, 0] > 0.04] > 0))

    def test_two_dielectrics_match_the_analytic_displacement(self):
        mesh = DeviceMesher()
        mesh.add_device_region("OXIDE", "SIO2", region_id=10)
        mesh.add_device_region("GAP", "VACUUM", region_id=20)
        mesh.add_contact("LEFT", contact_type="GATE")
        mesh.add_contact("RIGHT", contact_type="GATE")
        load_irregular_layers(mesh, np.linspace(0, 1, 21), np.linspace(0, 0.2, 5), 0.4,
                              (10, 20), ("LEFT", "RIGHT"))
        results = DCSweep(mesh, PhysicsEngine()).run_sweep("RIGHT", 0, 1, 2)
        state = results[-1]["state_data"]
        epsilon_oxide = MaterialDB.get_material("SIO2")["eps"] * 1e-2
        epsilon_gap = MaterialDB.get_material("VACUUM")["eps"] * 1e-2
        x = np.array([node["x"] for node in mesh.nodes])

        # Use the series dielectric solution to predict the potential profile and terminal charge.
        inverse_capacitance = 0.4 / epsilon_oxide + 0.6 / epsilon_gap
        exact = (np.minimum(x, 0.4) / epsilon_oxide + np.maximum(x - 0.4, 0) / epsilon_gap) / inverse_capacitance
        np.testing.assert_allclose(state.potential, exact, atol=2e-12, rtol=0)
        right_charge = results[-1]["terminal_charge"]["RIGHT"]
        self.assertAlmostEqual(right_charge / (0.2 / inverse_capacitance), 1.0, delta=2e-11)

    def test_nonrectangular_mesh_with_slanted_terminal_edges(self):
        mesh = DeviceMesher()
        mesh.add_device_region("DIELECTRIC", "SIO2", region_id=1)
        mesh.add_contact("FIRST", contact_type="GATE")
        mesh.add_contact("OPPOSITE", contact_type="GATE")

        # Build a hexagonal dielectric mesh with opposing electrode edges and a center node.
        angles = np.arange(6) * np.pi / 3
        points = np.column_stack((np.cos(angles), np.sin(angles)))
        points = np.vstack((points, [0, 0]))
        triangles = [(6, corner, (corner + 1) % 6) for corner in range(6)]
        mesh.load_triangular_mesh(points, triangles, [1] * 6, {"FIRST": [(0, 1)], "OPPOSITE": [(3, 4)]})
        results = DCSweep(mesh, PhysicsEngine()).run_sweep("OPPOSITE", 0, 1, 1)
        final = results[-1]
        self.assertAlmostEqual(final["state_data"].potential[6], 0.5, places=13)
        self.assertAlmostEqual(sum(final["terminal_charge"].values()), 0.0, places=24)

    def test_shared_physics_runs_at_nondefault_temperature_and_bias(self):

        # Run the same device with temperature scaling, field mobility and recombination enabled.
        config = PhysicsConfig(temperature=330.0, doping_dependent_mobility=True, field_dependent_mobility=True,
                               con_srh_recombination=True, direct_recombination=True)
        mesh, points = run_biased_pn_junction(config=config)
        high_field = PhysicsEngine(config)
        self.assertGreater(high_field.intrinsic_concentration, PhysicsEngine().intrinsic_concentration)
        state = points[-1]["state_data"]
        gummel = GummelOrchestrator(state, physics_engine=high_field)
        coefficients, _ = gummel.get_transport_coefficients(state.potential)
        self.assertTrue(np.any(coefficients < gummel.electron_coefficients))
        self.assertTrue(np.all(high_field.get_integrated_recombination_factor(state) > 0))
        self.assertGreater(points[-1]["terminal_currents"]["ANODE"], 0)
        self.assertLess(abs(sum(points[-1]["terminal_currents"].values())), 2e-15)
        self.assertEqual(state.mesher, mesh)

    def test_cutback_retries_without_overwriting_the_converged_state(self):
        mesh = build_pn_mesh()
        model = PhysicsEngine(PhysicsConfig(intrinsic_concentration=1e10, electron_diffusivity=24, hole_diffusivity=12))
        solve = GummelOrchestrator.solve_gummel_loop
        failed = False

        # Simulate a failed voltage step after corrupting the trial fields to verify that a cutback
        # starts cleanly.
        def fail_once(solver, **kwargs):
            nonlocal failed

            if not failed and solver.state.applied_voltages["ANODE"] == 0.1:
                failed = True
                solver.state.potential[:] = np.nan
                raise RuntimeError("Deliberate use of the cutback path.")

            return solve(solver, **kwargs)

        with patch.object(GummelOrchestrator, "solve_gummel_loop", fail_once):
            points = DCSweep(mesh, model).run_sweep("ANODE", 0.0, 0.1, 1)

        # Check that the inserted point is reported and the retry reaches the originally requested
        # bias.
        self.assertEqual([point["voltage"] for point in points], [0, 0.05, 0.1])
        self.assertEqual([point["requested"] for point in points], [True, False, True])
        self.assertTrue(all(np.all(np.isfinite(point["state_data"].potential)) for point in points))
        self.assertEqual(mesh.contacts[0]["voltage"], 0.0)


if __name__ == "__main__":
    unittest.main()
