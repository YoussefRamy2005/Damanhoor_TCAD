import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np

from DC_Suite.DC_Sweep import DCSweep
from Mesh.Interface_handling import InterfaceHandler
from Mesh.Property_Assigner import PropertyAssigner
from Mesh.mesher import DeviceMesher
from Physics import constants
from Physics.materials import silicon
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from solver.tcad_adapter import TCADDataAdapter


class SurfaceRecombinationTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def _build_mos_edge_mesh(self, config):
        physics = PhysicsEngine(config)
        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 1.0, 0.25, 1.0)
        mesh.add_y_region(0.0, 1.0, 0.2, 1.0)
        mesh.add_device_region("silicon", 0.0, 1.0, 0.0, 1.0)
        mesh.add_device_region("oxide", 0.0, 0.5, 0.0, 0.4)
        mesh.add_doping_region("n", 1e16, 0.0, 1.0, 0.0, 1.0)
        mesh.add_contact("cathode", 1.0, 1.0, 0.0, 1.0)
        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh).process_interfaces()
        return mesh, physics

    def test_interface_lifetimes_match_atlas_formula_and_units(self):
        sn, sp = 1.0e3, 1.0e3
        mesh_bulk, _ = self._build_mos_edge_mesh(
            PhysicsConfig(con_srh_recombination=True, surface_recombination=False)
        )
        mesh_both, _ = self._build_mos_edge_mesh(
            PhysicsConfig(con_srh_recombination=True, surface_recombination=True, Sn_surface=sn, Sp_surface=sp)
        )
        mesh_surf_only, pe_surf_only = self._build_mos_edge_mesh(
            PhysicsConfig(
                con_srh_recombination=False,
                srh_recombination=False,
                surface_recombination=True,
                Sn_surface=sn,
                Sp_surface=sp,
            )
        )
        mesh_default_zero, _ = self._build_mos_edge_mesh(
            PhysicsConfig(con_srh_recombination=True, surface_recombination=True)
        )

        flat_id = next(n.id for n in mesh_both.nodes if abs(n.x - 0.25) < 1e-9 and abs(n.y - 0.4) < 1e-9)
        corner_id = next(n.id for n in mesh_both.nodes if abs(n.x - 0.5) < 1e-9 and abs(n.y - 0.4) < 1e-9)
        bulk_id = next(n.id for n in mesh_both.nodes if abs(n.x - 0.75) < 1e-9 and abs(n.y - 0.8) < 1e-9)
        oxide_id = next(n.id for n in mesh_both.nodes if abs(n.x - 0.25) < 1e-9 and abs(n.y - 0.2) < 1e-9)

        tau_bulk_n = mesh_bulk.nodes[flat_id].eff_tau_n
        tau_bulk_p = mesh_bulk.nodes[flat_id].eff_tau_p

        # Flat horizontal interface: d_i = 0.25 um, semi_cv_area = 0.25 * 0.1 = 0.025 um^2
        expected_flat_both_n = 1.0 / (1.0 / tau_bulk_n + (0.25 * 1e4 / 0.025) * sn)
        expected_flat_both_p = 1.0 / (1.0 / tau_bulk_p + (0.25 * 1e4 / 0.025) * sp)
        expected_flat_only_n = 0.025 / (0.25 * 1e4 * sn)
        # Corner node: d_i = 0.125 (horizontal) + 0.1 (vertical) = 0.225 um, semi_cv_area = 3 * 0.0125 = 0.0375 um^2
        expected_corner_only_n = 0.0375 / (0.225 * 1e4 * sn)

        self.assertAlmostEqual(mesh_both.nodes[flat_id].eff_tau_n, expected_flat_both_n, places=18)
        self.assertAlmostEqual(mesh_both.nodes[flat_id].eff_tau_p, expected_flat_both_p, places=18)
        self.assertAlmostEqual(mesh_surf_only.nodes[flat_id].eff_tau_n, expected_flat_only_n, places=18)
        self.assertAlmostEqual(mesh_surf_only.nodes[corner_id].eff_tau_n, expected_corner_only_n, places=18)
        expected_default_n = 1.0 / (1.0 / tau_bulk_n + (0.25 * 1e4 / 0.025) * silicon.Sn_surface)
        self.assertAlmostEqual(mesh_default_zero.nodes[flat_id].eff_tau_n, expected_default_n, places=18)

        # Bulk nodes stay unaffected when bulk SRH is on, and zeroed when only surface recombination is on.
        self.assertAlmostEqual(mesh_both.nodes[bulk_id].eff_tau_n, tau_bulk_n, places=18)
        self.assertEqual(mesh_surf_only.nodes[bulk_id].eff_tau_n, 0.0)
        self.assertEqual(mesh_surf_only.nodes[bulk_id].eff_tau_p, 0.0)
        self.assertEqual(mesh_surf_only.nodes[oxide_id].eff_tau_n, 0.0)
        self.assertEqual(mesh_surf_only.semi_fvm_fraction[oxide_id], 0.0)

        # Gummel and Newton recombination rates match on surface nodes and vanish in bulk/oxide.
        n_arr = np.array([n.nie * 10.0 + 1e12 for n in mesh_surf_only.nodes])
        p_arr = np.array([n.nie * 5.0 + 1e11 for n in mesh_surf_only.nodes])
        nie_arr = np.array([n.nie for n in mesh_surf_only.nodes])
        tn_arr = np.array([n.eff_tau_n for n in mesh_surf_only.nodes])
        tp_arr = np.array([n.eff_tau_p for n in mesh_surf_only.nodes])

        r_newton, _, _ = pe_surf_only.get_newton_recombination(n_arr, p_arr, nie_arr, tn_arr, tp_arr)
        diag_n, b_n = pe_surf_only.get_recombination(n_arr, p_arr, nie_arr, tn_arr, tp_arr, "n")

        self.assertEqual(r_newton[bulk_id], 0.0)
        self.assertEqual(diag_n[bulk_id], 0.0)
        self.assertEqual(b_n[bulk_id], 0.0)
        self.assertEqual(r_newton[oxide_id], 0.0)
        self.assertGreater(r_newton[flat_id], 0.0)
        np.testing.assert_allclose(
            constants.q * r_newton[flat_id],
            diag_n[flat_id] * n_arr[flat_id] - b_n[flat_id],
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            constants.q * r_newton[corner_id],
            diag_n[corner_id] * n_arr[corner_id] - b_n[corner_id],
            rtol=1e-12,
        )

    def test_gated_pn_diode_with_surface_recombination_agrees_in_newton_and_gummel(self):
        def run_solver(method, surface_enabled):
            config = PhysicsConfig(
                field_dependent_mobility=False,
                con_srh_recombination=False,
                srh_recombination=False,
                surface_recombination=surface_enabled,
                Sn_surface=1.0e3,
                Sp_surface=1.0e3,
                bgn_KLAASSEN=False,
            )
            physics = PhysicsEngine(config)
            mesh = DeviceMesher()
            mesh.add_x_region(0.0, 1.0, 0.1, 1.0)
            mesh.add_y_region(0.0, 0.6, 0.1, 1.0)
            mesh.add_device_region("silicon", 0.0, 1.0, 0.0, 0.6)
            mesh.add_device_region("oxide", 0.2, 0.8, 0.0, 0.2)
            mesh.add_doping_region("p", 1e17, 0.0, 0.5, 0.0, 0.6)
            mesh.add_doping_region("n", 1e17, 0.5, 1.0, 0.0, 0.6)
            mesh.add_contact("anode", 0.0, 0.0, 0.0, 0.6, type="ohmic")
            mesh.add_contact("cathode", 1.0, 1.0, 0.0, 0.6, type="ohmic")
            with redirect_stdout(StringIO()):
                mesh.generate_nodes()
                mesh.generate_elements()
                mesh.generate_edges()
                PropertyAssigner(mesh, physics).assign_properties()
                InterfaceHandler(mesh).process_interfaces()
                adapter = TCADDataAdapter(mesh)
                sweeper = DCSweep(adapter=adapter, solving_method=method, physics_engine=physics)
                points = sweeper.run_sweep("anode", 0.0, 0.6, 6, solving_variable="logarithmic")
                _, current = sweeper.extract_iv_data(points, "anode")
            return current

        j_newton_no_surf = run_solver("newton", False)
        j_newton = run_solver("newton", True)
        j_gummel = run_solver("gummel", True)
        self.assertTrue(np.all(np.isfinite(j_newton)))
        self.assertGreater(j_newton[2], j_newton_no_surf[2])
        self.assertGreater(j_newton[-1], j_newton_no_surf[-1])
        np.testing.assert_allclose(j_newton[4:], j_gummel[4:], rtol=1e-4, atol=1e-18)

    def test_custom_user_surface_velocities_and_validation(self):
        for name in ("Sn_surface", "Sp_surface"):
            for invalid in (-1.0, float("nan"), float("inf"), True, "invalid"):
                with self.subTest(field=name, invalid=invalid):
                    with self.assertRaises(ValueError):
                        PhysicsConfig(surface_recombination=True, **{name: invalid})

        mesh, _ = self._build_mos_edge_mesh(
            PhysicsConfig(
                con_srh_recombination=False,
                srh_recombination=False,
                surface_recombination=True,
                Sn_surface=2.5e4,
                Sp_surface=5.0e3,
            )
        )
        flat_id = next(n.id for n in mesh.nodes if abs(n.x - 0.25) < 1e-9 and abs(n.y - 0.4) < 1e-9)
        self.assertAlmostEqual(mesh.nodes[flat_id].eff_tau_n, 0.025 / (0.25 * 1e4 * 2.5e4), places=18)
        self.assertAlmostEqual(mesh.nodes[flat_id].eff_tau_p, 0.025 / (0.25 * 1e4 * 5.0e3), places=18)


if __name__ == "__main__":
    unittest.main()
