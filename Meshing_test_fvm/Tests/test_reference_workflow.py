import csv
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from Compare_iv_curves import read_iv_curve
from DC_Suite.DC_Orchestrator import MultiSweep
from DC_Suite.DC_Sweep import DCSweep
from Examples.MOSCAP import run_moscap, run_moscap_reference
from Examples.PN import build_pn_mesh
from Meshing_FVM import Adaptive_Mesh
from Meshing_FVM.Device_Mesher import DeviceMesher
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from Plot.save_data import load_simulation, save_iv_csv, save_sweep_csv, save_sweep_states
from Solver_FVM.Device_State import DeviceState


class ReferenceWorkflowTests(unittest.TestCase):

    def test_capacitor_passes_inversion_at_zero_carrier_current(self):

        # Sweep through inversion with a single carrier reservoir and check the equilibrium result.
        _, points = run_moscap_reference(v_stop=3.0, num_steps=12, mesh_scale=2)
        final = points[-1]
        self.assertEqual(final["voltage"], 3.0)
        self.assertEqual(final["solver"], "CARRIER_EQUILIBRIUM")
        self.assertEqual(dict.fromkeys(("GATE", "BASE"), 0.0), final["terminal_currents"])
        self.assertGreater(final["terminal_charge"]["GATE"], 0.0)
        self.assertLess(max(final["electron_residual"], final["hole_residual"]), 1e-12)

    def test_schottky_state_reloads_with_its_thermionic_boundary(self):
        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 1.0, 0.02)
        mesh.add_y_region(0.0, 0.1, 0.05)
        mesh.add_device_region("BODY", "SILICON", 0, 1, 0, 0.1)
        mesh.add_doping_region("N", 1e16, 0, 1, 0, 0.1)

        # Place a thermionic contact and an ohmic reservoir on opposite ends of the silicon.
        mesh.add_contact("METAL", "LEFT", 0.0, 0.1, "SCHOTTKY", 4.7)
        mesh.add_contact("BASE", "RIGHT", 0.0, 0.1)
        mesh.build_mesh()

        config = PhysicsConfig(bgn_SLOOTBOOM=True, auger_recombination=True, surface_recombination=True)
        physics = PhysicsEngine(config)
        points = DCSweep(mesh, physics, "NEWTON").run_sweep("METAL", 0.0, 0.1, 4)

        # Compare the two nonlinear solvers at the same contact bias before testing replay.
        gummel_point = DCSweep(mesh, physics).run_sweep("METAL", 0.0, 0.1, 4)[-1]
        final = points[-1]
        current = final["terminal_currents"]
        self.assertGreater(current["METAL"], 0.0)
        self.assertLess(abs(sum(current.values())), 1e-13)
        np.testing.assert_allclose(final["state_data"].potential, gummel_point["state_data"].potential, atol=1e-10)

        # Save and reload the run in a temporary directory to check the boundary data and
        # diagnostics.
        with TemporaryDirectory() as folder:
            archive = Path(folder) / "schottky.npz"
            table = Path(folder) / "schottky.csv"
            save_sweep_states(archive, mesh, points, {"current_contact": "METAL"})
            loaded = load_simulation(archive)
            replay = loaded["sweep_results"]
            save_sweep_csv(table, replay)

            with table.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))

            self.assertEqual(rows[-1]["Solver"], "NEWTON")
            self.assertEqual(loaded["physics_engine"].config, config)
            self.assertEqual(loaded["mesher"].contacts[0]["work_function"], 4.7)
            self.assertEqual(replay[-1]["state_data"].schottky_n, final["state_data"].schottky_n)
            np.testing.assert_array_equal(replay[-1]["state_data"].potential, final["state_data"].potential)

            # Check the team-style export labels its units and converts only once.
            save_iv_csv(table, replay, "METAL", "METAL")
            voltage, current = read_iv_curve(table, "METAL", "A/cm")
            self.assertEqual(voltage[-1], final["voltage"])
            self.assertAlmostEqual(current[-1], final["terminal_currents"]["METAL"], delta=1e-21)

    def test_family_keeps_the_stepped_contact_fixed_per_curve(self):
        mesh = build_pn_mesh()
        family = MultiSweep(DCSweep(mesh, PhysicsEngine(), solving_method="NEWTON"))
        curves = family.extract_family_of_curves("CATHODE", (0.0, 0.02), "ANODE", (0.0, 0.05),
                                                setup_steps=2, sweep_steps=2, guess_strategy="SECOND_ORDER")

        # Verify that each curve reaches the target with its own fixed cathode voltage.
        for bias, points in curves.items():
            self.assertTrue(all(point["state_data"].applied_voltages["CATHODE"] == bias for point in points))
            self.assertEqual(points[-1]["voltage"], 0.05)

    def test_sweep_checks_a_supplied_state_before_reported_reuse(self):
        mesh = build_pn_mesh(structured=True)
        sweep = DCSweep(mesh, PhysicsEngine())
        equilibrium = sweep.run_sweep("ANODE", 0.0, 0.0, 0)[-1]["state_data"]
        trial = equilibrium.copy_solution()
        free_node = next(node for node in range(trial.num_nodes) if node not in trial.potential_bc)
        trial.potential[free_node] += 0.1

        with self.assertRaisesRegex(ValueError, "solve_initial=True"):
            sweep.run_sweep("ANODE", 0.0, 0.0, 0, initial_state=trial)

        with self.assertRaisesRegex(ValueError, "positive integer"):
            sweep.run_sweep("ANODE", 0.0, 0.01, 2, max_steps=1.5)

        rebalanced = sweep.run_sweep("ANODE", 0.0, 0.0, 0, initial_state=trial, solve_initial=True)[-1]
        np.testing.assert_allclose(rebalanced["state_data"].potential, equilibrium.potential, atol=1e-10, rtol=0)

    def test_archives_preserve_large_ids_and_default_terminal_bias(self):
        mesh = DeviceMesher()
        mesh.add_device_region("OXIDE", "SIO2", region_id=1)
        mesh.add_contact("LEFT", contact_type="GATE")
        mesh.add_contact("RIGHT", contact_type="GATE")
        mesh.set_contact_voltage("LEFT", 0.125)
        ids = [-2**70, 11, 2**70, 17]
        a, b, c, d = ids
        mesh.load_triangular_mesh([(0, 0), (1, 0), (1, 1), (0, 1)], [(a, b, c), (a, c, d)],
                                  [1, 1], {"LEFT": [(a, d)], "RIGHT": [(b, c)]}, node_ids=ids)
        points = DCSweep(mesh, PhysicsEngine()).run_sweep("RIGHT", 0.0, 0.5, 2)

        with TemporaryDirectory() as folder:
            archive = Path(folder) / "states.npz"
            table = Path(folder) / "sweep.csv"
            save_sweep_states(archive, mesh, points)
            save_sweep_csv(table, points)
            loaded = load_simulation(archive)
            self.assertEqual([node["external_id"] for node in loaded["mesher"].nodes], ids)
            self.assertEqual(loaded["mesher"].contacts[0]["voltage"], 0.125)
            self.assertEqual(loaded["sweep_results"][-1]["state_data"].applied_voltages, {"LEFT": 0.125, "RIGHT": 0.5})
            voltage, _ = read_iv_curve(table, "RIGHT", "A/um", sweep_contact="LEFT")
            np.testing.assert_array_equal(voltage, [0.125, 0.125, 0.125])

            with np.load(archive, allow_pickle=False) as data:
                broken = dict(data)

            broken["triangles"][0, 0] = -1
            np.savez(archive, **broken)

            with self.assertRaisesRegex(ValueError, "point-row indices"):
                load_simulation(archive)

            # A historical model can still display its saved fields without enabling that model.
            state = points[-1]["state_data"]
            state.physics_config = replace(state.physics_config, linear_impact_ionization=True)
            save_sweep_states(archive, mesh, [points[-1]])
            with np.load(archive, allow_pickle=False) as data:
                historical = {key: data[key] for key in data.files if key != "model_revision"}
            np.savez(archive, **historical)
            loaded = load_simulation(archive)
            self.assertIsNone(loaded["physics_engine"])
            self.assertIn("impact ionization", loaded["physics_issue"])
            np.testing.assert_array_equal(loaded["sweep_results"][0]["state_data"].potential, state.potential)

    def test_tonyplot_current_and_sweep_voltage_use_different_electrodes(self):
        with TemporaryDirectory() as folder:
            case = Path(folder) / "reference.log"

            # Use a constant drain voltage and a varying gate voltage to distinguish the two
            # columns.
            case.write_text("v TONYPLOT\nd\t0 0 0 0.4 0.4 1e-6 0 0 0 0 0 0\n"
                            "d 0 0 0 0.4 0.4 3e-6 0.2 0.2 0 0 0 0\n", encoding="utf-8")
            voltage, current = read_iv_curve(case, "DRAIN", "A/um")
            np.testing.assert_allclose(voltage, [0.0, 0.2])
            np.testing.assert_allclose(current, [0.01, 0.03])

    def test_two_column_compare_requires_the_requested_voltage_axis(self):
        with TemporaryDirectory() as folder:
            case = Path(folder) / "transfer_named_drain.csv"
            case.write_text("Drain Voltage,Drain Current (A/um)\n0,0\n0.4,2e-5\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "contains DRAIN voltage"):
                read_iv_curve(case, "DRAIN", "A/um", sweep_contact="GATE")

            voltage, current = read_iv_curve(case, "DRAIN", "A/um", sweep_contact="DRAIN")
            np.testing.assert_allclose(voltage, [0.0, 0.4])
            np.testing.assert_allclose(current, [0.0, 0.2])


class RecombinationTests(unittest.TestCase):

    def test_integrated_pair_loss_jacobian_includes_all_enabled_models(self):
        mesh = build_pn_mesh()
        config = PhysicsConfig(srh_recombination=True, con_srh_recombination=True, direct_recombination=True,
                               auger_recombination=True, surface_recombination=True, bgn_KLAASSEN=True)
        physics = PhysicsEngine(config)
        state = DeviceState(mesh)

        # Set a physical carrier state before differentiating the enabled pair-loss terms.
        state.bandgap_shift = physics.carrier_potential_shift(state)
        state.n[:] = 8e15
        state.p[:] = 1e15
        loss, slope_n, slope_p = physics.get_newton_recombination(state)

        # Use a physical perturbation of both carrier densities to check the
        # combined bulk and interface terms without a circuit bias.
        rates = []
        step = 1e-5
        direction_n, direction_p = 2e15, -1e14

        for sign in (-1, 1):
            trial = state.copy_solution()
            trial.n += sign * step * direction_n
            trial.p += sign * step * direction_p
            rates.append(physics.get_newton_recombination(trial)[0])

        self.assertTrue(np.all(loss > 0))
        self.assertGreater(np.max(state.surface_length), 0.0)

        # Compare the finite difference with the sum of the n and p directional derivatives.
        derivative = (rates[1] - rates[0]) / (2 * step)
        np.testing.assert_allclose(derivative, slope_n * direction_n + slope_p * direction_p, rtol=2e-8)


@unittest.skipUnless(hasattr(Adaptive_Mesh, "AdaptiveMesh") and find_spec("triangle"), "Adaptive refinement is disabled or triangle is unavailable.")
class AdaptiveMeshTests(unittest.TestCase):

    def test_refines_tagged_oxide_and_silicon_and_resolves_the_same_bias(self):
        coarse, results = run_moscap(v_stop=0.05, num_steps=2)
        old_state = results[-1]["state_data"]

        # Use the saved capacitor point to choose triangles and transfer its fields.
        fine, guess = Adaptive_Mesh.AdaptiveMesh().refine_from_state(old_state, potential_change=0.025, log_density_change=0.6)

        self.assertGreater(len(fine.nodes), len(coarse.nodes))
        self.assertIsNot(fine, coarse)
        self.assertEqual([node["external_id"] for node in fine.nodes[:len(coarse.nodes)]],
                         [node["external_id"] for node in coarse.nodes])

        # Verify that subdivisions preserve each contact's name and total geometric length.
        for old_contact, new_contact in zip(coarse.contacts, fine.contacts):
            self.assertEqual(old_contact["name"], new_contact["name"])
            old_length = sum(coarse.edges[index]["primal_length"] for index in old_contact["edge_ids"])
            new_length = sum(fine.edges[index]["primal_length"] for index in new_contact["edge_ids"])
            self.assertAlmostEqual(new_length, old_length, places=12)

        physics = PhysicsEngine(old_state.physics_config)

        # Solve again at the original gate bias on the refined connectivity.
        result = DCSweep(fine, physics).run_sweep("GATE", 0.05, 0.05, 0, initial_state=guess, solve_initial=True)[-1]
        self.assertEqual(result["solver"], "CARRIER_EQUILIBRIUM")
        self.assertLess(result["charge_residual"], 1e-23)
        self.assertEqual(result["terminal_currents"]["GATE"], 0.0)


if __name__ == "__main__":
    unittest.main()
