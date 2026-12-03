from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from Compare_iv_curves import read_iv_curve
from DC_Suite.DC_Sweep import DCSweep
from Examples.MOSCAP import build_moscap_mesh
from Meshing_FVM.Device_Mesher import DeviceMesher
from Physics.models_config import PhysicsConfig
from Physics.physical_models.doping import gaussian_concentration
from Physics.physics_engine import PhysicsEngine
from Plot.save_data import load_simulation, save_sweep_states
from Solver_FVM.Device_State import DeviceState
from Solver_FVM.Engines.Solver_Director import SolverDirector
from Tests.mesh_fixtures import build_irregular_pn_mesh


class AuditRegressionTests(unittest.TestCase):
    def test_temperature_models_and_offset_implant_through_sweep(self):
        mesh = DeviceMesher()
        mesh.add_x_region(0, 1, 0.2)
        mesh.add_y_region(0, 1, 0.2)
        mesh.add_device_region("BODY", "SILICON", 0, 1, 0, 1)
        mesh.add_doping_region("P", 1e15)
        mesh.add_doping_region("N", 1e17, 0.1, 0.2, 0.2, 0.35, profile="GAUSS", junc=0.55, lat_char=0.04)
        mesh.add_contact("BASE", "BOTTOM", 0, 1)
        mesh.build_mesh()
        implant = mesh.doping_regions[1]
        self.assertIn(0.55, mesh.y_lines)
        self.assertEqual(implant["x_char"], 0.04)
        self.assertAlmostEqual(gaussian_concentration(0.15, 0.55, implant) / 1e15, 1, places=13)

        for temperature in (77, 300, 400):
            physics = PhysicsEngine(PhysicsConfig(temperature=temperature, Eg_Passler_model_temperature_dependence=True))
            correction = lambda t: (1 + (2*t/406)**2.33)**(1/2.33)
            expected = 1.08 + 0.000318*203*(correction(300) - correction(temperature))
            self.assertAlmostEqual(physics.bandgap, expected, places=14)
            dn, dp = physics.get_element_diffusivities(mesh)
            np.testing.assert_allclose(dn / physics.thermal_voltage, 1340.)
            np.testing.assert_allclose(dp / physics.thermal_voltage, 461.3)
            point = DCSweep(mesh, physics).run_sweep("BASE", 0, 0, 0)[0]
            self.assertLessEqual(point["charge_residual"], 1e-23)

    def test_gate_restart_preserves_zero_carriers_and_zero_current(self):
        mesh = build_moscap_mesh(True)
        gate = next(contact for contact in mesh.contacts if contact["type"] == "GATE")
        gate["work_function"] = 4.65
        physics = PhysicsEngine()
        sweep = DCSweep(mesh, physics, "NEWTON")
        point = sweep.run_sweep("GATE", 0, 0.1, 2)[-1]
        state = point["state_data"]
        expected = 0.1 + 4.17 - 4.65 + physics.thermal_voltage * np.log(
            physics.density_of_states[0] / physics.intrinsic_concentration)
        np.testing.assert_allclose(state.potential[gate["node_ids"]], expected)
        state.n[state.semiconductor_area == 0] = 42
        replay = sweep.run_sweep("GATE", 0.1, 0.1, 0, initial_state=state)[0]
        np.testing.assert_array_equal(replay["state_data"].n[state.semiconductor_area == 0], 0)
        self.assertTrue(all(current == 0 for current in replay["terminal_currents"].values()))

    def test_impact_jacobian_and_manufactured_rate(self):
        mesh = build_irregular_pn_mesh()
        config = PhysicsConfig(linear_impact_ionization=True, electron_diffusivity=24, hole_diffusivity=12)
        physics = PhysicsEngine(config)
        state = DeviceState(mesh)
        xy = np.array([(node["x"], node["y"]) for node in mesh.nodes]) * 1e-4
        gradient = np.array([2e5, -3e5])
        state.potential[:] = xy @ gradient
        state.n[:] = 2e15
        state.p[:] = 3e13
        solver = SolverDirector(state, physics, "NEWTON").gummel
        dn, dp = solver.get_transport_coefficients(state.potential)
        generation, _ = solver.impact.evaluate(state, dn, dp)

        # At constant density SG reduces exactly to drift. This checks both vector components,
        # particle versus charge units and exactly one semiconductor area factor.
        expected = np.zeros(state.num_nodes)
        for prefactor, critical, diffusion, density in ((7.03e5, 1.231e6, 24, state.n),
                                                       (1.582e6, 2.036e6, 12, state.p)):
            expected += density * diffusion / physics.thermal_voltage * np.sum(
                prefactor * np.exp(-critical / abs(gradient)) * abs(gradient))
        np.testing.assert_allclose(generation, state.semiconductor_area * expected, rtol=2e-12)

        # Differentiate the complete integrated source with nonuniform densities and velocity saturation.
        physics = PhysicsEngine(replace(config, field_dependent_mobility=True))
        solver = SolverDirector(state, physics, "NEWTON").gummel
        rng = np.random.default_rng(43)
        state.n *= rng.uniform(0.9, 1.1, state.num_nodes)
        state.p *= rng.uniform(0.9, 1.1, state.num_nodes)
        direction = (rng.normal(size=state.num_nodes), state.n * rng.normal(size=state.num_nodes),
                     state.p * rng.normal(size=state.num_nodes))
        dn, dp, sn, sp = solver.transport.calculate(physics, state.potential, linearize=True)
        _, partials = solver.impact.evaluate(state, dn, dp, sn, sp, linearize=True)
        analytic = sum(block @ step for block, step in zip(partials, direction))
        samples = []
        for sign in (1, -1):
            trial = state.copy_solution()
            for field, step in zip((trial.potential, trial.n, trial.p), direction):
                field += sign * 1e-6 * step
            coefficients = solver.get_transport_coefficients(trial.potential)
            samples.append(solver.impact.evaluate(trial, *coefficients)[0])
        difference = (samples[0] - samples[1]) / 2e-6
        self.assertLess(np.linalg.norm(difference - analytic) / np.linalg.norm(analytic), 2e-8)

    def test_schottky_overrides_archive_and_blocking_contact(self):
        mesh = DeviceMesher()
        mesh.add_x_region(0, 1, 0.1)
        mesh.add_y_region(0, 0.1, 0.05)
        mesh.add_device_region("BODY", "SILICON", 0, 1, 0, 0.1)
        mesh.add_doping_region("N", 1e16)
        mesh.add_contact("METAL", "LEFT", 0, 0.1, "SCHOTTKY", barrier_height=0.7, v_surf_n=2e6, v_surf_p=0)
        mesh.add_contact("BASE", "RIGHT", 0, 0.1)
        mesh.build_mesh()
        config = PhysicsConfig(linear_impact_ionization=True)
        points = DCSweep(mesh, PhysicsEngine(config), "NEWTON").run_sweep("METAL", 0, 0.03, 2)
        state = points[-1]["state_data"]
        self.assertAlmostEqual(sum(rate for rate, _ in state.schottky_n.values()), 2e6 * 1e-5)
        self.assertTrue(all(rate == 0 for rate, _ in state.schottky_p.values()))
        with TemporaryDirectory() as folder:
            archive = Path(folder) / "bias.npz"
            save_sweep_states(archive, mesh, points)
            replay = load_simulation(archive)
            self.assertEqual(replay["physics_engine"].config, config)
            self.assertEqual(state.schottky_n, replay["sweep_results"][-1]["state_data"].schottky_n)

    def test_combined_fdm_csv_selects_axis_family_and_depth(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "family.csv"
            path.write_text("Channel Length,Gate Voltage,Drain Voltage,Drain Current\n"
                            "0.2,1,0.1,0.00014\n0.2,1,0.2,0.00028\n0.7,1,0.1,0.00001\n")
            with self.assertRaisesRegex(ValueError, "Select one curve"):
                read_iv_curve(path, "DRAIN", "A", sweep_contact="DRAIN")
            voltage, current = read_iv_curve(path, "DRAIN", "A", sweep_contact="DRAIN",
                                             reference_depth_um=14, select={"Channel Length": 0.2})
            np.testing.assert_allclose(voltage, [0.1, 0.2])
            np.testing.assert_allclose(current, [0.1, 0.2])
