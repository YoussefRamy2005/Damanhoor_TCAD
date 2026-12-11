import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from DC_Suite.DC_Sweep import DCSweep
from Mesh.Interface_handling import InterfaceHandler
from Mesh.Property_Assigner import PropertyAssigner
from Mesh.mesher import DeviceMesher
from Physics import constants
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from solver.Boundaries.Boundary_Manager import BoundaryManager
from solver.Device_State import DeviceState
from solver.Engines.Gummel.Continuity_Engine import ContinuityEngine
from solver.Engines.Gummel.Gummel_Orchestrator import GummelOrchestrator
from solver.Engines.Gummel.Poisson_Engine import PoissonEngine
from solver.tcad_adapter import TCADDataAdapter


class GummelSolverTests(unittest.TestCase):
    """Regression tests for ECE-38 (stale edge currents, outer Poisson error, outer density error)."""

    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def _build_pn_diode(self, linear_impact_ionization=False):
        mesh = DeviceMesher()
        mesh.add_x_region(start=0.0, end=1.0, h1=0.1, ratio=1.0)
        mesh.add_y_region(start=0.0, end=0.4, h1=0.1, ratio=1.0)
        mesh.add_device_region("Silicon", 0.0, 1.0, 0.0, 0.4)
        mesh.add_doping_region("P", 1e16, 0.0, 0.5, 0.0, 0.4)
        mesh.add_doping_region("N", 1e16, 0.5, 1.0, 0.0, 0.4)
        mesh.add_contact("Anode", 0.0, 0.0, 0.0, 0.4, type="ohmic")
        mesh.add_contact("Cathode", 1.0, 1.0, 0.0, 0.4, type="ohmic")

        physics = PhysicsEngine(
            PhysicsConfig(
                field_dependent_mobility=False,
                linear_impact_ionization=linear_impact_ionization,
            )
        )
        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh).process_interfaces()
            adapter = TCADDataAdapter(mesh)

        payload = adapter.get_solver_payload()
        state = DeviceState(payload)
        boundaries = BoundaryManager(payload, physics)
        boundaries.initialize_device_boundaries(state)
        return adapter, physics, state, boundaries

    def test_continuity_generation_uses_passed_iterate_not_stale_state(self):
        _, physics, state, boundaries = self._build_pn_diode(linear_impact_ionization=True)
        with redirect_stdout(StringIO()):
            from solver.Initial_Guess.Thermal_Equilibrium import ThermalEquilibrium

            ThermalEquilibrium(physics).solve_equilibrium(state)
        boundaries.apply_bias(state)

        phi_trial = state.phi + np.linspace(0.0, 3.0, state.N_unk)
        n_trial = state.n * 2.0
        p_trial = state.p * 2.0

        recorded_calls = []
        continuity = ContinuityEngine(physics)
        orig_calc = continuity.Current_Density_Engine.calculate_edge_currents

        def spy_calc(st, phi=None, n=None, p=None):
            res = orig_calc(st, phi=phi, n=n, p=p)
            recorded_calls.append((phi, n, p))
            return res

        continuity.Current_Density_Engine.calculate_edge_currents = spy_calc

        # Pollute state.phi/n/p to confirm ContinuityEngine never reads stale self.state values
        state.phi = np.full_like(state.phi, -999.0)
        state.n = np.full_like(state.n, 1e-30)
        state.p = np.full_like(state.p, 1e-30)

        n_new = continuity.solve_electrons(state, phi_trial, n_trial, p_trial)
        p_new = continuity.solve_holes(state, phi_trial, n_trial, p_trial)

        self.assertEqual(len(recorded_calls), 2)
        for phi_arg, n_arg, p_arg in recorded_calls:
            np.testing.assert_array_equal(phi_arg, phi_trial)
            np.testing.assert_array_equal(n_arg, n_trial)
            np.testing.assert_array_equal(p_arg, p_trial)
        self.assertTrue(np.all(np.isfinite(n_new)))
        self.assertTrue(np.all(np.isfinite(p_new)))

    def test_continuity_injects_impact_generation_into_rhs(self):
        adapter_off, physics_off, state_off, boundaries_off = self._build_pn_diode(linear_impact_ionization=False)
        adapter_on, physics_on, state_on, boundaries_on = self._build_pn_diode(linear_impact_ionization=True)
        for st, bnd, phys in ((state_off, boundaries_off, physics_off), (state_on, boundaries_on, physics_on)):
            with redirect_stdout(StringIO()):
                from solver.Initial_Guess.Thermal_Equilibrium import ThermalEquilibrium

                ThermalEquilibrium(phys).solve_equilibrium(st)
            bnd.apply_bias(st)

        # Apply a steep ramp across the junction so impact ionization is active
        phi_trial = state_on.phi + np.linspace(0.0, 12.0, state_on.N_unk)
        n_off = ContinuityEngine(physics_off).solve_electrons(state_off, phi_trial, state_off.n, state_off.p)
        p_off = ContinuityEngine(physics_off).solve_holes(state_off, phi_trial, state_off.n, state_off.p)
        n_on = ContinuityEngine(physics_on).solve_electrons(state_on, phi_trial, state_on.n, state_on.p)
        p_on = ContinuityEngine(physics_on).solve_holes(state_on, phi_trial, state_on.n, state_on.p)

        self.assertGreater(np.max(np.abs(n_on - n_off)), 0.0)
        self.assertGreater(np.max(np.abs(p_on - p_off)), 0.0)

    def test_poisson_gummel_step_returns_total_outer_phi_change(self):
        adapter, physics, state, boundaries = self._build_pn_diode(linear_impact_ionization=False)
        with redirect_stdout(StringIO()):
            from solver.Initial_Guess.Thermal_Equilibrium import ThermalEquilibrium

            ThermalEquilibrium(physics).solve_equilibrium(state)
        adapter.contacts["CATHODE"]["voltage"] = 0.25
        boundaries.apply_bias(state)

        poisson = PoissonEngine(physics)
        with redirect_stdout(StringIO()):
            phi_new, _, _, err_phi = poisson.solve_gummel_step(
                state, state.phi, state.n, state.p, max_iter=10, tol_x=1e-6
            )

        expected_outer_err = float(np.max(np.abs(phi_new - state.phi)))
        self.assertGreater(expected_outer_err, 1e-2)
        self.assertGreaterEqual(err_phi, expected_outer_err - 1e-12)

    def test_gummel_loop_does_not_stop_when_outer_carriers_still_change(self):
        adapter, physics, state, boundaries = self._build_pn_diode(linear_impact_ionization=False)
        boundaries.apply_bias(state)

        # Start from zero-potential perturbed guess where first Poisson inner loop converges in <=7 steps
        # and continuity output matches n_inter closely while differing strongly from n_curr.
        state.n[:] = 1e8
        state.p[:] = 1e8
        gummel = GummelOrchestrator(state, physics, "linear", adapter)
        orig_continuity = gummel.continuity_engine.solve_electrons
        observed_calls = []

        def count_calls(*args, **kwargs):
            observed_calls.append(1)
            return orig_continuity(*args, **kwargs)

        gummel.continuity_engine.solve_electrons = count_calls
        with redirect_stdout(StringIO()):
            gummel.solve_gummel_loop(max_iter=20, tol_phi=1e-5, tol_n=1e-4, tol_p=1e-4)

        self.assertFalse(gummel.iterations_lim_reached)
        self.assertGreater(len(observed_calls), 1)


if __name__ == "__main__":
    unittest.main()
