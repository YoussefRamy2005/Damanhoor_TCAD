import unittest
from contextlib import redirect_stdout
from io import StringIO
from math import gamma

import numpy as np
from scipy.integrate import quad
from scipy.special import expit

from Mesh.Interface_handling import InterfaceHandler
from Mesh.Property_Assigner import PropertyAssigner
from Mesh.mesher import DeviceMesher
from Physics import constants
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from solver.Boundaries.Boundary_Manager import BoundaryManager
from solver.Device_State import DeviceState
from solver.Initial_Guess.Guess_Manager import GuessManager
from solver.tcad_adapter import TCADDataAdapter


class ThermalEquilibriumStatisticsTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(constants.SimState.update_temperature, constants.SimState.T)
        constants.SimState.update_temperature(300.0)

    def solve_equilibrium(self, config, carrier_type, doping, *, legacy_payload=False):
        physics = PhysicsEngine(config)
        mesh = DeviceMesher()
        mesh.add_x_region(0.0, 1.0, 0.1, 1.0)
        mesh.add_y_region(0.0, 1.0, 0.1, 1.0)
        mesh.add_device_region("silicon", 0.0, 1.0, 0.0, 1.0)
        mesh.add_device_region("oxide", 0.3, 0.7, 0.0, 0.2)
        mesh.add_doping_region(carrier_type, doping, 0.0, 1.0, 0.0, 1.0)
        mesh.add_contact("left", 0.0, 0.0, 0.0, 1.0)
        mesh.add_contact("right", 1.0, 1.0, 0.0, 1.0)
        with redirect_stdout(StringIO()):
            mesh.generate_nodes()
            mesh.generate_elements()
            mesh.generate_edges()
            PropertyAssigner(mesh, physics).assign_properties()
            InterfaceHandler(mesh).process_interfaces()
            payload = TCADDataAdapter(mesh).get_solver_payload()
            if legacy_payload:
                del payload["physics"]["Nc_col"]
                del payload["physics"]["Nv_col"]
            state = DeviceState(payload)
            BoundaryManager(payload, physics).initialize_device_boundaries(state)
            GuessManager(physics_engine=physics).prepare_initial_state(state, 0.0)
        return state

    def test_fermi_recovers_boltzmann_at_low_density(self):
        boltzmann = self.solve_equilibrium(PhysicsConfig(), "n", 1e14)
        fermi = self.solve_equilibrium(PhysicsConfig(carrier_statistics="FERMI"), "n", 1e14, legacy_payload=True)
        np.testing.assert_allclose(fermi.phi, boltzmann.phi, atol=1e-6)
        np.testing.assert_allclose(fermi.n, boltzmann.n, rtol=1e-5)
        np.testing.assert_allclose(fermi.p, boltzmann.p, rtol=1e-5)

    def test_degenerate_bulk_and_contacts_are_charge_neutral(self):
        doping = 1e20
        config = PhysicsConfig(carrier_statistics="fermi")
        for carrier_type, sign in (("n", 1), ("p", -1)):
            with self.subTest(carrier=carrier_type):
                state = self.solve_equilibrium(config, carrier_type, doping)
                self.assertGreater(state.oxide_idx.size, 0)
                np.testing.assert_array_equal(state.n[state.oxide_idx], 0.0)
                np.testing.assert_array_equal(state.p[state.oxide_idx], 0.0)
                np.testing.assert_allclose((state.n - state.p)[state.non_oxide_idx], sign * doping, rtol=1e-7)

                node = state.ohmic_nodes[0]
                dos = state.Nc[node] if carrier_type == "n" else state.Nv[node]
                eta = np.log(state.nie[node] / dos) + sign * state.phi[node] / constants.SimState.VT
                integral = quad(lambda energy: np.sqrt(energy) * expit(eta - energy), 0, np.inf)[0]
                self.assertAlmostEqual(dos * integral / (gamma(1.5) * doping), 1.0, places=7)
