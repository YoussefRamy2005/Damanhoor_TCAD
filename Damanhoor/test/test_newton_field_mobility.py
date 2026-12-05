import unittest
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix

from Physics import constants
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from Physics.state_dependent_models import StateDependentModels
from solver.Engines.Newton.Electron_Newton import ElectronNewton
from solver.Engines.Newton.Hole_Newton import HoleNewton


class NewtonFieldMobilityTests(unittest.TestCase):
    def test_continuity_potential_columns_match_finite_differences(self):
        # Nonuniform spacing, positive and negative drops, and an exactly flat edge.
        phi = np.array([0.01, 0.13, -0.08, 0.12, 0.13, 0.02, 0.06, -0.08, 0.15])
        n = np.linspace(1e15, 1e16, phi.size)
        p = np.linspace(2e16, 2e15, phi.size)
        log_nie = np.log(np.linspace(1e10, 3e10, phi.size))
        vt = constants.SimState.VT
        state = SimpleNamespace(
            Nx=3, Ny=3, N_unk=phi.size,
            dx=np.tile([1e-5, 2e-5, -3e-5], 3)[:-1],
            dy=np.repeat([2e-5, 1e-5], 3),
            cv_x=np.tile([0.5e-5, 1.5e-5, 1e-5], 3),
            cv_y=np.repeat([1e-5, 1.5e-5, 0.5e-5], 3),
            nie=np.exp(log_nie),
            d_ln_nie_x=np.diff(log_nie),
            d_ln_nie_y=log_nie[3:] - log_nie[:-3],
            tau_n=np.full(phi.size, 1e-6), tau_p=np.full(phi.size, 1e-6),
            oxide_idx=np.array([2]), ohmic_nodes=np.array([6]),
        )
        adapter = SimpleNamespace(Ny=state.Ny)
        for axis in ('x', 'y'):
            size = getattr(state, f'd{axis}').size
            weights = np.linspace(0.15, 0.85, size)
            for name, values in (
                ('w1', weights), ('w2', 1.0 - weights),
                ('mu_n1', np.full(size, 1400.0)), ('mu_n2', np.full(size, 250.0)),
                ('mu_p1', np.full(size, 450.0)), ('mu_p2', np.full(size, 100.0)),
            ):
                setattr(adapter, f'fvm_{name}_{axis}', values)

        for field_dependent in (True, False):
            config = PhysicsConfig(field_dependent_mobility=field_dependent, con_srh_recombination=False)
            physics = PhysicsEngine(config)
            models = StateDependentModels(state, config, adapter)
            for variable in ('LINEAR', 'LOGARITHMIC', 'QUASI_FERMI', 'SLOTBOOM'):
                for carrier, engine_class in enumerate((ElectronNewton, HoleNewton)):
                    with self.subTest(field_dependent=field_dependent, variable=variable, engine=engine_class.__name__):
                        engine = engine_class(physics, variable, state)

                        def evaluate(delta, *, linearize=False):
                            state.phi = phi + delta
                            if variable in ('QUASI_FERMI', 'SLOTBOOM'):
                                state.n = n * np.exp(delta / vt)
                                state.p = p * np.exp(-delta / vt)
                            else:
                                state.n, state.p = n, p
                            slopes = models.update_all_state_dependent_models(
                                state.phi, state.n, state.p, linearize=linearize
                            )
                            return engine.compute_equation(state, None if slopes is None else slopes[carrier])

                        _, entries = evaluate(np.zeros_like(phi), linearize=True)
                        jacobian = coo_matrix(
                            (entries, (engine.I_cached, engine.J_cached)),
                            shape=(3 * phi.size, 3 * phi.size),
                        ).toarray()[engine.ROW_OFFSET::3, 0::3]

                        step = 1e-8
                        numerical = np.column_stack([
                            (evaluate(delta)[0] - evaluate(-delta)[0]) / (2.0 * step)
                            for delta in step * np.eye(phi.size)
                        ])
                        # Scale per row so near-zero entries from cancelling fluxes
                        # are checked relative to the other potential derivatives.
                        scale = np.maximum(1.0, np.max(np.abs(numerical), axis=1, keepdims=True))
                        np.testing.assert_allclose(jacobian / scale, numerical / scale, rtol=1e-6, atol=1e-6)
