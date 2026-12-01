"""
Regression tests of the hydrodynamic (energy balance) solver.

    python test/test_hydrodynamic.py        (or: pytest test/test_hydrodynamic.py)

1. The complex-step Jacobian of HDAssembler matches central finite differences.
2. With the carrier temperatures frozen at TL, the hydrodynamic Newton engine
   reproduces the drift-diffusion Newton engine.
3. With hot electrons, NEWTON and GUMMEL (Meinerzhagen) give the same solution.
"""
import os
import sys
import io
import contextlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from DC_Suite.DC_Sweep import DCSweep
from solver.Device_State import DeviceState
from solver.Boundaries.Boundary_Manager import BoundaryManager
from solver.Initial_Guess.Thermal_Equilibrium import ThermalEquilibrium
from solver.Engines.Solver_Director import SolverDirector
from solver.Engines.Hydrodynamic.HD_Assembler import HDAssembler, NVAR
from hd_test_device import build_short_nmos


def _config(**kw):
    base = dict(doping_dependent_mobility=True, field_dependent_mobility=True,
                con_srh_recombination=True, bgn_KLAASSEN=False)
    base.update(kw)
    return PhysicsConfig(**base)


def _ramp(method, config, vd=1.0, force_hd=False):
    pe = PhysicsEngine(config)
    _, adapter = build_short_nmos(pe)
    original = SolverDirector.solve
    if force_hd:
        SolverDirector.solve = lambda self, st: self._solve_hydrodynamic(st)
    try:
        sweeper = DCSweep(adapter, method, pe)
        with contextlib.redirect_stdout(io.StringIO()):
            g = sweeper.run_sweep('Gate', 0, 1.5, 6, solving_variable='quasi_fermi')
            d = sweeper.run_sweep('Drain', 0, vd, 5, solving_variable='quasi_fermi',
                                  ext_initial_guess=g[-1]['state_data'])
            v, i = sweeper.extract_iv_data(d, 'Drain')
    finally:
        SolverDirector.solve = original
    return np.array(v), np.array(i), d[-1]['state_data']


def _assert_same_at_common_bias(v1, i1, v2, i2, rtol):
    """Compare currents at the bias points both sweeps solved (cutbacks may insert extra points)."""
    common = [v for v in v1 if v > 0 and np.any(np.isclose(v2, v))]
    assert len(common) >= 3
    for v in common:
        a = i1[np.isclose(v1, v)][0]
        b = i2[np.isclose(v2, v)][0]
        assert abs(a - b) <= rtol * abs(a), (v, a, b)


def test_jacobian_matches_finite_differences():
    pe = PhysicsEngine(_config(hydrodynamic_electrons=True, hydrodynamic_holes=True,
                               auger_recombination=True, energy_relaxation_model='GONZALEZ'))
    _, ad = build_short_nmos(pe)
    ad.contacts['DRAIN']['voltage'] = 1.0
    ad.contacts['GATE']['voltage'] = 1.5
    payload = ad.get_solver_payload()
    st = DeviceState(payload)
    bm = BoundaryManager(payload)
    with contextlib.redirect_stdout(io.StringIO()):
        bm.initialize_device_boundaries(st)
        ThermalEquilibrium(pe).solve_equilibrium(st)
        bm.apply_bias(st)
    rng = np.random.default_rng(0)
    x = np.tile(st.x, st.Ny)
    st.Tn = 300 + 1500 * np.exp(-((x - 0.8e-4) / 0.1e-4) ** 2) + 50 * rng.random(st.N_unk)
    st.Tp = 300 + 200 * rng.random(st.N_unk)
    asm = HDAssembler(st, pe, ad)
    asm.stamp_fixed_temperatures(st)
    F, J = asm.evaluate(st)
    free = ~asm.fixed_mask

    X0 = np.stack([st.phi, st.n, st.p, st.Tn, st.Tp], axis=1).ravel()

    def set_x(X):
        st.phi, st.n, st.p, st.Tn, st.Tp = (X[k::NVAR].copy() for k in range(NVAR))

    for k in range(NVAR):
        v = np.zeros_like(X0)
        v[k::NVAR] = (np.abs(X0[k::NVAR]) * 1e-6 + (1e-6 if k == 0 else 0)) * rng.standard_normal(st.N_unk)
        v[~free] = 0
        set_x(X0 + v); Fp, _ = asm.evaluate(st, jacobian=False)
        set_x(X0 - v); Fm, _ = asm.evaluate(st, jacobian=False)
        set_x(X0)
        fd, an = (Fp - Fm) / 2, J @ v
        for r in range(NVAR):
            rows = free.reshape(-1, NVAR)[:, r]
            f, a = fd[r::NVAR][rows], an[r::NVAR][rows]
            # compare against the row-block magnitude (FD round-off for tiny cross terms)
            Jr = abs(J[r::NVAR, :])
            scale = np.max(Jr @ np.abs(v))                 # size of the tested derivative terms
            roundoff = 1e-14 * np.max(Jr @ np.abs(X0))     # FD cancellation floor of this row block
            assert np.max(np.abs(a - f)) <= 1e-6 * scale + roundoff, (k, r)


def test_frozen_temperature_reproduces_drift_diffusion():
    cfg = _config(field_dependent_mobility=False)
    v_dd, i_dd, _ = _ramp('newton', cfg)
    v_hd, i_hd, _ = _ramp('newton', cfg, force_hd=True)
    _assert_same_at_common_bias(v_dd, i_dd, v_hd, i_hd, rtol=1e-5)


def test_newton_and_gummel_agree_with_hot_electrons():
    cfg = _config(hydrodynamic_electrons=True)
    v_n, i_n, st_n = _ramp('newton', cfg)
    v_g, i_g, st_g = _ramp('gummel', cfg)
    _assert_same_at_common_bias(v_n, i_n, v_g, i_g, rtol=1e-3)
    assert abs(st_n.Tn.max() - st_g.Tn.max()) < 1.0
    assert st_n.Tn.max() > 1000.0   # electrons are heated near the drain


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print(f"PASSED  {name}")
