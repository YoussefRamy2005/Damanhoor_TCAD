# Hydrodynamic / Energy Balance Transport Solver

This adds ATLAS's Energy Balance Transport Model (`MODELS HCTE / HCTE.EL / HCTE.HO`, ATLAS User's Manual §3.4) to Damanhoor, with **Gummel** and **Newton** solvers.

## 1. Turning it on

```python
config = PhysicsConfig(
    field_dependent_mobility = True,   # with HCTE -> carrier-temperature mobility (EVSATMOD=0)
    hydrodynamic_electrons   = True,   # HCTE.EL
    hydrodynamic_holes       = False,  # HCTE.HO
    ksn = -1.0, ksp = -1.0,            # KSN/KSP: -1 energy balance (default), 0 hydrodynamic
    energy_relaxation_model = 'CONSTANT',   # or 'GONZALEZ'
    linear_impact_ionization = True,        # with HCTE -> Toyabe model
)
sweeper = DCSweep(adapter, 'newton', PhysicsEngine(config))        # or 'gummel', 'gummel_newton'
```

The `SolverDirector` routes to the hydrodynamic engines whenever either `hydrodynamic_*` flag is set. Nothing changes for drift-diffusion runs. A full example is in `Examples/MOSFET_HYDRODYNAMIC.py`.

## 2. Equations (steady state, Boltzmann statistics)

Unknowns per node: ψ, n, p, Tn, Tp. Lattice temperature TL = `SimState.T`. Here u = k·T/q.

| | Electrons | ATLAS eq. |
|---|---|---|
| Current | Jn = q μn [ un ∇n + (1+ξn) n ∇un − n ∇ψ ] | 3-130, 3-135, 3-137 |
| Energy flux | Sn = −Kn ∇Tn − (k δn/q) Jn Tn, δn = 5/2+ξn, Kn = q n μn (k/q)² δn Tn | 3-131, 3-139, 3-150 |
| Energy balance | ∇·Sn = Jn·E − Wn | 3-129 |
| Loss rate | Wn = 3/2 (n+CLIM.EB) k(Tn−TL)/τw + 3/2 k Tn R_SRH + Eg (Gn − RnA) | 3-158 |

Holes are symmetric (3-132…3-134, 3-159). Energies are multiplied by q, so the energy residual is in W/cm³.

Boundary conditions (§3.5.9): Tn = Tp = TL at contacts. Zero normal energy flux on other boundaries, which the box method gives automatically. Temperatures are fixed at TL inside the insulator and for carriers whose temperature is not solved.

## 3. Discretization (`solver/Engines/Hydrodynamic/HD_Discretization.py`)

* **Current: generalized Scharfetter-Gummel.** u is frozen at its edge mean ū in the diffusion coefficient. The effective potential ψ ∓ (1+ξ)u is linear along the edge:
  `Jn = (q μ ū/h)[n_j B(d) − n_i B(−d)]`, `d = (Δψ − (1+ξ)Δu)/ū`.
  When T = TL this is exactly the existing drift-diffusion SG flux (verified to 1e-11).
* **Energy flux: exponential fitting.** The energy flux is a convection–diffusion flux in u: `S = (D_u/h)[B(P) u_i − B(−P) u_j]`, with `D_u = δ q μ c̄ ū` and `P = −Γ h/(μ c̄ ū)`. It upwinds itself where convection dominates.
* **Joule heating.** J·E is integrated over the two half-edges: each end node receives −J·Δψ/2.
* **Jacobian.** Every edge flux and node source is analytic, so its derivatives come from the complex-step method. They are exact to machine precision (checked against finite differences in `test/test_hydrodynamic.py`). Impact ionization is lagged, as in the existing DD Newton.

## 4. Solvers

| Method | Engine | What it does |
|---|---|---|
| `NEWTON` | `HD_Newton_Orchestrator` | Solves all 5N equations fully coupled. Supports the solving variables `LINEAR`, `LOGARITHMIC`, `QUASI_FERMI` and `SLOTBOOM` through a column transform J·M. Row-equilibrated direct solve with Bank-Rose residual damping. |
| `GUMMEL` | `HD_Gummel_Orchestrator` | Nonlinear block relaxation. Default `MEINERZHAGEN`: ψ (frozen quasi-Fermi) → (n,Tn) together → (p,Tp) together, following Meinerzhagen et al., NUPAD IV 1992. `DECOUPLED`: ψ → n → p → Tn → Tp, the classical scheme, for comparison only. |
| `GUMMEL_NEWTON` | both | Runs 15 Gummel cycles, then continues with Newton from that iterate (like ATLAS `METHOD GUMMEL NEWTON`). |

Each Gummel block takes Newton steps on the matching sub-block of the same exact Jacobian. A converged Gummel solution is therefore the same discrete solution as Newton's.

Choose the decoupling with `DCSweep(..., hd_gummel_decoupling='MEINERZHAGEN' | 'DECOUPLED')`.

**Measured on the 0.5 µm test MOSFET** (V_G = 1.5 V, V_D 0 → 1 V):
* Newton and Meinerzhagen-Gummel agree: I_D = 7.798e-5 A in both, peak Tn = 3896.6 K in both.
* The fully decoupled scheme needs hundreds of cycles and many cutbacks. This is the slow convergence the paper reports for the "old algorithm".

## 5. Physical model changes

| Model | Change |
|---|---|
| Mobility (`mobility.py`) | New `calculate_carrier_temperature_dependent_mobility`, ATLAS EVSATMOD=0, eqs 3-347…3-354. Manual eq. 3-351 prints "−4"; the exact solution has "+4", and that is what is implemented. `vsat` and β are now shared helpers. There is an optional Canali β(TL) (`canali_beta`, eq. 3-341) for both DD and HD. |
| Energy relaxation (`energy_balance.py`) | Constant TAUREL (4e-13 s), or the Gonzalez model (eqs 3-164…3-166). New energy loss rates W (3-158/3-159), with CLIM.EB regularization. |
| Impact ionization (`generation.py`) | Toyabe carrier-temperature model, α = A·exp(−B/E_eff) with E_eff = 3kT/(2q·LREL) and LREL = vsat·TAUREL (eqs 3-486…3-491). Used for hot carriers. Carriers with no temperature equation keep the local-field model. |
| Recombination (`recombination.py`) | Auger split into electron and hole channels (R_nA, R_pA), needed by W. |
| Materials (`silicon.py`) | Adds TAUREL, TAUMOB, KSN/KSP, CLIM.EB, Gonzalez and Toyabe parameters. |
| State / BCs / guesses | `DeviceState.Tn/Tp`. Contacts are stamped to TL. Temperatures are carried through the sweep history and the external initial guess. |
| Post-processing | `PostProcessor.calculate_currents` uses the hydrodynamic fluxes (and also returns energy fluxes) when the state was solved hydrodynamically. Terminal currents are therefore consistent. |

## 6. Limitations / not implemented

* Lattice heating (ATLAS LAT.TEMP) is not included: TL is uniform.
* Fermi-Dirac statistics are not supported (λ* = 1, Δ = δ). Nc(Tn) (eq. 3-155) does not appear, because n is the unknown.
* Transient terms ∂(λ* n Tn)/∂t are not included.
* Meinerzhagen's "Poisson + 1-D channel continuity" coupling (his Step 2) is not implemented. Step 2 here is the classical nonlinear Poisson.
* Impact ionization is lagged inside Newton. This can slow the final convergence near breakdown.
* `SLOTBOOM` solving variables become badly scaled at high bias, because of the exp(±ψ/V_T) factors. In the test MOSFET they stall near V_D ≈ 1 V. Use `QUASI_FERMI` (recommended), `LOGARITHMIC` or `LINEAR`. All three give identical currents.
* With impact ionization on, the lagged generation term makes Newton need more bias cutbacks. `GUMMEL` or `GUMMEL_NEWTON` handle these cases better.

## 7. Verification (`test/test_hydrodynamic.py`, 0.5 µm n-MOSFET, V_G = 1.5 V)

| Check | Result |
|---|---|
| Complex-step Jacobian vs. central finite differences | agrees within FD round-off |
| HD engines with T frozen at TL vs. existing DD Newton | same currents (≤1e-5 relative) |
| HD Newton vs. HD Gummel (Meinerzhagen), hot electrons and holes, V_D = 1.5 V | I_D 8.1068e-5 vs 8.1065e-5 A |
| Same, with Toyabe impact ionization | I_D 8.1074e-5 vs 8.1070e-5 A; I_bulk −4.42e-9 A in both |
| Same, KSN = KSP = 0 | I_D 7.6344e-5 vs 7.6347e-5 A |
