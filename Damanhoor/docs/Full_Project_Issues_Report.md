# Damanhoor TCAD — Full Project Audit Report (Current Issues & Missing Capabilities)

**Audit scope:** Full codebase inspection (`Mesh/`, `Physics/`, `solver/`, `DC_Suite/`, `Plot/`, `Plotting.py`, `Examples/`, `Regression_Testing/`, `test/`, `main*.py`, and `Compare_iv_curves*.py`) as of **2026-12-09**.

> [!NOTE]
> **Explicitly excluded from this report per user request:**
> 1. Fermi–Dirac carrier statistics (`Fermi_Dirac.py`, non-equilibrium Fermi–Dirac transport/boundaries)
> 2. Impact ionization
> 3. Driving force of field-dependent mobility

---

## Executive Summary

| Severity | Count | Primary Impact |
| :--- | :---: | :--- |
| **P0 — Critical Physics / Runtime Bugs** | 12 | Corrupts lifetime homogenization (`~16×`), leaks carriers/charge into insulators, breaks `1st-order` continuation predictor, overflows `dBernoulli`/Newton/Boltzmann equilibrium, breaks `1D` (`Ny == 1`) meshes, and crashes `MultiSweep` / unguarded `BoundaryManager`. |
| **P1 — Solver Convergence, Parity & Discretization** | 12 | Gummel/Newton recombination mismatch, missing step damping when `field_dependent_mobility=False`, `apply_bias` Schottky oxide/NaN regression (`0f1393b`), Gummel mixed iterates, and `DC_Sweep` cutback/step-limit bugs. |
| **P2 — Physics, Geometry & Configuration Gaps** | 14 | Silicon-only hardcoding (`Ge`/`Al`/`Cu` incomplete), unhooked `surface_recombination` & Canali toggles, missing MOS channel surface mobility, SRH low-T clamp distortion, mesh row-order boundary dependence, and `round(..., 6)` precision loss. |
| **P3 — Tests, Plotting, Regression & Scripts** | 15 | Automated unit suite currently fails (**1 failure, 9 errors out of 14 tests**); `Plotting.py` crashes on current contact schema; stale/broken comparison scripts, `Examples/MOSFET.py` syntax error, and `main_run_instructions.py` broken import. |

---

## 1. Critical Physics & Solver Runtime Bugs (P0)

### 1.1 Broken `eff_tau_n` / `eff_tau_p` Homogenization Formula
- **Where:** [`Interface_handling.py#L60-L61`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Interface_handling.py#L60-L61) (`InterfaceHandler._compute_effective_nodes`)
- **Code observed:**
  ```python
  node.eff_tau_n = sum(node.tau_n[k] / node.sub_cv[k] for k in semi_keys) * phys_divisor
  node.eff_tau_p = sum(node.tau_p[k] / node.sub_cv[k] for k in semi_keys) * phys_divisor
  ```
- **Issue & impact:** Divides $\tau$ by sub-CV area and multiplies by `total_cv_area`. On a uniform 4-quadrant doping interface ($A_k = A$, $A_{\text{tot}} = 4A$), each lifetime is inflated by **$16\times$** instead of remaining $\tau$; on nonuniform graded grids it scales arbitrarily with $A_{\text{tot}} / A_{\min}$, and raises `ZeroDivisionError` if any `sub_cv[k] == 0.0`.
- **Expected fix:** Replace with proper CV-weighted arithmetic mean (`sum(tau * sub_cv) / sum(sub_cv)`) or effective-rate harmonic homogenization (`semi_cv_area / sum(sub_cv / tau)` weighted by semiconductor fraction consistently with how continuity `R` integrates over the node CV).

### 1.2 Non-Semiconductor Nodes Retain `semi_fvm_fraction = 1.0`
- **Where:** [`Interface_handling.py#L20`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Interface_handling.py#L20), [`L32-L111`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Interface_handling.py#L32-L111), [`L129`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Interface_handling.py#L129)
- **Issue & impact:** `current_semi_fvm_fraction` is initialized to `1.0` and only reassigned inside `if semi_keys and total_cv_area > 0.0:`. Pure `OXIDE` / `VACUUM` / `METAL` nodes and `OXIDE`/`VACUUM` interface nodes never enter that branch and keep `semi_fvm_fraction = 1.0`. Poisson residuals and Jacobians ([`Poisson_Newton.py#L109-L124`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Engines/Newton/Poisson_Newton.py#L109-L124), [`Poisson_Engine.py#L57-L68`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Engines/Gummel/Poisson_Engine.py#L57-L68), [`Thermal_Equilibrium.py#L90`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Initial_Guess/Thermal_Equilibrium.py#L90)) multiply `(p - n)` and `(n + p)` by `semi_fvm_fraction`, so any nonzero density inside the oxide actively corrupts electrostatics.
- **Expected fix:** Explicitly set `current_semi_fvm_fraction = 0.0` in all non-semiconductor branches (`else:` blocks when `semi_keys` is empty or `cat != 'SEMICONDUCTOR'`).

### 1.3 `first_order_predictor` Reads Oldest History Instead of Latest Step
- **Where:** [`Extrapolators.py#L13-L26`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Initial_Guess/Extrapolators.py#L13-L26) (`first_order_predictor`)
- **Code observed:**
  ```python
  v_prev_prev, sol_prev_prev = history[0]
  v_prev, sol_prev = history[1]
  ```
- **Issue & impact:** `GuessManager` keeps up to 3 previous solutions (`max_history = 3`). Starting at step 3 (`len(history) == 3`), `FIRST_ORDER` extrapolates from `history[0]` and `history[1]`, completely ignoring the newest converged state `history[-1]`. Similarly, `zero_order_predictor` uses `history[-1]`, making fallback discontinuous with `first_order_predictor`.
- **Expected fix:** Unpack `history[-2]` and `history[-1]`.

### 1.4 Oxide Carrier Amplification in `QUASI_FERMI` / `SLOTBOOM` Newton + Nonzero Oxide Extrapolation
- **Where:** [`Extrapolators.py#L37-L38`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Initial_Guess/Extrapolators.py#L37-L38), [`L80-L81`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Initial_Guess/Extrapolators.py#L80-L81); [`Device_State.py#L79-L80`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Device_State.py#L79-L80), [`L130`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Device_State.py#L130); [`Newton_Orchestrator.py#L171-L185`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Engines/Newton/Newton_Orchestrator.py#L171-L185)
- **Issue & impact:**
  1. `DeviceState.__init__` initializes `n = p = 1e-60` globally, `Extrapolators` clamps `np.maximum(..., 1e-60)` across all nodes including oxide, and `DeviceState.load_initial_guess` has its oxide zeroing line commented out (as `# ... = 1e60`, a typo if uncommented).
  2. In Newton (`QUASI_FERMI` / `SLOTBOOM`), `ElectronNewton` / `HoleNewton` set `dx_var = 0` on `ox_idx`, but `NewtonOrchestrator` still updates `n_new[ox_idx] = n_curr[ox_idx] * exp(dx_phi / VT)` and `p_new[ox_idx] = p_curr[ox_idx] * exp(-dx_phi / VT)`. With gate/oxide potentials above ~3.5 V, `1e-60 * exp(phi / VT)` grows to large non-physical densities inside the oxide, which then enter Poisson because of Finding 1.2 (`semi_fvm_fraction == 1.0`).
- **Expected fix:** Zero `n` and `p` strictly on `oxide_idx` in `DeviceState.__init__`, `load_initial_guess`, `Extrapolators`, and after every Newton/Gummel update; fix Finding 1.2 simultaneously.

### 1.5 `BoundaryManager.apply_bias` Regressions After Recent Schottky Update (`0f1393b`)
- **Where:** [`Boundary_Manager.py#L106-L122`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Boundaries/Boundary_Manager.py#L106-L122) vs commented prior logic [`L305-L315`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Boundaries/Boundary_Manager.py#L305-L315)
- **Issue & impact:** Compared with the commented previous block (`L305–L315`), active `apply_bias`:
  - No longer clears non-semiconductor (`~state.semiconductor_mask`) nodes belonging to `schottky_contact_nodes` back to `0.0`.
  - No longer repairs `NaN`/`inf`/`<= 0.0` initial guess entries on `schottky_vsurf_true_nodes` back to equilibrium `schottky_n_bnd`/`schottky_p_bnd`.

### 1.6 `BoundaryManager._get_semiconductor_reference` Crashes When `physics_engine=None`
- **Where:** [`Boundary_Manager.py#L8`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Boundaries/Boundary_Manager.py#L8), [`L26`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Boundaries/Boundary_Manager.py#L26), [`L125-L147`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Boundaries/Boundary_Manager.py#L125-L147)
- **Issue & impact:** `__init__` accepts `physics_engine=None`, yet the fallback block in `_get_semiconductor_reference` is commented out, so calling `initialize_device_boundaries(state)` raises `TypeError: cannot unpack non-iterable NoneType object`.

### 1.7 `dBernoulli(x)` Overflows to `NaN` for `x > 709.78` and Crashes on Scalars
- **Where:** [`Bernoulli.py#L5-L53`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Mathematical_functions/Bernoulli.py#L5-L53)
- **Issue & impact:**
  1. `ex = np.exp(xl)` overflows to `inf` above `709.78` (`|Δφ| > ~18.35 V` at 300 K or `~4.71 V` at 77 K across one edge), producing `-inf / inf = NaN` in `(ex * (1.0 - xl) - 1.0) / ((ex - 1.0)**2)`. Even `(ex - 1.0)**2` overflows to `inf` earlier at `xl > ~354.9`. Because [`Electron_Newton.py#L140-L152`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Engines/Newton/Electron_Newton.py#L140-L152) and [`Hole_Newton.py#L114-L123`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Engines/Newton/Hole_Newton.py#L114-L123) evaluate `dB(±dpsi)` on all edges (including oxide), `0.0 * NaN = NaN` poisons the Jacobian.
  2. Neither `Bernoulli` nor `dBernoulli` coerces inputs with `np.asarray`, raising `TypeError` on scalar floats or Python lists.
  3. The $x^{11}$ coefficient in `dBernoulli`'s Taylor branch (`- xs**11/239500800`, L47) is mathematically wrong (`-2/12!` instead of $B_{12}/11! = -691/108972864000$).

### 1.8 `ThermalEquilibrium` Boltzmann Mode Evaluates `exp(±phi/VT)` on Oxide (`0 * inf = NaN`) & Unguarded `spsolve`
- **Where:** [`Thermal_Equilibrium.py#L79`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Initial_Guess/Thermal_Equilibrium.py#L79), [`L120-L122`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Initial_Guess/Thermal_Equilibrium.py#L120-L122), [`L144-L147`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Initial_Guess/Thermal_Equilibrium.py#L144-L147)
- **Issue & impact:** Unlike the masked branch at `L149–L162`, Boltzmann mode (`_carrier_terms` L144–L147) computes `state.nie * np.exp(±state.phi / VT)` on all nodes including oxide (`nie == 0`), producing `0.0 * inf = NaN` if `|phi| > 709.78 * VT`. `spsolve` lacks finite/exception guards, and `state.n`/`state.p` are overwritten even when `converged == False`.

### 1.9 1D Mesh (`Ny == 1`) Runtime Crash in Transport & Plotting
- **Where:** [`state_dependent_models.py#L46-L54`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/state_dependent_models.py#L46-L54), [`L68`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/state_dependent_models.py#L68); [`Continuity_Engine.py#L57`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Engines/Gummel/Continuity_Engine.py#L57); [`Electron_Newton.py#L113`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Engines/Newton/Electron_Newton.py#L113); [`Post_Processor.py#L91-L94`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Post_Processor.py#L91-L94); [`DC_Sweep.py#L467-L501`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/DC_Suite/DC_Sweep.py#L467-L501)
- **Issue & impact:** For `Ny == 1`, `StateDependentModels` sets `state.Dn_y = state.Dp_y = None`, causing `TypeError` (`float * NoneType`) in Gummel and Newton engines. Additionally, `PostProcessor` returns `J*_y` with shape `(1, Nx)` instead of `(0, Nx)` (crashing [`currents_1D.py#L68-L79`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Plot/currents_1D.py#L68-L79)), and `extract_iv_data` computes `cv_width_y(0) = 0.0` (returning zero current on 1D grids).

### 1.10 `DC_Orchestrator.py` (`MultiSweep`) Is Non-Functional
- **Where:** [`DC_Orchestrator.py#L9-L45`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/DC_Suite/DC_Orchestrator.py#L9-L45)
- **Issue & impact:** `MultiSweep.extract_family_of_curves` cannot run: calls nonexistent `self._get_equilibrium_state()` (L13) and `self.single_sweeper.flush_history()` (L17, L32), passes nonexistent keyword `starting_state=` instead of `ext_initial_guess=` (L25, L39), omits `num_steps` (defaulting `DCSweep` to 0 steps), and never resets the swept contact bias between step values.

### 1.11 Stale `SimState.VT` Used by `PostProcessor` & `StateDependentModels`
- **Where:** [`Post_Processor.py#L21`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Post_Processor.py#L21); [`Device_State.py#L10-L74`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Device_State.py#L10-L74); [`state_dependent_models.py#L19-L44`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/state_dependent_models.py#L19-L44); [`DC_Sweep.py#L246-L249`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/DC_Suite/DC_Sweep.py#L246-L249)
- **Issue & impact:** `DeviceState` stores no `T` or `VT`. `PostProcessor.calculate_currents(state)` reads global `constants.SimState.VT`. Calling `calculate_currents` on states saved during `run_temperature_sweep` after the `finally` block restores `original_temp` silently evaluates fluxes with the wrong thermal voltage. Moreover, `run_temperature_sweep`'s `finally` block restores `SimState` and `physics_engine` without refreshing `PropertyAssigner`, `InterfaceHandler`, or `adapter`, leaving `adapter` stuck at the last swept temperature.

### 1.12 `calculate_nie_node` Crashes on NumPy Arrays
- **Where:** [`bandgap_narrowing.py#L19-L26`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physical_models/bandgap_narrowing.py#L19-L26)
- **Issue & impact:** `if abs_dop > 0.0:` raises `ValueError: The truth value of an array with more than one element is ambiguous` whenever a NumPy array is passed instead of a scalar.

---

## 2. Solver, Boundary & DC Sweep Reliability Issues (P1)

1. **Newton step limiter silently disabled when `field_dependent_mobility=False`:**
   In [`Newton_Orchestrator.py#L137-L154`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Engines/Newton/Newton_Orchestrator.py#L137-L154), the coupled `step_fraction` limiter runs only `if transport_slopes is not None and self.solving_variable in ('LOGARITHMIC', 'QUASI_FERMI'):`. When `field_dependent_mobility=False`, `transport_slopes` is `None`, leaving `dx_var_n`/`dx_var_p` completely undamped and clipping `dx_phi` elementwise (breaking Newton step direction and risking `exp` overflow). `LINEAR` and `SLOTBOOM` updates (`L163–L165`, `L179–L184`) also lack positivity guards, allowing negative carrier densities, and `SLOTBOOM` overflows `exp(±phi/VT)` at `|phi| > 709.78 * VT`.
2. **Stale `self.state` current-density reads & inner error in `GummelOrchestrator` / `PoissonEngine`:**
   [`Gummel_Orchestrator.py#L130-L132`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Engines/Gummel/Gummel_Orchestrator.py#L130-L132) only updates `self.state` at the end of the loop, so [`Continuity_Engine.py#L84`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Engines/Gummel/Continuity_Engine.py#L84) calling `CurrentDensityEngine.calculate_edge_currents(state)` reads `phi, n, p` from iteration `gummel - 1`. Also [`Poisson_Engine.py#L74`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Engines/Gummel/Poisson_Engine.py#L74), [`L125`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Engines/Gummel/Poisson_Engine.py#L125) returns only the last inner iteration's `max(|dphi|)` as `err_phi`, and `GummelOrchestrator` compares `n_new, p_new` to `n_inter, p_inter` rather than `n_curr, p_curr` (`L92–L93`).
3. **Convergence criteria weaknesses & failed-state mutation:**
   - Neither Gummel (`tol_phi_rhs, tol_n_rhs, tol_p_rhs`) nor `PoissonEngine` (`tol_rhs`) nor Newton actually checks RHS residuals in their stopping `if` conditions ([`Gummel_Orchestrator.py#L122`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Engines/Gummel/Gummel_Orchestrator.py#L122), [`Poisson_Engine.py#L121`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Engines/Gummel/Poisson_Engine.py#L121), [`Newton_Orchestrator.py#L243`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Engines/Newton/Newton_Orchestrator.py#L243)).
   - Both Gummel and Newton normalize carrier error by `np.maximum(..., 4.5e13)` ([`Gummel_Orchestrator.py#L92-L93`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Engines/Gummel/Gummel_Orchestrator.py#L92-L93), [`Newton_Orchestrator.py#L198-L199`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Engines/Newton/Newton_Orchestrator.py#L198-L199)), masking large relative errors in depleted/low-density/cryogenic regions.
   - `NewtonOrchestrator` commits trial arrays back to `self.state` at [`L251-L258`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Engines/Newton/Newton_Orchestrator.py#L251-L258) even after failing (`iterations_lim_reached = True` or nonfinite failure), and catches `MatrixRankWarning` as an exception (`L118`) rather than via `warnings.catch_warnings`.
4. **Recombination parity & `q`-scaling discrepancy between Gummel and Newton:**
   - `direct_recombination` works in Gummel ([`physics_engine.py#L158-L161`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physics_engine.py#L158-L161)) but is missing in `get_newton_recombination` (`L206–L229`).
   - `auger_recombination` works in Newton (`L223–L227`) but raises `ValueError` in Gummel (`L163–L164`).
   - [`recombination.py#L16-L50`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physical_models/recombination.py#L16-L50) multiplies by `constants.q` inside Gummel helpers, while Newton helpers (`L53–L88`) omit `q` (multiplied externally in `Electron_Newton` / `Hole_Newton`).
   - Continuity recombination is not scaled by `semi_fvm_fraction` at interface nodes (`Electron_Newton.py#L186-L193`, `Hole_Newton.py#L149-L155`, `Continuity_Engine.py#L76-L80`).
5. **`v_surf_config` default conflict (`Device_Manager` vs `BoundaryManager`):**
   [`Device_Manager.py#L102`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Device_Manager.py#L102) defaults `v_surf_config=False`, whereas [`Boundary_Manager.py#L82-L84`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Boundaries/Boundary_Manager.py#L82-L84) treats `None`/missing as `True`.
6. **Ohmic low-density underflow & multi-material contact inconsistency:**
   [`Boundary_Manager.py#L44`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Boundaries/Boundary_Manager.py#L44) lacks a `1e-60` floor on `minority` (so cryogenic `ni**2 -> 0` creates zero carrier densities at ohmic contacts); if an ohmic contact overlaps insulator + semiconductor nodes (`L47`, `L54–L56`), oxide nodes get `_metal_potential` while semiconductor nodes overwrite `phi` without `workfunction`.
7. **`schottky_exchange_rates` inaccuracy on 2D box and corner contacts:**
   [`Current_Density_Engine.py#L7-L25`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Current_Density_Engine.py#L7-L25) applies one contact-wide `horizontal` width ratio to all semiconductor nodes in `contact['nodes']` (wrong face/width on 2D box interiors/perpendicular edges, and full `cv_x` on oxide-bordering corners).
8. **`DCSweep` step-limit, validation, cutback, and `z_width_um` issues (`DC_Sweep.py`):**
   - `if idx >= max_steps:` ([`DC_Sweep.py#L63`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/DC_Suite/DC_Sweep.py#L63)) stops before solving the final point `v_stop` whenever `num_steps == max_steps` (because `voltages` has `num_steps + 1` elements).
   - Missing `num_steps < 0` check (`L56`): silently returns `[]` instead of raising `ValueError`.
   - When `idx == 0` fails, `v_prev = voltages[idx - 1] if idx > 0 else 0` (`L110`) repeats `0.0 V` at `v_start == 0.0` or uses `0` instead of `ext_initial_guess` bias; `consecutive_cutbacks = 0` resets on any single converged cutback step (`L122`).
   - Failed sweeps do not roll back `adapter.contacts[contact_name]['voltage']` mutated at `L78`, and `run_sweep` ignores `guess_manager.prepare_initial_state(...)` returning `False` (`L95`).
   - `z_width_um = 1.0` is hardcoded inside `extract_iv_data` (`L417`) instead of being configurable.
   - `run_temperature_sweep` proceeds if `pre_biases` returns a non-empty incomplete sweep (`L217–L222`).
9. **`DeviceState` & `TCADDataAdapter` data-contract gaps:**
   - [`tcad_adapter.py#L37`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/tcad_adapter.py#L37), [`L44-L45`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/tcad_adapter.py#L44-L45), [`L70-L71`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/tcad_adapter.py#L70-L71): `eps_col`, `Dn`, `Dp` remain zeros; `fvm_w1_*`, `fvm_mu_*` are omitted from `get_solver_payload()` (`L300–L344`); debug `print` statements remain at `L70–L71`; `dx` has negative jumps on row breaks before masking (`L96`); and `outer_boundaries` is exported (`L342`) but unused downstream.
   - [`Device_State.py#L41-L47`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Device_State.py#L41-L47) computes spurious `d_ln_nie_x` across row breaks (`i = k * Nx - 1`); `semi_fvm_fraction` (`L62`) is not wrapped with `np.asarray(..., dtype=float)`.
   - [`Current_Density_Engine.py#L28-L54`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/Current_Density_Engine.py#L28-L54): docstring claims 1D nodal arrays of length `N_unk`, whereas implementation returns staggered edge arrays.

---

## 3. Physics, Materials & Mesh Issues / Missing Features (P2)

### Physics Gaps & Inconsistencies
- **Missing physical models & config gaps:**
  - `surface_recombination` flag ([`models_config.py#L18`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/models_config.py#L18)) and `Sn_surface` / `Sp_surface` ([`silicon.py#L30-L31`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/materials/silicon.py#L30-L31)) are completely unimplemented.
  - `use_canali = False` is hardcoded locally in [`mobility.py#L39`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physical_models/mobility.py#L39); also line `57` (`scaled_field ** (beta - 1.0)`) creates a `0.0**(beta - 1.0)` singularity when `beta < 1.0` (Canali at low $T$ or oxide edges with `mu_low == 0`).
  - `calculate_node_Low_Field_mobility` ([`mobility.py#L6-L22`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physical_models/mobility.py#L6-L22)) ignores its `mu0` argument, while disabling `doping_dependent_mobility=False` ([`physics_engine.py#L121-L124`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physics_engine.py#L121-L124)) locks mobility to 300 K `mu0` without lattice temperature dependence.
  - Missing **transverse/normal-field surface mobility** (e.g., Lombardi CVT for MOSFET inversion channels), **carrier–carrier scattering**, **incomplete ionization**, **oxide fixed charge ($Q_f$) / interface traps ($D_{it}$)**, **temperature dependence for lifetimes/Auger/direct recombination**, and **heterojunction band offsets** ($\Delta E_c, \Delta E_v, \Delta\chi$).
  - Mutually exclusive `PhysicsConfig` flags (`Eg_universal` vs `Eg_Passler`, `bgn_KLAASSEN` vs `bgn_SLOOTBOOM`) are not validated in `PhysicsConfig.__post_init__` ([`models_config.py#L37-L41`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/models_config.py#L37-L41)).
- **Silicon-only material hardcoding:**
  - `MaterialDB.PROPS` defines `GERMANIUM` (`SEMICONDUCTOR`), `ALUMINUM`, `COPPER` (`METAL`), `OXIDE`, `SIO2`, `VACUUM`, yet [`physics_engine.py#L87-L104`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physics_engine.py#L87-L104) and [`Property_Assigner.py#L74-L75`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Property_Assigner.py#L74-L75) assign Silicon `Eg, Nc, Nv, Arora, tau, BGN` to every semiconductor, and non-contact `METAL` regions are solved as dielectrics (`eps = EPSILON_0`).
- **Low-temperature SRH clamp & bandgap/SimState validation:**
  - SRH uses `1e-20` denominator floor (`np.maximum(denom, 1e-20)` in Gummel vs `+ 1e-20` in Newton, [`recombination.py#L25, L60`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physical_models/recombination.py#L25)), which exceeds true $\tau(n + n_1)$ at cryogenic temperatures (`~77 K`), distorting $R_{\text{SRH}}$ and derivatives.
  - `SimState.update_temperature` ([`constants.py#L14-L21`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/constants.py#L14-L21)) does not validate `new_temp > 0` or finiteness (`passler` produces complex/`NaN` at negative `T`, `bandgap_narrowing` divides by `T`, and `constants.py#L11` mislabels `VT` comment as `eV`). Also `get_schottky_surface_velocities` ([`physics_engine.py#L82-L83`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physics_engine.py#L82-L83)) scales as $T^2$ when `DOS_temperature_dependence=False`.

### Mesh & Geometry Bugs
- **Order-dependent `boundary_code` in `generate_edges` ([`mesh_gen.py#L258-L305`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/mesh_gen.py#L258-L305)):** Contacts lying along material borders (`VACUUM`/`SILICON` or `OXIDE`/`SILICON`) receive `7` or `2` depending solely on which element is traversed first; 2D box contact interior edges are falsely marked `is_interface=True`. Same-category borders (`OXIDE`/`SIO2`) get `boundary_code = 0`.
- **Outer-boundary interfaces omitted from `interface_edges`/`interface_nodes` ([`Property_Assigner.py#L20-L32`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Property_Assigner.py#L20-L32)):** `if edge.is_outer_boundary: ... else: if edge.is_interface:` excludes contact/material edges on outer boundaries and diagonal corner/doping interfaces from `mesh.interface_edges` / `mesh.interface_nodes`; `sub_cv` is not `.clear()`ed on repeat runs (`L60`).
- **Grid & Gaussian generation hazards:**
  - [`Grid_Manager.py#L50-L84`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Grid_Manager.py#L50-L84): `_calculate_erfc_segment` marches outward from `center` assuming `start <= center <= end`; if `center` is outside `[start, end]`, points fall outside the segment and an endpoint is dropped. `_calculate_segment` (`L8–L48`) lacks validation for `h1 <= 0`, `ratio <= 0`, `ratio ~ 1.0`, `NaN`.
  - [`Device_Manager.py#L20-L21`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Device_Manager.py#L20-L21), [`L85-L86`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Device_Manager.py#L85-L86), [`L129-L130`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Device_Manager.py#L129-L130): `round(..., 6)` re-rounds all existing `erfc` lines; [`mesh_gen.py#L179-L180`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/mesh_gen.py#L179-L180), [`L230-L232`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/mesh_gen.py#L230-L232) truncate fine `cv_dx`/`area` to `0.0`.
  - [`Device_Manager.py#L100-L139`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Device_Manager.py#L100-L139): Duplicate contact names break `set_contact_voltage` (`break` after first segment) and discard secondary segment metadata in `TCADDataAdapter`; fixed `tolerance=1e-5` merges sub-nm adjacent contacts; `abs(conc)` silently turns negative doping positive; `junc` background lookup at `L60–L66` samples only one midpoint and fails if substrate doping is added afterward.
  - [`mesh_helper.py#L125-L133`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/mesh_helper.py#L125-L133): When `junc` lies inside `[box_min, box_max]`, `dist = junc` yields `0.0` (at `junc=0`) or **negative `char_length`** (when `junc < 0`), collapsing the Gaussian tail into a step in `get_doping_at` instead of raising `ValueError`.
- **Verification printout bug:** [`Verifying_results.py#L14-L24`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Verifying_results.py#L14-L24) skips all non-interface nodes due to indentation under a commented-out `# else:` and prints un-averaged dicts on `node.epsilon`/`edge.edge_epsilon`.

---

## 4. Plotting, Examples, Regression & Test Suite Issues (P3)

### 4.1 Broken Unit Test Suite (Directly Executed)
Running `unittest discover -s test -p "test_*.py"` from `Damanhoor/` ran **14 tests** and failed with **1 failure and 9 errors**:
- **[`test/test_schottky.py`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/test/test_schottky.py) (9 Errors across 7 test methods):** Line `30` calls `mesh.add_contact(..., barrier_height=0.7)`, raising `TypeError` because `PhysicsManager.add_contact` now takes `workfunction` (`test_surface_velocity_validation` also hits `UnboundLocalError` at `L157`), and lines `100–107` assert old `apply_bias` oxide/invalid repair removed in commit `0f1393b`.
- **[`test/test_dc_sweep_initial_guess_only.py#L98-L99`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/test/test_dc_sweep_initial_guess_only.py#L98-L99) (1 Failure):** Expects `ValueError` for `num_steps=-1`, which `DCSweep.run_sweep` never checks (`AssertionError: ValueError not raised`).
- **Discovery & legacy tests:** `test/` lacks `__init__.py`; stale/incompatible files `test/test`, `test/test.py`, and `test/pn_test.py` remain; **zero unit tests** exist for `Mesh/`, `InterfaceHandler`, `PhysicsEngine`, `Extrapolators`, `Gummel`, `Newton`, `MultiSweep`, `PostProcessor`, or `Plot/`.

### 4.2 Plotting & Persistence Defects
- **[`Plotting.py#L86-L110`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Plotting.py#L86-L110) (`Visualizer` mixin on `DeviceMesher`):** `plot_elements()` reads old contact keys (`c['location']`, `c['min_pos']`, `c['max_pos']`) -> `KeyError: 'location'` whenever contacts exist, and raises `UnboundLocalError` on `dev_width` when no contacts exist. `el.epsilon < 4e-14` (`L59`) never matches CGS permittivities (`EPSILON_0 = 8.854e-14`), legend (`L164`) says `'lightgrey'` while oxide paints `'green'`, and `plot_potential()` (`L205–L208`) labels `Y = center_y_val` while plotting `phi_2d[0, :]`.
- **[`Plot/element_plot.py#L87-L106`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Plot/element_plot.py#L87-L106):** Uses `thick_x = dev_width * 5` and `thick_y = dev_depth * 5` (500% of device size), and `w < 1e-6` skips line contacts created with default `tolerance=1e-5` (`w = 2e-5`). Same `'green'`/`'lightgrey'` and `el.epsilon < 4e-14` mismatch, and lacks `plt.show()`.
- **[`Plot/main_plot.py#L16-L24`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Plot/main_plot.py#L16-L24):** Missing `Plot/__init__.py` + non-package sibling imports (`ModuleNotFoundError: No module named 'save_data'` when imported as `Plot.main_plot`), hardcoded file path (`L37–L40`), and reads `'final_current_data'` never saved by `save_simulation`.
- **[`Plot/carriers_1D.py#L73-L74`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Plot/carriers_1D.py#L73-L74):** `+ 0` no-op triggers `log(0)` warnings; also fails alongside [`Plot/currents_1D.py#L68-L79`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Plot/currents_1D.py#L68-L79) and [`Plot/currents_3D.py#L78-L88`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Plot/currents_3D.py#L78-L88) on 1D (`Nx=1` / `Ny=1`) meshes.
- **[`Plot/energy_bands.py#L72-L89`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Plot/energy_bands.py#L72-L89):** Hardcodes `Eg = 1.08` eV, `VT = 0.0259` V, and masks insulators by `nie_slice > 1e-10` (which masks out Silicon itself at ~77 K).
- **[`Plot/iv_curve.py#L21-L37`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Plot/iv_curve.py#L21-L37):** No zero filtering before `semilogy`, and labels Y-axis `[A/cm]` instead of `[A/um]`.
- **[`Plot/save_data.py#L17-L18`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Plot/save_data.py#L17-L18):** Does not call `os.makedirs(parent, exist_ok=True)`, failing scripts writing to missing subdirectories.

### 4.3 Broken Scripts, Comparison Utilities & Regression Gaps
- **[`Examples/MOSFET.py#L460-L461`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Examples/MOSFET.py#L460-L461):** Fails Python compilation with `SyntaxError: keyword argument repeated: max_cutback` (`max_cutback = 8` twice).
- **[`Examples/DOUBLE_GATE.py#L79`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Examples/DOUBLE_GATE.py#L79), [`L111-L112`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Examples/DOUBLE_GATE.py#L111-L112):** Passes `h_max=0.00` to `_calculate_erfc_segment` and registers `"Gate_Bot"` twice instead of `"Gate_Top"` + `"Gate_Bot"`.
- **[`main_run_instructions.py#L5`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/main_run_instructions.py#L5):** Imports nonexistent `DC_SWEEP.DC_Sweep` (`ModuleNotFoundError`), omits required `contact_name` in `extract_iv_data` (`L189`), and calls `add_contact("Anode", ...)` twice (`L114–L123`).
- **`Compare_iv_curves*.py` ([`Compare_iv_curves.py#L135-L185`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Compare_iv_curves.py#L135-L185), [`Compare_iv_curves_IDVG_IDVD.py#L112-L181`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Compare_iv_curves_IDVG_IDVD.py#L112-L181), [`Compare_iv_curves_IDVG_IDVD_VBS_fixed.py#L26-L45`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Compare_iv_curves_IDVG_IDVD_VBS_fixed.py#L26-L45)):** Older variants have `TclError` (`root.destroy()` before `splitlist`), missing parser branches that plot voltages on Y instead of currents, and linear `log10` axes; even the newest `_VBS_fixed.py` hardcodes `TONYPLOT_VOLTAGE_INDEX = 4` / `CURRENT = 6` and omits `"anode voltage"`/`"anode current"`/`"gate current"` aliases.
- **Regression Suite ([`run_regression.py#L228-L350`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Regression_Testing/run_regression.py#L228-L350), [`benchmark_utils.py#L175`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Regression_Testing/benchmark_utils.py#L175), [`MOS_CAP.py`](file:///D:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Regression_Testing/Test_Cases/MOS_CAP.py)):**
  - `compare_with_baseline` still returns `status = "PASS"` when baseline SHA-256 differs from `manifest.json` (appending only a warning).
  - `MOS_CAP` regression checks only steady-state DC gate current (`0.0 A` everywhere), offering zero sensitivity to potential, charge, or inversion regressions.
  - `ramp_contact_states` resets `v_last = 0.0` even when `initial_state` is supplied; `save_test_outputs` checks `calculate_currents` without inspecting non-finiteness.
  - No regression cases cover Schottky contacts, Gaussian doping, Double-Gate MOSFET, NPN BJT, BGN (`Klaassen`/`Slootboom`), or `GUMMEL_NEWTON`.
  - Minor repo hygiene: tracked 0-byte file `Regression_Testing/Silvaco_Scripts/-as`, hardcoded local path in `Silvaco_Scripts/README.md`, no `pyproject.toml` / `requirements.txt`, and orphaned `__pycache__/*.pyc` artifacts from removed modules.

---

## Recommended Fix Priority

1. **Immediate (Correctness & Passing Unit Suite):**
   - Fix `InterfaceHandler` (`eff_tau_n/p` weighting & `semi_fvm_fraction = 0.0` in non-semiconductors).
   - Fix `Extrapolators.first_order_predictor` (`history[-2], history[-1]`) and strictly zero `n, p` on `oxide_idx` across `DeviceState`, `Extrapolators`, `BoundaryManager.apply_bias`, and `NewtonOrchestrator`.
   - Fix `dBernoulli` overflow (`xl > ~350/700`), `NewtonOrchestrator` unconditional step damping, and `DCSweep.run_sweep` `num_steps < 0` + `idx >= max_steps` bugs.
   - Sync `test/test_schottky.py` with `workfunction` and fix `BoundaryManager._get_semiconductor_reference` (`physics_engine=None` fallback) and `v_surf_config` default consistency so all unit tests pass.
2. **Short-Term (Engineering & Usability):**
   - Fix `Plotting.py` (`plot_elements`, `plot_potential`), `Plot/element_plot.py`, `Plot/energy_bands.py`, `Plot/save_data.py`, `Examples/MOSFET.py`, and `Examples/DOUBLE_GATE.py`.
   - Complete or deprecate `DC_Orchestrator.py` (`MultiSweep`) and make `z_width_um` configurable in `DCSweep`.
   - Harden `Regression_Testing` (`MOS_CAP` potential/charge metrics, strict SHA-256 failure on baseline tampering).
3. **Medium-Term (TCAD Capability & Parity):**
   - Enable `direct_recombination` in Newton, support `auger_recombination` in Gummel (or reject uniformly with `direct`), implement `surface_recombination`, expose `Canali` config, add transverse-field MOSFET mobility (Lombardi CVT), and add multi-material parameters beyond Silicon (`Ge`, oxide charges $Q_f$/$D_{it}$).
