# Triangular finite-volume device simulator

The numerical definitions, verified fixes, cross-simulator comparisons and test commands are in the [simulator audit](SIMULATOR_AUDIT.md).

Use Python 3.10 or newer with NumPy, SciPy and Matplotlib 3.7 or newer. The optional adaptive mesher uses the `triangle` package. Run these commands from this directory.

```powershell
python Meshing_FVM/main.py pn
python Meshing_FVM/main.py moscap --no-show --output-dir output
python Examples/PN.py --structured --no-show
python Examples/MOSFET.py --no-show --output-dir output/mosfet --log-file output/mosfet/run.log
python -m unittest discover -s Tests -v
```

The small PN and MOSCAP examples use coordinate grids in this checkout because the optional irregular example is disabled. Tagged unstructured meshes still use the same FVM solver. `--structured` explicitly selects the coordinate grid, and `--mesh-scale` changes example grid spacing. `--stop-voltage` and `--steps` control the measurement sweep. The console shows live iteration tables by default. The `psi`, `n` and `p` columns show updates and equation residuals. An asterisk marks a satisfied tolerance. Use `--quiet` for the bias-point summary or `--log-file` to keep a copy of the console.

| Device argument for `Meshing_FVM/main.py` | Default reference run |
| --- | --- |
| `pn-reference` | Sweep the abrupt 10 µm PN diode to −20 V with SRH and bandgap narrowing. |
| `moscap-reference` | Sweep the 100 nm oxide MOS capacitor to 3 V. Plot gate charge versus voltage. |
| `npn` | Sweep the collector to 3 V with the base floating. |
| `mosfet` | Set the drain and sweep the gate using the settings in `Examples/MOSFET.py`. |
| `mosfet-output` | Set the gate to 2.5 V and sweep the drain to 2 V on the thin-oxide device. |

## MOSFET example

The MOSFET uses the team's default geometry, uniform implants and graded coordinate lines. Edit the voltage and step defaults in `run_mosfet()` in `Examples/MOSFET.py`, or supply them on the command line. The standard example ramps the drain first and holds it fixed during the gate sweep. The `mosfet-output` example in `Examples/Mosfet_test.py` ramps the gate first and measures the drain sweep. The console prints the voltage and step settings for both stages before solving.

```powershell
python Examples/MOSFET.py --mesh-scale 4 --drain-voltage 0.05 --drain-steps 2 --stop-voltage 0.8 --steps 8 --no-show
```

The coarser, low-bias command is for a quick regression. The default mesh has 6,831 nodes and 13,328 triangles. Use `--setup-voltage` and `--setup-steps` for the first ramp, and `--stop-voltage` and `--steps` for the measurement sweep. `--drain-voltage` and `--drain-steps` control the drain in either MOSFET example. Both MOSFET launchers accept `--channel-length` in µm and `--bulk-voltage` in V. The step count divides the voltage span into intervals. A sweep from 0 V to 0 V has one bias point.

The double-gate example keeps its two gate voltages independent. It ramps the drain, brings each gate to its starting voltage, then measures each gate in turn. The replay archive records the final bottom-gate sweep.

```powershell
python Examples/MOSFET.py --double-gate --mesh-scale 4 --drain-voltage 0.01 --gate-start -0.02 --gate-stop 0.04 --drain-steps 2 --setup-steps 2 --gate-steps 2 --output-dir output/double_gate
```

## Plots and saved runs

The default plot layout opens separate mesh, doping, potential, carrier, energy-band, current-density and I–V figures. MOSFET cuts include the channel and source positions from the reference workflow. A MOS capacitor also gets a gate Q–V figure. An output directory keeps the plots, a detailed `*_sweep.csv`, a two-column `*_iv.csv` and an NPZ archive. The archive stores triangle and contact tags, doping profiles, physics settings, biases, residuals and nodal solutions. Use `--plot-layout summary` for the compact figures.

The console, I–V plots and two-column export default to A/µm, numerically equal to total current for a device 1 µm deep. The detailed CSV, archive and solver retain A/cm of depth. Multiply A/cm by 10⁻⁴ to get A/µm. Use `--current-units A/cm` to display the per-centimetre values. Spatial current density is in A/cm² and terminal charge is in C/cm of depth.

Each example run saves its converged states to `output/latest_run.npz`, including runs with `--no-show`. Run `python Plot/main_plot.py` to open the latest run. The console prints the contact voltages of the plotted state. Edit the shared MOSFET cutlines in `Plot/cuts.py`, or use the plot control panel and command-line overrides for a replay. Set `DATA_FILE` or pass an archive path to reopen a specific saved run.

```powershell
python Plot/main_plot.py output/mosfet/mosfet_gate_states.npz --bias-index -1 --x 2.5 --x 0.5
python Compare_iv_curves.py output/mosfet/mosfet_iv.csv team_transfer.csv --contact DRAIN --sweep-contact GATE --log
```

Passing an archive path uses its saved cutlines. The command-line flags override the selected cuts for that run. Historical archives made with impact ionization can display the saved fields and terminal curves. Reconstructing their band and current-density plots requires a supported physics configuration. The comparison script reads the detailed FVM CSV, labeled two-column exports, the team's two-column CSV, and TonyPlot files with electrode triplets. Choose `--sweep-contact GATE` to use gate voltage in a detailed FVM or TonyPlot file. For a two-column file, the same option checks the labeled voltage axis. Use `--electrode-order` if the raw file lists terminals in a different order. The reference unit defaults to A/µm for files without a unit label. For the current Damanhoor extractor, use `--reference-units A --reference-depth-um 14`. Combined FDM tables accept fixed-column filters such as `--select "Gate Voltage=2"` and `--select "Channel Length=0.7"`.

## Input and numerical conventions

`DeviceMesher.load_triangular_mesh(points, triangles, region_ids, contact_edges, node_ids=...)` accepts `(x, y)` coordinates in µm, three node IDs per triangle, one region ID per triangle, and named lists of contact edge pairs. Register materials and contact types before loading. By default, the IDs in triangles and contact edges are point-row indices. The optional `node_ids` array lets you pass external integer IDs in any order.

```python
from Meshing_FVM.Device_Mesher import DeviceMesher

mesher = DeviceMesher()
mesher.add_device_region("BODY", "SILICON", region_id=10)
mesher.add_doping_region("N", 1e16, region_id=10)
mesher.add_contact("BULK", contact_type="OHMIC")
mesher.load_triangular_mesh(
    points=[(0.0, 0.0), (1.0, 0.0), (0.4, 0.8)],
    triangles=[(101, 305, 212)],
    region_ids=[10],
    contact_edges={"BULK": [(101, 305)]},
    node_ids=[101, 305, 212],
)
```

The mesh must be conforming, with explicit region tags on triangles and fitted edges for contacts and material interfaces. Uniform doping can follow the material tags. Uniform coordinate boxes use a centroid rule, so align abrupt box boundaries with triangle edges. A Gaussian implant uses a rectangular or line-shaped peak window and a decay length in each direction. Supply `char` directly or use `junc` and `bulk_conc` to set the depth where the implant equals the background. Three points inside each semiconductor triangle estimate its mean concentration. The signed portions of its dual area distribute that mean to the nodes and preserve the estimated element dose. A mesh that produces a negative integrated donor or acceptor dose needs local refinement.

The current two-point scheme requires valid circumcentric volumes and nonnegative assembled transmissibilities. Negative individual dual contributions from obtuse triangles can cancel across an edge. A remaining negative transmissibility calls for improving the local triangulation.

The solver uses centimetre units after geometry conversion. Poisson includes the permittivity of every material around an edge. Mobile charge, carrier transport and bulk recombination use the semiconductor portion. Ideal ohmic silicon contacts fix potential and both carrier densities. An ideal dielectric gate fixes electrostatic potential at applied voltage plus its optional `potential_offset` and carries zero DC carrier current. A Schottky contact on silicon uses a work-function barrier in Poisson and a thermionic carrier flux through the tagged contact edge lengths. Specify a metal work function or an explicit local `barrier_height` in eV. With neither, silicon Schottky contacts use 0.7 eV. Optional `v_surf_n` and `v_surf_p` set the thermionic exchange velocities in cm/s. A dielectric gate accepts either a work function or its voltage offset. The contact definitions accept tagged edges, two segment endpoints, four axis-aligned bounds, or an outer grid side. [COMSOL metal contact model](https://doc.comsol.com/6.3/doc/com.comsol.help.semicond/semicond_ug_semiconductor.6.63.html)

`PhysicsConfig` supports a simulation temperature, Varshni or Pässler bandgap, temperature-dependent density of states, Klaassen or Slotboom bandgap narrowing, fixed diffusivity overrides, Arora mobility and field-dependent velocity saturation. The recombination flags cover SRH with constant or impurity-dependent lifetimes, direct recombination, Auger, and surface SRH with electron and hole exchange velocities. Bulk terms multiply semiconductor control-volume area. Surface SRH multiplies exposed or dielectric-adjacent silicon edge length. Narrowing uses total impurity and shifts the two band edges symmetrically in equilibrium, transport, contacts and the energy-band plot. The carrier equations currently use Boltzmann silicon. Enable `linear_impact_ionization` for the reference Cartesian Chynoweth pair source. The PN reference and both MOSFET launchers also accept `--impact-ionization`. [Silvaco ATLAS User's Manual](https://ridl.cfd.rit.edu/products/manuals/Silvaco/atlas_users.pdf)

`DCSweep` supports Gummel, coupled Newton and `GUMMEL_NEWTON`. The hybrid takes up to four Gummel predictor iterations and passes the trial state to Newton. Newton offers `LINEAR`, `LOGARITHMIC`, `QUASI_FERMI` and `SLOTBOOM` variables. Both solvers use the same integrated Scharfetter–Gummel fluxes and recombination models. When all carrier reservoirs share a voltage, the carrier quasi-Fermi levels are constant and Poisson can determine the biased electrostatic solution directly. This covers an insulated gate sweep through inversion. The DC workflow also supports cutbacks, first- and second-order guesses, continuation from a previous converged bias, and curve families through `MultiSweep`.

## Adaptive refinement

Adaptive refinement is disabled in this checkout. When enabled, `AdaptiveMesh` can refine an existing tagged mesh using per-triangle area targets or mark triangles with strong changes in potential or log carrier density. It preserves fitted material, abrupt implant and contact segments. The refined mesh goes through the regular circumcentric and transmissibility checks. The transferred fields are a starting guess for a fresh solve at the same contact biases. Conforming Delaunay refinement is provided by [Triangle](https://www.cs.cmu.edu/~quake/triangle.refine.html).

```python
from DC_Suite.DC_Sweep import DCSweep
from Examples.PN import run_biased_pn_junction
from Meshing_FVM.Adaptive_Mesh import AdaptiveMesh
from Physics.physics_engine import PhysicsEngine

mesh, points = run_biased_pn_junction(v_stop=0.05, num_steps=2)
state = points[-1]["state_data"]
refined_mesh, guess = AdaptiveMesh().refine_from_state(state)
sweeper = DCSweep(refined_mesh, PhysicsEngine(state.physics_config), "NEWTON")
refined_points = sweeper.run_sweep("ANODE", 0.05, 0.05, 0, initial_state=guess, solve_initial=True)
```

## MOSFET comparison

The 61-point transfer sweep was checked at a 0.4 V drain bias against a fresh run of the team's deck and the matching ATLAS export. The current values below are in A/µm.

| Gate voltage | Triangular FVM | Team run | ATLAS export |
| --- | ---: | ---: | ---: |
| 0.20 V | 1.3820e-12 | 1.1454e-14 | 1.3690e-12 |
| 0.40 V | 6.2361e-10 | 6.3056e-10 | 6.1862e-10 |
| 1.00 V | 2.5857e-6 | 2.5895e-6 | 2.5846e-6 |
| 2.00 V | 1.4012e-5 | 1.4009e-5 | 1.4013e-5 |
| 4.00 V | 3.8052e-5 | 3.8028e-5 | 3.8033e-5 |

At 4 V the current differs by 0.064% from the team run and 0.049% from ATLAS. At the common gate voltages from 0.4 V upward, the largest differences are 1.68% against the team run and 0.81% against ATLAS. The final silicon potential differs from the team field by 3.22 mV RMS.

In the historical comparison above, the team's Gummel loop could break before assigning its converged `phi`, `n` and `p` arrays. Moving that assignment before the break in a temporary verification copy changes the 0.2 V result to 1.3890e-12 A/µm and removes the low-voltage current plateau. The FVM solver commits the converged state when its residual checks pass.

The historical team comparison used drain voltage from TonyPlot rows. For a gate sweep this can put the correct drain current against a constant drain voltage. The FVM comparator selects the voltage and current electrodes independently. The current team plot replay computes current density from the final state when the archive omits it. The FVM archive contains the fields and model settings needed to reconstruct those figures.

## MOSFET and Newton migration

| File | Change |
| --- | --- |
| `Meshing_FVM/Device_Manager.py`, `Mesh_Helper.py`, `Grid_Manager.py` | Added Gaussian profile inputs, semiconductor-only element quadrature, and fitted peak-window coordinates. |
| `Meshing_FVM/Device_Mesher.py` | Clarified the grid-build, tagged-input and mesh-validation stages in comments and spacing. |
| `Physics/physics_engine.py`, `physical_models/mobility.py`, `physical_models/recombination.py` | Added mobility and recombination derivatives with explicit units. |
| `Solver_FVM/Device_State.py` | Expanded comments around shared mesh data and independent bias snapshots. |
| `Solver_FVM/Mathematical_functions/Bernoulli.py` | Added the stable SG derivative. |
| `Solver_FVM/Engines/Transport_Assembly.py`, `Gummel/Continuity_Engine.py`, `Gummel/Gummel_Orchestrator.py` | Shared the SG edge inputs with Newton and added the Gummel predictor handoff. |
| `DC_Suite/DC_Sweep.py` | Added solver selection and continuation from a previous sweep's bias vector and solution. |
| `Examples/PN.py`, `Examples/MOSCAP.py`, `Examples/layered_mesh.py` | Expanded the comments and spacing around the example setup. |
| `Meshing_FVM/main.py`, `Plot/device_plot.py`, `Plot/save_data.py` | Added the MOSFET entry point, channel cuts, transfer curve and two-stage export. |

New modules in that migration included `Examples/MOSFET.py`, the solver director, the three Newton engine modules and the Gaussian profile evaluator. The team deck's active bias sequence and device definition are the basis for this FVM example.

## Changes to the existing FVM files

| File | Change |
| --- | --- |
| `Meshing_FVM/Device_Manager.py` | Added region-tag doping, coordinate and tagged contacts, and ideal gate potential offsets. Kept the side-contact input. |
| `Meshing_FVM/Device_Mesher.py` | Added the grid and imported triangle entry points and a shared geometry and tag pipeline. |
| `Meshing_FVM/Grid_Manager.py` | Added ratio and erfc grid grading, exact feature coordinates, and support for tagged doping in the grid builder. |
| `Meshing_FVM/Mesh_Helper.py` | Integrated uniform doping from tags and stored triangle donor and acceptor concentrations for material models. |
| `Meshing_FVM/Property_Assigner.py` | Mapped both edge tags and coordinate segments to contact edges and nodes. |
| `Meshing_FVM/mesh_gen.py` | Used local-coordinate geometry and signed cotangent edge lengths, checked adjacent triangle sides, and removed the unused triangulation-library import. |
| `Meshing_FVM/main.py` | Replaced the commented experiments with the PN and MOSCAP launcher. |
| `Meshing_FVM/example_poisson.py` | Updated imports so the existing analytic demo continues to run. |
| `Solver_FVM/Device_State.py` | Added semiconductor control-volume data in cm units and solution snapshots for continuation. |
| `Solver_FVM/Boundary_Conditions.py` | Kept the existing function as an entry point to the new boundary manager. |
| `Solver_FVM/Poisson_Assembly.py` | Shared nodal charge data with the state and checked the material-weighted Poisson stencil. |
| `Solver_FVM/Thermal_Equilibrium.py` | Shared the same Poisson charge derivative and kept gate potentials separate from carrier constraints. |
| `Solver_FVM/Engines/Transport_Assembly.py` | Integrated triangle-specific diffusivities on semiconductor face portions and checked the SG stencil. |
| `Solver_FVM/Engines/Gummel/Continuity_Engine.py` | Added integrated recombination, scaled residual checks, and contact-crossing current from the same SG edge weights. |
| `Solver_FVM/Engines/Gummel/Gummel_Orchestrator.py` | Updated field-dependent transport and committed solutions after the Poisson and carrier checks pass. |
| `Solver_FVM/Engines/Gummel/Poisson_Engine.py` | Shared physical constants and exposed terminal charges from the unmodified Poisson balances. |

## Workflow and verification changes

| Files | Changes |
| --- | --- |
| `Meshing_FVM/Device_Manager.py`, `Device_Mesher.py`, `Grid_Manager.py`, `Mesh_Helper.py`, `Material_DB.py` | Added coordinate contact bounds, consolidated grid-line insertion, and clarified the mesh and doping stages. |
| `Meshing_FVM/Adaptive_Mesh.py` | Added optional refinement and positive carrier interpolation on tagged triangles. |
| `Meshing_FVM/example_poisson.py`, `test_poisson.py` | Routed the analytic example through the active mesh pipeline and removed the commented scratch test file. Executable regressions are in `Tests`. |
| `Physics/models_config.py`, `physics_engine.py`, `constants.py`, `materials/silicon.py`, `physical_models` | Wired temperature and bandgap models, narrowing, SRH, direct, Auger, surface loss, vectorized mobility, and shared units. |
| `Solver_FVM/Device_State.py`, `Boundaries/Boundary_Manager.py`, `Boundary_Conditions.py`, `Poisson_Assembly.py`, `Thermal_Equilibrium.py` | Integrated Schottky reservoirs and boundary exchange, surface lengths, band shifts and common-reservoir Poisson solving. |
| `Solver_FVM/Engines`, `Mathematical_functions/Bernoulli.py`, `Solver_Log.py` | Added live convergence tables, signed dual-face caching, stable near-cancellation transport flux evaluation, and four Newton variable choices. |
| `Solver_FVM/Current_Density_Engine.py`, `Post_Processor.py` | Added triangular current-vector reconstruction and spatial sampling. |
| `DC_Suite/DC_Sweep.py`, `DC_Orchestrator.py`, `Solver_FVM/Initial_Guess/Guess_Manager.py` | Added sweep controls, bounded retries, explicit re-solving after interpolation, and independent bias families. |
| `Meshing_FVM/main.py`, `Examples/PN.py`, `MOSCAP.py`, `MOSFET.py`, `NPN.py`, `Mosfet_test.py` | Added the team reference run cases, fixed-terminal ramps and consistent defaults for console, plots and export. |
| `Plot`, `Compare_iv_curves.py` | Added the individual plot views, archive replay, unit-aware two-column export, measurement cuts and raw reference comparison. |
| `Tests/test_mosfet_newton.py`, `Tests/test_reference_workflow.py` | Checked Newton transformations, recombination derivatives, Schottky contacts, archive replay, family sweeps, TonyPlot import and adaptive refinement. |
