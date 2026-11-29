# Thesis Outline & Organization — Damanhoor_TCAD

> **Suggested Title:** *Design and Implementation of a Modular 2D Finite-Volume TCAD Semiconductor Device Simulator in Python*

---

## Chapter 1: Introduction — What We Are Building and Why
- **1.1 Background & Motivation**
  - Role of Technology Computer-Aided Design (TCAD) in modern microelectronics (MOSFETs, PN junctions, MOS capacitors, BJTs).
  - Why build an open, modular Python TCAD simulator? (Commercial tools like Silvaco ATLAS and Synopsys Sentaurus are black-box; educational/research transparency, rapid prototyping of physical models and numerical schemes).
- **1.2 Problem Statement**
  - Challenges in 2D semiconductor simulation: steep exponential nonlinearities, multi-scale geometries (nm gate oxides vs. $\mu\text{m}$ substrates), abrupt material/doping interfaces, and numerical convergence.
- **1.3 Project Objectives & Scope**
  - 2D steady-state DC Drift-Diffusion simulator in standard TCAD centimeter units.
  - Non-uniform meshing (`ratio` and `erfc` grading), multi-material & multi-profile doping (`UNIFORM`, `GAUSSIAN`), calibrated Silicon physical models, and validation against commercial TCAD benchmarks.
- **1.4 Thesis Organization** (Road map of chapters).

---

## Chapter 2: Semiconductor Device Physics & Governing Equations
- **2.1 The Drift-Diffusion Framework**
  - Poisson's equation: $\nabla \cdot (\epsilon \nabla \phi) = -\rho$.
  - Electron & hole continuity equations: $\nabla \cdot \mathbf{J}_n = q(R - G)$, $\nabla \cdot \mathbf{J}_p = -q(R - G)$.
  - Current density equations (Drift + Diffusion) and Einstein relation ($D = \mu V_T$).
- **2.2 Carrier Statistics & Bandgap Physics**
  - Boltzmann vs. Fermi-Dirac statistics; effective intrinsic carrier concentration $n_{ie}$.
  - Temperature dependence of $E_g(T)$ (Universal/Varshni and Pässler) and $N_c(T), N_v(T)$.
  - Heavy-doping Bandgap Narrowing (BGN): Klaassen and Slotboom models.
- **2.3 Carrier Transport (Mobility Models)**
  - Low-field doping- and temperature-dependent mobility (Arora model).
  - High-field velocity saturation (Caughey-Thomas model).
- **2.4 Recombination & Generation Mechanisms**
  - Concentration-dependent lifetimes ($\tau_n, \tau_p$), Shockley-Read-Hall (SRH), Direct (Radiative), and Auger recombination.
  - Impact Ionization (Chynoweth model).

---

## Chapter 3: Numerical Discretization & Evolution (FDM to FVM)
- **3.1 Phase 1: Initial Finite Difference (FDM) Prototype & Simple Averaging**
  - How the first prototype was structured (`add_node_physical_properties` legacy approach).
  - Simple arithmetic averaging of $\epsilon$ across edges and doping across nodes.
- **3.2 Why Simple Averaging Failed (Root-Cause Analysis)**
  - Loss of flux/charge conservation on non-uniform (graded) meshes.
  - Nonlinear bias (Jensen's inequality) when evaluating $n_{ie}(N)$ and $\tau(N)$ on pre-averaged doping.
  - Incorrect interface physics at `Oxide`–`Silicon` boundaries.
- **3.3 Phase 2: Transition to Finite Volume Method (Box Integration) & Sub-Control Volumes**
  - Control volume formulation around each node (`cv_dx`, `cv_dy`) and quadrant `sub_cv` decomposition.
  - Element-first physics evaluation followed by area/width-weighted control-volume integration (`PropertyAssigner` + `InterfaceHandler`).
  - Scharfetter-Gummel discretization along edges for current continuity.

---

## Chapter 4: Software Architecture & Design Decisions
- **4.1 Architectural Philosophy & Separation of Concerns**
  - Why we separated `Mesh`, `Physics`, `solver`, `DC_Suite`, and `Plot` into independent packages.
- **4.2 Facade & Mixin Design (`DeviceMesher`)**
  - Combining `GridManager`, `PhysicsManager`, `MeshGenerator`, and `Visualizer` for a clean user API.
- **4.3 Configuration-Driven Physics (`PhysicsConfig` + `PhysicsEngine` + `SimState`)**
  - Decoupling model selection flags from mathematical implementations and supporting global temperature sweeps.
- **4.4 The Solver Bridge (`TCADDataAdapter`)**
  - Why an adapter layer translates OOP mesh entities (`Node`, `Element`, `Edge`) into vectorized 1D/staggered NumPy arrays (`N_unk = Nx * Ny`) and handles unit scaling ($\mu\text{m} \to \text{cm}$).
- **4.5 End-to-End Execution Pipeline** (Sequence diagram from user script to post-processing).

---

## Chapter 5: Mesh Generation & Interface Handling
- **5.1 Non-Uniform Grid Generation (`GridManager`)**
  - Geometric ratio grading (`_calculate_segment`) and `erfc`-based local refinement (`_calculate_erfc_segment`) around junctions and $\text{SiO}_2/\text{Si}$ interfaces.
- **5.2 Region, Doping & Contact Modeling (`PhysicsManager` & `mesh_helper`)**
  - Bounding-box region assignment, `MaterialDB`, `BOUNDARY_CODES`, additive `UNIFORM` and `GAUSSIAN` doping profiles (`calculate_gaussian_params`), and ohmic contacts.
- **5.3 Topological Entities (`Node`, `Element`, `Edge`)**
  - Quad4 element assembly, centroid evaluation, edge orientation, and outer Neumann vs. inner interface detection.
- **5.4 Element-First Assignment & Control-Volume Weighting (`PropertyAssigner` & `InterfaceHandler`)**
  - Quadrant `sub_cv` for nodes and half-width `sub_cv` for edges; handling dielectric vs. semiconductor interfaces.

---

## Chapter 6: Physical Models Implementation & State-Dependent Coupling
- **6.1 Material Database (`silicon.py`) & Calibrated Constants**
- **6.2 Static (Doping/Temperature) vs. Dynamic (Field/Carrier) Models**
  - Pre-solver evaluation in `PropertyAssigner` vs. in-loop updates in `StateDependentModels`.
- **6.3 Model-by-Model Implementation Details**
  - Bandgap & BGN, Arora & Caughey-Thomas mobility, SRH/Direct/Auger recombination, and Chynoweth impact ionization.

---

## Chapter 7: Solver Integration, Verification & Benchmarking
- **7.1 Mesh & Payload Verification (`Verifying_results.py`)**
- **7.2 DC Sweep & Nonlinear Solver Overview (`DCSweep`, Gummel / Newton, Cutback & Extrapolation)**
- **7.3 Validation Against Commercial TCAD (Silvaco ATLAS & Sentaurus)**
  - Test cases: PN Junction, MOS Capacitor, NPN BJT, and 2D NMOSFET ($I_D\text{–}V_{GS}$, $I_D\text{–}V_{DS}$ with/without field mobility, BGN, Arora).
  - Quantitative error analysis (comparing Phase 1 simple averaging vs. Phase 2 FVM `sub_cv` results).

---

## Chapter 8: Conclusion & Future Work
- **8.1 Summary of Contributions**
- **8.2 Current Limitations & Roadmap** (e.g., Hydrodynamic Canali model, BGN electric-field term, surface recombination & Auger in linear solvers, transient/AC analysis).
