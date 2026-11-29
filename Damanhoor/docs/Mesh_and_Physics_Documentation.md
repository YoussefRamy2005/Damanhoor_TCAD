# Damanhoor_TCAD — Mesh & Physical Models Technical Documentation

> **Scope:** This document tracks the technical evolution, software architecture, mathematical foundations, and implementation details of the **Mesh** (`Damanhoor/Mesh/`) and **Physics** (`Damanhoor/Physics/`) subsystems, as well as how they bridge to the solver via `TCADDataAdapter` (`Damanhoor/solver/tcad_adapter.py`).

---

## 1. Project Evolution: From Naive FDM & Simple Averaging to FVM Box Integration

### 1.1 Phase 1 — Initial Prototype (Uniform/Simple FDM + Naive Averaging)
In the earliest stage of the simulator (preserved for reference in the commented-out `add_node_physical_properties` method inside [`mesh_gen.py`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/mesh_gen.py#L338-L420)), the mesh and physics assignment followed a simple Finite Difference Method (FDM) mindset:

1. **Arithmetic Averaging on Edges:**
   - Edge permittivity was computed as a simple 50/50 average of adjacent elements:
     $$\epsilon_{\text{edge}} = \frac{\epsilon_1 + \epsilon_2}{2}$$
   - Edge diffusivities ($D_n, D_p$) were overwritten or taken from whichever semiconductor element was visited, ignoring the actual geometric proportion of each element bordering the edge.
2. **Pre-Physics Doping Averaging on Nodes:**
   - Node doping was computed as an unweighted arithmetic mean of surrounding semiconductor elements (`node_doping_sum / node_el_count`).
   - Nonlinear physical models—specifically effective intrinsic concentration ($n_{ie}$) and carrier lifetimes ($\tau_n, \tau_p$)—were then evaluated *after* averaging the doping (`physics_engine.get_nie_node(node.doping)`).

#### Why Phase 1 Produced Poor Results
1. **Non-Uniform Grid Distortion:** On graded meshes (e.g., fine oxide or channel grid next to a coarse bulk grid), a 50/50 arithmetic average gives equal weight to a $1\text{ nm}$ element and a $100\text{ nm}$ element, violating Gauss's Law ($\nabla \cdot (\epsilon \nabla \phi) = -\rho$) and current continuity.
2. **Nonlinear Model Bias (Jensen's Inequality):** Because models like Bandgap Narrowing ($n_{ie} \propto \exp(\Delta E_g / 2 k_B T)$) and Arora mobility ($\mu \propto (1 + N/N_{\text{crit}})^{-1}$) are strongly nonlinear functions of doping, $f(\overline{N}) \neq \overline{f(N)}$. Averaging doping first and then evaluating physics distorts carrier statistics and transport across abrupt junctions.
3. **Interface Charge & Transport Errors:** At an `Oxide`–`Silicon` interface, unweighted averaging fails to account for the fact that only the semiconductor sub-control volume carries mobile charge and doping, while the total control-volume area governs the discrete Poisson integral.

---

### 1.2 Phase 2 — Current Architecture (FVM Box Integration & Sub-Control Volumes)
To resolve these issues, the codebase was refactored into a **Finite Volume Method (FVM) / Box Integration** pipeline split across three dedicated stages:

1. **Element-First Physics Evaluation ([`PropertyAssigner`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Property_Assigner.py)):**
   - Doping ($N_D, N_A$) is evaluated analytically at each element's centroid `(center_x, center_y)`.
   - All material/doping-dependent physical models ($\mu_n, \mu_p, D_n, D_p, n_{ie}, \tau_n, \tau_p$) are computed **per element first** before any spatial averaging occurs.
2. **Sub-Control Volume (`sub_cv`) Decomposition:**
   - **Nodes:** Each surrounding Quad4 element contributes one quadrant sub-control volume around the node (`TOP_R`, `TOP_L`, `BOTTOM_R`, `BOTTOM_L`) with area:
     $$A_{\text{sub\_cv}} = \frac{\Delta x_{\text{el}}}{2} \cdot \frac{\Delta y_{\text{el}}}{2}$$
   - **Edges:** Each adjacent element contributes a half-width sub-control width (`TOP`/`BOTTOM` for horizontal edges with $\Delta y_{\text{el}}/2$; `RIGHT`/`LEFT` for vertical edges with $\Delta x_{\text{el}}/2$).
   - If a node or edge sits on a material or doping interface, it stores a **dictionary** mapping each quadrant/side to its local element's physical properties rather than collapsing them prematurely.
3. **Control-Volume Weighted Effective Properties ([`InterfaceHandler`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Interface_handling.py)):**
   - Computes `eff_*` properties on nodes and edges by integrating over `sub_cv`:
     $$\text{eff\_prop} = \frac{\sum_{k \in \text{semi}} \text{prop}_k \cdot A_k}{\sum_{\text{all } k} A_k}$$
   - Permittivity ($\epsilon$) is weighted across *all* surrounding materials (`Oxide`, `Silicon`, `Insulator`, etc.) over the total control volume, preserving Gauss's Law across dielectric interfaces.
   - Semiconductor properties ($N_D, N_A, n_{ie}, \tau_n, \tau_p, \mu, D$) sum only over `SEMICONDUCTOR` sub-volumes and divide by `total_cv_area` (or `total_edge_cv`), naturally conserving charge per unit control volume and degrading effective transport across `Oxide` interfaces.

---

## 2. System Architecture & Data Flow

The simulator follows a modular, layered architecture separating **Geometry/Meshing**, **Physics Models**, **Solver Adaptation**, and **DC Sweep / Post-Processing**:

```mermaid
flowchart LR
    A["User Script\n(e.g. Examples/MOSFET.py)"] --> B["PhysicsConfig & PhysicsEngine\n(Physics/)"]
    A --> C["DeviceMesher\n(Mesh/mesher.py)"]
    C --> C1["GridManager\n(ratio / erfc)"]
    C --> C2["PhysicsManager\n(regions / doping / contacts)"]
    C --> C3["MeshGenerator\n(Nodes / Elements / Edges)"]
    C3 --> D["PropertyAssigner\n(Element-first physics + sub_cv)"]
    B --> D
    D --> E["InterfaceHandler\n(CV-weighted eff_* properties)"]
    E --> F["TCADDataAdapter\n(solver/tcad_adapter.py)"]
    F --> G["DCSweep & Solvers\n(Gummel / Newton)"]
    B --> H["StateDependentModels\n(E-field & T updates)"]
    H --> G
    G --> I["PostProcessor & Visualizer\n(Plotting.py / Plot/)"]
```

### Why This Architecture?
- **Separation of Concerns:** `Mesh` knows geometry and topology; `Physics` knows semiconductor equations and material constants; `solver` only sees clean 1D/staggered NumPy arrays from `TCADDataAdapter`.
- **Multiple Inheritance Facade (`DeviceMesher`):** Combines `GridManager`, `PhysicsManager`, `MeshGenerator`, and `Visualizer` into one clean user-facing API (`mesher.add_x_region`, `mesher.add_device_region`, `mesher.generate_nodes`, etc.).
- **Config-Driven Physics (`PhysicsConfig` + `PhysicsEngine`):** Models can be toggled on/off per simulation without editing solver code.
- **Global Dynamic Temperature (`SimState`):** Allows temperature sweeps to propagate consistently across $V_T$, $E_g(T)$, $N_c(T), N_v(T)$, Arora mobility, Caughey-Thomas $v_{\text{sat}}(T)$, BGN, and SRH recombination.

---

## 3. Mesh Subsystem (`Damanhoor/Mesh/`)

### 3.1 Units Convention
- **User Input Coordinates (Mesher):** Micrometers ($\mu\text{m}$).
- **Solver Internal Units (`TCADDataAdapter`):** Standard TCAD **Centimeter System** ($\text{cm}$, $\text{cm}^{-3}$, $\text{F/cm}$, $\text{V}$, $\text{cm}^2/\text{V}\cdot\text{s}$). Coordinates (`x_lines`, `y_lines`) and control-volume dimensions (`cv_dx`, `cv_dy`) are scaled by $10^{-4}$ inside [`TCADDataAdapter`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/tcad_adapter.py#L26-L28).

### 3.2 Grid Generation — [`GridManager`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Grid_Manager.py)
Supports two 1D segment generators along X and Y, with automatic deduplication and sorting:
1. **Geometric Ratio (`method='ratio'`, `_calculate_segment`):**
   - Uniform grid when `ratio == 1.0`.
   - Geometric progression $\Delta x_{k+1} = r \cdot \Delta x_k$ when `ratio != 1.0`, with endpoint anchoring so the final coordinate matches `end` exactly. Validates that $1 - (1-r)\cdot \text{width}/h_1 > 0$.
2. **Complementary Error Function (`method='erfc'`, `_calculate_erfc_segment`):**
   - Concentrates fine spacing `h_min` around a critical `center` (e.g., metallurgical junction or $\text{SiO}_2/\text{Si}$ interface) and smoothly expands toward `h_max` using:
     $$w(x) = \operatorname{erfc}(\text{encroach} \cdot |x - \text{center}|), \quad \Delta x = h_{\min} w + h_{\max} (1 - w)$$

### 3.3 Device & Doping Definition — [`PhysicsManager`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Device_Manager.py)
- **`add_device_region(name, x_min, x_max, y_min, y_max)`:** Registers rectangular material blocks validated against `MaterialDB.PROPS` and snaps `x_lines`/`y_lines` to region boundaries.
- **`add_doping_region(...)`:** Supports `UNIFORM` and `GAUSSIAN` profiles (`N` or `P`).
  - For `GAUSSIAN`, [`calculate_gaussian_params`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/mesh_helper.py#L94-L124) computes vertical/lateral characteristic lengths (`x_char`, `y_char`) from either explicit `char` or Silvaco's junction depth formula:
    $$L_{\text{char}} = \frac{x_{\text{junc}}}{\sqrt{\ln(N_{\text{peak}} / N_{\text{bulk}})}}$$
  - Multiple doping boxes are **additive** in [`get_doping_at`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/mesh_helper.py#L4-L66) ($N_D = \sum N_{D,i}$, $N_A = \sum N_{A,i}$).
- **`add_contact(...)` & `set_contact_voltage(...)`:** Defines ohmic/electrode bounding boxes and pins grid lines to contact edges.

### 3.4 Mesh Entities & Material Database — [`mesh_gen.py`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/mesh_gen.py)
- **`MaterialDB`:** Stores permittivity $\epsilon$ for `VACUUM` ($1.0\epsilon_0$), `OXIDE`/`SIO2` ($3.9\epsilon_0$), `SILICON` ($11.8\epsilon_0$), `GERMANIUM` ($16.2\epsilon_0$), `ALUMINUM`/`COPPER` ($1.0\epsilon_0$), and `BOUNDARY_CODES` (`1` to `7`) for material category pairs.
- **`Node`:** Stores coordinates `(x, y)`, `cv_dx`, `cv_dy`, quadrant `sub_cv`, `neighbour_nodes`, contact info, raw/dict properties, and `eff_*` properties.
- **`Element`:** Quad4 element `[n0, n1, n2, n3]` with centroid `(center_x, center_y)`, `dx`, `dy`, `area`, material `region`, `epsilon`, and centroid-evaluated `N_D`, `N_A`, `doping`.
- **`Edge`:** Connects `(node1, node2)` with `length`, orientation (`'H'` or `'V'`), `boundary_code`, `is_interface`, `is_outer_boundary`, `exposed_to` (`TOP`/`BOTTOM`/`LEFT`/`RIGHT`), half-width `sub_cv`, and `eff_*` transport/permittivity values.

### 3.5 Property Assignment, Interface Handling & Verification
- [`PropertyAssigner`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Property_Assigner.py):
  - Categorizes contact, outer-boundary, and interface nodes/edges.
  - Maps Quad4 elements to node quadrants (`TOP_R`, `TOP_L`, `BOTTOM_R`, `BOTTOM_L`) and edge sides (`TOP`/`BOTTOM`, `RIGHT`/`LEFT`).
  - Calls `PhysicsEngine` per element to populate node and edge properties.
- [`InterfaceHandler`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Interface_handling.py):
  - Computes `eff_epsilon`, `eff_N_D`, `eff_N_A`, `eff_doping`, `eff_nie`, `eff_tau_n`, `eff_tau_p`, `eff_mobility_n/p`, `eff_Dn/p` on nodes and edges using `sub_cv` weighting.
- [`Verifying_results.py`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Mesh/Verifying_results.py):
  - Provides `verify_mesh_results` and `verify_payload_results` for pre-solver sanity checks.

---

## 4. Physical Models Subsystem (`Damanhoor/Physics/`)

### 4.1 Constants, State & Configuration
- [`constants.py`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/constants.py): Universal constants (`EPSILON_0 = 8.854187817e-14 F/cm`, `K_B = 8.617e-5 eV/K`, `q = 1.60218e-19 C`) and `SimState` (`T = 300.0 K`, `VT = K_B * T`, `update_temperature(new_temp)`).
- [`models_config.py`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/models_config.py): `PhysicsConfig` dataclass with boolean flags for every model.
- [`materials/silicon.py`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/materials/silicon.py): Calibrated Silicon parameters (ATLAS Table references for Arora, Velocity Saturation, BGN Klaassen/Slotboom, Pässler, SRH/Auger/Direct, Chynoweth).

### 4.2 Implemented Physical Models (`Physics/physical_models/`)

| Category | Model / Implementation | File & Function | Key Equations / Notes |
| :--- | :--- | :--- | :--- |
| **Bandgap $E_g(T)$** | Universal (Varshni) | [`bandgap_temp_dependent.py`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physical_models/bandgap_temp_dependent.py#L6-L24) | $E_g(T) = E_{g,300} + \frac{\alpha \cdot 300^2}{300 + \beta} - \frac{\alpha T^2}{T + \beta}$ |
| **Bandgap $E_g(T)$** | Pässler | [`bandgap_temp_dependent.py`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physical_models/bandgap_temp_dependent.py#L27-L51) | Reverse-computes $E_{g0}$ from $E_{g,300}$ using $\alpha_P, \theta_P, p_P$ |
| **DOS $N_c, N_v(T)$** | $T^{3/2}$ Scaling | [`physics_engine.py`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physics_engine.py#L58-L65) | $N_{c,v}(T) = N_{c,v,300}(T/300)^{1.5}$; $n_{i,\text{base}} = \sqrt{N_c N_v} e^{-E_g / (2 k_B T)}$ |
| **Bandgap Narrowing** | Klaassen & Slotboom | [`bandgap_narrowing.py`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physical_models/bandgap_narrowing.py#L7-L26) | $\Delta E_g = E_{\text{bgn}}\left(\ln(N/N_{\text{bgn}}) + \sqrt{\ln^2(N/N_{\text{bgn}}) + C_{\text{bgn}}}\right)$ |
| **Low-Field Mobility** | Arora (Doping & $T$) | [`mobility.py`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physical_models/mobility.py#L6-L22) | $\mu_0 = \mu_1(T) + \frac{\mu_2(T)}{1 + |N_{\text{tot}}|/N_{\text{crit}}(T)}$ |
| **Diffusivity** | Einstein Relation | [`mobility.py`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physical_models/mobility.py#L24-L31) | $D = \mu \cdot V_T$ |
| **High-Field Mobility** | Caughey-Thomas | [`mobility.py`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physical_models/mobility.py#L33-L51) | $\mu(E) = \mu_{\text{low}} \left[1 + \left(\frac{\mu_{\text{low}}|E|}{v_{\text{sat}}(T)}\right)^\beta\right]^{-1/\beta}$ |
| **Lifetimes** | Concentration-Dep. | [`recombination.py`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physical_models/recombination.py#L7-L14) | $\tau = \tau_0 / (1 + |N_{\text{tot}}| / N_{\text{ref},\tau})$ |
| **Recombination** | SRH (Gummel & Newton) | [`recombination.py`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physical_models/recombination.py#L16-L70) | $R_{\text{SRH}} = \frac{np - n_{ie}^2}{\tau_p(n+n_1) + \tau_n(p+p_1)}$ (+ analytical $\partial R/\partial n, \partial R/\partial p$) |
| **Recombination** | Direct (Radiative) | [`recombination.py`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physical_models/recombination.py#L36-L50) | $R_{\text{dir}} = C_{\text{direct}}(np - n_{ie}^2)$ |
| **Recombination** | Auger (Newton) | [`recombination.py`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physical_models/recombination.py#L72-L88) | $R_{\text{Aug}} = (C_n n + C_p p)(np - n_{ie}^2)$ (+ analytical derivatives) |
| **Generation** | Chynoweth Impact Ionization | [`generation.py`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/physical_models/generation.py#L43-L88) | Interpolates edge $E, J_n, J_p$ to nodes; $G = (\alpha_n |J_n| + \alpha_p |J_p|)/q$ |

### 4.3 Dynamic State-Dependent Updates — [`StateDependentModels`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/Physics/state_dependent_models.py)
During nonlinear solver iterations, electric fields change with $\phi$. `StateDependentModels` recovers low-field edge mobilities ($\mu_{\text{low}} = D_{\text{init}} / V_{T,\text{init}}$), computes edge electric fields $E_x = |\Delta \phi / \Delta x|$ and $E_y = |\Delta \phi / \Delta y|$, applies Caughey-Thomas velocity saturation via `PhysicsEngine`, and updates `state.Dn_x, Dn_y, Dp_x, Dp_y` in place using the current `SimState.VT`.

---

## 5. Bridging to the Solver (`TCADDataAdapter`)

[`TCADDataAdapter`](file:///d:/Baraa/Damanhoor/Damanhoor_TCAD/Damanhoor/solver/tcad_adapter.py) converts the object-oriented mesh (`Node`, `Element`, `Edge`) into flat row-major 1D NumPy arrays (`N_unk = Nx * Ny`) and staggered edge arrays (`eps_x, eps_y, Dn_x, Dn_y, Dp_x, Dp_y`), scales dimensions from $\mu\text{m}$ to $\text{cm}$, doubles boundary `cv_x`/`cv_y` where appropriate, and groups Dirichlet contacts and outer Neumann boundaries for `DCSweep`.
