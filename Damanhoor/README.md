# 2D Python TCAD Simulator for MOS Capacitors

### Units System
To maintain physical consistency and avoid numerical overflow, the simulator operates strictly on the standard TCAD **Centimeter System**:
- **Dimensions / Spatial Grid:** Centimeters (cm)
- **Doping Concentration (N_A, N_D):** cm^{-3}
- **Intrinsic Concentration (n_i):** 1.5 * 10^10 \ cm^{-3}
- **Permittivity (\epsilon):** F/cm
- **Potential / Voltage (V):** Volts (V)
**Boundary Codes**:
- ('Oxide', 'Semiconductor'): 1,    
-  ('Metal', 'Semiconductor'): 2,   
-  ('Metal', 'Oxide'): 3,            
-  ('Semiconductor', 'Semiconductor'): 4,
- if code = 0 (it's inner point of the region or boundary with Air)
if boundary with Air check 'is_outer_boundary' value in the edges matrix if True then it's Air if not then it's inner point

---

## 2. Project Architecture
The project is structured following Object-Oriented Programming (OOP) principles, dividing the simulation pipeline into distinct, encapsulated modules:

1. **`main.py` (User Input):**
   The user interface script where the device geometry, doping, and contact voltages are defined, and the simulation sequence is executed.

2. **`mesher.py` (DeviceMesher):** 
   Handles the spatial discretization of the device. It defines the grid density (X and Y lines), assigns material regions (Oxide, Silicon), sets up doping profiles, and precisely locates surface contacts. It is internally divided into:
   * **`Device_Manager`**: Assigns the regions, doping profiles, contacts, and contact voltages. Ensures that there are always mesh nodes perfectly aligned on the boundaries of each region.
   * **`Grid_Manager`**: Adds the X and Y regions to generate the grid with specified ascending or descending step ratios.
   * **`mesh_gen`**: Takes the outputs from the Grid and Device managers to create the spatial entities. It assigns specific physical and geometric parameters to each:
     * *Nodes:* ID, X, Y, Doping, Contact (name & voltage), \epsilon, and Control Volume dimensions (cv_x & cv_y for Finite Volume Method).
     * *Elements:* ID, Element Nodes IDs, Material, \epsilon, and Centroid coordinates.
     * *Edges:* Length, Edge Nodes IDs, Orientation (horizontal or vertical), and Boundary Code and the direction of the exposed contact (Rigth,Left,Top,Bottom).

3. **`Plotting.py` (Visualizer):** 
   The rendering engine utilizing `matplotlib`. It plots the physical mesh structure (elements, materials, and doping) and visualizes the computed potential distribution (2D Contour & 3D Surface). 

4. **`Mos_cap_mesher.py` (MosCapSolver):** 
   The core physics engine. It assembles the system matrix $A$ and the residual vector $b$, applies boundary conditions, and solves the nonlinear Poisson equation iteratively.

---

## 3. Physics Model & Numerical Methods

### The Governing Equation
The simulator calculates the electrostatic potential ($\phi$) by solving the **Nonlinear Poisson Equation**:
$$\nabla \cdot (\epsilon \nabla \phi) = -\rho$$

Where the charge density ($\rho$) in the semiconductor region is modeled using Boltzmann statistics:
$$\rho = q \left( N_D - N_A + n_i e^{-\phi/V_T} - n_i e^{\phi/V_T} \right)$$

### The Solver (Newton-Raphson)
Because the charge density ($\rho$) depends exponentially on the potential ($\phi$), the equation is highly nonlinear. The solver employs a **Newton-Raphson Method** to linearize the problem and find the roots by computing the Jacobian (derivative of $\rho$ with respect to $\phi$):
$$\frac{\partial \rho}{\partial \phi} = -\frac{q}{V_T} \left( N_A e^{-\phi/V_T} + \frac{n_i^2}{N_A} e^{\phi/V_T} \right)$$

---

## 4. Boundary & Interface Conditions
Accurate simulation requires precise handling of boundaries:

- **Ohmic contacts (Dirichlet):** $\psi$, $n$ and $p$ are fixed. On silicon nodes $n, p$ follow charge neutrality and $\psi = \pm V_T \ln(N/n_{ie}) + V_{applied}$; on metal-only nodes (e.g. a gate on oxide) $\psi = \Phi_i - W_m + V_{applied}$.
- **Schottky contacts (thermionic emission):** $\psi = \Phi_i - W_m + V_{applied}$ is fixed; on silicon nodes $n, p$ remain unknowns closed by $J_n = q\,v_{sn}(n - n_{eq})$, $J_p = q\,v_{sp}(p - p_{eq})$ with $n_{eq} = n_{ie} e^{\psi_0/V_T}$ ($= N_c e^{-\phi_B/V_T}$ without BGN), so no current flows at zero bias. $v_{sn,sp} = A^{*}T^2/(qN_{c,v})$ unless `v_surf_n` / `v_surf_p` are given. Image-force barrier lowering is not modelled.
- **Metal work function $W_m$ (same rule for every contact):** `barrier_height` wins ($W_m = \chi + \phi_B$), else `workfunction`, else a midgap metal ($W_m = \Phi_i$, $\psi = 0$). Giving both with different values raises a warning. Any number of ohmic and Schottky contacts can coexist.
- **Interface Conditions (Oxide-Silicon):** At the boundary between two different materials, Gauss's law is applied to ensure the continuity of the electric displacement field ($D$):
  $$\epsilon_{ox} \frac{\partial \phi}{\partial y}\bigg\vert{}_{ox} = \epsilon_{Si} \frac{\partial \phi}{\partial y}\bigg\vert{}_{Si}$$

---

## 5. Quick Start / User Guide


    Below is an example of how to build and simulate a MOS Capacitor in `main.py`:

    ```python
    from Mos_cap_mesher import MosCapSolver
    from mesher import DeviceMesher
    from visualizer import Visualizer

    # 1. Initialize Mesher
    mesher = DeviceMesher()

    # 2. Define Grid (Mesh Density)
    mesher.add_x_region(start=0.0, end=2.0, h1=0.05, ratio=1.0)
    mesher.add_y_region(start=0.0, end=1.0, h1=0.05, ratio=1.0) # Oxide
    mesher.add_y_region(start=1.0, end=5.0, h1=0.08, ratio=1.0) # Silicon Bulk

    # 3. Add Material Regions & Doping
    mesher.add_device_region(name="Oxide", x_min=0, x_max=2, y_min=0, y_max=1)
    mesher.add_device_region(name="Silicon", x_min=0, x_max=2, y_min=1, y_max=5)
    mesher.add_doping_region('P', 1e15, x_min=0, x_max=2, y_min=1, y_max=5) # cm^-3

    # 4. Apply Contacts & Target Voltages
    mesher.add_contact("Gate", location="top", start_pos=0, end_pos=2.0)
    mesher.set_contact_voltage("Gate", voltage=2.5)  
    mesher.add_contact("Bulk", location="bottom", start_pos=0, end_pos=2.0)
    mesher.set_contact_voltage("Bulk", voltage=0.0) 

    # 5. Generate Mesh Data
    mesher.generate_nodes()
    mesher.generate_elements()
    mesher.generate_edges()

    # 6. Run the Nonlinear Solver 
    solver = MosCapSolver(mesher)
    V_solution = solver.solve_poisson_nonlinear()

    # 7. Visualize Results
    if V_solution is not None:
        viz = Visualizer(mesher)
        viz.plot_elements()           # Show physical structure and doping
        viz.plot_potential(V_solution) # Show 2D and 3D potential distributions

---

## 6. API Reference (Class & Method Documentation)

This section provides a detailed reference for all main classes and their accessible methods, defining their inputs (Arguments) and outputs (Returns).

### 6.1. Class: `DeviceMesher`
**File:** `mesher.py`
**Description:** The primary interface for defining the device geometry, doping, contacts, and generating the mesh.

*   **`__init__(self)`**
    *   **Description:** Initializes the mesher, internal lists for nodes, elements, edges, and managers.

*   **`add_x_region(start, end, h1, ratio=1.0)`**
    *   **Args:** 
        *   `start` (float): Starting coordinate in X-axis (cm).
        *   `end` (float): Ending coordinate in X-axis (cm).
        *   `h1` (float): Base step size (mesh density).
        *   `ratio` (float): Geometric ratio for descending/ascending mesh steps.
    *   **Returns:** `None`

*   **`add_y_region(start, end, h1, ratio=1.0)`**
    *   **Args:** Same as X-region but for the Y-axis (depth).
    *   **Returns:** `None`

*   **`add_device_region(name, x_min, x_max, y_min, y_max, color=None)`**
    *   **Args:** Defines a rectangular material region (e.g., 'Oxide' or 'Silicon').
    *   **Returns:** `None`

*   **`add_doping_region(type, net_conc, x_min, x_max, y_min, y_max)`**
    *   **Args:**
        *   `type` (str): 'P' or 'N' type.
        *   `net_conc` (float): Doping concentration in $cm^{-3}$.
        *   `x_min, x_max, y_min, y_max` (float): Spatial boundaries.
    *   **Returns:** `None`

*   **`add_contact(name, x_min, x_max, y_min, y_max, type='ohmic', workfunction=None, barrier_height=None, v_surf_n=None, v_surf_p=None)`**
    *   **Args:**
        *   `name` (str): Name of the contact (e.g., "Gate").
        *   `x_min, x_max, y_min, y_max` (float): Bounding box (um); nodes inside it belong to the contact.
        *   `type` (str): `'ohmic'` or `'schottky'`.
        *   `barrier_height` (float, eV) / `workfunction` (float, eV): metal work function, see Section 4 for the priority rule.
        *   `v_surf_n`, `v_surf_p` (float, cm/s): Schottky surface recombination velocities (default from Richardson constants).
    *   **Returns:** `None`

*   **`set_contact_voltage(contact_name, voltage)`**
    *   **Args:**
        *   `contact_name` (str): Must match an already added contact.
        *   `voltage` (float): Target voltage value in Volts.
    *   **Returns:** `None`

*   **`generate_nodes()` / `generate_elements()` / `generate_edges()`**
    *   **Description:** Three sequential methods to build the mathematical grid based on inputs.
    *   **Args:** `None`
    *   **Returns:** `None` (Updates the object's internal properties: `self.nodes`, `self.elements`, `self.edges`).

---

### 6.2. Class: `MosCapSolver`
**File:** `Mos_cap_mesher.py`
**Description:** The physics engine that constructs matrices and solves the Poisson equation.

*   **`__init__(self, mesher_obj)`**
    *   **Args:** `mesher_obj` (DeviceMesher object containing fully generated grid data).
    *   **Description:** Imports mesh data, applies Unit Conversions to the centimeter system, and initializes physical constants.

*   **`solve_poisson_nonlinear(initial_guess=None)`**
    *   **Description:** The main numerical solver using the Newton-Raphson method and internal Voltage Stepping.
    *   **Args:** 
        *   `initial_guess` (numpy.ndarray, optional): 1D array of previous voltage solutions. Defaults to zeros if not provided.
    *   **Returns:** 
        *   `phi` (numpy.ndarray): 1D array containing the electrostatic potential (Voltage) at every node in the mesh. Returns `None` if convergence fails.

*   **`assemble_system(phi, doping)`** *(Internal Method)*
    *   **Description:** Constructs the Laplacian matrix and residual vectors.
    *   **Args:** 
        *   `phi` (numpy.ndarray): Current potential vector.
        *   `doping` (numpy.ndarray): Doping vector.
    *   **Returns:** 
        *   `A` (numpy.ndarray): The sparse Jacobian Matrix.
        *   `b` (numpy.ndarray): The right-hand side vector.

*   **`get_specific_interface_nodes(target_code)`** *(Internal Method)*
    *   **Args:** `target_code` (int): Boundary Code (e.g., 1 for Oxide-Semiconductor interface).
    *   **Returns:** `list`: List of unique node IDs that lie on the specified interface.

---

### 6.3. Class: `Visualizer`
**File:** `Plotting.py`
**Description:** Handles all graphical output and post-processing visualization using Matplotlib.

*   **`__init__(self, mesher_obj)`**
    *   **Args:** `mesher_obj` (DeviceMesher object) to extract coordinates, materials, and contacts.

*   **`plot_elements()`**
    *   **Description:** Plots the physical 2D structure. Displays regions (colors), mesh lines, nodes, and net doping distribution.
    *   **Args:** `None`
    *   **Returns:** `None` (Opens a Matplotlib GUI window).

*   **`plot_potential(phi)`**
    *   **Description:** Renders the computed voltage data into visual formats.
    *   **Args:** 
        *   `phi` (numpy.ndarray): The 1D solution vector returned from `MosCapSolver`.
    *   **Returns:** `None` (Opens a 2D Heatmap window and a 3D Surface Plot window). 

---
