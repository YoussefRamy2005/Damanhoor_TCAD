# """Node-centred triangular FVM for -div(epsilon * grad(phi)) = rho.

# This first version solves electrostatics with prescribed charge. The mesh uses
# micrometres and F/m; the solver converts to cm, F/cm, and C/cm^3 at its boundary.
# All integrated charges and displacement fluxes are PER UNIT DEPTH (C/cm).
# Unspecified exterior boundary portions have zero normal displacement flux.
# The supported mesh has nonnegative assembled material-weighted transmissibilities.
# Signed circumcentric contributions are combined before that check.
# """

# from dataclasses import dataclass

# import numpy as np
# from scipy.sparse.csgraph import connected_components
# from scipy.sparse.linalg import spsolve

# from Physics.constants import UM_TO_CM, UM2_TO_CM2
# from Solver_FVM.Poisson_Assembly import assemble_poisson_matrix, calculate_edge_transmissibilities


# @dataclass
# class PoissonResult:

#     # Keep the nodal potential and integrated quantities available for the analytic checks.
#     potential_v: np.ndarray
#     edge_displacement_flux_c_cm: np.ndarray
#     charge_per_length_c_cm: np.ndarray
#     # Free-node entries measure equation error. Prescribed-node entries are
#     # boundary reactions, NOT failed Poisson equations.
#     residual_c_cm: np.ndarray
#     free_nodes: np.ndarray
#     dirichlet_nodes: np.ndarray
#     relative_residual: float


# class PoissonSolver:
#     def __init__(self, mesher):

#         # Read the dense mesh rows used by the sparse matrix.
#         self.number_of_nodes = len(mesher.nodes)

#         if not mesher.nodes or not mesher.edges:
#             raise ValueError("Generate nodes, edges, and their geometry first.")

#         if [node["id"] for node in mesher.nodes] != list(range(self.number_of_nodes)):
#             raise ValueError("Mesh node IDs must match their list positions.")

#         # Convert the incoming micrometre coordinates and control-volume areas to centimetre units.
#         self.coordinates_cm = np.array(
#             [[node["x"], node["y"]] for node in mesher.nodes], dtype=float
#         ) * UM_TO_CM
#         self.control_volume_areas_cm2 = np.array(
#             [node["control_volume_area"] for node in mesher.nodes], dtype=float
#         ) * UM2_TO_CM2

#         if not np.all(np.isfinite(self.coordinates_cm)):
#             raise ValueError("Node coordinates must be finite.")

#         if (not np.all(np.isfinite(self.control_volume_areas_cm2))
#                 or np.any(self.control_volume_areas_cm2 <= 0)):
#             raise ValueError("Control-volume areas must be finite and positive.")

#         # Cache edge endpoints for the reported fluxes.
#         self.edge_nodes = np.array([edge["nodes"] for edge in mesher.edges], dtype=int)

#         if np.any(self.edge_nodes < 0) or np.any(self.edge_nodes >= self.number_of_nodes):
#             raise ValueError("An edge refers to an unknown node.")

#         # Use the same signed dual-face assembly as equilibrium and drift diffusion.
#         self.transmissibility_f_cm = calculate_edge_transmissibilities(mesher)
#         self.stiffness = assemble_poisson_matrix(mesher, self.transmissibility_f_cm)

#     def solve(self, dirichlet, charge_density_c_cm3=0.0):
#         """Solve A*phi=Q, with dirichlet={node_id: potential_in_volts}.

#         charge_density_c_cm3 is a scalar or one control-volume-averaged density
#         per node. It is prescribed explicitly; doping is not loaded implicitly.
#         Q_i = rho_i * area_i, integrated once, gives C/cm of out-of-plane depth.
#         """

#         if not dirichlet:
#             raise ValueError("Specify a potential reference using Dirichlet nodes.")

#         if any(not isinstance(node, (int, np.integer)) for node in dirichlet):
#             raise ValueError("Dirichlet keys must be integer node IDs.")

#         fixed = np.array(sorted(dirichlet), dtype=int)

#         if np.any(fixed < 0) or np.any(fixed >= self.number_of_nodes):
#             raise ValueError("A Dirichlet condition refers to an unknown node.")

#         fixed_potential = np.array([dirichlet[node] for node in fixed], dtype=float)

#         if not np.all(np.isfinite(fixed_potential)):
#             raise ValueError("Prescribed potentials must be finite.")

#         # Expand a scalar density if needed, then integrate it over the nodal area to get C/cm of
#         # depth.
#         rho = np.asarray(charge_density_c_cm3, dtype=float)

#         if rho.ndim == 0:
#             rho = np.full(self.number_of_nodes, float(rho))

#         if rho.shape != (self.number_of_nodes,) or not np.all(np.isfinite(rho)):
#             raise ValueError("Charge density must be finite, scalar or one value per node.")

#         charge = rho * self.control_volume_areas_cm2

#         # Every disconnected component needs its own potential reference.
#         component_count, labels = connected_components(self.stiffness, directed=False)

#         if len(np.unique(labels[fixed])) != component_count:
#             raise ValueError("Each connected mesh component needs a Dirichlet node.")

#         # Separate the unknown rows from the contact rows before reducing the matrix.
#         free_mask = np.ones(self.number_of_nodes, dtype=bool)
#         free_mask[fixed] = False
#         free = np.flatnonzero(free_mask)
#         potential = np.zeros(self.number_of_nodes)
#         potential[fixed] = fixed_potential

#         # Eliminate prescribed values, preserving the symmetric free-node system:
#         # A_ff * phi_f = Q_f - A_fc * phi_c.
#         if free.size:
#             rhs = charge[free] - self.stiffness[free][:, fixed] @ fixed_potential
#             potential[free] = spsolve(self.stiffness[free][:, free], rhs)

#         if not np.all(np.isfinite(potential)):
#             raise RuntimeError("The electrostatic solve returned non-finite potentials.")

#         # Evaluate the original balance to retain the boundary reactions. Use only free rows in the
#         # error check.
#         residual = self.stiffness @ potential - charge
#         relative_residual = 0.0

#         if free.size:
#             scale = (abs(self.stiffness) @ np.abs(potential) + np.abs(charge))[free]
#             relative_residual = float(
#                 np.max(np.abs(residual[free]))
#                 / max(np.max(scale), np.finfo(float).tiny)
#             )

#         i, j = self.edge_nodes.T

#         # Report the signed displacement flux in the stored endpoint order.
#         edge_flux = self.transmissibility_f_cm * (potential[i] - potential[j])
#         return PoissonResult(
#             potential, edge_flux, charge, residual, free, fixed, relative_residual
#         )

# Keep the prescribed-charge benchmark available through its original import path.
# from Solver_FVM.Prescribed_Charge import PoissonResult, PoissonSolver
