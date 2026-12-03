# This optional refinement code is commented out. It builds a new tagged mesh and transfers the previous bias point as an initial guess.

# from copy import copy
# import math
# from numbers import Integral

# import numpy as np
# from matplotlib.tri import LinearTriInterpolator
# from scipy.spatial import cKDTree

# from Solver_FVM.Device_State import DeviceState
# from Solver_FVM.Poisson_Assembly import calculate_edge_transmissibilities
# from Solver_FVM.Post_Processor import PostProcessor


# class AdaptiveMesh:
#     """Refine a tagged mesh while preserving material and contact boundaries."""

#     def __init__(self, minimum_angle=20.0, max_nodes=100_000):
#         # Validate the refinement controls before passing them to Triangle.
#         if not math.isfinite(minimum_angle) or not 0 < minimum_angle < 60:
#             raise ValueError("Choose a positive Triangle quality angle below 60 degrees.")

#         if not isinstance(max_nodes, Integral) or max_nodes < 4:
#             raise ValueError("The refinement node limit must be an integer of at least four.")

#         self.minimum_angle = minimum_angle
#         self.max_nodes = max_nodes

#     def refine_from_state(self, state, potential_change=0.05, log_density_change=1.0, area_factor=0.4):
#         """Return a refined mesh and an interpolated starting guess at the old bias."""

#         if not all(math.isfinite(value) and value > 0 for value in (potential_change, log_density_change)):
#             raise ValueError("Potential and log-density marking thresholds must be finite and positive.")

#         if not math.isfinite(area_factor) or not 0 < area_factor < 1:
#             raise ValueError("The refined area factor must be between zero and one.")

#         if state.applied_voltages is None:
#             raise ValueError("Adaptive refinement needs a solved bias point.")

#         # Read the current mesh geometry and the saved nodal fields before marking triangles.
#         mesher = state.mesher
#         triangles = np.array([element["nodes"] for element in mesher.elements])
#         semiconductor = np.array([element["category"] == "SEMICONDUCTOR" for element in mesher.elements])
#         areas = np.array([element["area"] for element in mesher.elements])

#         # Mark elements that cross a strong variation. Carrier criteria apply
#         # inside silicon, where a logarithmic change measures a density ratio.
#         marked = np.ptp(state.potential[triangles], axis=1) > potential_change

#         for densities in (state.n, state.p):
#             values = densities[triangles[semiconductor]]

#             if np.any(values <= 0):
#                 raise ValueError("Refinement requires positive silicon carrier densities.")

#             marked[semiconductor] |= np.ptp(np.log(values), axis=1) > log_density_change

#         if not np.any(marked):
#             return mesher, state.copy_solution()

#         # Request a smaller maximum area only on marked triangles. A limit of -1 leaves that
#         # triangle unrestricted.
#         limits = np.where(marked, areas * area_factor, -1.0)
#         refined = self.refine(mesher, limits)
#         return refined, self._transfer_solution(state, refined)

#     def refine(self, mesher, maximum_areas):
#         """Apply one conforming refinement pass with per-triangle limits in µm²."""

#         try:
#             import triangle
#         except ImportError as error:
#             raise RuntimeError("Install the optional triangle package to refine a mesh.") from error

#         # Check the number of area limits against the input triangles and reserve room for new
#         # vertices.
#         limits = np.asarray(maximum_areas, dtype=float)

#         if limits.shape != (len(mesher.elements),) or np.any(~np.isfinite(limits) | ((limits <= 0) & (limits != -1))):
#             raise ValueError("Supply one finite area limit per triangle. Use -1 for an unrestricted triangle.")

#         original = PostProcessor(mesher)
#         budget = self.max_nodes - len(original.points)

#         if budget <= 0:
#             raise ValueError("The original mesh already reaches the refinement node limit.")

#         # Old archives may contain element doping without the original implant
#         # definitions. Give each such piecewise-constant region its own tag.
#         attributes, element_tags = {}, []

#         for element in mesher.elements:
#             tag = (element["region_id"],)

#             if not mesher.doping_regions:
#                 tag += (element["donor_concentration"], element["acceptor_concentration"])

#             element_tags.append(attributes.setdefault(tag, len(attributes) + 1))

#         # Constrain every exterior edge, physical interface, contact and
#         # fitted abrupt implant boundary before asking Triangle to refine.
#         centroids = original.points[original.triangles].mean(axis=1)
#         uniform = []

#         for profile in mesher.doping_regions:
#             if profile["profile"] == "UNIFORM" and profile["region_id"] is None:
#                 low = [profile["x_min"], profile["y_min"]]
#                 high = [profile["x_max"], profile["y_max"]]
#                 uniform.append(np.all((centroids >= low) & (centroids <= high), axis=1))

#         contacts = {contact["name"]: index + 2 for index, contact in enumerate(mesher.contacts)}
#         segments, markers = [], []

#         for edge in mesher.edges:
#             adjacent = edge["adjacent_triangles"]

#             if len(adjacent) == 2 and not edge["contacts"]:
#                 left, right = adjacent

#                 if element_tags[left] == element_tags[right] and not any(mask[left] != mask[right] for mask in uniform):
#                     continue

#             segments.append(edge["nodes"])
#             markers.append(contacts[edge["contacts"][0]] if edge["contacts"] else 1)

#         # Pass the fitted segments and their markers alongside the original triangles.
#         mesh_input = {"vertices": original.points, "triangles": original.triangles,
#                       "triangle_attributes": np.asarray(element_tags, dtype=float)[:, None],
#                       "triangle_max_area": limits[:, None], "segments": np.asarray(segments, dtype=int),
#                       "segment_markers": np.asarray(markers, dtype=int)[:, None]}
#         # The conforming Delaunay option keeps circumcentric faces usable.
#         output = triangle.triangulate(mesh_input, f"prq{self.minimum_angle:g}aDS{budget}Q")

#         if "triangles" not in output or not np.array_equal(output["vertices"][:len(original.points)], original.points):
#             raise RuntimeError("Triangle could not preserve the original mesh vertices.")

#         if len(output["vertices"]) == self.max_nodes:
#             raise RuntimeError("The refinement exhausted the node budget before it could certify mesh quality.")

#         # Convert Triangle's contiguous tags back to the project's region and
#         # contact IDs. Keep existing external node IDs stable across passes.
#         node_ids = [int(node.get("external_id", node["id"])) for node in mesher.nodes]
#         next_id = max(node_ids) + 1
#         added_count = len(output["vertices"]) - len(node_ids)
#         node_ids.extend(range(next_id, next_id + added_count))
#         corners = [[node_ids[index] for index in indices] for indices in output["triangles"]]
#         # Read the returned segment markers to recover each electrode after edge subdivision.
#         names = {marker: name for name, marker in contacts.items()}
#         contact_edges = {name: [] for name in contacts}

#         for endpoints, marker in zip(output["segments"], output["segment_markers"].ravel()):
#             if marker in names:
#                 contact_edges[names[marker]].append([node_ids[index] for index in endpoints])

#         tag_by_number = {number: tag for tag, number in attributes.items()}
#         tags = [tag_by_number[int(number)] for number in output["triangle_attributes"].ravel()]
#         refined = copy(mesher)
#         refined.load_triangular_mesh(output["vertices"], corners, [tag[0] for tag in tags], contact_edges, node_ids=node_ids)

#         if not mesher.doping_regions:
#             refined._calculate_doping_integrals(np.asarray([tag[1:] for tag in tags]))

#         # Refuse a result with damaged material areas or an invalid Poisson stencil.
#         for region in mesher.regions:
#             region_id = region["id"]
#             old_area = sum(element["area"] for element in mesher.elements if element["region_id"] == region_id)
#             new_area = sum(element["area"] for element in refined.elements if element["region_id"] == region_id)

#             if not math.isclose(old_area, new_area, rel_tol=1e-9):
#                 raise RuntimeError(f"Refinement changed the area of region '{region['name']}'.")

#         calculate_edge_transmissibilities(refined)
#         return refined

#     @staticmethod
#     def _transfer_solution(state, refined):
#         # Allocate a solution on the new mesh and retain the previous bias and model settings.
#         working = DeviceState(refined)
#         working.applied_voltages = state.applied_voltages.copy()
#         working.physics_config = state.physics_config
#         old = PostProcessor(state.mesher)
#         coordinates = np.array([(node["x"], node["y"]) for node in refined.nodes])
#         active = working.semiconductor_area > 0

#         # Interpolation supplies a starting guess. BoundaryManager and the
#         # solver then restore the contact values and rebalance all refined rows.
#         def transfer(values, target, semiconductor_only=False):
#             regions = state.semiconductor_area > 0 if semiconductor_only else np.ones(state.num_nodes, dtype=bool)
#             interpolator = LinearTriInterpolator(old.triangulation(semiconductor_only), values)
#             points = coordinates[target]
#             result = interpolator(points[:, 0], points[:, 1]).filled(np.nan)
#             missing = ~np.isfinite(result)

#             if np.any(missing):
#                 nearest = cKDTree(old.points[regions]).query(points[missing])[1]
#                 result[missing] = values[regions][nearest]

#             return result

#         working.potential[:] = transfer(state.potential, np.ones(working.num_nodes, dtype=bool))

#         if np.any(active):
#             # Map the log densities inside silicon so the interpolated carrier values stay positive.
#             old_active = state.semiconductor_area > 0

#             for previous, updated in ((state.n, working.n), (state.p, working.p)):
#                 logs = np.zeros(state.num_nodes)
#                 logs[old_active] = np.log(previous[old_active])
#                 updated[active] = np.exp(transfer(logs, active, semiconductor_only=True))

#         return working
