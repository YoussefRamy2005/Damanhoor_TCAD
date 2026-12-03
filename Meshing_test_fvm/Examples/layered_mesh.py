# This disabled example builds an irregular two-region test mesh with a fitted interface.

# import numpy as np
# from scipy.spatial import Delaunay


# def load_layered_example(mesher, x_lines, y_lines, interface_x, region_ids, contact_names):
#     """Generate a repeatable irregular mesh with a fitted material or doping interface."""

#     # Use the same displacement sequence each time so comparisons are repeatable.
#     random = np.random.default_rng(14)
#     columns = len(x_lines)
#     interface_column = int(np.flatnonzero(x_lines == interface_x)[0])
#     points = []

#     # Keep physical boundary rows fixed while perturbing eligible interior nodes.
#     for j, y in enumerate(y_lines):
#         for i, x in enumerate(x_lines):
#             dx, dy = 0.0, 0.0

#             # Keep a fitted strip at contacts and alongside the interface.
#             # The interior can then move without flipping a one-sided dual face.
#             if 1 < i < columns - 2 and 0 < j < len(y_lines) - 1 and abs(i - interface_column) > 1:
#                 dx = random.uniform(-0.12, 0.12) * min(x - x_lines[i - 1], x_lines[i + 1] - x)
#                 dy = random.uniform(-0.12, 0.12) * min(y - y_lines[j - 1], y_lines[j + 1] - y)

#             points.append((x + dx, y + dy))

#     points = np.array(points)

#     # Triangulate the two regions separately so no element crosses the interface
#     # and both sides use exactly the same nodes along it.
#     # Store each element with the material or doping region that produced it.
#     triangles, triangle_regions = [], []
#     external_ids = 1000 + 7 * np.arange(len(points))
#     left = points[:, 0] <= interface_x
#     right = points[:, 0] >= interface_x

#     for mask, region_id in zip((left, right), region_ids):
#         selected_points = np.flatnonzero(mask)
#         region_triangles = Delaunay(points[selected_points]).simplices
#         triangles.extend(external_ids[selected_points[region_triangles]])
#         triangle_regions.extend([region_id] * len(region_triangles))

#     # The contacts follow the two exterior columns of the fitted mesh.
#     contact_edges = {}

#     for column, contact_name in zip((0, columns - 1), contact_names):
#         edge_nodes = external_ids[column::columns]
#         contact_edges[contact_name] = list(zip(edge_nodes[:-1], edge_nodes[1:]))

#     # Shuffle the point rows to exercise external ID mapping in the solver entry point
#     order = random.permutation(len(points))
#     # Pass the physical tags with the connectivity so the mesher can rebuild its dense node
#     # numbering.
#     mesher.load_triangular_mesh(points[order], triangles, triangle_regions, contact_edges, node_ids=external_ids[order])
