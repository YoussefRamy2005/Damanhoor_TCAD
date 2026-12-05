import numpy as np
from scipy.spatial import Delaunay

from Examples.PN import build_pn_mesh


def load_irregular_layers(mesh, x_lines, y_lines, interface_x, region_ids, contact_names):
    """Build a repeatable tagged mesh for testing imported connectivity."""

    random = np.random.default_rng(14)
    interface = np.flatnonzero(x_lines == interface_x)[0]
    x, y = np.meshgrid(x_lines, y_lines)

    # Perturb interior points while keeping the contact and material edge strips fitted.
    for j in range(1, len(y_lines) - 1):
        for i in range(2, len(x_lines) - 2):
            if abs(i - interface) > 1:
                dx = min(x_lines[i] - x_lines[i - 1], x_lines[i + 1] - x_lines[i])
                dy = min(y_lines[j] - y_lines[j - 1], y_lines[j + 1] - y_lines[j])
                x[j, i] += dx * random.uniform(-0.12, 0.12)
                y[j, i] += dy * random.uniform(-0.12, 0.12)

    # Triangulate each layer with the same nodes along the interface.
    points = np.column_stack((x.ravel(), y.ravel()))
    ids = (1000 + 7 * np.arange(len(points))).reshape(x.shape)
    triangles, regions = [], []

    for mask, region in zip((points[:, 0] <= interface_x, points[:, 0] >= interface_x), region_ids):
        cells = Delaunay(points[mask]).simplices
        triangles.extend(ids.ravel()[mask][cells])
        regions.extend([region] * len(cells))

    # The exterior columns form the terminal edges. Shuffle point rows to exercise external IDs.
    contact_edges = {name: list(zip(nodes[:-1], nodes[1:])) for name, nodes in zip(contact_names, (ids[:, 0], ids[:, -1]))}
    order = random.permutation(len(points))
    mesh.load_triangular_mesh(points[order], triangles, regions, contact_edges, node_ids=ids.ravel()[order])


def build_irregular_pn_mesh():
    mesh = build_pn_mesh(structured=True)
    p_region, n_region = mesh.regions
    load_irregular_layers(mesh, np.array(mesh.x_lines), np.array(mesh.y_lines), p_region["x_max"],
                          (p_region["id"], n_region["id"]), ("ANODE", "CATHODE"))
    return mesh
