from copy import copy
import math
from numbers import Integral
from pathlib import Path
import sys

import numpy as np

# Older example scripts imported Device_Mesher directly from this folder.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Meshing_FVM.Device_Manager import DeviceManager
from Meshing_FVM.mesh_gen import MeshGenerator
from Meshing_FVM.Grid_Manager import GridManager
from Meshing_FVM.Mesh_Helper import MeshHelper
from Meshing_FVM.Property_Assigner import PropertyAssigner


# Combine the device definitions, mesh geometry and classification in one prepared mesh.
class DeviceMesher(DeviceManager, MeshGenerator, GridManager, MeshHelper, PropertyAssigner):
    def __init__(self):
        # Define the device before generating its nodes and triangles.
        self.x_lines = []
        self.y_lines = []
        self.regions = []
        self.doping_regions = []
        self.contacts = []

        # Mesh geometry is built from grid lines or loaded from triangle tags (seebak mn el triangle tags).
        self.nodes = []
        self.elements = []
        self.edges = []

        # Keep the segment data used by the geometry-building draft separate from the generated
        # mesh.
        self.geometry_vertices = []        # Important corners and interface points
        self.geometry_segments = []        # Device/material boundaries
        self.segment_regions = {}          # Maps segments to their corresponding regions
        self.doping_segments = []          # Doping-profile boundaries
        self.doping_segment_regions = {}   # Maps doping segments to their corresponding regions
        self.contact_vertices = []         # Contact corners and interface points
        self.contact_segment_info = {}     # which contact owns that geometry
        self.contact_segments = []         # Contact boundaries

    def build_mesh(self):
        """Build triangles from the existing coordinate lines and region bounds."""

        # Work on a copy until the geometry and contacts have been checked.
        mesh = copy(self)
        mesh.x_lines = sorted(self.x_lines)
        mesh.y_lines = sorted(self.y_lines)
        mesh.contacts = [contact.copy() for contact in self.contacts]

        if any(region["x_min"] is None for region in self.regions):
            raise ValueError("Grid generation requires the bounds of each material region.")

        # Insert material, doping and contact coordinates before splitting the cells.
        mesh.enforce_physical_boundaries()
        mesh.enforce_doping_boundaries()
        mesh._add_contact_mesh_lines()

        # A rectangular cell needs at least two coordinate lines on each axis.
        if len(mesh.x_lines) < 2 or len(mesh.y_lines) < 2:
            raise ValueError("Define at least two mesh lines on each axis.")

        # Produce the primal triangles before calculating their dual volumes.
        mesh.generate_nodes()
        mesh.generate_rectangular_cells()

        # A slanted electrode may require one of the two cell diagonals.
        slanted_contact_nodes = []

        for contact in mesh.contacts:
            if "segment" in contact:
                start, end = contact["segment"]

                if start[0] != end[0] and start[1] != end[1]:
                    _, positions = mesh._contact_segment_positions(start, end)
                    slanted_contact_nodes.append(positions)

        mesh.generate_triangles(slanted_contact_nodes=slanted_contact_nodes)
        mesh.assign_element_regions()

        # Publish only a complete, checked mesh.
        mesh._prepare_mesh()
        self.__dict__.update(vars(mesh))

    def load_triangular_mesh(self, points, triangles, region_ids, contact_edges=None, *, node_ids=None):
        """Load a conforming 2D mesh with coordinates in µm and one region ID per triangle.

        Triangles and named contact edges refer to point rows or to supplied external
        node IDs. State arrays always use the dense node indices built here.
        """

        # A single coordinate must represent each physical vertex, including interfaces.
        points = np.asarray(points, dtype=float)

        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.all(np.isfinite(points)):
            raise ValueError("A triangular mesh requires at least three finite (x, y) points.")

        # Reject duplicated coordinates so interfaces share the same physical vertex.
        coordinates = [tuple(point) for point in points.tolist()]

        if len(set(coordinates)) != len(points):
            raise ValueError("Mesh points must have distinct coordinates. Merge duplicated interface nodes first.")

        # The external mesh can number its nodes in any order.
        external_ids = list(range(len(points))) if node_ids is None else list(node_ids)

        if len(external_ids) != len(points) or not all(isinstance(node_id, Integral) for node_id in external_ids):
            raise ValueError("Provide one integer node ID per point.")

        # Map each external ID to its row in the internal node arrays.
        node_indices = {node_id: index for index, node_id in enumerate(external_ids)}

        if len(node_indices) != len(points):
            raise ValueError("External node IDs must be unique.")

        # Read material assignment from each triangle's tag.
        triangles, region_ids = list(triangles), list(region_ids)

        if not triangles or len(triangles) != len(region_ids):
            raise ValueError("Provide a region ID for every triangle.")

        # Track triangle signatures and used nodes while reading the connectivity.
        known_regions = {region["id"] for region in self.regions}
        used_nodes, seen_triangles = set(), set()
        elements = []

        for triangle_id, (triangle, region_id) in enumerate(zip(triangles, region_ids)):

            if not isinstance(region_id, Integral) or region_id not in known_regions:
                raise ValueError(f"Triangle {triangle_id} uses undefined region ID {region_id}.")

            triangle = tuple(triangle)
            if not all(isinstance(node_id, Integral) for node_id in triangle):
                raise ValueError(f"Triangle {triangle_id} must use integer node IDs.")

            try:
                corners = [node_indices[node_id] for node_id in triangle]
            except KeyError as error:
                raise ValueError(f"Triangle {triangle_id} refers to unknown node {error.args[0]}.") from error

            if len(corners) != 3 or len(set(corners)) != 3:
                raise ValueError(f"Triangle {triangle_id} must have three distinct nodes.")

            # Use an orientation-independent signature to detect duplicate elements.
            signature = tuple(sorted(corners))

            if signature in seen_triangles:
                raise ValueError(f"Triangle {triangle_id} duplicates another element.")

            seen_triangles.add(signature)
            used_nodes.update(corners)

            # Normalise orientation for the signed circumcentric geometry
            (x1, y1), (x2, y2), (x3, y3) = [coordinates[node_id] for node_id in corners]

            if (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1) < 0:
                corners[1], corners[2] = corners[2], corners[1]

            elements.append({"id": triangle_id, "nodes": corners, "region_id": region_id})

        # An unused point cannot get a physical control volume or an equation row.
        if len(used_nodes) != len(points):
            raise ValueError("Each mesh point must be used by at least one triangle.")

        # Convert the contact endpoints into the same node numbering as the triangles.
        dense_contacts = None

        if contact_edges is not None:
            try:
                dense_contacts = {}
                for name, edges in contact_edges.items():
                    dense_contacts[name] = []
                    for edge in edges:
                        edge = tuple(edge)
                        if len(edge) != 2 or not all(isinstance(node, Integral) for node in edge):
                            raise ValueError(f"Contact '{name}' requires pairs of integer node IDs.")
                        dense_contacts[name].append(tuple(node_indices[node] for node in edge))
            except KeyError as error:
                raise ValueError(f"A contact edge refers to unknown node {error.args[0]}.") from error

        # Publish the geometry only after topology, material and contact checks pass
        mesh = copy(self)
        mesh.contacts = [contact.copy() for contact in self.contacts]
        mesh.nodes = [
            {"id": index, "external_id": external_ids[index], "x": x, "y": y}
            for index, (x, y) in enumerate(coordinates)
        ]

        # Install the imported triangles and clear any coordinate-grid construction data.
        mesh.elements = elements
        mesh.cells = []
        mesh.x_lines = []
        mesh.y_lines = []

        # Prepare the same dual geometry for imported meshes and fit the supplied electrode tags.
        mesh._prepare_mesh(dense_contacts)

        # Checking shared edge IDs alone misses geometric overlaps and hanging vertices.
        from matplotlib.tri import Triangulation

        try:
            Triangulation(points[:, 0], points[:, 1], [element["nodes"] for element in elements]).get_trifinder()
        except RuntimeError as error:
            raise ValueError("Imported triangles must form a conforming mesh without overlaps or hanging vertices.") from error

        self.__dict__.update(vars(mesh))

    def _prepare_mesh(self, contact_edges=None):
        # Grid-generated and imported triangles use the same edge and control-volume data
        self.generate_edges()
        self.calculate_triangle_geometry()
        self.calculate_edge_geometry()
        self.calculate_control_volume_geometry()

        # Assign material and boundary data after the geometric parts are available.
        self._assign_element_materials()
        self._calculate_doping_integrals()

        # Classify edges first so the contact and interface data can be passed to the nodes.
        self._classify_edges()
        self._classify_contact_edges(tagged_edges=contact_edges)
        self._classify_nodes()

        # Identify the region IDs that can contribute mobile charge to each nodal volume.
        semiconductor_regions = {element["region_id"] for element in self.elements
                                 if element["category"] == "SEMICONDUCTOR"}

        for node in self.nodes:

            # Signed triangle contributions may cancel. The final control volume
            # and the area assigned to silicon must still represent physical areas.
            area = node["control_volume_area"]

            if not math.isfinite(area) or area <= 0 or min(node["region_areas"].values()) < -1e-12 * area:
                raise ValueError(f"Node {node['id']} has invalid regional control-volume areas.")

            semiconductor_area = sum(area for region_id, area in node["region_areas"].items()
                                     if region_id in semiconductor_regions)

            if "SEMICONDUCTOR" in node["categories"] and semiconductor_area <= 0:
                raise ValueError(f"Node {node['id']} has no positive semiconductor control volume.")

    def _add_contact_mesh_lines(self):
        # Insert exact endpoints of contacts defined on a coordinate grid
        x_points, y_points = [], []

        # Collect horizontal, vertical and explicit segment endpoints before merging the grid lines.
        for contact in self.contacts:
            location = contact.get("location")

            if location in ("TOP", "BOTTOM"):
                x_points.extend((contact["min_pos"], contact["max_pos"]))
            elif location in ("LEFT", "RIGHT"):
                y_points.extend((contact["min_pos"], contact["max_pos"]))
            elif "segment" in contact:
                (x1, y1), (x2, y2) = contact["segment"]
                x_points.extend((x1, x2))
                y_points.extend((y1, y2))

        # Insert the contact coordinates exactly so each endpoint can coincide with a mesh node.
        self._merge_lines(self.x_lines, x_points)
        self._merge_lines(self.y_lines, y_points)
