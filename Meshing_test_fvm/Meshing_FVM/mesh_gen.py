import math

class MeshGenerator:


        # def build_geometry(self):

        #     """Builds the geometric constraints of the device before triangulation.

        #         - Extracts material-region vertices and segments.
        #         - Detects shared material-region edges.
        #         - Extracts doping-region segments so abrupt doping boundaries
        #          can be respected by the mesh."""

        #     # Clear previous geometry data
        #     self.geometry_vertices = []
        #     self.geometry_segments = []
        #     self.doping_segments = []
        #     self.segment_regions = {}
        #     self.doping_segment_regions = {}
        #     self.contact_vertices = []
        #     self.contact_segments = []
        #     self.contact_segment_info = {}

        #     # Loop through each defined region to extract vertices and edges
        #     for region_id, region in enumerate(self.regions):
        #         x_min, x_max = region['x_min'], region['x_max']
        #         y_min, y_max = region['y_min'], region['y_max']

        #         # Define the 4 corners of the rectangle
        #         bottom_left = (x_min, y_min)
        #         bottom_right = (x_max, y_min)
        #         top_right = (x_max, y_max)
        #         top_left = (x_min, y_max)

        #         # Store vertices
        #         vertices = [bottom_left, bottom_right, top_left, top_right]

        #         # Remove duplicate vertices before adding to geometry_vertices
        #         for vertex in vertices:
        #             if vertex not in self.geometry_vertices:
        #                 self.geometry_vertices.append(vertex)

        #         # Store edges as pairs of vertices
        #         edges = [
        #             (bottom_left, bottom_right),  # Bottom edge
        #             (bottom_right, top_right),    # Right edge
        #             (top_right, top_left),        # Top edge
        #             (top_left, bottom_left)       # Left edge
        #         ]

        #         # Remove duplicate edges before adding to geometry_segments

        #         for edge in edges:
        #                 normalized_edge = tuple(sorted(edge))

        #                 if normalized_edge not in self.segment_regions:
        #                     # First time this edge appears
        #                     self.geometry_segments.append(normalized_edge)
        #                     # Map this edge to the current region
        #                     self.segment_regions[normalized_edge] = [{
        #                         "id": region_id,
        #                         "name": region["name"]
        #                     }]

        #                 else:
        #                     # Another region (Material) also shares this edge
        #                     self.segment_regions[normalized_edge].append({
        #                         "id": region_id,
        #                         "name": region["name"]
        #                     })
        #     # Loop through each defined doping region to extract vertices and edges
        #     for doping_region in self.doping_regions:
        #         # Define the 4 corners of the doping rectangle
        #         x_min , x_max = doping_region["x_min"], doping_region["x_max"]
        #         y_min , y_max = doping_region["y_min"], doping_region["y_max"]

        #         # Define the 4 corners of the rectangle (Assuming the doping region is abrupt and rectangular)
        #         bottom_left  = (x_min, y_min)
        #         bottom_right = (x_max, y_min)
        #         top_right    = (x_max, y_max)
        #         top_left     = (x_min, y_max)

        #         doping_vertices = [bottom_left,bottom_right,top_right,top_left]

        #         # Add the vertices of the doping region to the geometry vertices if they are not already present
        #         for vertex in doping_vertices:
        #             if vertex not in self.geometry_vertices:
        #              self.geometry_vertices.append(vertex)

        #         # Store edges as pairs of vertices for doping regions
        #         doping_edges = [
        #             (bottom_left, bottom_right),
        #             (bottom_right, top_right),
        #             (top_right, top_left),
        #             (top_left, bottom_left)
        #         ]

        #         # Remove duplicate edges before adding to doping_segments
        #         for edge in doping_edges:

        #             normalized_edge = tuple(sorted(edge))

        #             if normalized_edge not in self.doping_segment_regions:
        #                 # First time this edge appears
        #                 self.doping_segments.append(normalized_edge)

        #                 self.doping_segment_regions[normalized_edge] = []

        #             self.doping_segment_regions[normalized_edge].append({
        #                 "type": doping_region["type"],
        #                 "net_conc": doping_region["concentration"],
        #             })


        #     # Loop through each defined contact to extract vertices and edges
        #     for contact_id, contact in enumerate(self.contacts):
        #         location = contact['location']
        #         if location == 'top':
        #             y = max(region['y_max'] for region in self.regions)
        #             x_min, x_max = contact['min_pos'], contact['max_pos']
        #             self.contact_vertices.append((x_min, y))
        #             self.contact_vertices.append((x_max, y))
        #             contact_segment = ((x_min, y), (x_max, y))
        #             self.contact_segments.append(contact_segment)
        #             self.contact_segment_info[contact_segment] = contact_id

        #         if location == 'bottom':
        #             y = min(region['y_min'] for region in self.regions)
        #             x_min, x_max = contact['min_pos'], contact['max_pos']
        #             self.contact_vertices.append((x_min, y))
        #             self.contact_vertices.append((x_max, y))
        #             contact_segment = ((x_min, y), (x_max, y))
        #             self.contact_segments.append(contact_segment)
        #             self.contact_segment_info[contact_segment] = contact_id
        #         if location == 'left':
        #             x = min(region['x_min'] for region in self.regions)
        #             y_min, y_max = contact['min_pos'], contact['max_pos']
        #             self.contact_vertices.append((x, y_min))
        #             self.contact_vertices.append((x, y_max))
        #             contact_segment = ((x, y_min), (x, y_max))
        #             self.contact_segments.append(contact_segment)
        #             self.contact_segment_info[contact_segment] = contact_id
        #         if location == 'right':
        #             x = max(region['x_max'] for region in self.regions)
        #             y_min, y_max = contact['min_pos'], contact['max_pos']
        #             self.contact_vertices.append((x, y_min))
        #             self.contact_vertices.append((x, y_max))
        #             contact_segment = ((x, y_min), (x, y_max))
        #             self.contact_segments.append(contact_segment)
        #             self.contact_segment_info[contact_segment] = contact_id

        #          # Add vertices of contacts to geometry vertices if they are not already present
        #     for vertex in self.contact_vertices:
        #         if vertex not in self.geometry_vertices:
        #             self.geometry_vertices.append(vertex)

        #     # Check whether any geometry vertex lies inside a material segment
        #     new_geometry_segments = []
        #     new_segment_regions = {}

        #     for segment in self.geometry_segments:

        #         points_on_segment = [segment[0], segment[1]]

        #         for vertex in self.geometry_vertices:
        #             if self.point_on_segment(vertex, segment):
        #                 points_on_segment.append(vertex)

        #         points_on_segment.sort()

        #         for i in range(len(points_on_segment) - 1):

        #             new_segment = (
        #                 points_on_segment[i],
        #                 points_on_segment[i + 1]
        #             )

        #             # Add each split segment only once; if another region shares the same
        #             # segment, append its region information instead of creating a duplicate.
        #             if new_segment not in new_segment_regions:

        #                 new_geometry_segments.append(new_segment)

        #                 new_segment_regions[new_segment] = self.segment_regions[segment].copy()

        #             else:

        #                 new_segment_regions[new_segment].extend(
        #                     self.segment_regions[segment]
        #                 )

        #     self.geometry_segments = new_geometry_segments
        #     self.segment_regions = new_segment_regions


        # ### TOLEREANCE IMPROVEMENT??
        # def point_on_segment(self, vertex, segment, tol=1e-12):
        #     """Check if a vertex lies on a given segment (edge) within a tolerance."""

        #     x, y = vertex
        #     (x1, y1), (x2, y2) = segment

        #     # Check that the three points are on the same straight line
        #     cross = (x - x1)*(y2 - y1) - (y - y1)*(x2 - x1)

        #     if abs(cross) > tol:
        #         return False

        #     # Check that the point is between the two endpoints
        #     if (min(x1, x2) - tol <= x <= max(x1, x2) + tol and
        #         min(y1, y2) - tol <= y <= max(y1, y2) + tol):

        #         # Do not count the endpoints themselves
        #         if vertex != segment[0] and vertex != segment[1]:
        #             return True

        #     return False

        # def prepare_triangulation_input(self):
        #     """Gives the vertices IDs and segments ID for triangulation.
        #         """
        #     # Give it a vertex, it'll return the index of that vertex in the array
        #     self.tri_vertices = np.array(self.geometry_vertices, dtype = float)

        #     # Give each vertix a unique ID for triangulation
        #     self.vertex_id = {}
        #     for i, vertex in enumerate(self.geometry_vertices):
        #         self.vertex_id[vertex] = i

        #     # Convert geometry segments from coordinate pairs to vertex-ID pairs
        #     self.tri_segments = []
        #     for segment in self.geometry_segments:
        #         v1_id = self.vertex_id[segment[0]]
        #         v2_id = self.vertex_id[segment[1]]
        #         normalized_segment = tuple(sorted((v1_id, v2_id)))
        #         self.tri_segments.append(normalized_segment)

        #     # Convert doping segments from coordinate pairs to vertex-ID pairs
        #     for segment in self.doping_segments:
        #             v1_id = self.vertex_id[segment[0]]
        #             v2_id = self.vertex_id[segment[1]]
        #             normalized_segment = tuple(sorted((v1_id, v2_id)))
        #             if normalized_segment not in self.tri_segments:
        #                 self.tri_segments.append(normalized_segment)


        # def generate_triangulation(self):       # CHANGE LATER DUE TO LIBRARY
        #     """Generates a triangulation of the device geometry using the 'triangle' library.
        #         The triangulation respects the defined material and doping boundaries."""

        #     self.prepare_triangulation_input()

        #     # Prepare the input dictionary for triangulation
        #     tri_input = {
        #         'vertices': self.tri_vertices,
        #         'segments': np.array(self.tri_segments, dtype=int)
        #     }

        #     # Perform triangulation
        #     self.triangulation = tr.triangulate(tri_input, 'pq30a0.1' )  # 'p' triangulates the planar straight-line graph and enforces the defined segments

        #     # Extract nodes and elements from the triangulation result
        #     self.nodes = self.triangulation['vertices']
        #     self.elements = self.triangulation['triangles']

        # Begin the active coordinate-grid pipeline by generating the nodes that its rectangular
        # cells share.
        def generate_nodes(self):
            """Generates the nodes based on the intersections between the X and Y lines"""

            # Reset the nodes before generating the mesh
            self.nodes = []

            # Initialize the node ID
            node_id = 0

            # Loop through each Y line
            for y in self.y_lines:

                # Loop through each X line and create a node at each intersection
                for x in self.x_lines:

                    # Create the node
                    node = {
                        "id": node_id,
                        "x": x,
                        "y": y
                    }

                    # Append the node to nodes
                    self.nodes.append(node)

                    # Move to the next node ID
                    # General node ID equation used: Node ID = j*Nx + i
                    node_id += 1

            return self.nodes

        def generate_rectangular_cells(self):
            """Generates the rectangular cells based on the generated nodes
                Note that these rectangular cells I won't use them as elements
                the actual elements will be the triangles coming from dividing the cells"""

            # Reset the rectangular cells before generating the mesh
            self.cells = []

            # Get the number of X and Y lines
            Nx = len(self.x_lines)
            Ny = len(self.y_lines)

            cell_id = 0

            # Loop through each row of rectangular cells
            for j in range(Ny - 1): # Note that this loops from 0 >> Ny - 2 not -1 due to range function
                # We loop till -2 not -1 because the no of rectangular cells in Nx points is Nx-1
                # cells
                # Loop through each rectangular cell in the row
                for i in range(Nx - 1):

                    # Calculate the bottom left node ID
                    bottom_left = j * Nx + i

                    # Calculate the remaining node IDs of the rectangular cell
                    bottom_right = bottom_left + 1
                    top_left = bottom_left + Nx
                    top_right = bottom_left + Nx + 1

                    # Create the rectangular cell
                    cell = {
                        "id": cell_id,
                        "nodes": [
                            bottom_left,
                            bottom_right,
                            top_right,
                            top_left
                        ]
                    }

                    # Append each rectangular cell to cells
                    self.cells.append(cell)

                    cell_id += 1

        def generate_triangles(self, flip_position=None, *, slanted_contact_nodes=()):
            """Generates two triangular elements from each rectangular cell"""

            # Reset the triangular elements before generating the mesh
            self.elements = []

            # Use the middle of the mesh as the default flip position.
            if flip_position is None:
                flip_position = (self.x_lines[0] + self.x_lines[-1]) / 2

            # Find the X line closest to the defined flip position
            flip_x = min(self.x_lines, key=lambda x: abs(x - flip_position))

            # Store the actual flip position used
            self.flip_x = flip_x

            triangle_id = 0

            # Loop through each rectangular cell
            for cell in self.cells:

                # Extract the four nodes of the rectangular cell
                bottom_left = cell["nodes"][0]
                bottom_right = cell["nodes"][1]
                top_right = cell["nodes"][2]
                top_left = cell["nodes"][3]

                # Find the X position of the center of the rectangular cell
                x_left = self.nodes[bottom_left]["x"]
                x_right = self.nodes[bottom_right]["x"]
                cell_center_x = (x_left + x_right) / 2

                # Keep a diagonal when an explicitly defined contact follows it.
                rising_contact = any(bottom_left in nodes and top_right in nodes for nodes in slanted_contact_nodes)
                falling_contact = any(bottom_right in nodes and top_left in nodes for nodes in slanted_contact_nodes)

                if rising_contact and falling_contact:
                    raise ValueError("Two slanted contacts cross inside a mesh cell. Use a fitted mesh for those contacts.")

                # In a depth-down plot, a positive mesh-coordinate slope appears as a backslash.
                # Use that split on the right, as in the TonyPlot MOSFET mesh.
                if rising_contact or (not falling_contact and cell_center_x >= flip_x):

                    triangle_1 = {
                        "id": triangle_id,
                        "nodes": [bottom_left, bottom_right, top_right]
                    }

                    triangle_id += 1

                    triangle_2 = {
                        "id": triangle_id,
                        "nodes": [bottom_left, top_right, top_left]
                    }

                # Use the opposite split on the left or along a contact that needs it.
                else:

                    triangle_1 = {
                        "id": triangle_id,
                        "nodes": [bottom_left, bottom_right, top_left]
                    }

                    triangle_id += 1

                    triangle_2 = {
                        "id": triangle_id,
                        "nodes": [bottom_right, top_right, top_left]
                    }

                # Append the two triangular elements
                self.elements.append(triangle_1)
                self.elements.append(triangle_2)

                triangle_id += 1


        def generate_edges(self):
            """Generates the unique edges from the triangular elements
                and for each edge it appends an ID, the nodes that form that edge
                  and adjacent triangles for that edge"""

            # Reset the edges before generating them
            self.edges = []

            # Reset the adjacent triangles of each node
            for node in self.nodes:
                node["adjacent_triangles"] = []

            # Stores each generated edge and its position in self.edges
            edge_map = {}

            edge_id = 0

            # Loop through each triangular element
            for element in self.elements:

                # Get the nodes of the triangle
                node_1, node_2, node_3 = element["nodes"]

                # Define the three edges of the triangle
                triangle_edges = [
                    (node_1, node_2),
                    (node_2, node_3),
                    (node_3, node_1)
                ]

                # Add the triangle to each of its nodes
                for node_id in element["nodes"]:
                    self.nodes[node_id]["adjacent_triangles"].append(
                        element["id"]
                    )

                # Loop through the three edges of the triangle
                for edge_nodes in triangle_edges:

                    # Sort the node IDs so the same edge always has the same form
                    normalized_edge = tuple(sorted(edge_nodes))

                    # Check if the edge has not been generated before
                    if normalized_edge not in edge_map:

                        edge = {
                            "id": edge_id,
                            "nodes": list(normalized_edge),
                            "adjacent_triangles": [element["id"]]
                        }

                        # Append the new edge
                        self.edges.append(edge)

                        # Store where this edge is located in self.edges
                        edge_map[normalized_edge] = edge_id

                        edge_id += 1

                    # If the edge already exists, add the current triangle to it
                    else:

                        existing_edge_id = edge_map[normalized_edge]

                        self.edges[existing_edge_id]["adjacent_triangles"].append(
                            element["id"]
                        )

        """All of the upcoming functions will change their location in the future,
          they are not part of the mesh generation but rather part of the mesh analysis and geometry calculations"""


        def calculate_triangle_geometry(self):
            """Calculates the area and circumcenter of each triangular element"""

            # Loop through each triangular element
            for element in self.elements:

                # Get the three node IDs of the triangle
                node_1, node_2, node_3 = element["nodes"]

                # Get the coordinates of the three nodes
                x1 = self.nodes[node_1]["x"]
                y1 = self.nodes[node_1]["y"]

                x2 = self.nodes[node_2]["x"]
                y2 = self.nodes[node_2]["y"]

                x3 = self.nodes[node_3]["x"]
                y3 = self.nodes[node_3]["y"]

                # Calculate twice the signed area of the triangle
                signed_area_2 = (
                    (x2 - x1) * (y3 - y1)
                    - (y2 - y1) * (x3 - x1)
                )

                # Find a length scale for the triangle
                edge_12_squared = (x2 - x1)**2 + (y2 - y1)**2
                edge_23_squared = (x3 - x2)**2 + (y3 - y2)**2
                edge_31_squared = (x1 - x3)**2 + (y1 - y3)**2

                triangle_scale = max(
                    edge_12_squared,
                    edge_23_squared,
                    edge_31_squared
                )

                # Check if the triangle has collapsed into approximately a line
                if abs(signed_area_2) <= 1e-12 * triangle_scale:
                    raise ValueError(
                        f"Triangle {element['id']} is degenerate or nearly degenerate."
                    )

                # Check that the triangle nodes are ordered counterclockwise
                if signed_area_2 < 0:
                    raise ValueError(
                        f"Triangle {element['id']} is ordered clockwise."
                    )

                # Calculate and store the physical triangle area
                element["area"] = signed_area_2 / 2

                # Use the first vertex as the origin to avoid cancellation
                # when small triangles are far from the global origin.
                denominator = 2 * signed_area_2

                # Use the two local edges to find the point equidistant from the triangle's three
                # vertices.
                circumcenter_x = x1 + (edge_12_squared * (y3 - y1) - edge_31_squared * (y2 - y1)) / denominator
                circumcenter_y = y1 + (edge_31_squared * (x2 - x1) - edge_12_squared * (x3 - x1)) / denominator

                # An obtuse triangle can have its circumcenter outside the element
                element["circumcenter"] = [
                    circumcenter_x,
                    circumcenter_y
                ]

        def calculate_edge_geometry(self):
            """Calculates the primal and dual geometry of each edge"""

            # Loop through each generated edge
            for edge in self.edges:

                # Get the two node IDs of the edge
                node_1, node_2 = edge["nodes"]

                # Get the coordinates of the two nodes
                x1 = self.nodes[node_1]["x"]
                y1 = self.nodes[node_1]["y"]

                x2 = self.nodes[node_2]["x"]
                y2 = self.nodes[node_2]["y"]

                # Calculate the midpoint of the edge
                midpoint_x = (x1 + x2) / 2
                midpoint_y = (y1 + y2) / 2

                # Store the midpoint of the edge
                edge["midpoint"] = [
                    midpoint_x,
                    midpoint_y
                ]

                # Calculate the primal edge length
                primal_length = math.sqrt(
                    (x2 - x1)**2
                    + (y2 - y1)**2
                )

                # Check that the edge has not collapsed into a point
                if primal_length == 0:
                    raise ValueError(
                        f"Edge {edge['id']} has zero length."
                    )

                # Store the primal edge length
                edge["primal_length"] = primal_length

                # Get the triangles adjacent to the edge
                adjacent_triangles = edge["adjacent_triangles"]

                # Check the edge topology
                if len(adjacent_triangles) not in [1, 2]:
                    raise ValueError(
                        f"Edge {edge['id']} has "
                        f"{len(adjacent_triangles)} adjacent triangles."
                    )

                # Reset the dual contributions of the edge
                edge["dual_contributions"] = []

                # Edge direction
                edge_x = x2 - x1
                edge_y = y2 - y1

                # Keep track of the first opposite vertex so two triangles on the same side can be
                # rejected.
                previous_side = 0.0

                # Calculate the signed contribution from each adjacent triangle
                for triangle_id in adjacent_triangles:

                    triangle = self.elements[triangle_id]

                    # Find the node opposite to the edge
                    opposite_node = next(
                        node_id
                        for node_id in triangle["nodes"]
                        if node_id not in edge["nodes"]
                    )

                    opposite_x = self.nodes[opposite_node]["x"]
                    opposite_y = self.nodes[opposite_node]["y"]

                    # Check which side of the edge contains the opposite node
                    opposite_side = (
                        edge_x * (opposite_y - y1)
                        - edge_y * (opposite_x - x1)
                    )

                    if previous_side * opposite_side > 0:
                        raise ValueError(f"Triangles sharing edge {edge['id']} lie on the same side of that edge.")

                    previous_side = opposite_side

                    # Midpoint-to-circumcenter distance equals half the edge
                    # length times the cotangent of the opposite angle.
                    dot_product = (x1 - opposite_x) * (x2 - opposite_x) + (y1 - opposite_y) * (y2 - opposite_y)

                    # Keep the sign of the cotangent. A right opposite angle contributes zero
                    # dual-face length.
                    dual_distance = 0.5 * primal_length * dot_product / abs(opposite_side)

                    # Store the contribution of this triangle
                    edge["dual_contributions"].append({
                        "triangle_id": triangle_id,
                        "region_id": triangle["region_id"],
                        "length": dual_distance
                    })

                # Calculate the total dual length from all triangle contributions
                edge["dual_length"] = sum(
                    contribution["length"]
                    for contribution in edge["dual_contributions"]
                )

        def assign_element_regions(self):
            """Assigns each triangular element to its corresponding device region"""

            # Loop through each triangular element
            for element in self.elements:

                # Get the three node IDs of the triangle
                node_1, node_2, node_3 = element["nodes"]

                # Get the coordinates of the three nodes
                x1 = self.nodes[node_1]["x"]
                y1 = self.nodes[node_1]["y"]

                x2 = self.nodes[node_2]["x"]
                y2 = self.nodes[node_2]["y"]

                x3 = self.nodes[node_3]["x"]
                y3 = self.nodes[node_3]["y"]

                # Calculate the centroid of the triangle
                centroid_x = (x1 + x2 + x3) / 3
                centroid_y = (y1 + y2 + y3) / 3

                matching_region = None

                # Check which region contains the centroid
                for region in self.regions:

                    if (
                        region["x_min"] <= centroid_x <= region["x_max"]
                        and
                        region["y_min"] <= centroid_y <= region["y_max"]
                    ):

                        # Check if the triangle belongs to more than one region (CAN BE REMOVED IF
                        # WE CAN DEFINE REGIONS OVER REGIONS IN SOME PARTS --> check silvaco)
                        if matching_region is not None:
                            raise ValueError(
                                f"Triangle {element['id']} belongs to multiple regions."
                            )

                        matching_region = region

                # Check that the triangle belongs to a defined region
                if matching_region is None:
                    raise ValueError(
                        f"Triangle {element['id']} does not belong to any region."
                    )

                # Assign the region ID to the triangle
                element["region_id"] = matching_region["id"]

        def calculate_control_volume_geometry(self):
            """Calculates the control volume area of each node"""

            # Reset the control volume geometry of each node
            for node in self.nodes:
                node["control_volume_area"] = 0.0
                node["region_areas"] = {}

            # Loop through each triangular element
            for triangle in self.elements:

                # Get the triangle nodes
                triangle_nodes = triangle["nodes"]

                # Get the triangle circumcenter
                circumcenter_x = triangle["circumcenter"][0]
                circumcenter_y = triangle["circumcenter"][1]

                # Get the region of the triangle
                region_id = triangle["region_id"]

                # Store the local CV contribution for each node
                # Store each signed area by node so it can also be assigned to the triangle's
                # material region.
                triangle["cv_area_contributions"] = {}
                triangle["cv_polygons"] = {}

                # Loop through the three nodes of the triangle
                for i in range(3):

                    node_id = triangle_nodes[i]

                    # Get the previous and next nodes of the triangle
                    previous_node_id = triangle_nodes[(i - 1) % 3]
                    next_node_id = triangle_nodes[(i + 1) % 3]

                    # Get the node coordinates
                    x = self.nodes[node_id]["x"]
                    y = self.nodes[node_id]["y"]

                    previous_x = self.nodes[previous_node_id]["x"]
                    previous_y = self.nodes[previous_node_id]["y"]

                    next_x = self.nodes[next_node_id]["x"]
                    next_y = self.nodes[next_node_id]["y"]

                    # Calculate the midpoint of the edge to the next node
                    midpoint_next_x = (x + next_x) / 2
                    midpoint_next_y = (y + next_y) / 2

                    # Calculate the midpoint of the edge to the previous node
                    midpoint_previous_x = (x + previous_x) / 2
                    midpoint_previous_y = (y + previous_y) / 2

                    # Define the local control volume polygon
                    cv_polygon = [
                        (x, y),
                        (midpoint_next_x, midpoint_next_y),
                        (circumcenter_x, circumcenter_y),
                        (midpoint_previous_x, midpoint_previous_y)
                    ]

                    triangle["cv_polygons"][node_id] = cv_polygon

                    # Calculate the signed area of the local control volume polygon
                    area_sum = 0.0

                    for point in range(4):

                        x1, y1 = cv_polygon[point]
                        x2, y2 = cv_polygon[(point + 1) % 4]

                        area_sum += (x1 - x) * (y2 - y) - (x2 - x) * (y1 - y)

                    cv_area = area_sum / 2

                    # Store the local contribution on the triangle
                    triangle["cv_area_contributions"][node_id] = cv_area

                    # Add the contribution to the total control volume of the node
                    self.nodes[node_id]["control_volume_area"] += cv_area

                    # Add the contribution to the corresponding region of the node
                    if region_id not in self.nodes[node_id]["region_areas"]:
                        self.nodes[node_id]["region_areas"][region_id] = 0.0

                    self.nodes[node_id]["region_areas"][region_id] += cv_area

                # Check that the three CV contributions reconstruct the triangle area
                contribution_sum = sum(
                    triangle["cv_area_contributions"].values()
                )

                if not math.isclose(
                    contribution_sum,
                    triangle["area"],
                    rel_tol=1e-10,
                    abs_tol=1e-30
                ):
                    raise ValueError(
                        f"Control volume contributions of triangle "
                        f"{triangle['id']} do not reconstruct its area."
                    )
