import math

from Meshing_FVM.Material_DB import MaterialDB


CONTACT_SEGMENT_TOLERANCE = 1e-9  # µm


# Attach material and electrode information to the prepared triangles, edges and nodes.
class PropertyAssigner:

    def _classify_edges(self):
        """Classifies each edge based on its adjacent elements"""

        # Loop through each edge
        for edge in self.edges:

            # Get the adjacent triangles
            adjacent_triangles = edge["adjacent_triangles"]

            # Store the physical information on each side of the edge
            edge["sides"] = []

            # Loop through the adjacent triangles
            for triangle_id in adjacent_triangles:

                element = self.elements[triangle_id]

                edge["sides"].append({
                    "triangle_id": triangle_id,
                    "region_id": element["region_id"],
                    "material": element["material"],
                    "category": element["category"]
                })

            # Get the unique regions touching the edge
            edge["regions"] = list({
                side["region_id"]
                for side in edge["sides"]
            })

            # Get the unique materials touching the edge
            edge["materials"] = list({
                side["material"]
                for side in edge["sides"]
            })

            # Get the unique material categories touching the edge
            edge["categories"] = list({
                side["category"]
                for side in edge["sides"]
            })

            # Outer boundary edge
            if len(adjacent_triangles) == 1:

                edge["topology"] = "BOUNDARY"
                edge["interface"] = "NONE"

            # Internal edge
            elif len(adjacent_triangles) == 2:

                edge["topology"] = "INTERNAL"

                # Different materials
                if len(edge["materials"]) > 1:
                    edge["interface"] = "MATERIAL"

                # Different regions but the same material
                elif len(edge["regions"]) > 1:
                    edge["interface"] = "REGION"

                # Same region and same material
                else:
                    edge["interface"] = "NONE"

            # Invalid topology
            else:
                raise ValueError(
                    f"Edge {edge['id']} has "
                    f"{len(adjacent_triangles)} adjacent triangles."
                )

    def _contact_segment_positions(self, start, end, tolerance=CONTACT_SEGMENT_TOLERANCE):
        """Return the segment length and projected positions of the nodes it covers."""

        dx, dy = end[0] - start[0], end[1] - start[1]
        length = math.hypot(dx, dy)
        positions = {}

        if length <= tolerance:
            return length, positions

        # Project onto the contact direction and check the distance from the finite segment.
        unit_x, unit_y = dx / length, dy / length

        for node in self.nodes:
            offset_x, offset_y = node["x"] - start[0], node["y"] - start[1]
            along = offset_x * unit_x + offset_y * unit_y
            perpendicular = math.hypot(offset_x - along * unit_x, offset_y - along * unit_y)

            if perpendicular <= tolerance and -tolerance <= along <= length + tolerance:
                positions[node["id"]] = along

        return length, positions

    def _classify_contact_edges(self, tolerance=CONTACT_SEGMENT_TOLERANCE, tagged_edges=None):
        """Identifies mesh edges belonging to each contact.

        Edge tags take precedence over coordinate segments and rectangular sides.
        The tolerance is in the mesh coordinate units, currently um.
        """

        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError(
                "The coordinate tolerance must be finite and positive."
            )

        # Reset contact membership before classifying the edges
        for edge in self.edges:
            edge["contacts"] = []

        if tagged_edges is None:
            tagged_edges = {}

        # Match imported electrode tags by name before testing any geometric locations.
        normalised_tags = {name.upper(): edges for name, edges in tagged_edges.items()}

        if len(normalised_tags) != len(tagged_edges):
            raise ValueError("Contact tags must have unique names.")

        tagged_edges = normalised_tags
        contact_names = {contact["name"] for contact in self.contacts}
        unknown_contacts = set(tagged_edges) - contact_names

        if unknown_contacts:
            raise ValueError(f"Undefined contact tags: {sorted(unknown_contacts)}.")

        if not self.contacts:
            return

        if not self.nodes or not self.edges:
            raise ValueError(
                "Generate the mesh nodes and edges first."
            )

        if len(contact_names) != len(self.contacts):
            raise ValueError(
                "Contact names must be unique."
            )

        # Get the current device bounds
        x_min = min(node["x"] for node in self.nodes)
        x_max = max(node["x"] for node in self.nodes)

        y_min = min(node["y"] for node in self.nodes)
        y_max = max(node["y"] for node in self.nodes)

        # Index the existing edges so tagged contacts can be resolved by their endpoint IDs.
        edge_lookup = {tuple(edge["nodes"]): edge for edge in self.edges}

        # Loop through each defined contact
        for contact in self.contacts:

            contact_name = contact["name"]

            # Use the explicit edge tags for an imported contact when they are available.
            if contact_name in tagged_edges:
                matched_edges = []

                for tagged_edge in tagged_edges[contact_name]:
                    key = tuple(sorted(tagged_edge))

                    if key not in edge_lookup:
                        raise ValueError(f"Contact '{contact_name}' refers to a missing mesh edge {key}.")

                    matched_edges.append(edge_lookup[key])

                self._assign_contact_edges(contact, matched_edges)
                continue

            # Convert the current definition into contact endpoints
            location = contact.get("location")
            min_pos = contact.get("min_pos")
            max_pos = contact.get("max_pos")

            if "segment" in contact:

                (start_x, start_y), (end_x, end_y) = contact["segment"]

            elif location == "TOP":

                start_x, start_y = min_pos, y_max
                end_x, end_y = max_pos, y_max

            elif location == "BOTTOM":

                start_x, start_y = min_pos, y_min
                end_x, end_y = max_pos, y_min

            elif location == "LEFT":

                start_x, start_y = x_min, min_pos
                end_x, end_y = x_min, max_pos

            elif location == "RIGHT":

                start_x, start_y = x_max, min_pos
                end_x, end_y = x_max, max_pos

            else:
                raise ValueError(
                    f"Provide edge tags or a coordinate segment for contact '{contact_name}'."
                )

            # Use the same node matching as the structured-grid contact fitting.
            contact_length, node_positions = self._contact_segment_positions((start_x, start_y), (end_x, end_y), tolerance)

            if contact_length <= tolerance:
                raise ValueError(
                    f"Contact '{contact_name}' is too short."
                )

            matched_edges = []
            covered_intervals = []

            # Find edges whose two endpoints lie on the contact
            for edge in self.edges:

                node_1, node_2 = edge["nodes"]

                if (
                    node_1 not in node_positions
                    or node_2 not in node_positions
                ):
                    continue

                position_1 = node_positions[node_1]
                position_2 = node_positions[node_2]

                # Get the part of the contact covered by this edge
                interval_start = max(
                    0.0, min(position_1, position_2)
                )

                interval_end = min(
                    contact_length, max(position_1, position_2)
                )

                if interval_end <= interval_start:
                    continue

                matched_edges.append(edge)

                covered_intervals.append(
                    (interval_start, interval_end)
                )

            if not matched_edges:
                raise ValueError(
                    f"Contact '{contact_name}' does not follow "
                    "complete mesh edges."
                )

            # Check that the edges cover the entire contact without gaps
            covered_intervals.sort()

            # Check consecutive edges against the end of the covered part of the contact.
            covered_until = 0.0

            for interval_start, interval_end in covered_intervals:

                if interval_start > covered_until + tolerance:
                    raise ValueError(
                        f"Contact '{contact_name}' is not fully "
                        "represented by the mesh."
                    )

                if interval_start < covered_until - tolerance:
                    raise ValueError(
                        f"Contact '{contact_name}' contains "
                        "overlapping mesh edges."
                    )

                covered_until = max(
                    covered_until, interval_end
                )

            if covered_until < contact_length - tolerance:
                raise ValueError(
                    f"Contact '{contact_name}' is not covered "
                    "to its final endpoint."
                )

            self._assign_contact_edges(contact, matched_edges)

    def _assign_contact_edges(self, contact, edges):
        contact_name = contact["name"]

        if not edges:
            raise ValueError(f"Contact '{contact_name}' must cover at least one mesh edge.")

        # Record the electrode's edge IDs and gather its endpoint nodes without duplicates.
        contact["edge_ids"] = []
        node_ids = set()

        for edge in edges:
            if edge["contacts"]:
                raise ValueError(f"Edge {edge['id']} is tagged more than once for contact '{contact_name}'.")

            edge["contacts"].append(contact_name)
            contact["edge_ids"].append(edge["id"])
            node_ids.update(edge["nodes"])

        # Keep the node list ordered for boundary assembly.
        contact["node_ids"] = sorted(node_ids)

    def _classify_nodes(self):
        """Classifies nodes using their adjacent elements and contact edges."""

        # Initialize outer-boundary membership
        boundary_nodes = set()

        # Initialize contact membership for each node
        node_contacts = {
            node["id"]: set()
            for node in self.nodes
        }

        # Collect boundary and contact information from the edges
        for edge in self.edges:

            if edge["topology"] == "BOUNDARY":

                boundary_nodes.update(
                    edge["nodes"]
                )

            # Add each edge's contact names to its endpoint nodes
            for contact_name in edge["contacts"]:

                for node_id in edge["nodes"]:

                    node_contacts[node_id].add(
                        contact_name
                    )

        # Loop through each node
        for node in self.nodes:

            node_id = node["id"]

            # Get the triangles surrounding the node
            adjacent_triangles = node["adjacent_triangles"]

            # Initialize the physical information of the node
            regions = set()
            materials = set()
            categories = set()

            # Get physical information from the surrounding elements
            for triangle_id in adjacent_triangles:

                element = self.elements[triangle_id]

                regions.add(element["region_id"])
                materials.add(element["material"])
                categories.add(element["category"])

            # Store the physical information on the node
            node["regions"] = list(regions)
            node["materials"] = list(materials)
            node["categories"] = list(categories)

            # Check whether the node lies on a region interface
            node["region_interface"] = (
                len(regions) > 1
            )

            # Check whether the node lies on a material interface
            node["material_interface"] = (
                len(materials) > 1
            )

            # Outer-boundary membership is independent of contact membership
            node["boundary"] = (
                node_id in boundary_nodes
            )

            # Store the contact names without duplicates
            node["contacts"] = sorted(
                node_contacts[node_id]
            )

            # Reject shared contact nodes until we define their treatment
            if len(node["contacts"]) > 1:
                raise ValueError(
                    f"Node {node_id} belongs to multiple contacts: "
                    f"{node['contacts']}. "
                    "Shared contact nodes are not supported yet."
                )

    def _assign_element_materials(self):
        """Assigns the material properties to each triangular element"""

        # Create a lookup table for the defined regions using their IDs
        region_lookup = {
            region["id"]: region
            for region in self.regions
        }

        # Loop through each triangular element
        for element in self.elements:

            # Get the region ID assigned to the element
            region_id = element["region_id"]

            # Check that the region ID exists
            if region_id not in region_lookup:
                raise ValueError(
                    f"Region ID {region_id} does not exist."
                )

            # Get the region definition of the element
            region = region_lookup[region_id]

            # Get the material name of the region
            material_name = region["material"]

            # Get the material properties from the material database
            material_properties = MaterialDB.get_material(
                material_name
            )

            # Store the material name on the element
            element["material"] = material_name

            # Store the material category on the element
            element["category"] = material_properties["category"]

            # Store the permittivity on the element
            # Keep the original permittivity units here. The solver converts them during assembly.
            element["epsilon"] = material_properties["eps"]
