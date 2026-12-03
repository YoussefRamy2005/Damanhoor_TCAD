import math

from Physics.physical_models.doping import gaussian_concentration


class MeshHelper:

    def _calculate_doping_integrals(self, element_doping=None):
        """Integrate donor and acceptor concentrations over the node control volumes."""

        # Reset the nodal integrals before processing the elements.
        for node in self.nodes:
            node["donor_doping_integral"] = 0.0
            node["acceptor_doping_integral"] = 0.0
            node["net_doping_integral"] = 0.0
            node["region_doping_integrals"] = {}

        for triangle in self.elements:

            # A dielectric has no ionized semiconductor dopants.
            donor_doping, acceptor_doping = 0.0, 0.0

            if triangle["category"] == "SEMICONDUCTOR":

                # Evaluate the device profiles for a new mesh. A saved mesh can provide its element
                # averages.
                if element_doping is None:
                    donor_doping, acceptor_doping = self._calculate_element_doping(triangle)
                else:
                    donor_doping, acceptor_doping = element_doping[triangle["id"]]

                if not all(math.isfinite(value) and value >= 0 for value in (donor_doping, acceptor_doping)):
                    raise ValueError(f"Triangle {triangle['id']} has an invalid dopant concentration.")

            # Save the same element-average concentrations for low-field mobility.
            triangle["donor_concentration"] = donor_doping
            triangle["acceptor_concentration"] = acceptor_doping
            region_id = triangle["region_id"]

            for node_id, cv_area in triangle["cv_area_contributions"].items():

                # Each triangle contributes its signed portion of the nodal dual area.
                donor_integral = donor_doping * cv_area
                acceptor_integral = acceptor_doping * cv_area
                net_integral = donor_integral - acceptor_integral
                node = self.nodes[node_id]

                # Add each triangle's share to the full nodal integrals.
                node["donor_doping_integral"] += donor_integral
                node["acceptor_doping_integral"] += acceptor_integral
                node["net_doping_integral"] += net_integral

                # Keep the material contributions so Poisson and transport can use them separately.
                if region_id not in node["region_doping_integrals"]:
                    node["region_doping_integrals"][region_id] = {"donor": 0.0, "acceptor": 0.0, "net": 0.0}

                regional_integral = node["region_doping_integrals"][region_id]
                regional_integral["donor"] += donor_integral
                regional_integral["acceptor"] += acceptor_integral
                regional_integral["net"] += net_integral

        # Signed dual portions can cancel. If they give a genuinely negative species
        # integral, the local mesh cannot resolve the implant with this quadrature.
        for node in self.nodes:
            for region_id, regional in node["region_doping_integrals"].items():
                for species in ("donor", "acceptor"):
                    integral = regional[species]

                    if integral < 0:
                        adjacent = (self.elements[index] for index in node["adjacent_triangles"])
                        magnitude = math.fsum(abs(triangle["cv_area_contributions"][node["id"]])
                                              * triangle[f"{species}_concentration"]
                                              for triangle in adjacent if triangle["region_id"] == region_id)

                        if integral < -1e-12 * magnitude:
                            raise ValueError(f"Node {node['id']} has a negative {species} integral in region {region_id}. "
                                             "Refine the mesh near the implant.")

    def _calculate_element_doping(self, triangle):
        """Evaluate the combined doping in one semiconductor element."""

        # Locate the centroid and quadrature points using the triangle's physical coordinates.
        vertices = [(self.nodes[node_id]["x"], self.nodes[node_id]["y"]) for node_id in triangle["nodes"]]
        centroid_x = sum(x for x, _ in vertices) / 3.0
        centroid_y = sum(y for _, y in vertices) / 3.0

        # Three equally weighted points integrate a smooth Gaussian within the
        # primal triangle. Use the resulting average in every local dual portion.
        sample_points = [(0.5 * (x + centroid_x), 0.5 * (y + centroid_y)) for x, y in vertices]
        donor_doping, acceptor_doping = 0.0, 0.0

        for doping in self.doping_regions:

            # An implant with a material tag is evaluated only in that region.
            region_id = doping.get("region_id")

            if region_id is not None and region_id != triangle["region_id"]:
                continue

            # Sample the smooth profile at each quadrature point before accumulating its
            # concentration.
            if doping.get("profile") == "GAUSSIAN":
                concentration = sum(gaussian_concentration(x, y, doping) for x, y in sample_points) / 3.0

            # Uniform boxes use a centroid test. Their boundaries should be fitted to the mesh.
            elif region_id is not None or (
                doping["x_min"] <= centroid_x <= doping["x_max"]
                and doping["y_min"] <= centroid_y <= doping["y_max"]
            ):
                concentration = abs(doping["concentration"])

            else:
                continue

            # Overlapping implants add in each species. Subtract only when forming net charge.
            if doping["type"] == "N":
                donor_doping += concentration
            elif doping["type"] == "P":
                acceptor_doping += concentration
            else:
                raise ValueError(f"Unknown doping type '{doping['type']}'.")

        return donor_doping, acceptor_doping
