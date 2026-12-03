import numpy as np

from Physics.constants import UM_TO_CM


class EdgeTransport:
    """Prepare the signed semiconductor dual faces used by both solvers."""

    def __init__(self, mesher, electron_diffusivity, hole_diffusivity):
        if electron_diffusivity is None or hole_diffusivity is None:
            raise ValueError("Provide electron and hole diffusivities.")

        # Material models may supply one diffusivity for the whole device or
        # one value for each triangle. Dielectric sides carry no particles.
        triangle_count = len(mesher.elements)
        dn = np.broadcast_to(np.asarray(electron_diffusivity, dtype=float), (triangle_count,))
        dp = np.broadcast_to(np.asarray(hole_diffusivity, dtype=float), (triangle_count,))
        active = np.array([triangle["category"] == "SEMICONDUCTOR" for triangle in mesher.elements], dtype=bool)

        if not np.all(np.isfinite(dn[active]) & (dn[active] > 0) & np.isfinite(dp[active]) & (dp[active] > 0)):
            raise ValueError("Diffusivities on semiconductor triangles must be finite and positive.")

        # Cache edge endpoint IDs and primal lengths before collecting material contributions.
        self.num_nodes = len(mesher.nodes)
        self.edge_ids = [edge["id"] for edge in mesher.edges]
        self.endpoints = np.array([edge["nodes"] for edge in mesher.edges], dtype=int).reshape(-1, 2)
        self.lengths = np.array([edge["primal_length"] for edge in mesher.edges], dtype=float)
        invalid = np.flatnonzero(~np.isfinite(self.lengths) | (self.lengths <= 0))

        if invalid.size:
            raise ValueError(f"Edge {self.edge_ids[invalid[0]]} has an invalid primal length.")

        # Store one entry per semiconductor contribution to an edge.
        side_edges, side_triangles, dual_lengths = [], [], []

        for edge_index, edge in enumerate(mesher.edges):
            for side in edge["dual_contributions"]:
                triangle_id = side["triangle_id"]

                if active[triangle_id]:
                    side_edges.append(edge_index)
                    side_triangles.append(triangle_id)
                    dual_lengths.append(side["length"])

        # Keep the map from each semiconductor triangle side to the associated mesh edge.
        self.side_edges = np.asarray(side_edges, dtype=int)
        self.dual_lengths = np.asarray(dual_lengths, dtype=float)
        self.diffusivities = dn[side_triangles], dp[side_triangles]
        invalid = np.flatnonzero(~np.isfinite(self.dual_lengths))

        if invalid.size:
            edge_id = self.edge_ids[self.side_edges[invalid[0]]]
            raise ValueError(f"Edge {edge_id} has an invalid dual length.")

    def calculate(self, physics_engine=None, potential=None, *, linearize=False):
        """Return electron and hole coefficients and optional voltage slopes."""

        field_dependent = physics_engine is not None and physics_engine.config.field_dependent_mobility

        if field_dependent and (np.shape(potential) != (self.num_nodes,) or not np.all(np.isfinite(potential))):
            raise ValueError("Field-dependent mobility requires a finite potential at each node.")

        # Mobility uses the magnitude of the field parallel to the primal edge.
        lengths_cm = self.lengths * UM_TO_CM

        if field_dependent:
            left, right = self.endpoints.T
            # Use +grad(phi) so the returned slope differentiates the right-minus-left voltage.
            potential_gradient = (potential[right] - potential[left]) / lengths_cm
            side_gradient = potential_gradient[self.side_edges]

        coefficients, slopes = [], []

        for carrier, diffusivity in zip(("n", "p"), self.diffusivities):
            side_slope = np.zeros_like(diffusivity) if linearize else None

            if field_dependent:
                diffusivity, side_slope = physics_engine.get_field_diffusivity_and_slope(diffusivity, side_gradient, carrier)

            # Sum D*dual_length over both semiconductor sides. A negative
            # total would make the SG stencil non-monotone on this edge.
            contribution = diffusivity * self.dual_lengths
            total = np.bincount(self.side_edges, contribution, minlength=len(self.lengths))

            # Estimate a roundoff allowance before testing for a negative weighted dual length.
            magnitude = np.bincount(self.side_edges, np.abs(contribution), minlength=len(self.lengths))
            maximum = np.zeros_like(self.lengths)
            np.maximum.at(maximum, self.side_edges, diffusivity)
            tolerance = 1e-12 * np.maximum(magnitude, maximum * self.lengths)
            invalid = np.flatnonzero(total < -tolerance)

            if invalid.size:
                edge_id = self.edge_ids[invalid[0]]
                raise ValueError(f"Edge {edge_id} has negative SG transmissibility. Improve the local triangulation.")

            # Divide the weighted dual length by the primal length to get the SG coefficient in
            # cm^2/s.
            coefficient = np.maximum(total, 0) / self.lengths
            coefficients.append(coefficient)

            if linearize:
                # The extra centimetre length comes from dE/d(phi_right - phi_left).
                slope = np.bincount(self.side_edges, side_slope * self.dual_lengths, minlength=len(self.lengths))
                slopes.append(np.where(coefficient > 0, slope / (self.lengths * lengths_cm), 0))

        # Return the voltage slopes only when Newton requests them.
        if not linearize:
            return coefficients[0], coefficients[1], None, None

        return coefficients[0], coefficients[1], slopes[0], slopes[1]


def calculate_edge_transport_coefficients(mesher, electron_diffusivity, hole_diffusivity, *,
                                          physics_engine=None, potential=None):
    """Return the semiconductor sums of D*dual_length/primal_length in cm^2/s."""

    transport = EdgeTransport(mesher, electron_diffusivity, hole_diffusivity)
    return transport.calculate(physics_engine, potential)[:2]


def linearize_edge_transport(mesher, electron_diffusivity, hole_diffusivity, physics_engine, potential):
    """Return the SG coefficients and their slopes with respect to edge voltage."""

    transport = EdgeTransport(mesher, electron_diffusivity, hole_diffusivity)
    return transport.calculate(physics_engine, potential, linearize=True)
