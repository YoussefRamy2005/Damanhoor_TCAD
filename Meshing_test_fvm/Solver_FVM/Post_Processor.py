import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation


class PostProcessor:
    """Read nodal results on the original triangular connectivity."""

    def __init__(self, mesher):
        # Preserve mesh row IDs for both spatial interpolation and plotting.
        self.points = np.array([(node["x"], node["y"]) for node in mesher.nodes])
        self.triangles = np.array([element["nodes"] for element in mesher.elements])
        self.semiconductor = np.array([element["category"] == "SEMICONDUCTOR" for element in mesher.elements])

    def triangulation(self, semiconductor_only=False):

        # Mask whole dielectric triangles for plots of carrier quantities.
        mask = ~self.semiconductor if semiconductor_only else None
        return Triangulation(self.points[:, 0], self.points[:, 1], self.triangles, mask=mask)

    def sample_line(self, values, start, end, num_points=300, semiconductor_only=False):
        """Interpolate on a uniform grid or trace the mesh crossings with num_points=None."""

        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)

        if start.shape != (2,) or end.shape != (2,) or not np.all(np.isfinite([start, end])):
            raise ValueError("Line endpoints must be finite (x, y) coordinates in µm.")

        if (num_points is not None and num_points < 2) or np.array_equal(start, end):
            raise ValueError("Sample a nonzero line with at least two points.")

        if np.shape(values) != (len(self.points),):
            raise ValueError("Provide one value per mesh node.")

        if semiconductor_only and not np.any(self.semiconductor):
            line = np.linspace(start, end, 2 if num_points is None else num_points)
            return line, np.full(len(line), np.nan)

        mesh = self.triangulation(semiconductor_only)
        line = self._cut_crossings(mesh, start, end) if num_points is None else np.linspace(start, end, num_points)

        # Linear interpolation uses only the vertices of the enclosing triangle.
        interpolate = LinearTriInterpolator(mesh, values)
        sampled_values = interpolate(line[:, 0], line[:, 1])

        # Use NaN for masked points so the plotted line breaks at a gap.
        return line, sampled_values.filled(np.nan)

    def _cut_crossings(self, mesh, start, end):
        # An interpolated field is linear between edge crossings. Include one point
        # between successive crossings so even a narrow gap produces a break.
        direction = end - start
        normal = np.array([-direction[1], direction[0]])
        offsets = self.points[mesh.edges] - start
        signed = offsets @ normal
        along = (offsets @ direction) / (direction @ direction)

        # A strict sign change crosses the edge interior. Include vertices that lie
        # on the cut separately, including the endpoints of collinear edges.
        opposite = ((signed[:, 0] < 0) & (signed[:, 1] > 0)) | ((signed[:, 0] > 0) & (signed[:, 1] < 0))
        left, right = signed[opposite].T
        fraction = left / (left - right)
        cross = along[opposite, 0] + fraction * (along[opposite, 1] - along[opposite, 0])
        locations = np.concatenate((along[signed == 0], cross))
        knots = np.unique(np.concatenate(([0.0, 1.0], locations[(locations > 0) & (locations < 1)])))

        positions = np.empty(2 * len(knots) - 1)
        positions[::2] = knots
        positions[1::2] = (knots[:-1] + knots[1:]) / 2
        line = start + positions[:, None] * direction
        line[-1] = end
        return line

    def sample_element_line(self, values, start, end, num_points=300):
        """Sample an element field along a line without interpolating across interfaces."""

        values = np.asarray(values)

        if values.shape != (len(self.triangles),):
            raise ValueError("Provide one value per mesh triangle.")

        line = np.linspace(start, end, num_points)

        # Find the containing triangle so each sample takes that element's value directly.
        indices = self.triangulation().get_trifinder()(line[:, 0], line[:, 1])

        # A cut can leave a nonrectangular device and enter it farther along.
        values_on_line = np.full(num_points, np.nan)
        inside = indices >= 0
        values_on_line[inside] = values[indices[inside]]
        return line, values_on_line

    def average_elements_at_nodes(self, values):
        """Area-average a scalar diagnostic for rendering a smooth node surface."""

        values = np.asarray(values)

        if values.shape != (len(self.triangles),):
            raise ValueError("Provide one value per mesh triangle.")

        # Use only elements where the diagnostic is defined.
        active = np.isfinite(values)
        triangles = self.triangles[active]
        coordinates = self.points[triangles]
        first = coordinates[:, 1] - coordinates[:, 0]
        second = coordinates[:, 2] - coordinates[:, 0]
        area = np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]) / 2

        # Sum the incident triangle areas and the corresponding weighted values at each vertex.
        total = np.bincount(triangles.ravel(), np.repeat(area, 3), minlength=len(self.points))
        weighted = np.bincount(triangles.ravel(), np.repeat(area * values[active], 3), minlength=len(self.points))
        average = np.full(len(self.points), np.nan)

        # Normalize the area weights where a node has at least one valid contribution.
        np.divide(weighted, total, out=average, where=total > 0)
        return average
