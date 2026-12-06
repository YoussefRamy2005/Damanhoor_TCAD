from bisect import bisect_left
import math
"""Future Improvements:
Contact fitting: Insert contact endpoints rather than shortening contacts. The current function also does not support your newer segment-based contact definition.
Gaussian doping: Refine around high doping gradients, not just peak windows.
Mesh quality: Check minimum spacing, aspect ratios and adjacent spacing ratios after inserting boundaries."""

# Manage the coordinate lines used by the rectangular grid builder.
class GridManager:
    def __init__(self):
        self.x_lines = []
        self.y_lines = []

    def add_x_region(self, start, end, h1, ratio=1.0, method="ratio", center=None, h_max=None, encroach=None):
        """Add uniform, geometrically graded or erfc-spaced X lines, in µm."""

        # Generate the region coordinates before merging them with the existing X lines.
        points = self._graded_points(start, end, h1, ratio, method, center, h_max, encroach)
        self._merge_lines(self.x_lines, points) 

    def add_y_region(self, start, end, h1, ratio=1.0, method="ratio", center=None, h_max=None, encroach=None):
        """Add uniform, geometrically graded or erfc-spaced Y lines, in µm."""

        # Generate the region coordinates before merging them with the existing Y lines.
        points = self._graded_points(start, end, h1, ratio, method, center, h_max, encroach)
        self._merge_lines(self.y_lines, points)

    @staticmethod
    def _merge_lines(lines, points):
        """Insert new points into a sorted list of lines, preserving the order and avoiding duplicates."""
        for point in points:

            # Find the insertion point in the sorted grid. Check the closest entries for duplicate
            # coordinates.
            index = bisect_left(lines, point)

            for neighbour in (index - 1, index):
                if 0 <= neighbour < len(lines) and math.isclose(lines[neighbour], point, rel_tol=0, abs_tol=1e-12):
                    lines[neighbour] = point  # Preserve the exact feature coordinate
                    break
            else:
                lines.insert(index, point)

    @staticmethod
    def _graded_points(start, end, h1, ratio, method, center, h_max, encroach):
        """Return a list of points in a graded region, including the endpoints."""
        if not all(map(math.isfinite, (start, end, h1))) or start == end or h1 <= 0:
            raise ValueError("Grid grading requires distinct endpoints and positive spacing.")

        if method.lower() == "ratio":
            if not math.isfinite(ratio) or ratio <= 0:
                raise ValueError("The spacing ratio must be finite and positive.")

            # Solve the geometric sum for the number of intervals, then scale
            # the first interval so the graded grid reaches the endpoint exactly
            width = abs(end - start)

            intervals = width / h1
            if ratio != 1:
                change = (ratio - 1) * intervals
                if change <= -1:
                    raise ValueError("The decreasing spacing cannot reach the end of this grid region.")
                log_ratio = math.log(ratio)
                intervals = math.log1p(change) / log_ratio

            # A roundoff excess at an integer must not insert an extra mesh line.
            nearest = round(intervals)
            if abs(intervals - nearest) <= 4 * math.ulp(intervals):
                intervals = nearest
            count = max(1, math.ceil(intervals))

            if ratio == 1:
                return [start + (end - start) * i / count for i in range(count)] + [end]

            scale = (end - start) / math.expm1(count * log_ratio)
            return [start + scale * math.expm1(i * log_ratio) for i in range(count)] + [end]

        # Check the center and the minimum and maximum steps for erfc grading.
        if method.lower() != "erfc":
            raise ValueError("Grid spacing method must be 'ratio' or 'erfc'.")

        if any(value is None or not math.isfinite(value) for value in (center, h_max, encroach)):
            raise ValueError("Erfc grading requires center, h_max and encroach.")

        if h_max < h1 or encroach < 0:
            raise ValueError("Erfc grading requires h_max >= h1 and nonnegative encroach.")

        # Walk out from the fine region toward each end with increasing spacing
        lower, upper = sorted((start, end))
        anchor = min(upper, max(lower, center))
        points = [anchor]

        for stop, sign in ((lower, -1), (upper, 1)):
            position = anchor

            while position != stop:

                # Blend between the fine step near the center and the coarser step farther away.
                weight = math.erfc(encroach * abs(position - center))
                step = h1 * weight + h_max * (1 - weight)
                next_position = position + sign * min(step, abs(stop - position))

                if abs(stop - position) <= step:
                    next_position = stop

                # Catch a step too small to advance in floating-point arithmetic.
                if next_position == position:
                    raise ValueError("Grid spacing is too small to advance at this coordinate.")

                points.append(next_position)
                position = next_position

        # Combine both directions into a single ordered list for merging.
        return sorted(points)

    def add_x_mesh(self, start, end, spacing):
        """Add uniformly spaced X lines including the two endpoints."""

        # Simplified function to add a uniform mesh in the X direction,
        #  which internally calls the more general add_x_region method with uniform spacing.
        self.add_x_region(start, end, spacing)

    def add_y_mesh(self, start, end, spacing):
        """Add uniformly spaced Y lines including the two endpoints."""
        # Simplified function to add a uniform mesh in the Y direction,
        #  which internally calls the more general add_y_region method with uniform spacing.

        self.add_y_region(start, end, spacing)

    def enforce_physical_boundaries(self):
        """Put coordinate-grid lines on the material interfaces."""

        # Insert every material boundary so the grid can fit an abrupt interface.
        for region in self.regions:
            self._merge_lines(self.x_lines, (region["x_min"], region["x_max"]))
            self._merge_lines(self.y_lines, (region["y_min"], region["y_max"]))

    # def fit_contacts_to_mesh(self):
    #     """Fits the defined contacts to the existing mesh using inward snapping"""

    #     # Loop through each defined contact
    #     for contact in self.contacts:

    #         # Use X lines for top and bottom contacts
    #         if contact.get("location") in ("TOP", "BOTTOM"):
    #             mesh_lines = self.x_lines

    #         # Use Y lines for left and right contacts
    #         elif contact.get("location") in ("LEFT", "RIGHT"):
    #             mesh_lines = self.y_lines

    #         else:
    #             print(
    #                 f"Warning: Contact '{contact['name']}' has an invalid location."
    #             )
    #             continue

    #         # Store the originally defined contact positions
    #         requested_min = contact["min_pos"]
    #         requested_max = contact["max_pos"]

    #         # Find the mesh lines that lie inside the defined contact
    #         valid_lines = []

    #         for line in mesh_lines:

    #             if (
    #                 (line > requested_min or math.isclose(line, requested_min, abs_tol=1e-12))
    #                 and
    #                 (line < requested_max or math.isclose(line, requested_max, abs_tol=1e-12))
    #             ):
    #                 valid_lines.append(line)

    #         # At least two mesh lines are needed to create a contact edge
    #         if len(valid_lines) < 2:

    #             contact["mesh_min_pos"] = None
    #             contact["mesh_max_pos"] = None

    #             print(
    #                 f"Warning: Contact '{contact['name']}' does not contain enough "
    #                 f"mesh points to form a contact."
    #             )

    #             continue

    #         # Snap the contact inward to the first and last valid mesh lines
    #         mesh_min_pos = valid_lines[0]
    #         mesh_max_pos = valid_lines[-1]

    #         # Store the actual contact positions used by the mesh
    #         contact["mesh_min_pos"] = mesh_min_pos
    #         contact["mesh_max_pos"] = mesh_max_pos

    #         # Give a warning if the contact was shortened
    #         if (
    #             not math.isclose(mesh_min_pos, requested_min, abs_tol=1e-12)
    #             or not math.isclose(mesh_max_pos, requested_max, abs_tol=1e-12)
    #         ):

    #             print(
    #                 f"Warning: Contact '{contact['name']}' was shortened to fit the mesh. "
    #                 f"Requested: [{requested_min}, {requested_max}], "
    #                 f"Used: [{mesh_min_pos}, {mesh_max_pos}]"
    #             )

    def enforce_doping_boundaries(self):
        """Put grid lines on abrupt implant boundaries and Gaussian peak windows."""

        # Fit coordinate-defined implants. A region-tagged implant already follows the material
        # mesh.
        for doping_region in self.doping_regions:
            if doping_region["x_min"] is None:
                continue  # A tagged profile follows its material region.

            bounds = doping_region.get("grid_bounds")
            if bounds is None:
                bounds = (doping_region["x_min"], doping_region["x_max"], doping_region["y_min"], doping_region["y_max"])
            self._merge_lines(self.x_lines, bounds[:2])
            self._merge_lines(self.y_lines, bounds[2:])

            if "junc" in doping_region:
                lines = self.y_lines if doping_region["direction"] == "Y" else self.x_lines
                junction = doping_region["junc"]
                if lines[0] < junction < lines[-1]:
                    self._merge_lines(lines, [junction])
