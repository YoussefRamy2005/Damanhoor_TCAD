import math

class GridManager:
    def __init__(self):
        self.x_lines = []
        self.y_lines = []

    def _calculate_segment(self, start, end, h1, ratio=1.0):
        """Mathematical Engine to calculate grid points using geometric ratio"""
        width = end - start
        if width <= 0:
            print(f"Warning: Invalid region width from {start} to {end}. Width must be positive.")
            return []

        if ratio == 1.0:
            nspaces = int(round(width / h1))
            if nspaces == 0:
                nspaces = 1
            dx = width / nspaces
        else:
            temp = 1.0 - (1.0 - ratio) * width / h1
            if temp <= 0:
                max_possible_width = h1 / (1.0 - ratio)
                raise ValueError(
                    f"Impossible Mesh Parameters! With h1={h1} and ratio={ratio}, "
                    f"the maximum distance the grid can mathematically reach is {max_possible_width:.4f} um, "
                    f"but you are trying to cover a width of {width:.4f} um. "
                    f"Please INCREASE the 'ratio' (closer to 1.0) or INCREASE 'h1'."
                )
            else:
                nspaces = int(round(math.log(temp) / math.log(ratio)))
            
            if nspaces == 0: nspaces = 1
            dx = width * (ratio - 1.0) / (math.pow(ratio, nspaces) - 1.0)
            
        points = [start]
        current_x = start
        current_dx = dx

        for _ in range(nspaces):
            current_x += current_dx
            points.append(round(current_x, 9))
            current_dx *= ratio
            
        # Endpoint Anchoring: Force the last point to perfectly match 'end'
        if points:
            points[-1] = end
        return points

    def _calculate_erfc_segment(self, start, end, center, h_min, h_max, encroach):
        """Mathematical Engine to calculate grid points using erfc spreading"""
        # Generate the right half (from center to end)
        right_points = [center]
        x = center
        while x < end:
            z = encroach * abs(x - center)
            weight = math.erfc(z)
            dx = h_min * weight + h_max * (1.0 - weight)
            
            if dx < 1e-9: dx = 1e-9
            x += dx
            if x >= end:
                right_points.append(end)
                break
            right_points.append(round(x, 9))
            
        # Generate the left half (from center to start)
        left_points = []
        x = center
        while x > start:
            z = encroach * abs(x - center)
            weight = math.erfc(z)
            dx = h_min * weight + h_max * (1.0 - weight)
            
            if dx < 1e-9: dx = 1e-9
            x -= dx
            if x <= start:
                left_points.append(start)
                break
            left_points.append(round(x, 9))
            
        left_points.reverse()
        full_mesh = left_points + right_points
        return full_mesh

    def add_x_region(self, start, end, h1, ratio=1.0, method='ratio', center=None, h_max=None, encroach=None):
        """Add grid lines along X-axis"""
        if method == 'ratio':
            pts = self._calculate_segment(start, end, h1, ratio)
        elif method == 'erfc':
            if None in (center, h_max, encroach):
                raise ValueError("For 'erfc' method, 'center', 'h_max', and 'encroach' parameters MUST be provided.")
            # Here we treat h1 as h_min to keep main variable names consistent
            pts = self._calculate_erfc_segment(start, end, center, h_min=h1, h_max=h_max, encroach=encroach)
        else:
            raise ValueError(f"Unknown method '{method}'. Please choose 'ratio' or 'erfc'.")
            
        self.x_lines.extend(pts)
        self.x_lines = sorted(list(set(self.x_lines)))

    def add_y_region(self, start, end, h1, ratio=1.0, method='ratio', center=None, h_max=None, encroach=None):
        """Add grid lines along Y-axis"""
        if method == 'ratio':
            pts = self._calculate_segment(start, end, h1, ratio)
        elif method == 'erfc':
            if None in (center, h_max, encroach):
                raise ValueError("For 'erfc' method, 'center', 'h_max', and 'encroach' parameters MUST be provided.")
            pts = self._calculate_erfc_segment(start, end, center, h_min=h1, h_max=h_max, encroach=encroach)
        else:
            raise ValueError(f"Unknown method '{method}'. Please choose 'ratio' or 'erfc'.")
            
        self.y_lines.extend(pts)
        self.y_lines = sorted(list(set(self.y_lines)))