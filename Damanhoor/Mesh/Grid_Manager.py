import math

class GridManager:
    def __init__(self):
        self.x_lines = []
        self.y_lines = []

    @staticmethod
    def _validate_finite(name, value):
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a finite real number, got bool.")
        try:
            num = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{name} must be a finite real number.") from error
        if not math.isfinite(num):
            raise ValueError(f"{name} must be finite, got {value}.")
        return num

    @staticmethod
    def _merge_lines(existing_lines, new_points, tol=1e-12):
        combined = sorted(float(v) for v in list(existing_lines) + list(new_points))
        if not combined:
            return []
        merged = [combined[0]]
        for val in combined[1:]:
            if abs(val - merged[-1]) > tol:
                merged.append(val)
        return merged

    def _calculate_segment(self, start, end, h1, ratio=1.0):
        """Mathematical Engine to calculate grid points using geometric ratio."""
        start = self._validate_finite("start", start)
        end = self._validate_finite("end", end)
        h1 = self._validate_finite("h1", h1)
        ratio = self._validate_finite("ratio", ratio)

        width = end - start
        if width <= 0.0:
            raise ValueError(f"Invalid region width from {start} to {end}: end must be greater than start.")
        if h1 <= 0.0:
            raise ValueError(f"Invalid grid spacing h1={h1}: h1 must be positive.")
        if ratio <= 0.0:
            raise ValueError(f"Invalid grid ratio={ratio}: ratio must be positive.")

        if abs(ratio - 1.0) < 1e-12:
            nspaces = max(1, int(round(width / h1)))
            dx = width / nspaces
            points = [start + i * dx for i in range(nspaces)] + [end]
            return points

        temp = 1.0 - (1.0 - ratio) * width / h1
        if temp <= 0.0:
            max_possible_width = h1 / (1.0 - ratio)
            raise ValueError(
                f"Impossible Mesh Parameters! With h1={h1} and ratio={ratio}, "
                f"the maximum distance the grid can mathematically reach is {max_possible_width:.4f} um, "
                f"but you are trying to cover a width of {width:.4f} um. "
                f"Please INCREASE the 'ratio' (closer to 1.0) or INCREASE 'h1'."
            )

        nspaces = max(1, int(round(math.log(temp) / math.log(ratio))))
        dx = width if nspaces == 1 else width * (ratio - 1.0) / (math.pow(ratio, nspaces) - 1.0)

        points = [start]
        current_x = start
        current_dx = dx

        for _ in range(nspaces):
            current_x += current_dx
            points.append(current_x)
            current_dx *= ratio

        # Endpoint Anchoring: Force the last point to perfectly match 'end'
        points[-1] = end
        return self._merge_lines([], points)

    @staticmethod
    def _march_erfc_half(anchor, limit, step_sign, center, h_min, h_max, encroach):
        """March monotonically from anchor (exclusive) toward limit (inclusive)."""
        pts = []
        x = anchor
        while (x < limit) if step_sign > 0.0 else (x > limit):
            z = encroach * abs(x - center)
            weight = math.erfc(z)
            dx = max(h_min * weight + h_max * (1.0 - weight), 1e-12)
            x += step_sign * dx
            if (step_sign > 0.0 and x >= limit) or (step_sign < 0.0 and x <= limit):
                pts.append(limit)
                break
            pts.append(x)
        return pts

    def _calculate_erfc_segment(self, start, end, center, h_min, h_max, encroach):
        """Mathematical Engine to calculate grid points using erfc spreading within [start, end]."""
        start = self._validate_finite("start", start)
        end = self._validate_finite("end", end)
        center = self._validate_finite("center", center)
        h_min = self._validate_finite("h_min", h_min)
        h_max = self._validate_finite("h_max", h_max)
        encroach = self._validate_finite("encroach", encroach)

        if end <= start:
            raise ValueError(f"Invalid region bounds [{start}, {end}]: end must be greater than start.")
        if h_min <= 0.0:
            raise ValueError(f"Invalid erfc h_min={h_min}: must be positive.")
        if h_max <= 0.0:
            raise ValueError(f"Invalid erfc h_max={h_max}: must be positive.")
        if encroach < 0.0:
            raise ValueError(f"Invalid erfc encroach={encroach}: must be non-negative.")

        if center <= start:
            raw = [start] + self._march_erfc_half(start, end, 1.0, center, h_min, h_max, encroach)
        elif center >= end:
            left = self._march_erfc_half(end, start, -1.0, center, h_min, h_max, encroach)
            left.reverse()
            raw = left + [end]
        else:
            left = self._march_erfc_half(center, start, -1.0, center, h_min, h_max, encroach)
            left.reverse()
            right = self._march_erfc_half(center, end, 1.0, center, h_min, h_max, encroach)
            raw = left + [center] + right

        return self._merge_lines([], raw)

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

        self.x_lines = self._merge_lines(self.x_lines, pts)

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

        self.y_lines = self._merge_lines(self.y_lines, pts)