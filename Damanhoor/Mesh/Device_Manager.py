from Mesh.mesh_gen import MaterialDB
from Mesh.mesh_helper import calculate_gaussian_params, get_doping_at, validate_surface_velocity

class PhysicsManager:
    @staticmethod
    def _merge_grid_lines(existing_lines, new_points, tol=1e-14):
        """Merge new grid coordinates without re-rounding existing fine mesh lines."""
        combined = sorted(float(v) for v in list(existing_lines) + list(new_points))
        if not combined:
            return []
        merged = [combined[0]]
        for val in combined[1:]:
            if abs(val - merged[-1]) > tol:
                merged.append(val)
        return merged

    # ==========================================
    # 1. Dynamic Material Definition
    # ==========================================
    def add_device_region(self, name, x_min, x_max, y_min, y_max, color='lightgrey'):
        """Define a material using Bounding Box and assign a custom Color"""
        self.regions.append({
            'name': name.upper(), # UPPER
            'color': color,
            'x_min': x_min, 'x_max': x_max,
            'y_min': y_min, 'y_max': y_max
        })
        region_name = name.upper()  
        if region_name not in MaterialDB.PROPS:
            raise ValueError(f"⚠️ Warning: Material '{region_name}' is not in '{list(MaterialDB.PROPS.keys())}' Please check your spelling.")  
        self.x_lines = self._merge_grid_lines(self.x_lines, [x_min, x_max])
        self.y_lines = self._merge_grid_lines(self.y_lines, [y_min, y_max])

    # ==========================================
    # 2. Doping Profile Definition
    # ==========================================
    def add_doping_region(self, doping_type, conc, x_min=None, x_max=None, y_min=None, y_max=None, profile='UNIFORM', 
                          char=None, junc=None, ratio_lat=0.7, lat_char=None, bulk_conc=None,
                          direction='Y', tolerance=0.0):
        """
        Defines a doping region geometry and delegates physics calculations.
        Note: tolerance defaults to 0.0 since doping is evaluated at element centroids.
        """
        peak_conc = abs(conc)
        profile_type = profile.upper()
        if doping_type.upper() not in ['N', 'P']:
            raise ValueError(f"⚠️ Warning: Doping type '{doping_type}' is not valid. Use 'N' or 'P'.")
        if profile_type not in ['UNIFORM', 'GAUSS', 'GAUSSIAN']:
            raise ValueError(f"⚠️ Warning: Profile type '{profile_type}' is not supported. Use 'UNIFORM', 'GAUSS', or 'GAUSSIAN'.")

        dir_upper = direction.upper()
        if dir_upper not in ['X', 'Y']:
            raise ValueError("Direction must be 'X' or 'Y'")

        is_gaussian = profile_type in ['GAUSS', 'GAUSSIAN']

        # 1. Geometry Handlings & Silvaco Defaults
        if dir_upper == 'Y':
            if x_min is None: x_min = min(self.x_lines)
            if x_max is None: x_max = max(self.x_lines)
            if y_min is None: y_min = 0.0
            if y_max is None: y_max = 0.0 if is_gaussian else max(self.y_lines)
        else:
            if y_min is None: y_min = min(self.y_lines)
            if y_max is None: y_max = max(self.y_lines)
            if x_min is None: x_min = 0.0
            if x_max is None: x_max = 0.0 if is_gaussian else max(self.x_lines)

        # 2. Delegate Calculations
        x_char, y_char = 0.0, 0.0
        if is_gaussian:
            if junc is not None and bulk_conc is None:
                x_test = 0.5 * (x_min + x_max) if dir_upper == 'Y' else junc
                y_test = junc if dir_upper == 'Y' else 0.5 * (y_min + y_max)
                nd_bg, na_bg = get_doping_at(x_test, y_test, self.doping_regions)
                bulk_conc = na_bg if doping_type.upper()[0] == 'N' else nd_bg

            box_min = y_min if dir_upper == 'Y' else x_min
            box_max = y_max if dir_upper == 'Y' else x_max
            x_char, y_char = calculate_gaussian_params(
                peak_conc, bulk_conc, char, junc, ratio_lat, dir_upper, box_min, box_max, lat_char=lat_char
            )

        # 3. Store Geometry and Profile Data
        self.doping_regions.append({
            'type': doping_type.upper()[0], # 'N' or 'P'
            'peak_conc': peak_conc, 
            'profile_type': 'GAUSSIAN' if profile_type == 'GAUSS' else profile_type,
            'y_char': y_char,
            'x_char': x_char,
            'x_min': x_min - tolerance, 'x_max': x_max + tolerance,
            'y_min': y_min - tolerance, 'y_max': y_max + tolerance
        })
        
        # 4. Update Grid Lines
        self.x_lines = self._merge_grid_lines(self.x_lines, [x_min, x_max])
        self.y_lines = self._merge_grid_lines(self.y_lines, [y_min, y_max])

        if is_gaussian and junc is not None:
            junc_val = float(junc)
            if dir_upper == 'Y' and min(self.y_lines) <= junc_val <= max(self.y_lines):
                self.y_lines = self._merge_grid_lines(self.y_lines, [junc_val])
            elif dir_upper == 'X' and min(self.x_lines) <= junc_val <= max(self.x_lines):
                self.x_lines = self._merge_grid_lines(self.x_lines, [junc_val])

    # ==========================================
    # 3. Contacts Definition
    # ==========================================
    def add_contact(self, name, x_min=None, x_max=None, y_min=None, y_max=None,
                    type='ohmic', tolerance=1e-5, workfunction=None,
                    v_surf_n=None, v_surf_p=None, v_surf_config=False):
        """Define a contact. Multiple segments sharing a name must share electrical settings."""
        contact_name = name.upper()
        contact_type = type.upper()
        if contact_type == 'OHMIC' and workfunction is not None:
            raise ValueError(
                f"Contact '{contact_name}': workfunction is only supported for 'schottky' contacts."
            )
        v_surf_n = validate_surface_velocity(name, 'v_surf_n', v_surf_n)
        v_surf_p = validate_surface_velocity(name, 'v_surf_p', v_surf_p)
        v_surf_config = bool(v_surf_config)
        
        # Handle defaults (spans the whole device if not specified)
        if x_min is None: x_min = min(self.x_lines)
        if x_max is None: x_max = max(self.x_lines) 
        if y_min is None: y_min = min(self.y_lines) 
        if y_max is None: y_max = max(self.y_lines) 

        existing = [c for c in self.contacts if c['name'] == contact_name]
        voltage = 0.0
        if existing:
            ref = existing[0]
            checks = (
                ('type', contact_type),
                ('workfunction', workfunction),
                ('v_surf_n', v_surf_n),
                ('v_surf_p', v_surf_p),
                ('v_surf_config', v_surf_config),
            )
            for key, val in checks:
                if ref.get(key) != val:
                    raise ValueError(
                        f"Contact '{contact_name}' already exists with {key}={ref.get(key)!r}; "
                        f"cannot add segment with {key}={val!r}."
                    )
            voltage = ref.get('voltage', 0.0)

        self.contacts.append({
            'name': contact_name,       
            'x_min': x_min - tolerance,
            'x_max': x_max + tolerance,
            'y_min': y_min - tolerance,
            'y_max': y_max + tolerance,
            'horizontal': (x_max - x_min) >= (y_max - y_min),
            'voltage': voltage,
            'type': contact_type,
            'workfunction': workfunction,
            'v_surf_n': v_surf_n,
            'v_surf_p': v_surf_p,
            'v_surf_config': v_surf_config
        })
        
        # Update grid lines to ensure nodes exist precisely at the contact edges
        self.x_lines = self._merge_grid_lines(self.x_lines, [x_min, x_max])
        self.y_lines = self._merge_grid_lines(self.y_lines, [y_min, y_max])

    def set_contact_voltage(self, contact_name, voltage):
        """Update the voltage on all segments belonging to an existing contact."""
        target = contact_name.upper()
        found = False
        for c in self.contacts:
            if c['name'] == target: 
                c['voltage'] = voltage
                found = True
        
        if found and getattr(self, 'nodes', None):
            for node in self.nodes:
                if node.contact == target:
                    node.voltage = voltage

        if not found:
            print(f"Warning: Contact '{target}' not found!")
