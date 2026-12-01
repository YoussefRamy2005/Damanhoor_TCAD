from Mesh.mesh_gen import MaterialDB
from Mesh.mesh_helper import calculate_gaussian_params, validate_surface_velocity

class PhysicsManager:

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
        self.x_lines = sorted(list(set([round(x, 6) for x in self.x_lines + [x_min, x_max]])))
        self.y_lines = sorted(list(set([round(y, 6) for y in self.y_lines + [y_min, y_max]])))

    # ==========================================
    # 2. Doping Profile Definition
    # ==========================================
    def add_doping_region(self, doping_type, conc, x_min=None, x_max=None, y_min=None, y_max=None, profile='UNIFORM', 
                          char=None, junc=None, ratio_lat=0.7, bulk_conc=None,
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

        # 1. Geometry Handlings & Silvaco Defaults
        if x_min is None: x_min = min(self.x_lines) 
        if x_max is None: x_max = max(self.x_lines) 

        # For Gaussian profiles, the y is set to 0.0 to ensure the profile is defined correctly.
        if y_min is None: y_min = 0.0
        if y_max is None: y_max = 0.0 if profile_type in ['GAUSS', 'GAUSSIAN'] else (max(self.y_lines))

        # 2. Delegate Calculations
        x_char, y_char = 0.0, 0.0
        if profile_type in ['GAUSS', 'GAUSSIAN']:
            x_char, y_char = calculate_gaussian_params(
                peak_conc, bulk_conc, char, junc, ratio_lat, direction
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
        self.x_lines = sorted(list(set([round(x, 6) for x in self.x_lines + [x_min, x_max]])))
        self.y_lines = sorted(list(set([round(y, 6) for y in self.y_lines + [y_min, y_max]])))

    # ==========================================
    # 3. Contacts Definition
    # ==========================================
    def add_contact(self, name, x_min=None, x_max=None, y_min=None, y_max=None,
                    type='ohmic', tolerance=1e-5, workfunction=None, barrier_height=None,
                    v_surf_n=None, v_surf_p=None):
        """Define a contact. Schottky exchange uses the longer axis of its bounds."""
        v_surf_n = validate_surface_velocity(name, 'v_surf_n', v_surf_n)
        v_surf_p = validate_surface_velocity(name, 'v_surf_p', v_surf_p)
        
        # Handle defaults (spans the whole device if not specified)
        if x_min is None: x_min = min(self.x_lines)
        if x_max is None: x_max = max(self.x_lines) 
        if y_min is None: y_min = min(self.y_lines) 
        if y_max is None: y_max = max(self.y_lines) 

        self.contacts.append({
            'name': name.upper(),       
            'x_min': x_min - tolerance,
            'x_max': x_max + tolerance,
            'y_min': y_min - tolerance,
            'y_max': y_max + tolerance,
            'horizontal': (x_max - x_min) >= (y_max - y_min),
            'voltage': 0.0,
            'type': type.upper(),
            'workfunction': workfunction,
            'barrier_height': barrier_height,
            'v_surf_n': v_surf_n,
            'v_surf_p': v_surf_p,
        })
        
        # Update grid lines to ensure nodes exist precisely at the contact edges
        self.x_lines = sorted(list(set([round(x, 6) for x in self.x_lines + [x_min, x_max]])))
        self.y_lines = sorted(list(set([round(y, 6) for y in self.y_lines + [y_min, y_max]])))

    def set_contact_voltage(self, contact_name, voltage):
        """Append or update the voltage value to an existing contact"""
        found = False
        for c in self.contacts:
            if c['name'] == contact_name.upper(): 
                c['voltage'] = voltage
                found = True
                break
        
        if not found:
            print(f"Warning: Contact '{contact_name.upper()}' not found!")
