import numpy as np
import math

def get_doping_at(x, y, doping_regions):
    """
    Calculate the accumulated donor (N_D) and acceptor (N_A)
    concentrations at a given (x, y) point.
    """
    total_ND = 0.0
    total_NA = 0.0

    for dop in doping_regions:
        peak_conc = dop['peak_conc']
        profile_type = dop['profile_type']
        y_char = dop['y_char']
        x_char = dop['x_char']

        # 1. calculate the vertical distance from the plateau region
        if dop['y_min'] <= y <= dop['y_max']:
            dy = 0.0
        elif y < dop['y_min']:
            dy = dop['y_min'] - y
        else:
            dy = y - dop['y_max']

        # 2. calculate the horizontal distance from the plateau region
        if dop['x_min'] <= x <= dop['x_max']:
            dx = 0.0
        elif x < dop['x_min']:
            dx = dop['x_min'] - x
        else:
            dx = x - dop['x_max']

        # 3. apply the physical Profile 
        if profile_type == 'UNIFORM':
            # Abrupt Profile: 100% inside the box, and 0% outside
            if dx == 0.0 and dy == 0.0:
                point_conc = peak_conc
            else:
                point_conc = 0.0

        elif profile_type == 'GAUSSIAN':
            # (Vertical Decay)
            if dy > 0:
                falloff_y = math.exp(-((dy / y_char) ** 2)) if y_char > 0 else 0.0
            else:
                falloff_y = 1.0

            # (Lateral Decay)
            if dx > 0:
                falloff_x = math.exp(-((dx / x_char) ** 2)) if x_char > 0 else 0.0
            else:
                falloff_x = 1.0

            point_conc = peak_conc * falloff_y * falloff_x

        else:
            raise NotImplementedError(f"Profile type '{profile_type}' is not supported yet.")

        # 4.(Additive Doping)
        if dop['type'] == 'N':
            total_ND += point_conc
        elif dop['type'] == 'P':
            total_NA += point_conc

    return total_ND, total_NA

def get_contact_at(x, y, contacts):
    """Helper function to determine whether a point belongs to a contact anywhere in the mesh."""
    for c in contacts:
        if (c['x_min'] <= x <= c['x_max']) and (c['y_min'] <= y <= c['y_max']):
            return c['name'], c['voltage'], c['type']
            
    return None, None, None

def validate_surface_velocity(contact, parameter, value):
    """Convert an optional contact velocity in cm/s to a finite, nonnegative float."""
    if value is None:
        return None

    message = f"Contact '{contact}': {parameter} must be a finite, nonnegative velocity in cm/s."
    try:
        velocity = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(message) from error
    if not math.isfinite(velocity) or velocity < 0.0:
        raise ValueError(message)
    return velocity

def check_metal_contact(n_a, n_b, current_mat, nodes, MaterialDB):
    """Helper function to check if an edge is a metal contact interface."""
    c_a = nodes[n_a].contact
    c_b = nodes[n_b].contact
    if c_a is not None and c_a == c_b:
        cat1 = MaterialDB.PROPS.get(current_mat, {'category': 'UNKNOWN'})['category']      
        cat2 = 'METAL'
        return MaterialDB.BOUNDARY_CODES.get(tuple(sorted([cat1, cat2])), 0)
    return 0

def get_material_at(x, y, regions, MaterialDB):
    """Helper function to get the material at a given point."""
    material_name = 'VACUUM'  # Default material
    for reg in regions:
        if (reg['x_min'] <= x <= reg['x_max']) and (reg['y_min'] <= y <= reg['y_max']):
            material_name = reg['name'].upper()  # Return the material name in uppercase for consistency
    return material_name  # Default material if no region matches

def calculate_gaussian_params(peak_conc, bulk_conc, char, junc, ratio_lat, direction, box_min=0.0, box_max=0.0, lat_char=None):
        """
        Helper function to calculate characteristic lengths (x_char, y_char)
        for Gaussian profiles based on Silvaco equations.
        """
        dir_upper = direction.upper()
        if dir_upper not in ['X', 'Y']:
            raise ValueError("Direction must be 'X' or 'Y'")

        if char is not None:
            char_length = float(char)
            if not math.isfinite(char_length) or char_length <= 0.0:
                raise ValueError(f"char ({char}) must be a finite positive length.")
        elif junc is not None:
            if bulk_conc is None or bulk_conc <= 0:
                raise ValueError("bulk_conc must be positive (or present in background doping) when specifying 'junc'.")
            if peak_conc <= bulk_conc:
                raise ValueError(f"peak_conc ({peak_conc:.2e}) must be greater than bulk_conc ({bulk_conc:.2e}) to form a junction.")

            if junc > box_max:
                dist = junc - box_max
            elif junc < box_min:
                dist = box_min - junc
            else:
                raise ValueError(
                    f"junc={junc} cannot lie inside the constant-concentration plateau [{box_min}, {box_max}]; "
                    f"specify junc strictly outside the box (junc < {box_min} or junc > {box_max})."
                )

            char_length = dist / math.sqrt(math.log(peak_conc / bulk_conc))
        else:
            char_length = 0.05  # Default safe value

        # Lateral characteristic length: use lat_char if given, else CL = RL * OCL (ATLAS Eq. 22-4)
        if lat_char is not None:
            cl = float(lat_char)
            if not math.isfinite(cl) or cl < 0.0:
                raise ValueError(f"lat_char ({lat_char}) must be finite and non-negative.")
        else:
            if not math.isfinite(float(ratio_lat)) or ratio_lat < 0.0:
                raise ValueError(f"ratio_lat ({ratio_lat}) must be finite and non-negative.")
            cl = char_length * ratio_lat

        # determine x_char and y_char based on the specified direction and lateral ratio
        if dir_upper == 'Y':
            y_char = char_length
            x_char = cl
        else:
            x_char = char_length
            y_char = cl

        return x_char, y_char
