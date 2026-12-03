"""Region categories and low-field permittivity for the device mesher."""


class MaterialDB:

    # Meshing keeps material permittivity in F/m. Poisson converts it to F/cm.
    EPSILON_0 = 8.8541878128e-12

    # Use the category to distinguish regions that carry mobile charge from other materials.
    PROPS = {
        'VACUUM':    {'eps': 1.0 * EPSILON_0,  'category': 'INSULATOR'},
        'OXIDE':     {'eps': 3.9 * EPSILON_0,  'category': 'OXIDE'},
        'SIO2':      {'eps': 3.9 * EPSILON_0,  'category': 'OXIDE'},
        'SILICON':   {'eps': 11.8 * EPSILON_0, 'category': 'SEMICONDUCTOR'},
        'GERMANIUM': {'eps': 16.2 * EPSILON_0, 'category': 'SEMICONDUCTOR'},
        'ALUMINUM':  {'eps': 1.0 * EPSILON_0,  'category': 'METAL'},
        'COPPER':    {'eps': 1.0 * EPSILON_0,  'category': 'METAL'}
    }

    @classmethod
    def get_material(cls, material_name):
        """Returns the properties of a material"""

        # Normalize the material name to the keys used by the database.
        material_name = material_name.upper()

        if material_name not in cls.PROPS:
            raise ValueError(f"Material '{material_name}' does not exist.")

        # Return the material properties used to classify elements and assemble Poisson.
        return cls.PROPS[material_name]
