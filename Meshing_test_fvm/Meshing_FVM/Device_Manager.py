import math
from numbers import Integral

from Physics.physical_models.doping import gaussian_concentration, gaussian_lengths


class DeviceManager:

    def add_device_region(self, name, material, x_min=None, x_max=None, y_min=None, y_max=None,
                          region_id=None, color="lightgrey"):
        """Register a material region. An imported mesh can supply its geometry by tag."""

        # Use explicit bounds for a coordinate grid. A tagged mesh can supply the region geometry
        # later.
        bounds = (x_min, x_max, y_min, y_max)

        if bounds != (None, None, None, None):
            if any(value is None or not math.isfinite(value) for value in bounds):
                raise ValueError("Provide four finite region bounds or use triangle region tags.")

            if x_min >= x_max or y_min >= y_max:
                raise ValueError("A region must have positive width and height.")

        # Assign a new region ID if the user did not supply one
        if region_id is None:
            region_id = max((region["id"] for region in self.regions), default=0) + 1
        elif not isinstance(region_id, Integral):
            raise ValueError("Material region IDs must be integers.")
        elif any(region["id"] == region_id for region in self.regions):
            raise ValueError(f"Region ID {region_id} already exists.")

        # Store the region definition for material lookup and mesh classification.
        self.regions.append({
            "id": region_id,
            "name": name.upper(),
            "material": material.upper(),
            "color": color,
            "x_min": x_min, "x_max": x_max,
            "y_min": y_min, "y_max": y_max
        })

    def add_doping_region(self, doping_type, concentration, x_min=None, x_max=None, y_min=None, y_max=None,
                          *, region_id=None, profile="UNIFORM", char=None, junc=None, ratio_lat=0.7,
                          bulk_conc=None, direction="Y", lat_char=None, tolerance=0.0):
        """Define uniform doping or a Gaussian implant, with concentrations in cm^-3."""

        # A region tag describes a whole material region or limits a Gaussian implant.
        profile = profile.upper()

        if profile == "GAUSS":
            profile = "GAUSSIAN"

        if profile not in ("UNIFORM", "GAUSSIAN"):
            raise ValueError("Doping profile must be 'UNIFORM' or 'GAUSSIAN'.")

        if region_id is not None and not any(region["id"] == region_id for region in self.regions):
            raise ValueError(f"Doping refers to undefined region ID {region_id}.")

        # Uniform box doping has area. A Gaussian peak window can be a surface line.
        direction = direction.upper()
        if direction not in ("X", "Y"):
            raise ValueError("The implant direction must be X or Y.")

        # Coordinate decks may omit the lateral bounds and use a surface peak.
        if region_id is None and self.x_lines and self.y_lines:
            if x_min is None:
                x_min = 0.0 if direction == "X" else self.x_lines[0]
            if y_min is None:
                y_min = 0.0 if direction == "Y" else self.y_lines[0]
            if x_max is None:
                x_max = 0.0 if profile == "GAUSSIAN" and direction == "X" else self.x_lines[-1]
            if y_max is None:
                y_max = 0.0 if profile == "GAUSSIAN" and direction == "Y" else self.y_lines[-1]

        bounds = (x_min, x_max, y_min, y_max)

        if region_id is None or profile == "GAUSSIAN":
            if any(value is None or not math.isfinite(value) for value in bounds):
                raise ValueError("Provide four finite bounds for a coordinate doping profile.")

            if x_min > x_max or y_min > y_max:
                raise ValueError("Doping bounds must be in increasing order.")

            if profile == "UNIFORM" and (x_min == x_max or y_min == y_max):
                raise ValueError("A uniform doping region must have positive width and height.")
        elif any(value is not None for value in bounds):
            raise ValueError("Use either a material region tag or coordinate bounds for uniform doping.")

        # Check the value before storing it in cm^-3.
        if not math.isfinite(concentration):
            raise ValueError("Doping concentration must be finite.")

        # P-type is stored with a negative sign. Integration keeps both species separately.
        doping_type = doping_type.upper()

        if doping_type == "N":
            concentration = abs(concentration)
        elif doping_type == "P":
            concentration = -abs(concentration)
        else:
            raise ValueError("doping_type must be 'N' or 'P'.")

        # Keep the material tag or peak-window bounds alongside the signed concentration.
        doping = {
            "type": doping_type,
            "concentration": concentration,
            "profile": profile,
            "region_id": region_id,
            "x_min": x_min, "x_max": x_max,
            "y_min": y_min, "y_max": y_max
        }

        # Keep decay-length inputs separate from the concentration evaluation.
        if profile == "GAUSSIAN":
            if concentration == 0:
                raise ValueError("A Gaussian implant requires a positive peak concentration.")

            plateau = (y_min, y_max) if direction == "Y" else (x_min, x_max)
            if junc is not None:
                if not math.isfinite(junc):
                    raise ValueError("The Gaussian junction coordinate must be finite.")
                doping.update(junc=junc, direction=direction)

            if junc is not None and char is None and bulk_conc is None:
                x = (x_min + x_max) / 2 if direction == "Y" else junc
                y = junc if direction == "Y" else (y_min + y_max) / 2
                bulk_conc = self._opposite_doping_at(x, y, doping_type, region_id)

            doping["x_char"], doping["y_char"] = gaussian_lengths(
                abs(concentration), char, junc, bulk_conc, ratio_lat, direction,
                plateau=plateau, lat_char=lat_char
            )

        # Expand the sampling window after calculating the decay lengths, as in the FDM deck.
        # Mesh lines still follow the requested implant geometry.
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("The doping tolerance must be finite and nonnegative in µm.")
        if tolerance:
            if x_min is None:
                raise ValueError("A sampling tolerance requires a coordinate doping window.")
            doping.update(grid_bounds=bounds, x_min=x_min - tolerance, x_max=x_max + tolerance,
                          y_min=y_min - tolerance, y_max=y_max + tolerance)

        self.doping_regions.append(doping)

    def _opposite_doping_at(self, x, y, implant_type, region_id):
        """Sum existing opposite-species profiles at the requested junction."""
        background = 0.0
        for profile in self.doping_regions:
            if profile["type"] == implant_type:
                continue

            tag = profile.get("region_id")
            if tag is not None:
                if region_id is not None and tag != region_id:
                    continue
                if region_id is None:
                    region = next(region for region in self.regions if region["id"] == tag)
                    if region["x_min"] is None:
                        raise ValueError("Supply bulk_conc or an implant region_id for tagged background doping.")
                    if not (region["x_min"] <= x <= region["x_max"] and region["y_min"] <= y <= region["y_max"]):
                        continue

            if profile["profile"] == "GAUSSIAN":
                background += gaussian_concentration(x, y, profile)
            elif tag is not None or (profile["x_min"] <= x <= profile["x_max"] and profile["y_min"] <= y <= profile["y_max"]):
                background += abs(profile["concentration"])

        return background

    def add_contact(self, name, location=None, start_pos=None, end_pos=None, contact_type="OHMIC",
                    work_function=None, *, segment=None, x_min=None, x_max=None, y_min=None, y_max=None,
                    potential_offset=0.0, barrier_height=None, v_surf_n=None, v_surf_p=None):
        """Define a contact by mesh edge tags, by two endpoints, or by a rectangular side."""

        ##### Will perfrom a cleanup and I'll make it only xmin, xmax, ymin, ymax.\
        # The other options will be removed.

        ## Potential offset is used to set the gate potential in the gate contact type. It is not a boundary condition.

        # Store one name per terminal so its voltage and edge tags stay linked.
        name = name.upper()
        contact_type = contact_type.upper()

        if not name or any(contact["name"] == name for contact in self.contacts):
            raise ValueError(f"Contact name '{name}' must be nonempty and unique.")

        if contact_type not in ("OHMIC", "SCHOTTKY", "GATE"):
            raise ValueError("contact_type must be 'OHMIC', 'SCHOTTKY', or 'GATE'.")

        # An explicit Schottky barrier takes precedence over the barrier inferred from the metal.
        if work_function is not None and not math.isfinite(work_function):
            raise ValueError("The metal work function must be finite.")
        if barrier_height is not None and (contact_type != "SCHOTTKY" or not math.isfinite(barrier_height)):
            raise ValueError("A barrier height in eV applies only to Schottky contacts.")
        if contact_type == "GATE" and work_function is not None and potential_offset != 0:
            raise ValueError("Specify either the gate work function or its potential offset.")

        velocities = {}
        for key, value in (("v_surf_n", v_surf_n), ("v_surf_p", v_surf_p)):
            if value is not None:
                try:
                    velocity = float(value)
                except (ValueError, TypeError) as error:
                    raise ValueError(f"{key} requires a finite nonnegative velocity in cm/s.") from error
                if contact_type != "SCHOTTKY" or not math.isfinite(velocity) or velocity < 0:
                    raise ValueError(f"{key} requires a Schottky contact and a finite nonnegative velocity.")
                velocities[key] = velocity

        if not math.isfinite(potential_offset) or (contact_type != "GATE" and potential_offset != 0):
            raise ValueError("A finite potential offset can only be assigned to a gate.")

        # Store the electrical settings first. Mesh construction will attach the contact to its
        # edges.
        contact = {
            "name": name,
            "voltage": 0.0,  # Default applied voltage in V
            "type": contact_type,
            "work_function": work_function,
            "potential_offset": potential_offset,
            "barrier_height": barrier_height,
            **velocities
        }

        # The reference decks give the limits of a horizontal or vertical contact.
        bounds = (x_min, x_max, y_min, y_max)

        if bounds != (None, None, None, None):
            if segment is not None or location is not None or any(value is None or not math.isfinite(value) for value in bounds):
                raise ValueError("Provide four finite contact bounds or use one of the other contact definitions.")

            if x_min > x_max or y_min > y_max or (x_min == x_max) == (y_min == y_max):
                raise ValueError("Contact bounds must describe a horizontal or vertical line of positive length.")

            segment = ((x_min, y_min), (x_max, y_max))

        # Keep the side-based input for the original axis-aligned mesh builder.
        if location is not None:
            location = location.upper()

            if location not in ("TOP", "BOTTOM", "LEFT", "RIGHT") or segment is not None:
                raise ValueError("Choose a rectangular side or a coordinate segment.")

            if any(value is None or not math.isfinite(value) for value in (start_pos, end_pos)):
                raise ValueError("A side contact requires two finite positions.")

            min_pos, max_pos = sorted((start_pos, end_pos))

            if min_pos == max_pos:
                raise ValueError("A contact must have positive length.")

            # Reject side contacts sharing an interval or endpoint because those nodes would get two
            # boundary values.
            for other in self.contacts:
                if other.get("location") == location and max(other["min_pos"], min_pos) <= min(other["max_pos"], max_pos):
                    raise ValueError(f"Contact '{name}' overlaps or touches contact '{other['name']}'.")

            contact.update(location=location, min_pos=min_pos, max_pos=max_pos)

        elif start_pos is not None or end_pos is not None:
            raise ValueError("Side positions require a rectangular side.")

        elif segment is not None:
            # A physical segment can follow an internal interface or outer edge.
            start, end = (tuple(point) for point in segment)

            if len(start) != 2 or len(end) != 2 or start == end or not all(map(math.isfinite, start + end)):
                raise ValueError("A contact segment requires two distinct, finite (x, y) endpoints.")

            contact["segment"] = (start, end)

        # Save the definition once its format and geometry have been checked.
        self.contacts.append(contact)

    def set_contact_voltage(self, contact_name, voltage):
        """Set or update the voltage of an existing contact."""

        # Find the registered terminal without requiring the caller to match its capitalization.
        contact_name = contact_name.upper()

        if not math.isfinite(voltage):
            raise ValueError("Contact voltage must be finite.")

        # Update the applied bias for the named terminal. The boundary manager uses it when setting
        # the fields.
        for contact in self.contacts:
            if contact["name"] == contact_name:
                contact["voltage"] = voltage
                return

        raise ValueError(f"Contact '{contact_name}' not found!")
