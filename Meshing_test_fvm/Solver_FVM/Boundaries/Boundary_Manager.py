import math

import numpy as np

from Meshing_FVM.Material_DB import MaterialDB
from Physics.constants import ELEMENTARY_CHARGE, UM_TO_CM, thermal_voltage
from Physics.materials import silicon


class BoundaryManager:
    """Apply silicon ohmic and thermionic contact models and dielectric gates."""

    def __init__(self, mesher, intrinsic_concentration, temperature=300.0, *, density_of_states=None,
                 electron_affinity=silicon.ELECTRON_AFFINITY,
                 richardson=(silicon.RICHARDSON_N, silicon.RICHARDSON_P)):

        # Keep the mesh, silicon parameters and temperature used to build terminal targets.
        self.mesher = mesher

        if not all(math.isfinite(value) and value > 0 for value in (intrinsic_concentration, temperature)):
            raise ValueError("Intrinsic carrier density and temperature must be finite and positive.")

        self.intrinsic_concentration = intrinsic_concentration
        self.temperature = temperature
        self.thermal_voltage = thermal_voltage(temperature)

        # Use the temperature-scaled silicon densities of states if the caller supplies no model
        # values.
        if density_of_states is None:
            scale = (temperature / 300.0) ** 1.5
            density_of_states = (silicon.NC_300 * scale, silicon.NV_300 * scale)

        self.density_of_states = density_of_states
        if not all(math.isfinite(value) and value > 0 for value in (*density_of_states, *richardson, electron_affinity)):
            raise ValueError("Contact material parameters must be finite and positive.")
        self.electron_affinity = electron_affinity
        self.richardson_n, self.richardson_p = richardson

    def apply_bias(self, state, voltages=None):
        """Set the contact targets in the state using applied voltages in V."""

        if state.mesher is not self.mesher:
            raise ValueError("The boundary manager and state must use the same mesh.")

        # Start from the registered terminal voltages and apply any overrides for this operating
        # point.
        applied_voltages = {contact["name"]: contact["voltage"] for contact in self.mesher.contacts}

        if voltages is not None:
            overrides = {name.upper(): voltage for name, voltage in voltages.items()}

            if len(overrides) != len(voltages):
                raise ValueError("Apply only one voltage per contact name.")

            unknown = set(overrides) - set(applied_voltages)

            if unknown:
                raise ValueError(f"Unknown contacts: {sorted(unknown)}.")

            applied_voltages.update(overrides)

        if not all(map(math.isfinite, applied_voltages.values())):
            raise ValueError("Applied voltages must be finite.")

        # Keep prescribed values separate from the finite-rate thermionic exchange terms.
        potential_bc, n_bc, p_bc = {}, {}, {}
        schottky_n, schottky_p = {}, {}

        for contact in self.mesher.contacts:
            contact_name = contact["name"]
            applied_voltage = applied_voltages[contact_name]
            contact_type = contact["type"].upper()

            if contact_type not in ("OHMIC", "GATE", "SCHOTTKY"):
                raise ValueError(f"Boundary model '{contact_type}' is not implemented for '{contact_name}'.")

            if not contact.get("node_ids") or not contact.get("edge_ids"):
                raise ValueError(f"Contact '{contact_name}' must be mapped to mesh edges before solving.")

            # Check the material on the contact edge itself, including internal interfaces
            contact_length = dict.fromkeys(contact["node_ids"], 0.0)

            for edge_id in contact["edge_ids"]:
                edge = self.mesher.edges[edge_id]

                ############### BUG if we define the ohmic contact on oxide it will cause an error.
                if contact_type == "GATE":
                    if "SEMICONDUCTOR" in edge["categories"] or not {"OXIDE", "INSULATOR"}.intersection(edge["categories"]):
                        raise ValueError(f"Gate '{contact_name}' must lie on a dielectric edge.")
                elif "SILICON" not in edge["materials"]:
                    raise ValueError(f"Carrier contact '{contact_name}' must meet silicon along each contact edge.")

                # Give each endpoint half of its contact-edge length for the integrated Schottky
                # carrier flux.

                ################ Check this later for shotkky contacts.
                if contact_type == "SCHOTTKY":
                    if sum(side["category"] == "SEMICONDUCTOR" for side in edge["sides"]) != 1:
                        raise ValueError(f"Schottky contact '{contact_name}' needs one silicon side per edge.")

                    for node_id in edge["nodes"]:
                        contact_length[node_id] += 0.5 * edge["primal_length"] * UM_TO_CM

            for node_id in contact["node_ids"]:

                
                if node_id in potential_bc:
                    raise ValueError(f"Node {node_id} belongs to multiple contacts.")

                if contact_type == "GATE":
                    # This target is the electrostatic voltage on the dielectric boundary
                    offset = contact.get("potential_offset", 0.0)
                    if contact.get("work_function") is not None:
                        nc, _ = self.density_of_states
                        # If user defines a metal work function,
                        #  apply the offset to the gate potential to account for the built-in barrier.
                        offset = (self.electron_affinity - contact["work_function"]
                                  + self.thermal_voltage * math.log(nc / self.intrinsic_concentration))
                    potential_bc[node_id] = applied_voltage + offset
                    continue

                # Check the semiconductor portion of the endpoint control volume before applying a
                # carrier boundary.

                ################ BUG if we define the ohmic contact on oxide it will cause an error.

                node = self.mesher.nodes[node_id]
                semiconductor_materials = {material for material in node["materials"]
                                           if MaterialDB.get_material(material)["category"] == "SEMICONDUCTOR"}

                if state.semiconductor_area[node_id] <= 0 or semiconductor_materials != {"SILICON"}:
                    raise ValueError(f"Carrier contact node {node_id} requires a silicon control volume.")

                # Use the local gap shift to obtain the intrinsic density at the contact node.
                shift = state.bandgap_shift[node_id]
                ni = self.intrinsic_concentration * math.exp(shift / self.thermal_voltage)  #ni Effective 

                # Fix n and p at an ohmic terminal. At a Schottky terminal, retain the
                # barrier-dependent exchange instead.
                if contact_type == "OHMIC":
                    n0, p0 = self._ohmic_densities(state.net_doping[node_id], ni) # Returns the majority and minority carrier densities
                    # at the ohmic contact node.
                    n_bc[node_id], p_bc[node_id] = n0, p0

                ## Check this later for shotkky contacts.    
                else:
                    n0, p0, speed_n, speed_p = self._thermionic_values(contact, ni, shift)
                    schottky_n[node_id] = contact_length[node_id] * speed_n, n0
                    schottky_p[node_id] = contact_length[node_id] * speed_p, p0

                # Add the applied voltage to the built-in potential set by the reservoir
                # concentrations.
                equilibrium_potential = self.thermal_voltage * (
                    math.log(n0) - math.log(ni)
                )
                potential_bc[node_id] = equilibrium_potential + applied_voltage

        # Stamp the contacted entries and keep the targets separate for matrix assembly
        state.contact_nodes = np.array(sorted(potential_bc), dtype=int)
        state.applied_voltages = applied_voltages
        state.potential_bc, state.n_bc, state.p_bc = potential_bc, n_bc, p_bc
        state.schottky_n, state.schottky_p = schottky_n, schottky_p

        # Start the trial fields at the prescribed values. Schottky carrier densities remain unknown.

        for node_id in potential_bc:
            state.potential[node_id] = potential_bc[node_id]

        # Dielectric-only carrier rows have a fixed zero target, including in restarted Newton solves.
        dielectric = state.semiconductor_area == 0  #  Check if this line is general for any material.
        state.n[dielectric] = 0.0
        state.p[dielectric] = 0.0

        for node_id in n_bc:
            state.n[node_id], state.p[node_id] = n_bc[node_id], p_bc[node_id]   #Only for ohmic contacts, the schottky contacts are not set here.
            #They are set in the schottky exchange terms.

    @staticmethod
    def _ohmic_densities(net_doping, ni):
        # Solve charge neutrality and n0*p0 = ni^2 without subtractive cancellation --> 
        # Catastropic cancellation occurs when the net doping
        #  is much larger than the intrinsic density. That's why there's absolute in net doping.
        half_doping = 0.5 * net_doping
        majority = abs(half_doping) + math.hypot(half_doping, ni)

        # Use mass action to obtain the minority density without subtracting nearly equal numbers.
        minority = (ni / majority) * ni
        return (majority, minority) if net_doping >= 0 else (minority, majority)


#### Check this later for shotkky contacts.
    def _thermionic_values(self, contact, ni, bandgap_shift):
        # The barrier fixes reference densities. The Richardson law gives the
        # exchange velocities for carrier flux at the silicon boundary.
        nc, nv = self.density_of_states
        # An explicit barrier is measured from the local conduction band.
        # A metal work function refers to vacuum and follows the symmetric band shift.
        barrier = contact.get("barrier_height")
        if barrier is None:
            work_function = contact.get("work_function")
            barrier = 0.7 if work_function is None else work_function - self.electron_affinity - bandgap_shift

        # Use the electron barrier for the reservoir density and mass action for the corresponding
        # hole density.
        log_n0 = math.log(nc) - barrier / self.thermal_voltage

        try:
            n0 = math.exp(log_n0)
            p0 = math.exp(2 * math.log(ni) - log_n0)
        except OverflowError as error:
            raise ValueError("The Schottky work function gives an unrepresentable reservoir density.") from error

        if min(n0, p0) <= 0:
            raise ValueError("The Schottky work function gives an unrepresentable reservoir density.")

        # The exchange rates use the full thermionic prefactor in cm/s.
        thermal_factor = self.temperature ** 2 / ELEMENTARY_CHARGE
        speed_n = self.richardson_n * thermal_factor / nc
        speed_p = self.richardson_p * thermal_factor / nv
        return n0, p0, contact.get("v_surf_n", speed_n), contact.get("v_surf_p", speed_p)
