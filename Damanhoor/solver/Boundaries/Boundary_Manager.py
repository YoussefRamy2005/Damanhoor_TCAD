import numpy as np
from Physics import constants
from Physics.materials import silicon
from solver.Current_Density_Engine import schottky_exchange_rates


class BoundaryManager:
    def __init__(self, payload, physics_engine=None):
        self.physics_engine = physics_engine
        self.ohmic = {}
        self.schottky = {}

        for name, contact in payload['contacts'].items():
            kind = contact['type'].upper()

            if kind == 'OHMIC':
                self.ohmic[name] = contact
            elif kind == 'SCHOTTKY':
                self.schottky[name] = contact
            else:
                raise ValueError(
                    f"Unsupported contact type '{kind}' on contact '{name}'."
                )

    def initialize_device_boundaries(self, state):
        _, phi_i, velocities = self._get_semiconductor_reference()

        self._initialize_ohmic(state, phi_i)
        self._initialize_schottky(state, phi_i, velocities)

    def _initialize_ohmic(self, state, phi_i):
        """Store fixed zero-bias potential and charge-neutral carrier densities."""

        #group all ohmic contact nodes together for efficiency
        nodes = self._contact_nodes(self.ohmic)
        state.ohmic_nodes = nodes

        # calculate the majority and minority carrier densities at the ohmic contact nodes
        silicon_nodes = nodes[state.semiconductor_mask[nodes]]
        ni = state.nie[silicon_nodes]
        doping = ( state.contact_node_ND[silicon_nodes] - state.contact_node_NA[silicon_nodes])

        majority = (np.abs(doping) + np.hypot(doping, 2 * ni)) / 2
        minority = np.divide(ni**2, majority, out=ni.copy(), where=majority > 0)

        for contact in self.ohmic.values():
            state.phi[np.asarray(contact['nodes'], dtype=int)] = (self._metal_potential(contact, phi_i))

        state.n[nodes] = state.p[nodes] = 0.0
        state.n[silicon_nodes] = np.where(doping >= 0, majority, minority)
        state.p[silicon_nodes] = np.where(doping >= 0, minority, majority)

        # calculate the contact potential relative to the intrinsic reference, consistent with the carrier concentrations above
        state.phi[silicon_nodes] = 0.0
        doped = doping != 0
        state.phi[silicon_nodes[doped]] = (np.sign(doping[doped]) * constants.SimState.VT * np.log(majority[doped] / ni[doped]))

        # store the zero-bias ohmic reference values for dirichlet boundary conditions in solver
        state.ohmic_phi_bnd = state.phi[nodes]
        state.ohmic_n_bnd = state.n[nodes]
        state.ohmic_p_bnd = state.p[nodes]


    def _initialize_schottky(self, state, phi_i, velocities):
        """Store fixed potential and equilibrium densities for thermionic exchange."""
        VT = constants.SimState.VT

        # group all Schottky contact nodes together for efficiency
        nodes = self._contact_nodes(self.schottky)
        state.schottky_contact_nodes = nodes
        state.schottky_nodes = nodes[state.semiconductor_mask[nodes]]

        # initialize the Schottky contact potential and carrier densities
        state.n[nodes] = state.p[nodes] = 0.0

        exchange_contacts = {}
        for name, contact in self.schottky.items():
            ids = np.asarray(contact['nodes'], dtype=int)
            psi_m = self._metal_potential(contact, phi_i)
            state.phi[ids] = psi_m

            mode = contact.get('v_surf_config')
            if mode is None or mode:
                exchange_contacts[name] = contact

            semiconductor = ids[state.semiconductor_mask[ids]]
            if not semiconductor.size:
                continue

            ni = state.nie[semiconductor]
            state.n[semiconductor] = np.maximum(ni * np.exp(psi_m / VT), 1e-60)
            state.p[semiconductor] = np.maximum(ni * np.exp(-psi_m / VT), 1e-60)

        # store the zero-bias Schottky reference values for thermionic exchange in solver for Robin boundary conditions
        state.schottky_phi_bnd = state.phi[nodes]
        state.schottky_n_bnd = state.n[state.schottky_nodes]
        state.schottky_p_bnd = state.p[state.schottky_nodes]

        active = np.isin(state.schottky_nodes, self._contact_nodes(exchange_contacts))
        state.schottky_vsurf_mask = active
        rates = np.zeros((2, state.schottky_nodes.size))
        rates[:, active] = schottky_exchange_rates(state, exchange_contacts, velocities)
        state.schottky_s_n, state.schottky_s_p = rates


    def apply_bias(self, state):
        """Apply contact voltages."""
        state.phi[state.ohmic_nodes] = state.ohmic_phi_bnd
        state.phi[state.schottky_contact_nodes] = state.schottky_phi_bnd

        for contact in self.ohmic.values():
            state.phi[np.asarray(contact['nodes'], dtype=int)] += contact['voltage']
        for contact in self.schottky.values():
            state.phi[np.asarray(contact['nodes'], dtype=int)] += contact['voltage']

        state.n[state.ohmic_nodes] = state.ohmic_n_bnd
        state.p[state.ohmic_nodes] = state.ohmic_p_bnd
        fixed = ~state.schottky_vsurf_mask
        fixed_nodes = state.schottky_vsurf_false_nodes
        state.n[fixed_nodes] = state.schottky_n_bnd[fixed]
        state.p[fixed_nodes] = state.schottky_p_bnd[fixed]

        contact_nodes = state.schottky_contact_nodes
        oxide_nodes = contact_nodes[~state.semiconductor_mask[contact_nodes]]
        state.n[oxide_nodes] = state.p[oxide_nodes] = 0.0

        active = state.schottky_vsurf_mask
        active_nodes = state.schottky_vsurf_true_nodes
        if active_nodes.size:
            pairs = (
                ('n', state.n, state.schottky_n_bnd),
                ('p', state.p, state.schottky_p_bnd),
            )
            for name, density, _ in pairs:
                if not np.all(np.isfinite(density[active_nodes])):
                    raise ValueError(
                        f"Non-finite initial guess detected for '{name}' at Schottky exchange nodes."
                    )
            for _, density, equilibrium in pairs:
                non_positive = density[active_nodes] <= 0.0
                if np.any(non_positive):
                    density[active_nodes[non_positive]] = equilibrium[active][non_positive]



    def _get_semiconductor_reference(self):
        """Return Nc, the intrinsic work function, and default surface velocities."""
        if self.physics_engine is not None:
            self.physics_engine.update_temperature_dependent_parameters()

            return (
                self.physics_engine.Nc,
                self.physics_engine.get_intrinsic_workfunction(),
                self.physics_engine.get_schottky_surface_velocities(),
            )

        # T, VT = constants.SimState.T, constants.SimState.VT
        # dos_scale = (T / 300.0)**1.5

        # Nc = silicon.Nc_300 * dos_scale
        # Nv = silicon.Nv_300 * dos_scale
        # phi_i = (silicon.affinity + (0.5 * silicon.Eg_300) + (0.5 * VT * np.log(Nc / Nv)))
        

        # v_sn = silicon.A_richardson_n * T**2 / (constants.q * Nc)
        # v_sp = silicon.A_richardson_p * T**2 / (constants.q * Nv)

        # return Nc, phi_i, (v_sn, v_sp)






    @staticmethod
    def _contact_nodes(contacts):
        return np.array(
            [
                idx
                for contact in contacts.values()
                for idx in contact['nodes']
            ],
            dtype=int
        )

    @staticmethod
    def _metal_potential(contact, phi_i):
        workfunction = contact.get('workfunction')

        if workfunction is not None:
            return phi_i - float(workfunction)
        else:
            return 0.0
















# import numpy as np
# from Physics import constants
# from Physics.materials import silicon
# from solver.Current_Density_Engine import schottky_exchange_rates


# class BoundaryManager:
#     def __init__(self, payload, physics_engine=None):
#         self.physics_engine = physics_engine
#         self.ohmic = {}
#         self.schottky = {}

#         for name, contact in payload['contacts'].items():
#             kind = contact['type'].upper()

#             if kind == 'OHMIC':
#                 self.ohmic[name] = contact
#             elif kind == 'SCHOTTKY':
#                 self.schottky[name] = contact
#             else:
#                 raise ValueError(
#                     f"Unsupported contact type '{kind}' on contact '{name}'."
#                 )

#     def initialize_device_boundaries(self, state):
#         _, phi_i, velocities = self._get_semiconductor_reference()

#         self._initialize_ohmic(state, phi_i)
#         self._initialize_schottky(state, phi_i, velocities)

#     def _initialize_ohmic(self, state, phi_i):
#         """Store fixed zero-bias potential and charge-neutral carrier densities."""

#         #group all ohmic contact nodes together for efficiency
#         nodes = self._contact_nodes(self.ohmic)
#         state.ohmic_nodes = nodes

#         # calculate the majority and minority carrier densities at the ohmic contact nodes
#         silicon_nodes = nodes[state.semiconductor_mask[nodes]]
#         ni = state.nie[silicon_nodes]
#         doping = ( state.contact_node_ND[silicon_nodes] - state.contact_node_NA[silicon_nodes])

#         majority = (np.abs(doping) + np.hypot(doping, 2 * ni)) / 2
#         minority = np.divide(ni**2, majority, out=ni.copy(), where=majority > 0)

#         for contact in self.ohmic.values():
#             state.phi[np.asarray(contact['nodes'], dtype=int)] = (self._metal_potential(contact, phi_i))

#         state.n[nodes] = state.p[nodes] = 0.0
#         state.n[silicon_nodes] = np.where(doping >= 0, majority, minority)
#         state.p[silicon_nodes] = np.where(doping >= 0, minority, majority)

#         # calculate the contact potential relative to the intrinsic reference, consistent with the carrier concentrations above
#         state.phi[silicon_nodes] = 0.0
#         doped = doping != 0
#         state.phi[silicon_nodes[doped]] = (np.sign(doping[doped]) * constants.SimState.VT * np.log(majority[doped] / ni[doped]))

#         # store the zero-bias ohmic reference values for dirichlet boundary conditions in solver
#         state.ohmic_phi_bnd = state.phi[nodes]
#         state.ohmic_n_bnd = state.n[nodes]
#         state.ohmic_p_bnd = state.p[nodes]


#     def _initialize_schottky(self, state, phi_i, velocities):
#         """Store metal potentials and carrier boundary data at zero bias."""
#         VT = constants.SimState.VT
#         nodes = self._contact_nodes(self.schottky)
#         silicon_nodes = nodes[state.semiconductor_mask[nodes]]
#         state.schottky_contact_nodes = nodes
#         state.schottky_nodes = silicon_nodes

#         # Legacy payloads can omit the mode or carry None.
#         exchange_contacts = {
#             name: contact for name, contact in self.schottky.items()
#             if contact.get('v_surf_config') is None or contact['v_surf_config']
#         }
#         active = np.isin(silicon_nodes, self._contact_nodes(exchange_contacts))
#         state.schottky_vsurf_mask = active

#         for contact in self.schottky.values():
#             ids = np.asarray(contact['nodes'], dtype=int)
#             state.phi[ids] = self._metal_potential(contact, phi_i)

#         state.n[nodes] = state.p[nodes] = 0.0
#         ni = state.nie[silicon_nodes]
#         potential_over_vt = state.phi[silicon_nodes] / VT
#         state.n[silicon_nodes] = np.maximum(ni * np.exp(potential_over_vt), 1e-60)
#         state.p[silicon_nodes] = np.maximum(ni * np.exp(-potential_over_vt), 1e-60)

#         state.schottky_phi_bnd = state.phi[nodes]
#         state.schottky_n_bnd = state.n[silicon_nodes]
#         state.schottky_p_bnd = state.p[silicon_nodes]

#         rates = np.zeros((2, silicon_nodes.size))
#         rates[:, active] = schottky_exchange_rates(state, exchange_contacts, velocities)
#         state.schottky_s_n, state.schottky_s_p = rates


#     def apply_bias(self, state):
#         """Apply contact voltages."""
#         state.phi[state.ohmic_nodes] = state.ohmic_phi_bnd
#         state.phi[state.schottky_contact_nodes] = state.schottky_phi_bnd

#         for contact in self.ohmic.values():
#             state.phi[np.asarray(contact['nodes'], dtype=int)] += contact['voltage']
#         for contact in self.schottky.values():
#             state.phi[np.asarray(contact['nodes'], dtype=int)] += contact['voltage']

#         state.n[state.ohmic_nodes] = state.ohmic_n_bnd
#         state.p[state.ohmic_nodes] = state.ohmic_p_bnd

#         fixed = ~state.schottky_vsurf_mask
#         fixed_nodes = state.schottky_vsurf_false_nodes
#         state.n[fixed_nodes] = state.schottky_n_bnd[fixed]
#         state.p[fixed_nodes] = state.schottky_p_bnd[fixed]

#         contact_nodes = state.schottky_contact_nodes
#         oxide_nodes = contact_nodes[~state.semiconductor_mask[contact_nodes]]
#         state.n[oxide_nodes] = state.p[oxide_nodes] = 0.0

#         active = state.schottky_vsurf_mask
#         active_nodes = state.schottky_vsurf_true_nodes
#         for density, equilibrium in ((state.n, state.schottky_n_bnd), (state.p, state.schottky_p_bnd)):
#             guess = density[active_nodes]
#             invalid = ~np.isfinite(guess) | (guess <= 0.0)
#             density[active_nodes[invalid]] = equilibrium[active][invalid]



#     def _get_semiconductor_reference(self):
#         """Return Nc, the intrinsic work function, and default surface velocities."""
#         if self.physics_engine is not None:
#             self.physics_engine.update_temperature_dependent_parameters()

#             return (
#                 self.physics_engine.Nc,
#                 self.physics_engine.get_intrinsic_workfunction(),
#                 self.physics_engine.get_schottky_surface_velocities(),
#             )

#         # T, VT = constants.SimState.T, constants.SimState.VT
#         # dos_scale = (T / 300.0)**1.5

#         # Nc = silicon.Nc_300 * dos_scale
#         # Nv = silicon.Nv_300 * dos_scale
#         # phi_i = (silicon.affinity + (0.5 * silicon.Eg_300) + (0.5 * VT * np.log(Nc / Nv)))
        

#         # v_sn = silicon.A_richardson_n * T**2 / (constants.q * Nc)
#         # v_sp = silicon.A_richardson_p * T**2 / (constants.q * Nv)

#         # return Nc, phi_i, (v_sn, v_sp)






#     @staticmethod
#     def _contact_nodes(contacts):
#         return np.array(
#             [
#                 idx
#                 for contact in contacts.values()
#                 for idx in contact['nodes']
#             ],
#             dtype=int
#         )

#     @staticmethod
#     def _metal_potential(contact, phi_i):
#         workfunction = contact.get('workfunction')

#         if workfunction is not None:
#             return phi_i - float(workfunction)
#         else:
#             return 0.0




