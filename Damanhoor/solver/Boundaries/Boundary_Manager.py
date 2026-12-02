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
        Nc, phi_i, velocities = self._get_semiconductor_reference()

        state.schottky_s_n, state.schottky_s_p = schottky_exchange_rates(
            state, self.schottky, velocities
        )

        self._initialize_ohmic(state, phi_i)
        self._initialize_schottky(state, phi_i, Nc)

    def _initialize_ohmic(self, state, phi_i):
        """Store fixed zero-bias potential and charge-neutral carrier densities."""
        nodes = self._contact_nodes(self.ohmic)
        state.ohmic_nodes = nodes

        silicon_nodes = nodes[state.semiconductor_mask[nodes]]
        ni = state.nie[silicon_nodes]
        doping = (
            state.contact_node_ND[silicon_nodes]
            - state.contact_node_NA[silicon_nodes]
        )

        majority = (np.abs(doping) + np.hypot(doping, 2 * ni)) / 2
        minority = np.divide(
            ni**2,
            majority,
            out=ni.copy(),
            where=majority > 0
        )

        for contact in self.ohmic.values():
            state.phi[np.asarray(contact['nodes'], dtype=int)] = (
                self._metal_potential(contact, phi_i)
            )

        state.n[nodes] = state.p[nodes] = 0.0
        state.n[silicon_nodes] = np.where(doping >= 0, majority, minority)
        state.p[silicon_nodes] = np.where(doping >= 0, minority, majority)
        state.phi[silicon_nodes] = 0.0

        doped = doping != 0
        state.phi[silicon_nodes[doped]] = (
            np.sign(doping[doped])
            * constants.SimState.VT
            * np.log(majority[doped] / ni[doped])
        )

        state.ohmic_phi_bnd = state.phi[nodes]
        state.ohmic_n_bnd = state.n[nodes]
        state.ohmic_p_bnd = state.p[nodes]

    def _initialize_schottky(self, state, phi_i, Nc):
        """Store fixed potential and equilibrium densities for thermionic exchange."""
        VT = constants.SimState.VT
        nodes = state.schottky_contact_nodes = self._contact_nodes(self.schottky)
        state.schottky_nodes = nodes[state.semiconductor_mask[nodes]]

        state.n[nodes] = state.p[nodes] = 0.0

        for contact in self.schottky.values():
            ids = np.asarray(contact['nodes'], dtype=int)
            state.phi[ids] = self._metal_potential(contact, phi_i)

            semiconductor = ids[state.semiconductor_mask[ids]]
            if not semiconductor.size:
                continue

            barrier = contact.get('barrier_height')
            if barrier is None:
                metal = contact.get('workfunction')
                barrier = (
                    0.7 if metal is None
                    else float(metal) - silicon.affinity
                )

            ni = state.nie[semiconductor]
            n_eq = max(Nc * np.exp(-float(barrier) / VT), 1e-60)

            state.phi[semiconductor] = (
                VT * np.log(Nc / ni) - float(barrier)
            )
            state.n[semiconductor] = n_eq
            state.p[semiconductor] = np.maximum(ni**2 / n_eq, 1e-60)

        state.schottky_phi_bnd = state.phi[nodes]
        state.schottky_n_bnd = state.n[state.schottky_nodes]
        state.schottky_p_bnd = state.p[state.schottky_nodes]

    def apply_bias(self, state):
        state.phi[state.ohmic_nodes] = state.ohmic_phi_bnd

        for contact in self.ohmic.values():
            state.phi[np.asarray(contact['nodes'], dtype=int)] += contact['voltage']

        state.n[state.ohmic_nodes] = state.ohmic_n_bnd
        state.p[state.ohmic_nodes] = state.ohmic_p_bnd

        state.phi[state.schottky_contact_nodes] = state.schottky_phi_bnd

        for contact in self.schottky.values():
            state.phi[np.asarray(contact['nodes'], dtype=int)] += contact['voltage']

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

        barrier = contact.get('barrier_height')
        return (
            0.0
            if barrier is None
            else phi_i - (silicon.affinity + float(barrier))
        )

    def _get_semiconductor_reference(self):
        """Return Nc, the intrinsic work function, and default surface velocities."""
        if self.physics_engine is not None:
            self.physics_engine.update_temperature_dependent_parameters()

            return (
                self.physics_engine.Nc,
                self.physics_engine.get_intrinsic_workfunction(),
                self.physics_engine.get_schottky_surface_velocities(),
            )

        T, VT = constants.SimState.T, constants.SimState.VT
        dos_scale = (T / 300.0)**1.5

        Nc, Nv = silicon.Nc_300 * dos_scale, silicon.Nv_300 * dos_scale
        phi_i = (
            silicon.affinity
            + 0.5 * silicon.Eg_300
            + 0.5 * VT * np.log(Nc / Nv)
        )

        v_sn = silicon.A_richardson_n * T**2 / (constants.q * Nc)
        v_sp = silicon.A_richardson_p * T**2 / (constants.q * Nv)

        return Nc, phi_i, (v_sn, v_sp)







# import numpy as np

# from Physics import constants
# from Physics.materials import silicon
# from solver.Current_Density_Engine import schottky_exchange_rates


# class BoundaryManager:
#     """
#     Initializes and applies ohmic and Schottky contact boundary conditions.

#     Ohmic contacts:
#         Electrostatic potential and carrier concentrations are fixed.

#     Schottky contacts:
#         Electrostatic potential is fixed, while carrier concentrations remain
#         unknowns. Thermionic emission is imposed through the Robin terms
#         assembled by ElectronNewton and HoleNewton.
#     """

#     DEFAULT_SCHOTTKY_BARRIER = 0.7  # eV

#     def __init__(self, payload, physics_engine=None):
#         self.physics_engine = physics_engine
#         self.ohmic = {}
#         self.schottky = {}

#         for name, contact in payload["contacts"].items():
#             kind = contact["type"].upper()

#             if kind == "OHMIC":
#                 self.ohmic[name] = contact
#             elif kind == "SCHOTTKY":
#                 self.schottky[name] = contact
#             else:
#                 raise ValueError(
#                     f"Unsupported contact type '{kind}' on contact '{name}'."
#                 )

#         # Keep the per-contact semiconductor-node ordering identical to the
#         # ordering used by schottky_exchange_rates().
#         self._schottky_semiconductor_nodes = {}

#     def initialize_device_boundaries(self, state):
#         Nc, phi_i, velocities = self._get_semiconductor_reference()

#         state.schottky_s_n, state.schottky_s_p = schottky_exchange_rates(
#             state, self.schottky, velocities
#         )

#         self._initialize_ohmic(state, phi_i)
#         self._initialize_schottky(state, phi_i, Nc)

#     def _initialize_ohmic(self, state, phi_i):
#         """Store zero-bias potential and charge-neutral carrier densities."""
#         nodes = self._contact_nodes(self.ohmic)
#         state.ohmic_nodes = nodes

#         silicon_nodes = nodes[state.semiconductor_mask[nodes]]
#         ni = state.nie[silicon_nodes]
#         doping = (
#             state.contact_node_ND[silicon_nodes]
#             - state.contact_node_NA[silicon_nodes]
#         )

#         majority = (np.abs(doping) + np.hypot(doping, 2.0 * ni)) / 2.0
#         minority = np.divide(
#             ni**2,
#             majority,
#             out=ni.copy(),
#             where=majority > 0.0,
#         )

#         for contact in self.ohmic.values():
#             ids = np.asarray(contact["nodes"], dtype=int)
#             state.phi[ids] = self._metal_potential(contact, phi_i)

#         state.n[nodes] = 0.0
#         state.p[nodes] = 0.0

#         state.n[silicon_nodes] = np.where(
#             doping >= 0.0, majority, minority
#         )
#         state.p[silicon_nodes] = np.where(
#             doping >= 0.0, minority, majority
#         )

#         # Semiconductor electrostatic potential relative to the intrinsic
#         # reference, consistent with the carrier concentrations above.
#         state.phi[silicon_nodes] = 0.0
#         doped = doping != 0.0
#         state.phi[silicon_nodes[doped]] = (
#             np.sign(doping[doped])
#             * constants.SimState.VT
#             * np.log(majority[doped] / ni[doped])
#         )

#         state.ohmic_phi_bnd = state.phi[nodes].copy()
#         state.ohmic_n_bnd = state.n[nodes].copy()
#         state.ohmic_p_bnd = state.p[nodes].copy()

#     def _initialize_schottky(self, state, phi_i, Nc):
#         """
#         Store zero-bias Schottky references.

#         The semiconductor carrier concentrations at Schottky nodes are not
#         fixed. They remain Newton unknowns; n_eq and p_eq are the reference
#         concentrations used by the thermionic-emission boundary conditions.
#         """
#         nodes = self._contact_nodes(self.schottky)
#         state.schottky_contact_nodes = nodes

#         semiconductor_nodes = []
#         n_eq_zero_bias = []
#         p_eq_zero_bias = []

#         state.n[nodes] = 0.0
#         state.p[nodes] = 0.0

#         for name, contact in self.schottky.items():
#             ids = np.asarray(contact["nodes"], dtype=int)
#             sem_nodes = ids[state.semiconductor_mask[ids]]

#             # The metal and semiconductor contact nodes share the prescribed
#             # contact electrostatic potential.
#             state.phi[ids] = self._metal_potential(contact, phi_i)

#             if sem_nodes.size == 0:
#                 self._schottky_semiconductor_nodes[name] = sem_nodes
#                 continue

#             barrier = self._schottky_barrier(contact)
#             ni = state.nie[sem_nodes]

#             # Boltzmann thermionic-equilibrium references at zero applied bias.
#             n_eq = np.maximum(Nc * np.exp(-barrier / constants.SimState.VT), 1e-60)
#             p_eq = np.maximum(ni**2 / n_eq, 1e-60)

#             semiconductor_nodes.append(sem_nodes)
#             n_eq_zero_bias.append(np.full(sem_nodes.size, n_eq))
#             p_eq_zero_bias.append(p_eq)

#             self._schottky_semiconductor_nodes[name] = sem_nodes

#         if semiconductor_nodes:
#             state.schottky_nodes = np.concatenate(semiconductor_nodes)
#             state.schottky_n_eq_zero_bias = np.concatenate(n_eq_zero_bias)
#             state.schottky_p_eq_zero_bias = np.concatenate(p_eq_zero_bias)
#         else:
#             state.schottky_nodes = np.empty(0, dtype=int)
#             state.schottky_n_eq_zero_bias = np.empty(0, dtype=float)
#             state.schottky_p_eq_zero_bias = np.empty(0, dtype=float)

#         state.schottky_phi_bnd = state.phi[nodes].copy()

#         # At zero bias, the boundary references equal their equilibrium values.
#         state.schottky_n_bnd = state.schottky_n_eq_zero_bias.copy()
#         state.schottky_p_bnd = state.schottky_p_eq_zero_bias.copy()

#     def apply_bias(self, state):
#         """Apply contact voltages without fixing Schottky carrier unknowns."""
#         state.phi[state.ohmic_nodes] = state.ohmic_phi_bnd

#         for contact in self.ohmic.values():
#             ids = np.asarray(contact["nodes"], dtype=int)
#             state.phi[ids] += float(contact["voltage"])

#         state.n[state.ohmic_nodes] = state.ohmic_n_bnd
#         state.p[state.ohmic_nodes] = state.ohmic_p_bnd

#         state.phi[state.schottky_contact_nodes] = state.schottky_phi_bnd

#         # Rebuild the Schottky reference concentrations from their zero-bias
#         # values on every call; this prevents cumulative bias multiplication.
#         state.schottky_n_bnd = state.schottky_n_eq_zero_bias.copy()
#         state.schottky_p_bnd = state.schottky_p_eq_zero_bias.copy()

#         VT = constants.SimState.VT
#         n_offset = 0

#         for name, contact in self.schottky.items():
#             ids = np.asarray(contact["nodes"], dtype=int)
#             voltage = float(contact["voltage"])
#             state.phi[ids] += voltage

#             sem_nodes = self._schottky_semiconductor_nodes[name]
#             count = sem_nodes.size
#             if count == 0:
#                 continue

#             # Positive voltage raises phi. With the simulator's Boltzmann
#             # convention n ~ exp(phi/VT), the electron reference increases
#             # and the hole reference decreases.
#             exponent = np.clip(voltage / VT, -700.0, 700.0)
#             state.schottky_n_bnd[n_offset:n_offset + count] *= np.exp(exponent)
#             state.schottky_p_bnd[n_offset:n_offset + count] *= np.exp(-exponent)
#             n_offset += count

#     @staticmethod
#     def _contact_nodes(contacts):
#         if not contacts:
#             return np.empty(0, dtype=int)
#         return np.concatenate([
#             np.asarray(contact["nodes"], dtype=int)
#             for contact in contacts.values()
#         ])

#     @classmethod
#     def _schottky_barrier(cls, contact):
#         """
#         Resolve the electron barrier in eV.

#         Explicit barrier_height takes precedence. Otherwise derive it from
#         workfunction - electron_affinity. If neither is supplied, use 0.7 eV.
#         """
#         barrier = contact.get("barrier_height")
#         if barrier is not None:
#             barrier = float(barrier)
#         else:
#             workfunction = contact.get("workfunction")
#             if workfunction is None:
#                 barrier = cls.DEFAULT_SCHOTTKY_BARRIER
#             else:
#                 barrier = float(workfunction) - silicon.affinity

#         if not np.isfinite(barrier):
#             raise ValueError("Schottky barrier height must be finite.")

#         return barrier

#     @classmethod
#     def _metal_potential(cls, contact, phi_i):
#         """Return the metal electrostatic potential in the simulator's convention."""
#         barrier = cls._schottky_barrier(contact)
#         return phi_i - (silicon.affinity + barrier)

#     def _get_semiconductor_reference(self):
#         """Return Nc, intrinsic workfunction, and default surface velocities."""
#         if self.physics_engine is not None:
#             self.physics_engine.update_temperature_dependent_parameters()
#             return (
#                 self.physics_engine.Nc,
#                 self.physics_engine.get_intrinsic_workfunction(),
#                 self.physics_engine.get_schottky_surface_velocities(),
#             )

#         T = constants.SimState.T
#         VT = constants.SimState.VT
#         dos_scale = (T / 300.0) ** 1.5

#         Nc = silicon.Nc_300 * dos_scale
#         Nv = silicon.Nv_300 * dos_scale

#         phi_i = (
#             silicon.affinity
#             + 0.5 * silicon.Eg_300
#             + 0.5 * VT * np.log(Nc / Nv)
#         )

#         v_sn = silicon.A_richardson_n * T**2 / (constants.q * Nc)
#         v_sp = silicon.A_richardson_p * T**2 / (constants.q * Nv)

#         return Nc, phi_i, (v_sn, v_sp)
