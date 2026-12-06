import numpy as np

from Physics import constants
from Physics.materials import silicon
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from solver.Current_Density_Engine import schottky_exchange_rates


class BoundaryManager:
    """Set zero-bias contact values, then apply the terminal voltages."""

    def __init__(self, payload, physics_engine=None):
        if physics_engine is None:
            physics_engine = PhysicsEngine(PhysicsConfig(Eg_universal_model_temperature_dependence=False))
        self.physics_engine = physics_engine

        self.ohmic = payload.get('ohmic_contacts', {})
        self.schottky = payload.get('schottky_contacts', {})
        self._legacy_contact_doping = payload.get('contact_boundary_conditions', {})
        contact_groups = {'OHMIC': self.ohmic, 'SCHOTTKY': self.schottky}
        for name, contact in payload.get('contacts', {}).items():
            kind = contact['type'].upper()
            if kind not in contact_groups:
                raise ValueError(f"Unsupported contact type '{kind}' on contact '{name}'.")
            contact_groups[kind][name] = contact

    def initialize_device_boundaries(self, state):
        self.physics_engine.update_temperature_dependent_parameters()
        intrinsic_workfunction = self.physics_engine.get_intrinsic_workfunction()
        self._initialize_ohmic(state, intrinsic_workfunction)
        self._initialize_schottky(state, intrinsic_workfunction)

    def _initialize_ohmic(self, state, intrinsic_workfunction):
        """Fix the ohmic carrier densities using charge neutrality in silicon."""
        nodes = self._contact_nodes(self.ohmic)
        state.ohmic_nodes = nodes
        is_silicon = state.semiconductor_mask[nodes]
        silicon_nodes = nodes[is_silicon]
        contact_doping = []
        for name, contact in self.ohmic.items():
            ids = np.asarray(contact['nodes'], dtype=int)
            state.phi[ids] = self._metal_potential(name, contact, intrinsic_workfunction)
            net_doping = contact.get('net_doping')
            if net_doping is None:
                donors = self._legacy_contact_doping.get('contact_node_ND', state.ND)
                acceptors = self._legacy_contact_doping.get('contact_node_NA', state.NA)
                net_doping = donors[ids] - acceptors[ids]
            contact_doping.append(net_doping)
        state.ohmic_net_doping = np.concatenate(contact_doping) if contact_doping else np.empty(0)

        ni = state.nie[silicon_nodes]
        doping = state.ohmic_net_doping[is_silicon]

        majority = (np.abs(doping) + np.hypot(doping, 2 * ni)) / 2
        minority = np.divide(ni**2, majority, out=ni.copy(), where=majority > 0)

        state.n[nodes] = state.p[nodes] = 0.0
        state.n[silicon_nodes] = np.where(doping >= 0, majority, minority)
        state.p[silicon_nodes] = np.where(doping >= 0, minority, majority)
        state.phi[silicon_nodes] = 0.0

        doped = doping != 0
        state.phi[silicon_nodes[doped]] = (
            np.sign(doping[doped]) * constants.SimState.VT * np.log(majority[doped] / ni[doped])
        )

        state.ohmic_phi_bnd = state.phi[nodes]
        state.ohmic_n_bnd = state.n[nodes]
        state.ohmic_p_bnd = state.p[nodes]

    def _initialize_schottky(self, state, intrinsic_workfunction):
        """Fix one metal potential per contact and seed its thermionic exchange."""
        nodes = self._contact_nodes(self.schottky)
        silicon_nodes = nodes[state.semiconductor_mask[nodes]]
        state.schottky_contact_nodes = nodes
        state.schottky_nodes = silicon_nodes

        for name, contact in self.schottky.items():
            ids = np.asarray(contact['nodes'], dtype=int)
            state.phi[ids] = self._metal_potential(name, contact, intrinsic_workfunction)

        state.n[nodes] = state.p[nodes] = 0.0
        ni = state.nie[silicon_nodes]
        reduced_potential = state.phi[silicon_nodes] / constants.SimState.VT
        # Use the same Boltzmann densities as the zero-bias equilibrium solver.
        state.n[silicon_nodes] = np.maximum(ni * np.exp(reduced_potential), 1e-60)
        state.p[silicon_nodes] = np.maximum(ni * np.exp(-reduced_potential), 1e-60)

        state.schottky_phi_bnd = state.phi[nodes]
        state.schottky_n_bnd = state.n[silicon_nodes]
        state.schottky_p_bnd = state.p[silicon_nodes]
        state.schottky_s_n, state.schottky_s_p = schottky_exchange_rates(
            state, self.schottky, self.physics_engine.get_schottky_surface_velocities()
        )

    def apply_bias(self, state):
        """Apply voltages and keep valid Schottky silicon carrier guesses."""
        for contacts, nodes, phi_at_zero_bias in (
            (self.ohmic, state.ohmic_nodes, state.ohmic_phi_bnd),
            (self.schottky, state.schottky_contact_nodes, state.schottky_phi_bnd),
        ):
            state.phi[nodes] = phi_at_zero_bias
            for contact in contacts.values():
                state.phi[np.asarray(contact['nodes'], dtype=int)] += contact['voltage']

        state.n[state.ohmic_nodes] = state.ohmic_n_bnd
        state.p[state.ohmic_nodes] = state.ohmic_p_bnd
        schottky_nodes = state.schottky_contact_nodes
        insulator = schottky_nodes[~state.semiconductor_mask[schottky_nodes]]
        state.n[insulator] = state.p[insulator] = 0.0

        nodes = state.schottky_nodes
        for density, equilibrium in ((state.n, state.schottky_n_bnd), (state.p, state.schottky_p_bnd)):
            guess = density[nodes]
            invalid = ~np.isfinite(guess) | (guess <= 0.0)
            density[nodes[invalid]] = equilibrium[invalid]

    @staticmethod
    def _contact_nodes(contacts):
        return np.array([node for contact in contacts.values() for node in contact['nodes']], dtype=int)

    @staticmethod
    def _metal_potential(name, contact, intrinsic_workfunction):
        barrier = contact.get('barrier_height')
        workfunction = contact.get('workfunction')
        if barrier is not None and workfunction is not None:
            raise ValueError(f"Contact '{name}': specify either barrier_height or workfunction.")
        if barrier is not None:
            workfunction = silicon.affinity + float(barrier)
        if workfunction is None:
            return 0.0
        workfunction = float(workfunction)
        if not np.isfinite(workfunction):
            raise ValueError(f"Contact '{name}': the barrier or workfunction must be finite.")
        return intrinsic_workfunction - workfunction
