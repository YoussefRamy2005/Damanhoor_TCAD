import warnings

import numpy as np
from Physics import constants
from Physics.materials import silicon
from solver.Current_Density_Engine import schottky_exchange_rates


class BoundaryManager:
    """
    Ohmic and Schottky contact boundary conditions. Any number of contacts of
    each type can be defined in one structure.

    Ohmic contacts:
        psi, n and p are fixed (Dirichlet). Semiconductor nodes use charge
        neutrality; metal-only nodes use the contact work function if one is
        given, otherwise the intrinsic level (psi = 0).

    Schottky contacts:
        psi is fixed at the metal potential psi = Phi_i - W_m (+ applied bias).
        On semiconductor nodes n and p stay unknowns, closed by thermionic
        emission: J = q v_s (c - c_eq) (Robin terms in the continuity engines).

    Work function / barrier height priority (identical for every contact, ohmic
    or Schottky, metal or semiconductor node):
        1. barrier_height  ->  W_m = affinity + barrier_height
        2. workfunction    ->  W_m = workfunction
        3. neither         ->  W_m = Phi_i (midgap metal, psi_metal = 0), as the
                               simulator always did for gates. A Schottky
                               contact on silicon then has phi_B ~ Eg/2; a
                               warning is issued so this is never silent.
    """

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

            self._check_barrier_and_workfunction(name, contact)

    def initialize_device_boundaries(self, state):
        phi_i, velocities = self._get_semiconductor_reference()

        state.schottky_s_n, state.schottky_s_p = schottky_exchange_rates(
            state, self.schottky, velocities
        )

        self._initialize_ohmic(state, phi_i)
        self._initialize_schottky(state, phi_i)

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

        state.ohmic_phi_bnd = state.phi[nodes].copy()
        state.ohmic_n_bnd = state.n[nodes].copy()
        state.ohmic_p_bnd = state.p[nodes].copy()

    def _initialize_schottky(self, state, phi_i):
        """
        Store the fixed zero-bias potential and the thermionic-emission
        reference densities n_eq, p_eq of every Schottky contact.

        Metal and semiconductor nodes of one contact share one potential,
        psi = Phi_i - W_m. The reference densities are the Boltzmann densities
        at that potential, n_eq = nie exp(psi/VT) = Nc exp(-phi_B/VT) (without
        bandgap narrowing), so they coincide exactly with the thermal
        equilibrium solution and the contact carries no current at zero bias.
        """
        VT = constants.SimState.VT
        nodes = state.schottky_contact_nodes = self._contact_nodes(self.schottky)
        state.schottky_nodes = nodes[state.semiconductor_mask[nodes]]

        state.n[nodes] = state.p[nodes] = 0.0

        for name, contact in self.schottky.items():
            ids = np.asarray(contact['nodes'], dtype=int)
            psi_m = self._metal_potential(contact, phi_i)
            state.phi[ids] = psi_m

            semiconductor = ids[state.semiconductor_mask[ids]]
            if not semiconductor.size:
                continue

            if self.metal_workfunction(contact) is None:
                warnings.warn(
                    f"Schottky contact '{name}' touches the semiconductor but defines "
                    f"neither barrier_height nor workfunction; using a midgap metal "
                    f"(phi_B = {phi_i - silicon.affinity:.3f} eV).",
                    stacklevel=2,
                )

            ni = state.nie[semiconductor]
            state.n[semiconductor] = np.maximum(ni * np.exp(psi_m / VT), 1e-60)
            state.p[semiconductor] = np.maximum(ni * np.exp(-psi_m / VT), 1e-60)

        state.schottky_phi_bnd = state.phi[nodes].copy()
        state.schottky_n_bnd = state.n[state.schottky_nodes].copy()
        state.schottky_p_bnd = state.p[state.schottky_nodes].copy()

    def apply_bias(self, state):
        """Shift every contact potential by its own voltage; fix ohmic carriers."""
        state.phi[state.ohmic_nodes] = state.ohmic_phi_bnd

        for contact in self.ohmic.values():
            state.phi[np.asarray(contact['nodes'], dtype=int)] += contact['voltage']

        state.n[state.ohmic_nodes] = state.ohmic_n_bnd
        state.p[state.ohmic_nodes] = state.ohmic_p_bnd

        # Schottky: only psi is fixed; carriers on semiconductor nodes are unknowns.
        # Metal/insulator-only contact nodes carry no carriers (like ohmic metal nodes).
        state.phi[state.schottky_contact_nodes] = state.schottky_phi_bnd
        metal = state.schottky_contact_nodes[~state.semiconductor_mask[state.schottky_contact_nodes]]
        state.n[metal] = state.p[metal] = 0.0

        for contact in self.schottky.values():
            state.phi[np.asarray(contact['nodes'], dtype=int)] += contact['voltage']

        # Schottky semiconductor nodes keep n, p as unknowns. Replace an unusable
        # initial guess there (zero, negative or nonfinite, e.g. from an
        # extrapolated or external guess) by the thermionic-emission reference.
        nodes = state.schottky_nodes
        for carriers, reference in ((state.n, state.schottky_n_bnd), (state.p, state.schottky_p_bnd)):
            guess = carriers[nodes]
            invalid = ~np.isfinite(guess) | (guess <= 0.0)
            carriers[nodes[invalid]] = reference[invalid]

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
    def metal_workfunction(contact):
        """
        Metal work function W_m in eV, or None if the contact defines neither
        barrier_height nor workfunction. barrier_height takes precedence over
        workfunction for every contact.
        """
        barrier = contact.get('barrier_height')
        if barrier is not None:
            return silicon.affinity + float(barrier)

        workfunction = contact.get('workfunction')
        if workfunction is not None:
            return float(workfunction)

        return None

    @classmethod
    def _metal_potential(cls, contact, phi_i):
        """Electrostatic potential of the metal at zero bias: psi = Phi_i - W_m."""
        workfunction = cls.metal_workfunction(contact)
        return 0.0 if workfunction is None else phi_i - workfunction

    @staticmethod
    def _check_barrier_and_workfunction(name, contact):
        barrier = contact.get('barrier_height')
        workfunction = contact.get('workfunction')
        for key, value in (('barrier_height', barrier), ('workfunction', workfunction)):
            if value is not None and not np.isfinite(float(value)):
                raise ValueError(f"Contact '{name}': {key} must be finite.")

        if barrier is not None and workfunction is not None:
            implied = float(workfunction) - silicon.affinity
            if abs(implied - float(barrier)) > 1e-6:
                warnings.warn(
                    f"Contact '{name}': barrier_height={float(barrier):.4f} eV and "
                    f"workfunction={float(workfunction):.4f} eV disagree "
                    f"(workfunction - affinity = {implied:.4f} eV). "
                    f"Using barrier_height.",
                    stacklevel=3,
                )

    def _get_semiconductor_reference(self):
        """Return the intrinsic work function Phi_i and default surface velocities."""
        if self.physics_engine is not None:
            self.physics_engine.update_temperature_dependent_parameters()

            return (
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

        return phi_i, (v_sn, v_sp)
