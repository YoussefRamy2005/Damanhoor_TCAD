from math import pi, sqrt

import numpy as np
from Physics import constants
from Physics.physical_models.carrier_statistics import (
    equilibrium_carriers_and_slope,
    fermi_reference_offsets,
    get_carrier_statistics,
    resolve_semiconductor_dos,
)
from solver.Current_Density_Engine import schottky_exchange_rates

_DEGENERATE_ASYMPTOTIC_FACTOR = 0.75 * sqrt(pi)


class BoundaryManager:
    def __init__(self, payload, physics_engine=None):
        self.physics_engine = physics_engine
        self.ohmic, self.schottky = self._categorize_contacts(payload['contacts'])

    def initialize_device_boundaries(self, state):
        """Initialize zero-bias potential, carrier densities, and exchange rates on all contacts."""
        _, phi_i, velocities = self._get_semiconductor_reference()
        self._initialize_ohmic(state)
        self._initialize_schottky(state, phi_i, velocities)

    def apply_bias(self, state):
        """Apply contact voltages and enforce contact carrier boundary conditions."""
        self._apply_contact_potentials(state)
        self._apply_fixed_contact_carriers(state)
        self._zero_oxide_schottky_carriers(state)
        self._validate_schottky_exchange_guess(state)

    # ------------------------------------------------------------------
    # Contact Registry
    # ------------------------------------------------------------------

    @staticmethod
    def _categorize_contacts(contacts):
        """Split contact payload entries into ohmic and Schottky dictionaries."""
        ohmic = {}
        schottky = {}
        for name, contact in contacts.items():
            kind = contact['type'].upper()
            if kind == 'OHMIC':
                ohmic[name] = contact
            elif kind == 'SCHOTTKY':
                schottky[name] = contact
            else:
                raise ValueError(
                    f"Unsupported contact type '{kind}' on contact '{name}'."
                )
        return ohmic, schottky

    @staticmethod
    def _contact_nodes(contacts):
        """Return a flat integer array of node IDs across all contacts in a group."""
        return np.array(
            [idx for contact in contacts.values() for idx in contact['nodes']],
            dtype=int,
        )

    @staticmethod
    def _metal_potential(contact, phi_i):
        """Return zero-bias metal potential relative to the intrinsic Fermi level."""
        workfunction = contact.get('workfunction')
        return phi_i - float(workfunction) if workfunction is not None else 0.0

    def _get_semiconductor_reference(self):
        """Return Nc, intrinsic work function phi_i, and Schottky surface velocities."""
        if self.physics_engine is not None:
            self.physics_engine.update_temperature_dependent_parameters()
            return (
                self.physics_engine.Nc,
                self.physics_engine.get_intrinsic_workfunction(),
                self.physics_engine.get_schottky_surface_velocities(),
            )

    # ------------------------------------------------------------------
    # Ohmic Contact Initialization & Neutrality Solving
    # ------------------------------------------------------------------

    def _initialize_ohmic(self, state):
        """Store fixed zero-bias potential and charge-neutral carrier densities on ohmic nodes."""
        nodes = self._contact_nodes(self.ohmic)
        state.ohmic_nodes = nodes
        state.phi[nodes] = 0.0
        state.n[nodes] = state.p[nodes] = 0.0

        silicon_nodes = nodes[state.semiconductor_mask[nodes]]
        if silicon_nodes.size:
            phi_eq, n_eq, p_eq = self._compute_ohmic_equilibrium(state, silicon_nodes)
            state.phi[silicon_nodes] = phi_eq
            state.n[silicon_nodes] = n_eq
            state.p[silicon_nodes] = p_eq

        state.ohmic_phi_bnd = state.phi[nodes]
        state.ohmic_n_bnd = state.n[nodes]
        state.ohmic_p_bnd = state.p[nodes]

    def _compute_ohmic_equilibrium(self, state, silicon_nodes):
        """Compute charge-neutral (phi, n, p) on semiconductor ohmic nodes for the active statistics."""
        VT = constants.SimState.VT
        statistics = get_carrier_statistics(self.physics_engine)
        ni = state.nie[silicon_nodes]
        doping = state.contact_node_ND[silicon_nodes] - state.contact_node_NA[silicon_nodes]

        if statistics == "fermi":
            Nc, Nv = resolve_semiconductor_dos(state, self.physics_engine, silicon_nodes)
            phi_eq, n_eq, p_eq = self._solve_fermi_ohmic_neutrality(doping, ni, VT, Nc, Nv)
        else:
            phi_eq, n_eq, p_eq = self._solve_boltzmann_ohmic_neutrality(doping, ni, VT)

        return (
            phi_eq,
            np.maximum(n_eq, constants.CARRIER_FLOOR),
            np.maximum(p_eq, constants.CARRIER_FLOOR),
        )

    @staticmethod
    def _solve_boltzmann_ohmic_neutrality(doping, ni, VT):
        """Closed-form charge-neutral potential and densities under Boltzmann statistics."""
        doping = np.asarray(doping, dtype=float)
        ni = np.asarray(ni, dtype=float)
        majority = np.maximum(
            (np.abs(doping) + np.hypot(doping, 2.0 * ni)) / 2.0,
            constants.CARRIER_FLOOR,
        )
        minority = np.maximum(
            np.divide(ni**2, majority, out=ni.copy(), where=majority > 0.0),
            constants.CARRIER_FLOOR,
        )
        n = np.where(doping >= 0.0, majority, minority)
        p = np.where(doping >= 0.0, minority, majority)

        phi = np.zeros_like(doping, dtype=float)
        doped = doping != 0.0
        if np.any(doped):
            ni_safe = np.maximum(ni[doped], 1e-300)
            phi[doped] = np.sign(doping[doped]) * VT * np.log(majority[doped] / ni_safe)
        return phi, n, p

    @classmethod
    def _initial_fermi_ohmic_guess(cls, doping, ni, VT, Nc, Nv, eta_n0, eta_p0):
        """Seed Fermi ohmic potential from Boltzmann neutrality and Sommerfeld asymptotes."""
        phi, _, _ = cls._solve_boltzmann_ohmic_neutrality(doping, ni, VT)

        degenerate_n = doping > Nc
        if np.any(degenerate_n):
            eta_guess = (
                _DEGENERATE_ASYMPTOTIC_FACTOR * (doping[degenerate_n] / Nc[degenerate_n])
            ) ** (2.0 / 3.0)
            phi[degenerate_n] = VT * (eta_guess - eta_n0[degenerate_n])

        degenerate_p = doping < -Nv
        if np.any(degenerate_p):
            eta_guess = (
                _DEGENERATE_ASYMPTOTIC_FACTOR * (-doping[degenerate_p] / Nv[degenerate_p])
            ) ** (2.0 / 3.0)
            phi[degenerate_p] = VT * (eta_p0[degenerate_p] - eta_guess)

        return phi

    @staticmethod
    def _fermi_neutrality_step(charge, slope, VT, max_step):
        """Compute a safe, clipped 1D Newton update for local ohmic charge neutrality."""
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            raw_step = np.where(
                charge == 0.0,
                0.0,
                np.where(
                    slope > 0.0,
                    VT * charge / slope,
                    np.sign(charge) * max_step,
                ),
            )
        return np.clip(raw_step, -max_step, max_step)

    @staticmethod
    def _is_charge_neutral(charge, doping, n, p, rtol):
        """Return True when the charge-neutrality residual is within relative tolerance."""
        scale = np.maximum(np.maximum(np.abs(doping), n + p), 1e-300)
        return bool(np.all(np.abs(charge) <= rtol * scale))

    @classmethod
    def _solve_fermi_ohmic_neutrality(cls, doping, ni, VT, Nc, Nv, tol=1e-12, max_iter=100):
        """Solve local ohmic charge neutrality n(phi) - p(phi) = doping via damped 1D Newton."""
        doping = np.asarray(doping, dtype=float)
        ni = np.asarray(ni, dtype=float)
        Nc = np.asarray(Nc, dtype=float)
        Nv = np.asarray(Nv, dtype=float)
        eta_n0, eta_p0 = fermi_reference_offsets(ni, Nc, Nv)

        phi = cls._initial_fermi_ohmic_guess(doping, ni, VT, Nc, Nv, eta_n0, eta_p0)
        max_step = 10.0 * VT
        step_tol = tol * max(1.0, VT)

        n, p, slope = equilibrium_carriers_and_slope(
            phi, VT, ni, statistics="fermi", Nc=Nc, Nv=Nv, eta_n0=eta_n0, eta_p0=eta_p0
        )

        for _ in range(max_iter):
            charge = doping - (n - p)
            if cls._is_charge_neutral(charge, doping, n, p, rtol=1e-12):
                return phi, n, p

            dphi = cls._fermi_neutrality_step(charge, slope, VT, max_step)
            phi = phi + dphi

            n, p, slope = equilibrium_carriers_and_slope(
                phi, VT, ni, statistics="fermi", Nc=Nc, Nv=Nv, eta_n0=eta_n0, eta_p0=eta_p0
            )
            if not (np.isfinite(phi).all() and np.isfinite(n).all() and np.isfinite(p).all()):
                raise RuntimeError(
                    "Fermi-Dirac ohmic contact charge-neutrality solve produced nonfinite values."
                )

            if np.all(np.abs(dphi) <= step_tol) and cls._is_charge_neutral(
                doping - (n - p), doping, n, p, rtol=1e-10
            ):
                return phi, n, p

        raise RuntimeError(
            "Fermi-Dirac ohmic contact charge-neutrality solve failed to converge."
        )

    # ------------------------------------------------------------------
    # Schottky Contact Initialization & Exchange Setup
    # ------------------------------------------------------------------

    def _initialize_schottky(self, state, phi_i, velocities):
        """Store fixed potential, equilibrium densities, and thermionic exchange rates."""
        VT = constants.SimState.VT
        statistics = get_carrier_statistics(self.physics_engine)

        nodes = self._contact_nodes(self.schottky)
        state.schottky_contact_nodes = nodes
        state.schottky_nodes = nodes[state.semiconductor_mask[nodes]]
        state.n[nodes] = state.p[nodes] = 0.0

        exchange_contacts = {}
        for name, contact in self.schottky.items():
            self._initialize_schottky_contact(state, contact, phi_i, VT, statistics)
            if bool(contact.get('v_surf_config')):
                exchange_contacts[name] = contact

        state.schottky_phi_bnd = state.phi[nodes]
        state.schottky_n_bnd = state.n[state.schottky_nodes]
        state.schottky_p_bnd = state.p[state.schottky_nodes]

        self._configure_schottky_exchange(state, exchange_contacts, velocities)

    def _initialize_schottky_contact(self, state, contact, phi_i, VT, statistics):
        """Set metal potential and equilibrium carrier densities for a single Schottky contact."""
        ids = np.asarray(contact['nodes'], dtype=int)
        psi_m = self._metal_potential(contact, phi_i)
        state.phi[ids] = psi_m

        semiconductor = ids[state.semiconductor_mask[ids]]
        if not semiconductor.size:
            return

        ni = state.nie[semiconductor]
        Nc, Nv = (
            resolve_semiconductor_dos(state, self.physics_engine, semiconductor)
            if statistics == "fermi"
            else (None, None)
        )
        n_eq, p_eq, _ = equilibrium_carriers_and_slope(
            np.full(semiconductor.size, psi_m, dtype=float),
            VT,
            ni,
            statistics=statistics,
            Nc=Nc,
            Nv=Nv,
        )
        state.n[semiconductor] = np.maximum(n_eq, constants.CARRIER_FLOOR)
        state.p[semiconductor] = np.maximum(p_eq, constants.CARRIER_FLOOR)

    def _configure_schottky_exchange(self, state, exchange_contacts, velocities):
        """Compute active thermionic-exchange mask and surface recombination rates."""
        active = np.isin(state.schottky_nodes, self._contact_nodes(exchange_contacts))
        state.schottky_vsurf_mask = active
        rates = np.zeros((2, state.schottky_nodes.size))
        rates[:, active] = schottky_exchange_rates(state, exchange_contacts, velocities)
        state.schottky_s_n, state.schottky_s_p = rates

    # ------------------------------------------------------------------
    # Bias Application Helpers
    # ------------------------------------------------------------------

    def _apply_contact_potentials(self, state):
        """Apply zero-bias reference potentials plus applied terminal voltages."""
        state.phi[state.ohmic_nodes] = state.ohmic_phi_bnd
        state.phi[state.schottky_contact_nodes] = state.schottky_phi_bnd

        for contact in self.ohmic.values():
            state.phi[np.asarray(contact['nodes'], dtype=int)] += contact['voltage']
        for contact in self.schottky.values():
            state.phi[np.asarray(contact['nodes'], dtype=int)] += contact['voltage']

    @staticmethod
    def _apply_fixed_contact_carriers(state):
        """Enforce fixed Dirichlet carrier densities on ohmic and non-exchange Schottky nodes."""
        state.n[state.ohmic_nodes] = state.ohmic_n_bnd
        state.p[state.ohmic_nodes] = state.ohmic_p_bnd

        fixed = ~state.schottky_vsurf_mask
        fixed_nodes = state.schottky_vsurf_false_nodes
        state.n[fixed_nodes] = state.schottky_n_bnd[fixed]
        state.p[fixed_nodes] = state.schottky_p_bnd[fixed]

    @staticmethod
    def _zero_oxide_schottky_carriers(state):
        """Ensure carrier densities remain zero on non-semiconductor Schottky contact nodes."""
        contact_nodes = state.schottky_contact_nodes
        oxide_nodes = contact_nodes[~state.semiconductor_mask[contact_nodes]]
        state.n[oxide_nodes] = state.p[oxide_nodes] = 0.0

    @staticmethod
    def _validate_schottky_exchange_guess(state):
        """Validate active Schottky exchange carrier guesses and repair non-positive entries."""
        active = state.schottky_vsurf_mask
        active_nodes = state.schottky_vsurf_true_nodes
        if not active_nodes.size:
            return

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
