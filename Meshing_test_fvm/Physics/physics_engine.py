import math

import numpy as np

from Physics.constants import thermal_voltage
from Physics.materials import silicon
from Physics.models_config import PhysicsConfig
from Physics.physical_models.bandgap_narrowing import calculate_bandgap_narrowing
from Physics.physical_models.bandgap_temp_dependent import calculate_bandgap
from Physics.physical_models.mobility import calculate_field_mobility_and_slope, calculate_low_field_mobility
from Physics.physical_models.recombination import calculate_srh_factor, calculate_srh_lifetimes


class PhysicsEngine:
    """Evaluate material models and leave geometric integration to FVM assembly."""

    def __init__(self, config=None):

        # Read the selected models once for the simulation and form a common thermal voltage.
        self.config = PhysicsConfig() if config is None else config
        self.temperature = self.config.temperature

        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Temperature must be finite and positive.")

        self.thermal_voltage = thermal_voltage(self.temperature)

        # Check that fixed reference densities or diffusivities are positive before using them.
        for value in (self.config.intrinsic_concentration, self.config.electron_diffusivity, self.config.hole_diffusivity):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError("Intrinsic density and diffusivity overrides must be finite and positive.")

        # Validate the enabled models and their surface parameters before evaluating them.
        if self.config.bgn_KLAASSEN and self.config.bgn_SLOOTBOOM:
            raise ValueError("Select one bandgap-narrowing model per run.")

        velocities = (self.config.surface_velocity_n, self.config.surface_velocity_p)

        if any(not math.isfinite(value) or value < 0 for value in velocities):
            raise ValueError("Surface recombination velocities must be finite and nonnegative.")

        if self.config.linear_impact_ionization:
            raise ValueError("Impact ionization is unavailable in this solver.")

        # Use one silicon band reference for equilibrium, contacts and transport.
        self.bandgap = calculate_bandgap(self.temperature, varshni=self.config.Eg_universal_model_temperature_dependence,
                                        passler=self.config.Eg_Passler_model_temperature_dependence)

        # Apply the optional T^(3/2) correction to the conduction and valence band densities of
        # states.
        dos_scale = (self.temperature / 300.0) ** 1.5 if self.config.DOS_temperature_dependence else 1.0
        self.density_of_states = (dos_scale * silicon.NC_300, dos_scale * silicon.NV_300)

        # Keep a supplied intrinsic density. Otherwise compute it from the bandgap and densities of
        # states.
        self.intrinsic_concentration = self.config.intrinsic_concentration  ###Look at this

        if self.intrinsic_concentration is None:
            self.intrinsic_concentration = dos_scale * math.sqrt(silicon.NC_300 * silicon.NV_300) * math.exp(
                -self.bandgap / (2.0 * self.thermal_voltage)
            )

        if not math.isfinite(self.intrinsic_concentration) or self.intrinsic_concentration <= 0:
            raise ValueError("This temperature gives an invalid intrinsic density for the silicon model.")

    def carrier_potential_shift(self, state):
        """Return half the gap reduction, applied symmetrically to the two bands."""

        # Select the impurity fit, then divide the resulting gap reduction between the two band
        # edges.
        parameters = None

        if self.config.bgn_KLAASSEN:
            parameters = silicon.KLAASSEN
        elif self.config.bgn_SLOOTBOOM:
            parameters = silicon.SLOTBOOM

        return calculate_bandgap_narrowing(state.total_impurity, parameters) / 2  ## -->> Look into state

    def get_intrinsic_density(self, state):
        """Return the local intrinsic concentration in cm^-3."""

        # Bandgap narrowing increases the intrinsic density through the Boltzmann factor.
        return self.intrinsic_concentration * np.exp(state.bandgap_shift / self.thermal_voltage)

    def get_element_diffusivities(self, mesher):
        """Return one low-field diffusivity per triangle for each carrier, in cm^2/s."""

        # Allocate both arrays in triangle ID order. Dielectric elements keep zero carrier
        # diffusivity.
        electron_diffusivities = np.zeros(len(mesher.elements))
        hole_diffusivities = np.zeros(len(mesher.elements))

        for element in mesher.elements:

            if element["category"] != "SEMICONDUCTOR":
                continue

            if element["material"] != "SILICON":
                raise ValueError(f"No drift-diffusion material model for '{element['material']}'.")

            # Arora mobility depends on the total impurity, including compensated doping.
            triangle_id = element["id"]
            total_impurity = element["donor_concentration"] + element["acceptor_concentration"]

            if not self.config.doping_dependent_mobility:
                total_impurity = 0.0

            # Convert mobility to diffusivity with the Einstein relation unless a fixed value was
            # supplied.
            electron_diffusivities[triangle_id] = self.config.electron_diffusivity or (
                self.thermal_voltage * calculate_low_field_mobility(total_impurity, self.temperature, "n")
            )
            hole_diffusivities[triangle_id] = self.config.hole_diffusivity or (
                self.thermal_voltage * calculate_low_field_mobility(total_impurity, self.temperature, "p")
            )

        return electron_diffusivities, hole_diffusivities

    def get_field_diffusivity(self, low_field_diffusivity, electric_field, carrier_type):

        # Use just the field-dependent value when assembly does not need a Newton derivative.
        diffusivity, _ = self.get_field_diffusivity_and_slope(low_field_diffusivity, electric_field, carrier_type)
        return diffusivity

    def get_field_diffusivity_and_slope(self, low_field_diffusivity, electric_field, carrier_type):
        """Return diffusivity and its derivative with respect to signed electric field."""

        # Apply the mobility law, then use D = VT * mu for both value and derivative.
        low_field_mobility = low_field_diffusivity / self.thermal_voltage
        mobility, slope = calculate_field_mobility_and_slope(
            low_field_mobility, electric_field, self.temperature, carrier_type
        )
        return self.thermal_voltage * mobility, self.thermal_voltage * slope

    def get_integrated_recombination_factor(self, state):
        """Return the nodal factor multiplying n*p - ni_eff^2, after integration."""

        # Gummel uses the integrated pair-loss factor with one carrier held fixed.
        factor, _, _ = self._pair_loss_factor(state)
        return factor

    def get_newton_recombination(self, state):
        """Return integrated pair loss and its density derivatives at fixed potential."""

        factor, factor_n, factor_p = self._pair_loss_factor(state, differentiate=True)

        # Use the product rule for Newton because the coefficient and the carrier product can both
        # vary.
        pair_excess = state.n * state.p - self.get_intrinsic_density(state) ** 2
        return (factor * pair_excess, factor * state.p + factor_n * pair_excess,
                factor * state.n + factor_p * pair_excess)

    def _pair_loss_factor(self, state, differentiate=False):

        # Accumulate the integrated loss coefficient and its derivatives on silicon nodes.
        factor = np.zeros(state.num_nodes)
        factor_n, factor_p = np.zeros(state.num_nodes), np.zeros(state.num_nodes)
        active = state.semiconductor_area > 0
        n, p = state.n[active], state.p[active]
        ni = self.get_intrinsic_density(state)[active]
        area = state.semiconductor_area[active]

        # Bulk loss is integrated over area. Interface SRH uses the same
        # trap occupancy law with inverse velocities and edge length.
        terms = []

        if self.config.srh_recombination or self.config.con_srh_recombination:
            tau_n, tau_p = calculate_srh_lifetimes(state.total_impurity[active], self.config.con_srh_recombination)
            terms.append((area, tau_n, tau_p))

        if self.config.surface_recombination and min(self.config.surface_velocity_n, self.config.surface_velocity_p) > 0:
            terms.append((state.surface_length[active], 1 / self.config.surface_velocity_n,
                          1 / self.config.surface_velocity_p))

        # Use each term's own geometric measure when adding its share to the node.
        for measure, tau_n, tau_p in terms:
            local_factor = calculate_srh_factor(n, p, ni, self.thermal_voltage, tau_n, tau_p)
            coefficient = measure * local_factor
            factor[active] += coefficient

            # Differentiate the inverse SRH denominator with respect to n and p.
            if differentiate:
                factor_n[active] -= coefficient * local_factor * tau_p
                factor_p[active] -= coefficient * local_factor * tau_n

        # Add the direct and Auger terms over the semiconductor control-volume area.
        if self.config.direct_recombination:
            factor[active] += area * silicon.C_DIRECT

        if self.config.auger_recombination:
            factor[active] += area * (silicon.C_AUGER_N * n + silicon.C_AUGER_P * p)

            if differentiate:
                factor_n[active] += area * silicon.C_AUGER_N
                factor_p[active] += area * silicon.C_AUGER_P

        return factor, factor_n, factor_p
