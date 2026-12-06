import numpy as np
from scipy.sparse import csr_matrix, diags

from Physics.constants import UM_TO_CM
from Physics.materials import silicon
from Solver_FVM.Current_Density_Engine import DualFaceReconstruction
from Solver_FVM.Engines.Gummel.Continuity_Engine import ContinuityEngine
from Solver_FVM.Mathematical_functions.Bernoulli import Bernoulli, scharfetter_gummel_balance, sg_voltage_slope


class ImpactIonization:
    """Integrate the reference Cartesian Chynoweth pair source over silicon."""

    def __init__(self, mesher, transport, thermal_voltage):
        self.endpoints = transport.endpoints
        self.thermal_voltage = thermal_voltage
        self.fit = DualFaceReconstruction(mesher, transport)

        # Each row maps nodal potential to the voltage drop phi_right - phi_left.
        left, right = self.endpoints.T
        edges = np.arange(len(left))
        shape = (len(edges), transport.num_nodes)
        self.drop = csr_matrix((np.ones(len(left)), (edges, right)), shape=shape)
        self.drop -= csr_matrix((np.ones(len(left)), (edges, left)), shape=shape)

        # Convert the physical field along an edge to an integrated face measurement.
        field_weight = -self.fit.face_lengths_cm / (transport.lengths * UM_TO_CM)
        face_field = diags(field_weight) @ self.drop
        self.field_components = (self.fit.x @ face_field, self.fit.y @ face_field)

    def evaluate(self, state, dn, dp, dn_slope=None, dp_slope=None, *, linearize=False):
        area = state.semiconductor_area
        generation = np.zeros(state.num_nodes)
        partials = [csr_matrix((state.num_nodes, state.num_nodes)) for _ in range(3)] if linearize else None
        fields = [component @ state.potential for component in self.field_components]

        # Use particle flows here. Multiplication by alpha gives pairs per volume per second.
        carriers = (("electron", state.n, dn, dn_slope, -1, silicon.IMPACT_N),
                    ("hole", state.p, dp, dp_slope, 1, silicon.IMPACT_P))
        for column, (carrier, density, coefficients, slopes, sign, parameters) in enumerate(carriers, 1):
            active, left, right, coefficient, argument = ContinuityEngine._edge_data(
                state.mesher, state.potential, coefficients, self.thermal_voltage, carrier,
                bandgap_shift=state.bandgap_shift, endpoints=self.endpoints
            )
            forward, reverse = Bernoulli(argument), Bernoulli(-argument)
            balance = scharfetter_gummel_balance(argument, density[left], density[right], forward, reverse)
            flow = coefficient * balance

            # At equilibrium the two directed flows cancel. Bound the uncertainty from
            # exponentiating log densities and subtracting those nearly equal terms.
            log_density = np.log(np.maximum(density, np.finfo(float).tiny))
            log_scale = 4 + abs(argument) + np.maximum(abs(log_density[left]), abs(log_density[right]))
            directed_sum = coefficient * (density[left] * forward + density[right] * reverse)
            face_roundoff = np.finfo(float).eps * log_scale * directed_sum

            if linearize:
                # Differentiate the SG face flow before reconstructing its Cartesian components.
                coefficient_slope = None if slopes is None else slopes[active]
                flow_slope = sg_voltage_slope(argument, density[left], density[right], coefficient,
                                              sign / self.thermal_voltage, balance, coefficient_slope)
                flow_phi = diags(flow_slope) @ self.drop[active]
                rows = np.arange(len(left))
                flow_density = csr_matrix((np.r_[coefficient * forward, -coefficient * reverse],
                                           (np.r_[rows, rows], np.r_[left, right])),
                                          shape=(len(left), state.num_nodes))

            for projection, field, gradient in zip((self.fit.x, self.fit.y), fields, self.field_components):
                fit = projection[:, active]
                flux = fit @ flow
                # An unresolved majority-carrier flux must not generate minority carriers.
                flux[abs(flux) <= abs(fit) @ face_roundoff] = 0.0
                prefactor, critical_field = parameters
                # exp(-B/|E|) and its slope both vanish in the zero-field limit.
                ratio = np.divide(critical_field, abs(field), out=np.full_like(field, np.inf), where=field != 0)
                alpha = prefactor * np.exp(-ratio)
                generation += area * alpha * abs(flux)

                if linearize:
                    slope = np.zeros_like(field)
                    finite = alpha > 0
                    slope[finite] = alpha[finite] * ratio[finite] / field[finite]
                    flux_weight = diags(area * alpha * np.sign(flux)) @ fit
                    partials[0] += diags(area * abs(flux) * slope) @ gradient + flux_weight @ flow_phi
                    partials[column] += flux_weight @ flow_density

        return generation, partials
