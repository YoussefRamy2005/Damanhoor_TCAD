# Physics_Engine.py

import numpy as np
from Physics import constants
from Physics.models_config import PhysicsConfig

# 1. Import Material Properties
from Physics.materials import silicon

# 2. Import Physical Models
from Physics.physical_models.bandgap_temp_dependent import (
    calculate_temperature_dependent_bandgap_universal,
    calculate_temperature_dependent_bandgap_Passler
)
from Physics.physical_models.bandgap_narrowing import calculate_nie_node
from Physics.physical_models.mobility import (
    calculate_node_Low_Field_mobility,
    calculate_field_dependent_mobility,
    calculate_node_diffusion_coefficient,
    calculate_carrier_temperature_dependent_mobility,
)

from Physics.physical_models.generation import (
    calculate_impact_ionization,
    calculate_impact_ionization_carrier_temperature,
)
from Physics.physical_models.energy_balance import (
    energy_relaxation_time,
    energy_loss_rate,
)

from Physics.physical_models.recombination import (
    calculate_Auger_recombination_newton,
    calculate_SRH_recombination_newton,
    calculate_tau_node, 
    calculate_srh_recombination,
    calculate_direct_recombination,
    calculate_SRH_recombination_newton,
    calculate_Auger_components_newton,
)

class PhysicsEngine:
    def __init__(self, config: PhysicsConfig):
        self.config = config
        
        self.bgn_model_name = None
        if self.config.bgn_KLAASSEN:
            self.bgn_model_name = 'KLAASSEN'
        elif self.config.bgn_SLOOTBOOM:
            self.bgn_model_name = 'SLOOTBOOM'
            
        self.update_temperature_dependent_parameters()

    def update_temperature_dependent_parameters(self):
        current_temp = constants.SimState.T
        
        # Engine controls Bandgap model
        if self.config.Eg_Passler_model_temperature_dependence:
            self.Eg = calculate_temperature_dependent_bandgap_Passler(current_temp)
        elif self.config.Eg_universal_model_temperature_dependence:
            self.Eg = calculate_temperature_dependent_bandgap_universal(current_temp)
        else:
            self.Eg = silicon.Eg_300
            
        if self.config.DOS_temperature_dependence:
            self.Nc = silicon.Nc_300 * ((current_temp / 300.0) ** 1.5)
            self.Nv = silicon.Nv_300 * ((current_temp / 300.0) ** 1.5)
        else:
            self.Nc = silicon.Nc_300
            self.Nv = silicon.Nv_300

        self.ni_base = np.sqrt(self.Nc * self.Nv) * np.exp(-self.Eg / (2 * constants.K_B * current_temp))

    def get_intrinsic_workfunction(self):
        """
        Returns the vacuum-to-intrinsic-Fermi-level energy (Phi_i, in eV)
        consistent with the current temperature-dependent Eg, Nc, Nv.
        """
        VT = constants.SimState.VT
        return silicon.affinity + 0.5 * self.Eg + 0.5 * VT * np.log(self.Nc / self.Nv)

    def get_schottky_surface_velocities(self):
        """
        Returns Crowell-Sze thermionic emission / surface recombination
        velocities (v_sn, v_sp) in cm/s from effective Richardson constants.
        """
        T = constants.SimState.T
        q = constants.q
        v_sn = (silicon.A_richardson_n * (T ** 2)) / (q * self.Nc)
        v_sp = (silicon.A_richardson_p * (T ** 2)) / (q * self.Nv)
        return v_sn, v_sp


    def get_base_properties(self, region_name):
        """
        Returns the undoped default base values (mu0, tau0) for a given region material.
        Used by the PropertyAssigner for FVM control volume integration before Doping is applied.
        """
        from Mesh.mesh_gen import MaterialDB
        cat = MaterialDB.PROPS.get(region_name.upper(), {'category': 'UNKNOWN'})['category']
        
        if cat == 'SEMICONDUCTOR':
            # For now, defaults to Silicon. Easily extendable to Ge, SiC, etc.
            return {
                'mu0_n': silicon.arora_n['mu1'] + silicon.arora_n['mu2'],
                'mu0_p': silicon.arora_p['mu1'] + silicon.arora_p['mu2'],
                'tau0_n': silicon.tau_n0,
                'tau0_p': silicon.tau_p0
            }
        else:
            return {'mu0_n': 0.0, 'mu0_p': 0.0, 'tau0_n': 0.0, 'tau0_p': 0.0}
        
    def get_nie_node(self, net_doping):
        """
        Returns the effective intrinsic concentration (nie).
        Engine controls the BGN flags and passes the correct parameters.
        """
        if self.config.bgn_KLAASSEN:
            return calculate_nie_node(self.ni_base, net_doping, silicon.KLAASSEN)
        elif self.config.bgn_SLOOTBOOM:
            return calculate_nie_node(self.ni_base, net_doping, silicon.SLOOTBOOM)
        else:
            # If no BGN model is enabled, simply return the base ni
            return self.ni_base
        
    def get_low_field_mobility(self, total_impurity, mu0, carrier_type='n'):
        # Pass the integrated mu0 to the model
        if self.config.doping_dependent_mobility:
            return calculate_node_Low_Field_mobility(total_impurity, mu0, carrier_type)
        else:
            return mu0

    def get_field_dependent_mobility(self, mu_low_field, E_field, carrier_type='n'):
        # Engine controls Field-Dependent Mobility flag
        if self.config.field_dependent_mobility:
            return calculate_field_dependent_mobility(mu_low_field, E_field, carrier_type,
                                                      use_canali=self.config.canali_beta)
        else:
            return mu_low_field

    def get_diffusion_coefficient(self, mu):
        """
        Returns the diffusion coefficient using the Einstein relation.
        """
        D = calculate_node_diffusion_coefficient(mu)
        return D

    def get_lifetimes(self, total_impurity, tau0_n, tau0_p):
        # Pass the integrated tau0 to the model
        if self.config.con_srh_recombination:
            return calculate_tau_node(total_impurity, tau0_n, tau0_p)
        else:
            return tau0_n, tau0_p
        
    def get_recombination(self, n, p, nie, tau_n, tau_p, carrier_type='n'):
        # Engine controls which Recombination models are added to the matrices
        main_diag = np.zeros_like(n)
        b_vec = np.zeros_like(n)

        if self.config.con_srh_recombination or self.config.srh_recombination:
            diag_srh, b_srh = calculate_srh_recombination(n, p, nie, tau_n, tau_p, carrier_type)
            main_diag += diag_srh
            b_vec += b_srh

        if self.config.direct_recombination:
            diag_dir, b_dir = calculate_direct_recombination(n, p, nie, carrier_type)
            main_diag += diag_dir
            b_vec += b_dir

        if self.config.auger_recombination:
            raise ValueError("Auger Recombination isn't supported in linear carrier solvers.")

        return main_diag, b_vec


    def get_generation(self, n, p, E_edge_x, E_edge_y, Jn_edge_x, Jn_edge_y, Jp_edge_x, Jp_edge_y):
        # Engine controls which Generation models are added to the matrices
        main_diag = np.zeros_like(n)
        b_vec = np.zeros_like(n)

        if self.config.linear_impact_ionization:
            diag_gen, b_gen = calculate_impact_ionization(n, p, E_edge_x, E_edge_y, Jn_edge_x, Jn_edge_y, Jp_edge_x, Jp_edge_y)
            main_diag += diag_gen
            b_vec += b_gen

        return main_diag, b_vec

    def get_newton_recombination(self, n, p, nie, tau_n, tau_p):
        """
        Engine controls which Recombination models are added to the Newton Jacobian.
        Returns total R, dR/dn, and dR/dp.
        """
        R_tot = np.zeros_like(n)
        dR_dn_tot = np.zeros_like(n)
        dR_dp_tot = np.zeros_like(p)

        # 1. SRH Recombination
        if self.config.con_srh_recombination or self.config.srh_recombination:
            R_srh, dRsrh_dn, dRsrh_dp = calculate_SRH_recombination_newton(n, p, nie, tau_n, tau_p)
            R_tot += R_srh
            dR_dn_tot += dRsrh_dn
            dR_dp_tot += dRsrh_dp

        # 2. auger Recombination
        if self.config.auger_recombination:
            R_aug, dRaug_dn, dRaug_dp = calculate_Auger_recombination_newton(n, p, nie)
            R_tot += R_aug
            dR_dn_tot += dRaug_dn
            dR_dp_tot += dRaug_dp

        return R_tot, dR_dn_tot, dR_dp_tot


    # =====================================================================
    # Hydrodynamic / Energy Balance model hooks (ATLAS Section 3.4)
    # =====================================================================
    @property
    def ksn(self):
        """Electron scattering-law exponent xi_n (ATLAS KSN)."""
        return silicon.ksn if self.config.ksn is None else self.config.ksn

    @property
    def ksp(self):
        """Hole scattering-law exponent xi_p (ATLAS KSP)."""
        return silicon.ksp if self.config.ksp is None else self.config.ksp

    def is_hydrodynamic(self, carrier_type):
        return self.config.hydrodynamic_electrons if carrier_type == 'n' else self.config.hydrodynamic_holes

    def get_hd_mobility(self, mu_low_field, T_carrier, carrier_type='n'):
        """
        Edge mobility of a hydrodynamic carrier. With field_dependent_mobility
        enabled, the velocity-saturation model is driven by the carrier
        temperature (ATLAS EVSATMOD=0) instead of the local electric field.
        Complex-step safe.
        """
        if self.config.field_dependent_mobility:
            return calculate_carrier_temperature_dependent_mobility(
                mu_low_field, T_carrier, carrier_type, use_canali=self.config.canali_beta)
        return mu_low_field + 0.0 * T_carrier

    def get_energy_relaxation_time(self, T_carrier, carrier_type='n'):
        return energy_relaxation_time(T_carrier, carrier_type, self.config.energy_relaxation_model)

    def get_energy_loss_rate(self, c, T_carrier, R_srh, G_ii, R_auger, carrier_type='n'):
        """W_n / W_p of ATLAS Eqs. 3-158/3-159 in W/cm^3 (complex-step safe)."""
        return energy_loss_rate(c, T_carrier, R_srh, G_ii, R_auger, carrier_type,
                                model=self.config.energy_relaxation_model, Eg=self.Eg)

    def get_hd_recombination(self, n, p, nie, tau_n, tau_p):
        """
        Recombination split into the channels required by the hydrodynamic
        solver: SRH (enters both continuity and the 3/2 kT R_srh energy term)
        and Auger per carrier (enters continuity and Eg*R^A energy terms).
        Returns a dict of rates and their derivatives w.r.t. n and p.
        """
        z = np.zeros_like(n)
        out = {'R_srh': z, 'dRsrh_dn': z, 'dRsrh_dp': z,
               'R_aug_n': z, 'dRaugn_dn': z, 'dRaugn_dp': z,
               'R_aug_p': z, 'dRaugp_dn': z, 'dRaugp_dp': z}
        if self.config.con_srh_recombination or self.config.srh_recombination:
            R, dRn, dRp = calculate_SRH_recombination_newton(n, p, nie, tau_n, tau_p)
            out.update(R_srh=R, dRsrh_dn=dRn, dRsrh_dp=dRp)
        if self.config.auger_recombination:
            Rn, dRn_dn, dRn_dp, Rp, dRp_dn, dRp_dp = calculate_Auger_components_newton(n, p, nie)
            out.update(R_aug_n=Rn, dRaugn_dn=dRn_dn, dRaugn_dp=dRn_dp,
                       R_aug_p=Rp, dRaugp_dn=dRp_dn, dRaugp_dp=dRp_dp)
        return out

    def get_hd_impact_ionization(self, Tn, Tp, Jn_mag, Jp_mag, E_mag):
        """
        Impact ionization generation (G_n, G_p) in cm^-3 s^-1 for the
        hydrodynamic solver. Toyabe carrier-temperature model for carriers whose
        temperature is solved, local field model otherwise.
        """
        z = np.zeros_like(Tn)
        if not self.config.linear_impact_ionization:
            return z, z
        use_Tn = self.config.hydrodynamic_electrons and self.config.toyabe_impact_ionization
        use_Tp = self.config.hydrodynamic_holes and self.config.toyabe_impact_ionization
        return calculate_impact_ionization_carrier_temperature(
            Tn, Tp, Jn_mag, Jp_mag, E_mag, use_Tn=use_Tn, use_Tp=use_Tp)
