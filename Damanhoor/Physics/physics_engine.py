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
    calculate_constant_low_field_mobility,
    calculate_field_dependent_mobility,
    calculate_field_dependent_mobility_quasi,
    calculate_field_dependent_mobility_zak,
    calculate_node_diffusion_coefficient
)

from Physics.physical_models.generation import (
    calculate_impact_ionization,
    calculate_impact_ionization_newton,
)

from Physics.physical_models.recombination import (
    calculate_Auger_recombination_newton,
    calculate_SRH_recombination_newton,
    calculate_auger_recombination,
    calculate_direct_recombination,
    calculate_direct_recombination_newton,
    calculate_srh_recombination,
    calculate_tau_node,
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

    @staticmethod
    def _calculate_temperature_dependent_dos(temp):
        """Return temperature-scaled (Nc, Nv) in cm^-3 at lattice temperature `temp` (K)."""
        dos_scale = (temp / 300.0) ** 1.5
        return silicon.Nc_300 * dos_scale, silicon.Nv_300 * dos_scale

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
            self.Nc, self.Nv = self._calculate_temperature_dependent_dos(current_temp)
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
        return silicon.affinity + (0.5 * self.Eg) + (0.5 * VT * np.log(self.Nc / self.Nv))

    def get_schottky_surface_velocities(self):
        """
        Returns Crowell-Sze thermionic emission / surface recombination
        velocities (v_sn, v_sp) in cm/s from effective Richardson constants.
        """
        T = constants.SimState.T
        q = constants.q
        if self.config.DOS_temperature_dependence:
            Nc, Nv = self.Nc, self.Nv
        else:
            Nc, Nv = self._calculate_temperature_dependent_dos(T)
        v_sn = (silicon.A_richardson_n * (T ** 2)) / (q * Nc)
        v_sp = (silicon.A_richardson_p * (T ** 2)) / (q * Nv)
        return v_sn, v_sp


    def get_base_properties(self, region_name):
        """
        Returns the undoped default base lifetime values (tau0) for a given region material.
        Used by the PropertyAssigner for FVM control volume integration before Doping is applied.
        """
        from Mesh.mesh_gen import MaterialDB
        cat = MaterialDB.PROPS.get(region_name.upper(), {'category': 'UNKNOWN'})['category']
        
        if cat == 'SEMICONDUCTOR':
            # For now, defaults to Silicon. Easily extendable to Ge, SiC, etc.
            return {
                'tau0_n': silicon.tau_n0,
                'tau0_p': silicon.tau_p0
            }
        else:
            return {'tau0_n': 0.0, 'tau0_p': 0.0}
        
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
        
    def get_low_field_mobility(self, total_impurity, carrier_type='n'):
        temp_dep = bool(self.config.temperature_dependent_mobility)
        if self.config.doping_dependent_mobility:
            return calculate_node_Low_Field_mobility(
                total_impurity, carrier_type, temperature_dependent=temp_dep
            )
        else:
            return calculate_constant_low_field_mobility(
                carrier_type, temperature_dependent=temp_dep
            )

    def get_field_dependent_mobility(self, mu_low_field, E_field, carrier_type='n', *, linearize=False):
        # Engine controls Field-Dependent Mobility flag
        if self.config.field_dependent_mobility:
            return calculate_field_dependent_mobility(mu_low_field, E_field, carrier_type, linearize=linearize)
        if linearize:
            return mu_low_field, np.zeros_like(mu_low_field, dtype=float)
        return mu_low_field

    def get_field_dependent_mobility_quasi(
        self,
        mu_low_field,
        delta_phi,
        carrier_start,
        carrier_end,
        spacing,
        carrier_type='n',
        *,
        d_ln_nie=0.0,
        valid_edge_mask=None,
        linearize=False,
    ):
        # Engine controls Quasi-Fermi Field-Dependent Mobility flag
        if self.config.field_dependent_mobility_quasi:
            return calculate_field_dependent_mobility_quasi(
                mu_low_field,
                delta_phi,
                carrier_start,
                carrier_end,
                spacing,
                carrier_type,
                d_ln_nie=d_ln_nie,
                valid_edge_mask=valid_edge_mask,
                linearize=linearize,
            )
        if linearize:
            zeros = np.zeros_like(mu_low_field, dtype=float)
            return mu_low_field, zeros, zeros, zeros
        return mu_low_field

    def get_field_dependent_mobility_zak(
        self,
        mu_low_field,
        delta_phi,
        carrier_start,
        carrier_end,
        spacing,
        carrier_type='n',
        *,
        d_ln_nie=0.0,
        valid_edge_mask=None,
        linearize=False,
    ):
        # Engine controls Zakhleniuk (combined quasi-Fermi & electric field) mobility flag
        if self.config.field_dependent_mobility_zak:
            return calculate_field_dependent_mobility_zak(
                mu_low_field,
                delta_phi,
                carrier_start,
                carrier_end,
                spacing,
                carrier_type,
                d_ln_nie=d_ln_nie,
                valid_edge_mask=valid_edge_mask,
                linearize=linearize,
            )
        if linearize:
            zeros = np.zeros_like(mu_low_field, dtype=float)
            return mu_low_field, zeros, zeros, zeros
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

    def get_surface_recombination_velocities(self):
        """Returns (Sn, Sp) in cm/s when surface recombination is enabled, else (0.0, 0.0)."""
        if self.config.surface_recombination:
            sn = silicon.Sn_surface if self.config.Sn_surface is None else self.config.Sn_surface
            sp = silicon.Sp_surface if self.config.Sp_surface is None else self.config.Sp_surface
            # print(f"Using surface recombination velocities: Sn = {sn:.2e} cm/s, Sp = {sp:.2e} cm/s")
            return float(sn), float(sp)
        return 0.0, 0.0
        
    def get_recombination(self, n, p, nie, tau_n, tau_p, carrier_type='n'):
        # Engine controls which Recombination models are added to the matrices (unscaled particle-rate units)
        main_diag = np.zeros_like(n, dtype=float)
        b_vec = np.zeros_like(n, dtype=float)

        # InterfaceHandler already folds surface recombination into tau_n/tau_p (ATLAS Eq. 3-421/3-422);
        # elif only runs when bulk SRH is off so bulk nodes with tau == 0 stay inactive.
        if self.config.con_srh_recombination or self.config.srh_recombination:
            diag_srh, b_srh = calculate_srh_recombination(n, p, nie, tau_n, tau_p, carrier_type)
            main_diag += diag_srh
            b_vec += b_srh
        elif self.config.surface_recombination:
            active = (tau_n > 0.0) & (tau_p > 0.0)
            if np.any(active):
                diag_srh, b_srh = calculate_srh_recombination(n, p, nie, tau_n, tau_p, carrier_type)
                main_diag += np.where(active, diag_srh, 0.0)
                b_vec += np.where(active, b_srh, 0.0)

        if self.config.direct_recombination:
            diag_dir, b_dir = calculate_direct_recombination(n, p, nie, carrier_type)
            main_diag += diag_dir
            b_vec += b_dir

        if self.config.auger_recombination:
            diag_aug, b_aug = calculate_auger_recombination(n, p, nie, carrier_type)
            main_diag += diag_aug
            b_vec += b_aug

        return main_diag, b_vec


    def get_generation(
        self,
        n,
        p,
        E_edge_x,
        E_edge_y,
        Jn_edge_x,
        Jn_edge_y,
        Jp_edge_x,
        Jp_edge_y,
        dx=None,
        dy=None,
        contact_nodes=None,
        elem_semi=None,
        edge_semi_frac_x=None,
        edge_semi_frac_y=None,
        Nx=None,
        Ny=None,
    ):
        # Engine controls which Generation models are added to the matrices
        main_diag = np.zeros_like(n, dtype=float)
        b_vec = np.zeros_like(n, dtype=float)

        if self.config.linear_impact_ionization:
            diag_gen, b_gen = calculate_impact_ionization(
                n,
                p,
                E_edge_x,
                E_edge_y,
                Jn_edge_x,
                Jn_edge_y,
                Jp_edge_x,
                Jp_edge_y,
                dx=dx,
                dy=dy,
                contact_nodes=contact_nodes,
                elem_semi=elem_semi,
                edge_semi_frac_x=edge_semi_frac_x,
                edge_semi_frac_y=edge_semi_frac_y,
                Nx=Nx,
                Ny=Ny,
            )
            main_diag += diag_gen
            b_vec += b_gen

        return main_diag, b_vec

    def get_newton_generation(self, state, electron_slopes=None, hole_slopes=None):
        """
        Computes coupled Newton impact ionization generation (q * G) and its
        exact 5-point-stencil analytical derivatives w.r.t. (phi, n, p).
        Returns None when impact ionization is disabled.
        """
        if not self.config.linear_impact_ionization:
            return None

        contact_nodes = np.concatenate([state.ohmic_nodes, state.schottky_vsurf_false_nodes])
        return calculate_impact_ionization_newton(
            state,
            electron_slopes=electron_slopes,
            hole_slopes=hole_slopes,
            contact_nodes=contact_nodes,
        )

    def get_newton_recombination(self, n, p, nie, tau_n, tau_p):
        """
        Engine controls which Recombination models are added to the Newton Jacobian.
        Returns total unscaled R (cm^-3/s), dR/dn (s^-1), and dR/dp (s^-1).
        """
        R_tot = np.zeros_like(n, dtype=float)
        dR_dn_tot = np.zeros_like(n, dtype=float)
        dR_dp_tot = np.zeros_like(p, dtype=float)

        # 1. SRH Recombination
        # InterfaceHandler already folds surface recombination into tau_n/tau_p (ATLAS Eq. 3-421/3-422);
        # elif only runs when bulk SRH is off so bulk nodes with tau == 0 stay inactive.
        if self.config.con_srh_recombination or self.config.srh_recombination:
            R_srh, dRsrh_dn, dRsrh_dp = calculate_SRH_recombination_newton(n, p, nie, tau_n, tau_p)
            R_tot += R_srh
            dR_dn_tot += dRsrh_dn
            dR_dp_tot += dRsrh_dp
        elif self.config.surface_recombination:
            active = (tau_n > 0.0) & (tau_p > 0.0)
            if np.any(active):
                R_srh, dRsrh_dn, dRsrh_dp = calculate_SRH_recombination_newton(n, p, nie, tau_n, tau_p)
                R_tot += np.where(active, R_srh, 0.0)
                dR_dn_tot += np.where(active, dRsrh_dn, 0.0)
                dR_dp_tot += np.where(active, dRsrh_dp, 0.0)

        # 2. Direct Recombination
        if self.config.direct_recombination:
            R_dir, dRdir_dn, dRdir_dp = calculate_direct_recombination_newton(n, p, nie)
            R_tot += R_dir
            dR_dn_tot += dRdir_dn
            dR_dp_tot += dRdir_dp

        # 3. Auger Recombination
        if self.config.auger_recombination:
            R_aug, dRaug_dn, dRaug_dp = calculate_Auger_recombination_newton(n, p, nie)
            R_tot += R_aug
            dR_dn_tot += dRaug_dn
            dR_dp_tot += dRaug_dp

        return R_tot, dR_dn_tot, dR_dp_tot




    