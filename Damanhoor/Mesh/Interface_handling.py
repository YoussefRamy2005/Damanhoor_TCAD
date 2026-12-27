from Mesh.mesh_gen import MaterialDB
import numpy as np

class InterfaceHandler:
    def __init__(self, mesh, physics_engine=None):
        self.mesh = mesh
        self.physics_engine = physics_engine if physics_engine is not None else getattr(mesh, 'physics_engine', None)

    def _get_surface_recombination_settings(self):
        """Return (surface_enabled, bulk_srh_enabled, Sn_cm_s, Sp_cm_s)."""
        if self.physics_engine is None:
            return False, True, 0.0, 0.0
        config = getattr(self.physics_engine, 'config', None)
        if config is None:
            return False, True, 0.0, 0.0
        bulk_srh_enabled = bool(
            getattr(config, 'srh_recombination', False)
            or getattr(config, 'con_srh_recombination', False)
        )
        surface_enabled = bool(getattr(config, 'surface_recombination', False))
        if not surface_enabled:
            return False, bulk_srh_enabled, 0.0, 0.0
        sn, sp = self.physics_engine.get_surface_recombination_velocities()
        return True, bulk_srh_enabled, float(sn), float(sp)

    def process_interfaces(self):
        self._compute_effective_nodes()
        self._compute_effective_edges()

    def _compute_effective_nodes(self):

        self.mesh.semi_fvm_fraction = []
        surface_enabled, bulk_srh_enabled, sn_surf, sp_surf = self._get_surface_recombination_settings()

        for node in self.mesh.nodes:
            d_i_um = float(getattr(node, 'surface_interface_length', 0.0)) if surface_enabled else 0.0
            total_cv_area = sum(node.sub_cv.values())

            # Variable to track the fraction for the current node
            current_semi_fvm_fraction = 1.0

            # 1. Effective Permittivity
            if isinstance(node.epsilon, dict):
                if total_cv_area > 0.0:
                    node.eff_epsilon = sum(node.epsilon[pos] * node.sub_cv[pos] for pos in node.epsilon) / total_cv_area
                else:
                    node.eff_epsilon = sum(node.epsilon.values()) / len(node.epsilon)
            else:
                node.eff_epsilon = node.epsilon

            # 2. Control Volume Averaging of Pre-calculated Element Properties
            if isinstance(node.region_name, dict):
                semi_keys = [
                    pos for pos, reg in node.region_name.items()
                    if MaterialDB.PROPS.get(reg, {'category': 'UNKNOWN'})['category'] == 'SEMICONDUCTOR'
                ]
                
                semi_cv_area = sum(node.sub_cv[k] for k in semi_keys) if semi_keys else 0.0
                if semi_keys and total_cv_area > 0.0 and semi_cv_area > 0.0:
                    # 2. Calculate the fraction for interface nodes
                    current_semi_fvm_fraction = semi_cv_area / total_cv_area
                    
                    # Doping is ALWAYS divided by TOTAL Area for proper Poisson charge conservation
                    node.eff_N_D = sum(node.N_D[k] * node.sub_cv[k] for k in semi_keys) / total_cv_area
                    node.eff_N_A = sum(node.N_A[k] * node.sub_cv[k] for k in semi_keys) / total_cv_area
                    node.eff_doping = node.eff_N_D - node.eff_N_A

                    node.contact_ND = sum(node.N_D[k] * node.sub_cv[k] for k in semi_keys) / semi_cv_area
                    node.contact_NA = sum(node.N_A[k] * node.sub_cv[k] for k in semi_keys) / semi_cv_area
                    
                    # Determine divisor for Physics (Degrade mobility if OXIDE is present)
                    categories = {MaterialDB.PROPS.get(reg, {'category': 'UNKNOWN'})['category'] for reg in node.region_name.values()}
                    if 'OXIDE' in categories:
                        phys_divisor = total_cv_area
                    else:
                        phys_divisor = total_cv_area
                        
                    node.eff_nie = sum(node.nie[k] * node.sub_cv[k] for k in semi_keys) / semi_cv_area
                    if bulk_srh_enabled or not surface_enabled:
                        inv_tau_n = sum(node.sub_cv[k] / node.tau_n[k] for k in semi_keys if node.sub_cv[k] > 0.0 and node.tau_n[k] > 0.0)
                        inv_tau_p = sum(node.sub_cv[k] / node.tau_p[k] for k in semi_keys if node.sub_cv[k] > 0.0 and node.tau_p[k] > 0.0)
                    else:
                        inv_tau_n = 0.0
                        inv_tau_p = 0.0
                    if surface_enabled and d_i_um > 0.0:
                        # Convert d_i (um) and S (cm/s -> 1e4 um/s) to match semi_cv_area (um^2) / tau (s).
                        inv_tau_n += d_i_um * 1e4 * sn_surf
                        inv_tau_p += d_i_um * 1e4 * sp_surf
                    node.eff_tau_n = (semi_cv_area / inv_tau_n) if inv_tau_n > 0.0 else 0.0
                    node.eff_tau_p = (semi_cv_area / inv_tau_p) if inv_tau_p > 0.0 else 0.0
                    node.eff_mobility_n = sum(node.mobility_n[k] * node.sub_cv[k] for k in semi_keys) / phys_divisor
                    node.eff_mobility_p = sum(node.mobility_p[k] * node.sub_cv[k] for k in semi_keys) / phys_divisor
                    node.eff_Dn = sum(node.Dn[k] * node.sub_cv[k] for k in semi_keys) / phys_divisor
                    node.eff_Dp = sum(node.Dp[k] * node.sub_cv[k] for k in semi_keys) / phys_divisor
                    
                else:
                    current_semi_fvm_fraction = 0.0
                    node.eff_N_D = 0.0
                    node.eff_N_A = 0.0
                    node.eff_doping = 0.0
                    node.eff_nie = 0.0
                    node.eff_tau_n = 0.0
                    node.eff_tau_p = 0.0
                    node.eff_mobility_n = 0.0
                    node.eff_mobility_p = 0.0
                    node.eff_Dn = 0.0
                    node.eff_Dp = 0.0

                    node.contact_ND = 0.0
                    node.contact_NA = 0.0

            else:
                cat = MaterialDB.PROPS.get(node.region_name, {'category': 'UNKNOWN'})['category']
                if cat == 'SEMICONDUCTOR':
                    node.eff_N_D = float(node.N_D)
                    node.eff_N_A = float(node.N_A)
                    node.eff_doping = float(node.doping)
                    node.eff_nie = float(node.nie)
                    if surface_enabled and not bulk_srh_enabled:
                        node.eff_tau_n = 0.0
                        node.eff_tau_p = 0.0
                    else:
                        node.eff_tau_n = float(node.tau_n)
                        node.eff_tau_p = float(node.tau_p)
                    node.eff_mobility_n = float(node.mobility_n)
                    node.eff_mobility_p = float(node.mobility_p)
                    node.eff_Dn = float(node.Dn)
                    node.eff_Dp = float(node.Dp)

                    node.contact_ND = float(node.N_D)
                    node.contact_NA = float(node.N_A)
                else:
                    current_semi_fvm_fraction = 0.0
                    node.eff_N_D = 0.0
                    node.eff_N_A = 0.0
                    node.eff_doping = 0.0
                    node.eff_nie = 0.0
                    node.eff_tau_n = 0.0
                    node.eff_tau_p = 0.0
                    node.eff_mobility_n = 0.0
                    node.eff_mobility_p = 0.0
                    node.eff_Dn = 0.0
                    node.eff_Dp = 0.0

                    node.contact_ND = 0.0
                    node.contact_NA = 0.0

            # Store final numbers for downstream plotting/solvers
            node.N_D = node.eff_N_D
            node.N_A = node.eff_N_A
            node.doping = node.eff_doping
            node.nie = node.eff_nie
            node.tau_n = node.eff_tau_n
            node.tau_p = node.eff_tau_p
            node.mobility_n = node.eff_mobility_n
            node.mobility_p = node.eff_mobility_p
            node.Dn = node.eff_Dn
            node.Dp = node.eff_Dp

            node.contact_ND = node.contact_ND
            node.contact_NA = node.contact_NA

            # 4. Append the calculated fraction to the mesh array
            self.mesh.semi_fvm_fraction.append(current_semi_fvm_fraction)

        self.mesh.semi_fvm_fraction = np.array(self.mesh.semi_fvm_fraction)

    def _compute_effective_edges(self):
        for edge in self.mesh.edges:
            total_edge_cv = sum(edge.sub_cv.values())

            # 1. Edge Epsilon
            if isinstance(edge.edge_epsilon, dict):
                if total_edge_cv > 0.0:
                    edge.eff_epsilon = sum(edge.edge_epsilon[pos] * edge.sub_cv[pos] for pos in edge.edge_epsilon) / total_edge_cv
                else:
                    edge.eff_epsilon = sum(edge.edge_epsilon.values()) / len(edge.edge_epsilon)
            else:
                edge.eff_epsilon = edge.edge_epsilon if edge.edge_epsilon is not None else 0.0

            # 2. Edge Transport (Mobility & Diffusion)
            if isinstance(edge.edge_material, dict):
                semi_keys = [
                    pos for pos, reg in edge.edge_material.items()
                    if MaterialDB.PROPS.get(reg, {'category': 'UNKNOWN'})['category'] == 'SEMICONDUCTOR'
                ]
                if semi_keys and total_edge_cv > 0.0:
                    semi_edge_cv = sum(edge.sub_cv[k] for k in semi_keys)
                    edge.semi_fvm_fraction = semi_edge_cv / total_edge_cv
                    
                    categories = {MaterialDB.PROPS.get(reg, {'category': 'UNKNOWN'})['category'] for reg in edge.edge_material.values()}
                    if 'OXIDE' in categories:
                        phys_divisor = total_edge_cv
                    else:
                        phys_divisor = total_edge_cv
                        
                    edge.eff_mobility_n = sum(edge.edge_mobility_n[k] * edge.sub_cv[k] for k in semi_keys) / phys_divisor
                    edge.eff_mobility_p = sum(edge.edge_mobility_p[k] * edge.sub_cv[k] for k in semi_keys) / phys_divisor
                    edge.eff_Dn = sum(edge.edge_Dn[k] * edge.sub_cv[k] for k in semi_keys) / phys_divisor
                    edge.eff_Dp = sum(edge.edge_Dp[k] * edge.sub_cv[k] for k in semi_keys) / phys_divisor
                else:
                    edge.semi_fvm_fraction = 0.0
                    edge.eff_mobility_n = 0.0
                    edge.eff_mobility_p = 0.0
                    edge.eff_Dn = 0.0
                    edge.eff_Dp = 0.0

                # Store per-side FVM weights and unscaled semiconductor mobilities
                side_keys = list(edge.edge_material.keys())
                if total_edge_cv > 0.0 and len(side_keys) >= 1:
                    k1 = side_keys[0]
                    is_semi_1 = MaterialDB.PROPS.get(edge.edge_material[k1], {'category': 'UNKNOWN'})['category'] == 'SEMICONDUCTOR'
                    edge.fvm_w1 = edge.sub_cv[k1] / total_edge_cv
                    edge.fvm_mu_n1 = float(edge.edge_mobility_n[k1]) if is_semi_1 else 0.0
                    edge.fvm_mu_p1 = float(edge.edge_mobility_p[k1]) if is_semi_1 else 0.0

                    if len(side_keys) >= 2:
                        k2 = side_keys[1]
                        is_semi_2 = MaterialDB.PROPS.get(edge.edge_material[k2], {'category': 'UNKNOWN'})['category'] == 'SEMICONDUCTOR'
                        edge.fvm_w2 = edge.sub_cv[k2] / total_edge_cv
                        edge.fvm_mu_n2 = float(edge.edge_mobility_n[k2]) if is_semi_2 else 0.0
                        edge.fvm_mu_p2 = float(edge.edge_mobility_p[k2]) if is_semi_2 else 0.0
                    else: 
                        edge.fvm_w2 = 0.0
                        edge.fvm_mu_n2 = 0.0
                        edge.fvm_mu_p2 = 0.0
            else:
                cat = MaterialDB.PROPS.get(edge.edge_material, {'category': 'UNKNOWN'})['category']
                if cat == 'SEMICONDUCTOR':
                    edge.semi_fvm_fraction = 1.0
                    edge.eff_mobility_n = float(edge.edge_mobility_n)
                    edge.eff_mobility_p = float(edge.edge_mobility_p)
                    edge.eff_Dn = float(edge.edge_Dn)
                    edge.eff_Dp = float(edge.edge_Dp)
                    edge.fvm_w1, edge.fvm_w2 = 1.0, 0.0
                    edge.fvm_mu_n1, edge.fvm_mu_n2 = edge.eff_mobility_n, 0.0
                    edge.fvm_mu_p1, edge.fvm_mu_p2 = edge.eff_mobility_p, 0.0
                else:
                    edge.semi_fvm_fraction = 0.0
                    edge.eff_mobility_n = 0.0
                    edge.eff_mobility_p = 0.0
                    edge.eff_Dn = 0.0
                    edge.eff_Dp = 0.0
                    edge.fvm_w1, edge.fvm_w2 = 1.0, 0.0
                    edge.fvm_mu_n1 = edge.fvm_mu_n2 = 0.0
                    edge.fvm_mu_p1 = edge.fvm_mu_p2 = 0.0

            edge.edge_mobility_n = edge.eff_mobility_n
            edge.edge_mobility_p = edge.eff_mobility_p
            edge.edge_Dn = edge.eff_Dn
            edge.edge_Dp = edge.eff_Dp