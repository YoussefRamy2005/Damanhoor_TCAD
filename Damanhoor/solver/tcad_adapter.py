import numpy as np
from Mesh.mesh_gen import MaterialDB

class TCADDataAdapter:
    """
    # Extracts data from the mesher to pass it to solver
    # Transforms unstructured mesher data into strictly ordered 1D arrays 
    and boundary mappings required by the 2D FDM Scharfetter-Gummel solver.
    """
    def __init__(self, mesher_obj):
        
        # 0. Save mesher data to instance variables
        self.mesher_obj = mesher_obj
        self.nodes = mesher_obj.nodes
        self.edges = mesher_obj.edges
        self.contact_nodes = mesher_obj.contact_nodes
        self.Outer_boundary_edges = mesher_obj.Outer_boundary_edges

        # 1. Extract Square Grid Dimensions
        self.Nx =       len(mesher_obj.x_lines)
        self.Ny =       len(mesher_obj.y_lines)
        self.N_unk =    self.Nx * self.Ny
        # sanity check: ensure the mesher's output is a valid rectangular grid
        if len(self.nodes) != self.N_unk:
            raise ValueError(f"Mesher provided {len(self.nodes)} nodes, but grid dimensions require {self.N_unk}.")

        # 2. Extract and scale (x,y) coordinates (um to cm)[cite: 10]
        self.x_axis = np.array(mesher_obj.x_lines, dtype=np.float64) * 1e-4
        self.y_axis = np.array(mesher_obj.y_lines, dtype=np.float64) * 1e-4

        
        # 3. Pre-allocate 1D arrays for the FDM matrix assembly
        # These correspond directly to the flattened column vectors used in the solver
        self.C_net_col =    np.zeros(self.N_unk)
        self.N_D_col =      np.zeros(self.N_unk)
        self.N_A_col =      np.zeros(self.N_unk)
        self.eps_col =      np.zeros(self.N_unk)
        self.nie_col =      np.zeros(self.N_unk)
        self.Nc_col =       np.zeros(self.N_unk)
        self.Nv_col =       np.zeros(self.N_unk)
        self.semiconductor_mask = np.zeros(self.N_unk, dtype=bool)
        self.tau_n_col =    np.zeros(self.N_unk)
        self.tau_p_col =    np.zeros(self.N_unk)
        self.Dn =           np.zeros(self.N_unk)
        self.Dp =           np.zeros(self.N_unk)
        self.Dn_x =         np.zeros(self.N_unk-1)
        self.Dn_y =         np.zeros(self.N_unk-self.Nx)
        self.Dp_x =         np.zeros(self.N_unk-1)
        self.Dp_y =         np.zeros(self.N_unk-self.Nx)
        self.eps_x =        np.zeros(self.N_unk-1)
        self.eps_y =        np.zeros(self.N_unk-self.Nx)
        self.fvm_w1_x =     np.ones(self.N_unk-1)
        self.fvm_w2_x =     np.zeros(self.N_unk-1)
        self.fvm_mu_n1_x =  np.zeros(self.N_unk-1)
        self.fvm_mu_n2_x =  np.zeros(self.N_unk-1)
        self.fvm_mu_p1_x =  np.zeros(self.N_unk-1)
        self.fvm_mu_p2_x =  np.zeros(self.N_unk-1)
        self.fvm_w1_y =     np.ones(self.N_unk-self.Nx)
        self.fvm_w2_y =     np.zeros(self.N_unk-self.Nx)
        self.fvm_mu_n1_y =  np.zeros(self.N_unk-self.Nx)
        self.fvm_mu_n2_y =  np.zeros(self.N_unk-self.Nx)
        self.fvm_mu_p1_y =  np.zeros(self.N_unk-self.Nx)
        self.fvm_mu_p2_y =  np.zeros(self.N_unk-self.Nx)
        self.edge_semi_frac_x = np.zeros(max(0, self.N_unk - 1))
        self.edge_semi_frac_y = np.zeros(max(0, self.N_unk - self.Nx))
        self.elem_semi = self._extract_element_semiconductor_mask()

        self.contact_node_ND =      np.zeros(self.N_unk)
        self.contact_node_NA =      np.zeros(self.N_unk)


        self.semi_fvm_fraction = mesher_obj.semi_fvm_fraction if hasattr(mesher_obj, 'semi_fvm_fraction') else [1.0] * self.N_unk
        print(self.semi_fvm_fraction)
        print(hasattr(mesher_obj, 'semi_fvm_fraction'))
        # self.semi_fvm_fravtion = [1.0] * self.N_unk
        

        # 4. Calculate the grid spacings (dx, dy) for the solver
        self.dx, self.dy = self._calculate_grid_spacing()
        self.cv_x , self.cv_y = self._map_cv_coefficients_from_nodes()

        
        # 5. Execute the data transformation from 
        # the mesher's node list to the solver's required 1D vectors
        self._map_nodes_to_vectors()

        self._edge_diffusibility_epsilon_handling()

        # 6. Dictionary to hold explicit coordinate row indices for contact boundaries
        # self.contacts[contact_name] = {'nodes', 'voltage'}
        self.contacts = self._group_contact_nodes()
        # self.outer_boundaries = [(node_id, boundary_edge (Right, Left, Top, Bottom))]
        self.outer_boundaries = self._get_outer_interface_nodes()

    def refresh_physics(self):
        """Re-maps node and edge physical properties after a physics or temperature update."""
        if hasattr(self.mesher_obj, 'semi_fvm_fraction'):
            self.semi_fvm_fraction = self.mesher_obj.semi_fvm_fraction
        self.elem_semi = self._extract_element_semiconductor_mask()
        self._map_nodes_to_vectors()
        self._edge_diffusibility_epsilon_handling()

    def _extract_element_semiconductor_mask(self):
        """Returns a (Ny-1, Nx-1) boolean mask marking semiconductor elements."""
        if self.Ny <= 1 or self.Nx <= 1 or not getattr(self.mesher_obj, 'elements', None):
            return np.empty((max(0, self.Ny - 1), max(0, self.Nx - 1)), dtype=bool)
        elem_semi = np.zeros((self.Ny - 1, self.Nx - 1), dtype=bool)
        nx_el = self.Nx - 1
        for el in self.mesher_obj.elements:
            ej = el.id // nx_el
            ei = el.id % nx_el
            elem_semi[ej, ei] = (
                MaterialDB.PROPS.get(el.region, {}).get('category') == 'SEMICONDUCTOR'
            )
        return elem_semi

    def reset_contacts(self, default_voltages=None):
        """Resets all contact voltages to 0.0 V, or to provided per-contact defaults."""
        defaults = {name.upper(): float(v) for name, v in (default_voltages or {}).items()}
        unknown = [name for name in defaults if name not in self.contacts]
        if unknown:
            raise ValueError(f"Unknown contact(s) in default_voltages: {unknown}")
        for name, info in self.contacts.items():
            info['voltage'] = defaults.get(name, 0.0)


    def _calculate_grid_spacing(self):
        """
        Calculates the uniform grid spacing (dx, dy) based on the x and y coordinates.
        Assumes a uniform grid for the FDM solver.
        """
        dx = np.diff(np.tile(self.x_axis, len(self.y_axis)))
        dy = np.repeat(np.diff(self.y_axis), len(self.x_axis))

        return dx, dy


    def _map_cv_coefficients_from_nodes(self):
        """"
        takes cv_x and cv_y from nodes from mesh gen (skipping boundary cv coefficients)
        """
        cv_x = np.zeros(len(self.nodes))
        cv_y = np.zeros(len(self.nodes))
        for node in self.nodes:
            idx = node.id

            cv_x[idx] = node.cv_dx * 1e-4
            cv_y[idx] = node.cv_dy * 1e-4

            # if ( (idx % self.Nx == 0)  or ((idx+1) % self.Nx == 0) ):
            #     cv_x[idx] *= 2

            # if ( (idx < self.Nx)  or  (idx >= self.N_unk - self.Nx) ):
            #     cv_y[idx] *= 2

        return cv_x, cv_y
            


    def _map_nodes_to_vectors(self):
        """
        Maps physical node data to 1D algebraic vectors ensuring strict 
        coordinate row indexing for symmetric finite difference assembly.
        """
        for node in self.nodes:
            # The mesher generates IDs sequentially as (j * Nx + i)
            # This perfectly matches the flattened row-major ordering required for the FDM equations.
            idx = node.id
            
            # Map physical properties
            self.C_net_col[idx] =   node.eff_doping
            self.N_D_col[idx] =     node.eff_N_D
            self.N_A_col[idx] =     node.eff_N_A
            #self.eps_col[idx] =     node.eff_epsilon if node.eff_epsilon is not None else 11.7 * 8.854e-14  # Default to Silicon permittivity if undefined, scaled for cm
            self.nie_col[idx] =     node.eff_nie if node.eff_nie is not None else 1.0e10  # Default intrinsic carrier concentration for Silicon at 300K
            self.Nc_col[idx] =      node.Nc
            self.Nv_col[idx] =      node.Nv
            regions = node.region_name.values() if isinstance(node.region_name, dict) else (node.region_name,)
            self.semiconductor_mask[idx] = any(
                MaterialDB.PROPS.get(region, {}).get('category') == 'SEMICONDUCTOR'
                for region in regions
            )
            self.tau_n_col[idx] =   node.eff_tau_n if node.eff_tau_n is not None else 1e-6  # Default electron lifetime
            self.tau_p_col[idx] =   node.eff_tau_p if node.eff_tau_p is not None else 1e-6  # Default hole lifetime
            #self.Dn[idx] =          node.eff_Dn 
            #self.Dp[idx] =          node.eff_Dp

            self.contact_node_ND[idx] = node.contact_ND if node.contact_ND is not None else 0.0
            self.contact_node_NA[idx] = node.contact_NA if node.contact_NA is not None else 0.0
                

    def _edge_diffusibility_epsilon_handling(self):
        """
        Maps the pre-calculated edge physics (Epsilon, Dn, Dp) directly 
        into the staggered grid arrays without recalculating means.
        """
        counter_x = 0
        counter_y = 0
        for edge in self.edges:
            # Determine the base index (bottom or left node of the edge)
            idx1 = min(edge.node1, edge.node2)
            
            if edge.is_horizontal == 'H':
                # Map to X-direction staggered arrays
                self.eps_x[idx1] = edge.eff_epsilon
                self.Dn_x[idx1] = edge.eff_Dn
                self.Dp_x[idx1] = edge.eff_Dp
                self.fvm_w1_x[idx1] = edge.fvm_w1
                self.fvm_w2_x[idx1] = edge.fvm_w2
                self.fvm_mu_n1_x[idx1] = edge.fvm_mu_n1
                self.fvm_mu_n2_x[idx1] = edge.fvm_mu_n2
                self.fvm_mu_p1_x[idx1] = edge.fvm_mu_p1
                self.fvm_mu_p2_x[idx1] = edge.fvm_mu_p2
                self.edge_semi_frac_x[idx1] = getattr(edge, 'semi_fvm_fraction', 1.0)
                counter_x+=1
            else:
                # Map to Y-direction staggered arrays
                self.eps_y[idx1] = edge.eff_epsilon
                self.Dn_y[idx1] = edge.eff_Dn
                self.Dp_y[idx1] = edge.eff_Dp    
                self.fvm_w1_y[idx1] = edge.fvm_w1
                self.fvm_w2_y[idx1] = edge.fvm_w2
                self.fvm_mu_n1_y[idx1] = edge.fvm_mu_n1
                self.fvm_mu_n2_y[idx1] = edge.fvm_mu_n2
                self.fvm_mu_p1_y[idx1] = edge.fvm_mu_p1
                self.fvm_mu_p2_y[idx1] = edge.fvm_mu_p2
                self.edge_semi_frac_y[idx1] = getattr(edge, 'semi_fvm_fraction', 1.0)
                counter_y+=1

        # print("Nx: %d Ny: %d Nunk: %d counter_x = %d counter_y = %d", self.Nx, self.Ny, self.N_unk, counter_x , counter_y)

        # # ==========================================
        # # 2. Electron Diffusivity (Harmonic Mean)
        # # ==========================================
        # Dn_x_r = self.Dn[1:]
        # Dn_x_l = self.Dn[:-1]
        # self.Dn_x = 2.0 * (Dn_x_r * Dn_x_l) / (Dn_x_r + Dn_x_l + 1e-20)
        
        # Dn_y_r = self.Dn[self.Nx:]
        # Dn_y_l = self.Dn[:-self.Nx]
        # self.Dn_y = 2.0 * (Dn_y_r * Dn_y_l) / (Dn_y_r + Dn_y_l + 1e-20)

        # # ==========================================
        # # 3. Hole Diffusivity (Harmonic Mean)
        # # ==========================================
        # Dp_x_r = self.Dp[1:]
        # Dp_x_l = self.Dp[:-1]
        # self.Dp_x = 2.0 * (Dp_x_r * Dp_x_l) / (Dp_x_r + Dp_x_l + 1e-20)
        
        # Dp_y_r = self.Dp[self.Nx:]
        # Dp_y_l = self.Dp[:-self.Nx]
        # self.Dp_y = 2.0 * (Dp_y_r * Dp_y_l) / (Dp_y_r + Dp_y_l + 1e-20)


    def _group_contact_nodes(self):
        """
        Scans all nodes and groups them by contact name for Dirichlet 
        boundary condition injection.
        """
        contact_temp = {}
        for idx in self.contact_nodes:
            node = self.nodes[idx]
            contact_name = node.contact
            
            if contact_name not in contact_temp:
                mesher_contact = [c for c in self.mesher_obj.contacts if c['name'] == contact_name]
                if not mesher_contact:
                    raise ValueError(f"Contact '{contact_name}' not found in mesher object.")

                primary = mesher_contact[0]
                for seg in mesher_contact[1:]:
                    for key in ('type', 'workfunction', 'v_surf_n', 'v_surf_p', 'v_surf_config'):
                        if seg.get(key) != primary.get(key):
                            raise ValueError(
                                f"Contact '{contact_name}' has inconsistent '{key}' across segments: "
                                f"{primary.get(key)!r} vs {seg.get(key)!r}."
                            )

                x_min = min(seg['x_min'] for seg in mesher_contact)
                x_max = max(seg['x_max'] for seg in mesher_contact)
                y_min = min(seg['y_min'] for seg in mesher_contact)
                y_max = max(seg['y_max'] for seg in mesher_contact)
                horiz_flags = {seg.get('horizontal') for seg in mesher_contact}
                if len(horiz_flags) == 1 and None not in horiz_flags:
                    horizontal = next(iter(horiz_flags))
                else:
                    horizontal = (x_max - x_min) >= (y_max - y_min)

                contact_temp[contact_name] = {
                    'name': contact_name,
                    'nodes': [], 
                    'voltage': node.voltage if node.voltage is not None else primary.get('voltage', 0.0),
                    'type': node.contact_type,
                    'x_min': x_min, 
                    'x_max': x_max,
                    'y_min': y_min,
                    'y_max': y_max,
                    'horizontal': horizontal,
                    'workfunction': primary.get('workfunction'),
                    'v_surf_n': primary.get('v_surf_n'),
                    'v_surf_p': primary.get('v_surf_p'),
                    'v_surf_config': primary.get('v_surf_config'),
                    'segments': [
                        {
                            'x_min': seg['x_min'],
                            'x_max': seg['x_max'],
                            'y_min': seg['y_min'],
                            'y_max': seg['y_max'],
                            'horizontal': seg.get('horizontal'),
                        }
                        for seg in mesher_contact
                    ],
                }
                
            contact_temp[contact_name]['nodes'].append(idx)
            

        return contact_temp
    

    def _get_outer_interface_nodes(self):
            """
            # Extracts outer interface nodes that are not part of any contact.
            # Returns a list of tuples containing 
            (node_id, which boundary (Right, Left, Top, Bottom)).
            # boundary_code = 0: insulator
            """
            outer_interface_nodes = set()
            
            for edge in self.Outer_boundary_edges:
                n1 = edge.node1
                n2 = edge.node2
                side = edge.exposed_to  # 'TOP', 'BOTTOM', etc.
                
                # make sure to only add nodes that are not part of any contact
                if self.nodes[n1].contact is None:
                    outer_interface_nodes.add((n1, side))
                if self.nodes[n2].contact is None:
                    outer_interface_nodes.add((n2, side))

            return list(outer_interface_nodes)

    def get_solver_payload(self):
        """
        Returns a structured dictionary containing all parameters formatted 
        identically to the requirements of the 2D PN junction solver.
        """
        return {
            'grid': {
                'Nx':           self.Nx,
                'Ny':           self.Ny,
                'N_unk':        self.N_unk,
                'x':            self.x_axis,
                'y':            self.y_axis,
                'dx':           self.dx,
                'dy':           self.dy,
                'cv_x':         self.cv_x,
                'cv_y':         self.cv_y
            },
            'physics': {
                'C_net_col':    self.C_net_col,
                'N_D_col':      self.N_D_col,
                'N_A_col':      self.N_A_col,
                'eps_col':      self.eps_col,
                'nie_col':      self.nie_col,
                'Nc_col':       self.Nc_col,
                'Nv_col':       self.Nv_col,
                'semiconductor_mask': self.semiconductor_mask,
                'tau_n_col':    self.tau_n_col,
                'tau_p_col':    self.tau_p_col,
                'Dn':           self.Dn,
                'Dp':           self.Dp,
                'Dn_x' :        self.Dn_x,
                'Dn_y' :        self.Dn_y,
                'Dp_x' :        self.Dp_x,
                'Dp_y' :        self.Dp_y,
                'eps_x':        self.eps_x,
                'eps_y':        self.eps_y,
                'edge_semi_frac_x': self.edge_semi_frac_x,
                'edge_semi_frac_y': self.edge_semi_frac_y,
                'elem_semi':        self.elem_semi,
            },
            'contact_boundary_conditions': {
                'contact_node_ND': self.contact_node_ND,
                'contact_node_NA': self.contact_node_NA
            },
            'contacts':         self.contacts,
            'outer_boundaries': self.outer_boundaries,
            'interface_fractions': self.semi_fvm_fraction
        }
