from Mesh.mesh_gen import MaterialDB

class PropertyAssigner:
    def __init__(self, mesh, physics_engine):
        self.mesh = mesh
        self.physics_engine = physics_engine
        self.mesh.physics_engine = physics_engine

    def categorize_mesh(self):
        interface_set = set()
        boundary_set = set()

        self.mesh.contact_nodes.clear()
        self.mesh.Outer_boundary_edges.clear()
        self.mesh.interface_edges.clear()

        for node in self.mesh.nodes:
            if node.contact is not None:
                self.mesh.contact_nodes.append(node.id)

        for edge in self.mesh.edges:
            if edge.is_outer_boundary:
                boundary_set.add(edge.node1)
                boundary_set.add(edge.node2)
                self.mesh.Outer_boundary_edges.append(edge)
            if edge.is_interface:
                interface_set.add(edge.node1)
                interface_set.add(edge.node2)
                self.mesh.interface_edges.append(edge)

        self.mesh.Outer_boundary_nodes = sorted(list(set(boundary_set)))
        self.mesh.interface_nodes = sorted(list(set(interface_set)))

    def assign_properties(self):
        self.categorize_mesh() 

        nodes = self.mesh.nodes
        elements = self.mesh.elements
        edges = self.mesh.edges
        interface_node_ids = self.mesh.interface_nodes

        # 1. Determine neighboring nodes
        for node in nodes:
            node.neighbour_nodes.clear()
            node.sub_cv.clear()
            node.surface_interface_length = 0.0
        for edge in edges:
            self.mesh.nodes[edge.node1].neighbour_nodes.append(edge.node2)
            self.mesh.nodes[edge.node2].neighbour_nodes.append(edge.node1)

        # ====================================================
        # 2. Group elements around each node & store Sub-Control Volumes
        # ====================================================
        node_elements_map = {n.id: {} for n in nodes}
        for el in elements:
            sub_cv_area = (el.dx / 2.0) * (el.dy / 2.0)
            for n_idx in el.nodes:
                node = nodes[n_idx]
                pos = "TOP_" if el.center_y > node.y else "BOTTOM_"
                pos += "R" if el.center_x > node.x else "L"
                node_elements_map[n_idx][pos] = el
                node.sub_cv[pos] = sub_cv_area

        # ====================================================
        # 3. Compute Physical Models per Element and Assign to Node Quadrants
        # ====================================================
        for node in nodes:
            elements_around = node_elements_map[node.id]
            el_list = list(elements_around.values())
            regions = {el.region for el in el_list}

            is_mat_interface = (node.id in interface_node_ids) or (len(regions) > 1)
            is_doping_interface = len({(el.N_D, el.N_A) for el in el_list}) > 1

            # ATLAS equations 3-31 and 3-32 use the semiconductor DOS at the lattice temperature.
            if any(MaterialDB.PROPS.get(region, {}).get('category') == 'SEMICONDUCTOR' for region in regions):
                node.Nc, node.Nv = self.physics_engine.Nc, self.physics_engine.Nv
            else:
                node.Nc = node.Nv = 0.0

            if is_mat_interface or is_doping_interface:
                node.region_name = {}
                node.epsilon = {}
                node.N_D = {}
                node.N_A = {}
                node.doping = {}
                node.nie = {}
                node.mobility_n = {}
                node.mobility_p = {}
                node.Dn = {}
                node.Dp = {}
                node.tau_n = {}
                node.tau_p = {}
                
                for pos, el in elements_around.items():
                    node.region_name[pos] = el.region
                    node.epsilon[pos] = el.epsilon
                    node.N_D[pos] = el.N_D
                    node.N_A[pos] = el.N_A
                    node.doping[pos] = el.doping

                    # Calculate physics on the element FIRST
                    phys_props = self.get_physical_properties(el.N_D, el.N_A, el.region, target='node')

                    node.nie[pos] = phys_props['nie']
                    node.mobility_n[pos] = phys_props['mobility_n']
                    node.mobility_p[pos] = phys_props['mobility_p']
                    node.Dn[pos] = phys_props['Dn']
                    node.Dp[pos] = phys_props['Dp']
                    node.tau_n[pos] = phys_props['tau_n']
                    node.tau_p[pos] = phys_props['tau_p']

            else:
                sample_el = el_list[0]
                node.region_name = sample_el.region
                node.epsilon = sample_el.epsilon
                node.N_D = sample_el.N_D
                node.N_A = sample_el.N_A
                node.doping = sample_el.doping

                phys_props = self.get_physical_properties(sample_el.N_D, sample_el.N_A, sample_el.region, target='node')
                
                node.nie = phys_props['nie']
                node.mobility_n = phys_props['mobility_n']
                node.mobility_p = phys_props['mobility_p']
                node.Dn = phys_props['Dn']
                node.Dp = phys_props['Dp']
                node.tau_n = phys_props['tau_n']
                node.tau_p = phys_props['tau_p']

        # ====================================================
        # 4. Group elements around each edge & store Sub-Control Widths
        # ====================================================
        edge_dict = {tuple(sorted((e.node1, e.node2))): e for e in edges}
        edge_elements_map = {tuple(sorted((e.node1, e.node2))): {} for e in edges}

        for el in elements:
            n0, n1, n2, n3 = el.nodes
            el_edges = [
                tuple(sorted((n0, n1))), tuple(sorted((n1, n2))),
                tuple(sorted((n2, n3))), tuple(sorted((n3, n0)))
            ]
            for edge_nodes in el_edges:
                if edge_nodes in edge_dict:
                    edge = edge_dict[edge_nodes]
                    node1 = nodes[edge.node1]
                    if edge.is_horizontal == 'H':
                        pos = "TOP" if el.center_y > node1.y else "BOTTOM"
                        edge.sub_cv[pos] = el.dy / 2.0
                    else:
                        pos = "RIGHT" if el.center_x > node1.x else "LEFT"
                        edge.sub_cv[pos] = el.dx / 2.0
                    edge_elements_map[edge_nodes][pos] = el

        # ====================================================
        # 5. Compute Edge Properties from Elements
        # ====================================================
        for edge in edges:
            edge_key = tuple(sorted((edge.node1, edge.node2)))
            elements_around = edge_elements_map[edge_key]
            el_list = list(elements_around.values())

            is_doping_diff_edge = len({(el.N_D, el.N_A) for el in el_list}) > 1

            if edge.is_interface or is_doping_diff_edge:
                edge.edge_material = {}
                edge.edge_epsilon = {}
                edge.edge_mobility_n = {}
                edge.edge_mobility_p = {}
                edge.edge_Dn = {}
                edge.edge_Dp = {}

                for pos, el in elements_around.items():
                    edge.edge_material[pos] = el.region
                    edge.edge_epsilon[pos] = el.epsilon

                    phys_props = self.get_physical_properties(el.N_D, el.N_A, el.region, target='edge')
                    edge.edge_mobility_n[pos] = phys_props['mobility_n']
                    edge.edge_mobility_p[pos] = phys_props['mobility_p']
                    edge.edge_Dn[pos] = phys_props['Dn']
                    edge.edge_Dp[pos] = phys_props['Dp']
            else:
                sample_el = el_list[0]
                edge.edge_material = sample_el.region
                edge.edge_epsilon = sample_el.epsilon

                phys_props = self.get_physical_properties(sample_el.N_D, sample_el.N_A, sample_el.region, target='edge')
                edge.edge_mobility_n = phys_props['mobility_n']
                edge.edge_mobility_p = phys_props['mobility_p']
                edge.edge_Dn = phys_props['Dn']
                edge.edge_Dp = phys_props['Dp']

        self._assign_surface_interface_lengths()
        return nodes, edges

    def _assign_surface_interface_lengths(self):
        """Accumulate per-node interface lengths d_i (um) along semiconductor-dielectric edges."""
        nodes = self.mesh.nodes
        for edge in self.mesh.edges:
            if getattr(edge, 'boundary_code', 0) in (2, 3, 7):
                continue
            edge_mat = getattr(edge, 'edge_material', None)
            if isinstance(edge_mat, dict):
                cats = {
                    MaterialDB.PROPS.get(reg, {'category': 'UNKNOWN'})['category']
                    for reg in edge_mat.values()
                }
                is_semi_dielectric = ('SEMICONDUCTOR' in cats) and bool(cats & {'OXIDE', 'INSULATOR'})
            else:
                is_semi_dielectric = getattr(edge, 'boundary_code', 0) in (1, 5)
            if not is_semi_dielectric:
                continue
            half_len = 0.5 * float(getattr(edge, 'length', 0.0))
            if half_len <= 0.0:
                continue
            nodes[edge.node1].surface_interface_length += half_len
            nodes[edge.node2].surface_interface_length += half_len

    def get_physical_properties(self, N_D, N_A, region_name, target='node'):
        region_category = MaterialDB.PROPS.get(region_name, {'category': 'UNKNOWN'})['category']
        is_insulator = region_category in ['INSULATOR', 'OXIDE', 'VACUUM', 'METAL']

        if is_insulator:
            props = {'mobility_n': 0.0, 'mobility_p': 0.0, 'Dn': 0.0, 'Dp': 0.0}
            if target == 'node':
                props.update({'nie': 0.0, 'tau_n': 0.0, 'tau_p': 0.0})
            return props

        # For semiconductor regions, fetch base properties from the physics engine
        base_props = self.physics_engine.get_base_properties(region_name)
        
        total_impurity = N_D + N_A
        
        # Calculate low-field mobility for electrons and holes using the physics engine
        mu_n = self.physics_engine.get_low_field_mobility(total_impurity, base_props['mu0_n'], 'n')
        mu_p = self.physics_engine.get_low_field_mobility(total_impurity, base_props['mu0_p'], 'p')
        
        props = {
            'mobility_n': mu_n,
            'mobility_p': mu_p,
            'Dn': self.physics_engine.get_diffusion_coefficient(mu_n),
            'Dp': self.physics_engine.get_diffusion_coefficient(mu_p)
        }

        if target == 'node':
            # Calculate lifetimes and intrinsic carrier concentration for nodes
            tau_n, tau_p = self.physics_engine.get_lifetimes(total_impurity, base_props['tau0_n'], base_props['tau0_p'])
            props.update({
                'nie': self.physics_engine.get_nie_node(total_impurity),
                'tau_n': tau_n,
                'tau_p': tau_p
            })

        return props
