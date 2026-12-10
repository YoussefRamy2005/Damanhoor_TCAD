import numpy as np
from dataclasses import dataclass, field
from .mesh_helper import get_doping_at, get_contact_at, check_metal_contact, get_material_at
from typing import List, Optional, Dict, Union
from Physics import constants
# ==========================================
# 1. Material Database
# ==========================================
class MaterialDB:
    EPSILON_0 = constants.EPSILON_0  # Vacuum permittivity 
    # --- All Keys and Categories converted to UPPERCASE ---
    PROPS = {
        'VACUUM':    {'eps': 1.0 * EPSILON_0, 'category': 'INSULATOR'},
        'OXIDE':     {'eps': 3.9 * EPSILON_0, 'category': 'OXIDE'},
        'SIO2':      {'eps': 3.9 * EPSILON_0,  'category': 'OXIDE'},
        'SILICON':   {'eps': 11.8 * EPSILON_0, 'category': 'SEMICONDUCTOR'},
        'GERMANIUM': {'eps': 16.2 * EPSILON_0, 'category': 'SEMICONDUCTOR'},
        'ALUMINUM':  {'eps': 1.0 * EPSILON_0,  'category': 'METAL'},
        'COPPER':    {'eps': 1.0 * EPSILON_0,  'category': 'METAL'}
    }
    
    BOUNDARY_CODES = {
        ('OXIDE', 'SEMICONDUCTOR'): 1,
        ('METAL', 'SEMICONDUCTOR'): 2,
        ('METAL', 'OXIDE'): 3,
        ('SEMICONDUCTOR', 'SEMICONDUCTOR'): 4,
        ('INSULATOR', 'SEMICONDUCTOR'): 5,
        ('INSULATOR', 'OXIDE'): 6,
        ('INSULATOR', 'METAL'): 7
    }

# ==========================================
# 2. Node Data Structure
# ==========================================
@dataclass
class Node:
    id: int
    x: float
    y: float
    cv_dx: float
    cv_dy: float
    
    # Stores the 4 quadrant sub-control volume areas around the node:
    # {'TOP_R': area, 'TOP_L': area, 'BOTTOM_R': area, 'BOTTOM_L': area}
    sub_cv: Dict[str, float] = field(default_factory=dict)
    
    # use Union to allow for either a single value or a dictionary of values for each property
    region_name: Union[str, Dict[str, str]] = None
    epsilon: Union[float, Dict[str, float]] = 0.0

    tau_n: Union[float, Dict[str, float]] = 0.0
    tau_p: Union[float, Dict[str, float]] = 0.0

    N_D: Union[float, Dict[str, float]] = 0.0
    N_A: Union[float, Dict[str, float]] = 0.0
    doping: Union[float, Dict[str, float]] = 0.0
    nie: Union[float, Dict[str, float]] = 0.0


    mobility_n: Union[float, Dict[str, float]] = 0.0
    mobility_p: Union[float, Dict[str, float]] = 0.0
    
    Dn: Union[float, Dict[str, float]] = 0.0
    Dp: Union[float, Dict[str, float]] = 0.0
    
    # neighbour_nodes will store the IDs of neighboring nodes for each node
    neighbour_nodes: List[int] = field(default_factory=list)
    
    contact: Optional[str] = None
    voltage: Optional[float] = None
    contact_type: Optional[str] = None

    # Effective properties (computed via Control Volume weighting)
    eff_epsilon: float = 0.0
    eff_doping: float = 0.0
    eff_nie: float = 0.0
    eff_N_D: float = 0.0
    eff_N_A: float = 0.0
    eff_mobility_n: float = 0.0
    eff_mobility_p: float = 0.0
    eff_Dn: float = 0.0
    eff_Dp: float = 0.0
    eff_tau_n: float = 0.0
    eff_tau_p: float = 0.0
    ############################

    # Doping on node for contact boubndary conditions
    contact_ND: float = 0
    contact_NA: float = 0

    # Effective densities of states in the semiconductor (cm^-3).
    Nc: float = 0.0
    Nv: float = 0.0
    surface_interface_length: float = 0.0


@dataclass
class Element:
    id: int 
    nodes: list
    region: str
    center_x: float
    center_y: float
    dx: float = 0.0
    dy: float = 0.0
    area: float = 0.0

    N_D: float = 0.0
    N_A: float = 0.0
    doping: float = 0.0
    epsilon: float = 0.0

@dataclass
class Edge:
    node1: int
    node2: int
    length: float
    is_horizontal: str
    boundary_code: int
    is_interface: bool
    is_outer_boundary: bool 
    exposed_to: Optional[str] = None

    # use Union to allow for either a single value or a dictionary of values for each property
    sub_cv: Dict[str, float] = field(default_factory=dict)
    
    edge_material: Union[str, Dict[str, str]] = None
    edge_epsilon: Union[float, Dict[str, float]] = None

    edge_mobility_n: Union[float, Dict[str, float]] = None
    edge_mobility_p: Union[float, Dict[str, float]] = None

    edge_Dn: Union[float, Dict[str, float]] = None
    edge_Dp: Union[float, Dict[str, float]] = None

    ########## temp until interfaces is handeled properly ####
    eff_epsilon: float = 0.0
    eff_mobility_n: float = 0.0
    eff_mobility_p: float = 0.0
    eff_Dn: float = 0.0
    eff_Dp: float = 0.0
    fvm_w1: float = 1.0
    fvm_w2: float = 0.0
    fvm_mu_n1: float = 0.0
    fvm_mu_n2: float = 0.0
    fvm_mu_p1: float = 0.0
    fvm_mu_p2: float = 0.0
    #########################

class MeshGenerator:

    def generate_nodes(self):
        """Generate Nodes and detect Contacts (Doping is deferred to Elements)"""
        if not self.x_lines or not self.y_lines:
            raise ValueError("Error: X and Y regions must be defined first!")
            
        Nx_total = len(self.x_lines)
        Ny_total = len(self.y_lines)
        self.nodes = []
        node_id = 0 


        for j,y in enumerate(self.y_lines):
            for i,x in enumerate(self.x_lines):
                

                contact_name, contact_voltage, contact_type = get_contact_at(x, y,self.contacts)
            
                dx_right = self.x_lines[i + 1] - x if i < Nx_total - 1 else 0.0
                dx_left = x - self.x_lines[i - 1] if i > 0 else 0.0
                cv_dx = (dx_right + dx_left) / 2.0

                dy_bottom = self.y_lines[j + 1] - y if j < Ny_total - 1 else 0.0
                dy_top = y - self.y_lines[j - 1] if j > 0 else 0.0
                cv_dy = (dy_top + dy_bottom) / 2.0

                new_node = Node(
                    id=node_id, 
                    x=x, 
                    y=y, 
                    contact=contact_name,
                    voltage=contact_voltage, 
                    contact_type=contact_type,
                    cv_dx=round(cv_dx, 8),
                    cv_dy=round(cv_dy, 8),
                )
                self.nodes.append(new_node)
                node_id += 1
                
        return self.nodes

    def generate_elements(self):
        """Assemble Quad4 elements, compute element dimensions/area, and evaluate Doping at Centroid"""
        if not self.nodes:
            raise ValueError("Error: Nodes must be generated before elements!")

        self.elements = []
        element_id = 0
        Nx = len(self.x_lines)
        Ny = len(self.y_lines)

        for j in range(Ny - 1):
            for i in range(Nx - 1):
                n0 = j * Nx + i             
                n1 = j * Nx + (i + 1)       
                n2 = (j + 1) * Nx + (i + 1) 
                n3 = (j + 1) * Nx + i   

                dx = self.x_lines[i + 1] - self.x_lines[i]
                dy = self.y_lines[j + 1] - self.y_lines[j]
                el_area = dx * dy
                cx = (self.x_lines[i] + self.x_lines[i+1]) / 2.0
                cy = (self.y_lines[j] + self.y_lines[j+1]) / 2.0

                assigned_region = get_material_at(cx, cy, self.regions, MaterialDB)
                region_category = MaterialDB.PROPS[assigned_region]['category']
                
                # Evaluate analytical doping ONLY inside semiconductor elements
                # Overlapped doping regions are automatically summed inside get_doping_at()
                if region_category == 'SEMICONDUCTOR':
                    nd_at_centroid, na_at_centroid = get_doping_at(cx, cy, self.doping_regions)
                    net_doping = nd_at_centroid - na_at_centroid
                else:
                    nd_at_centroid = 0.0
                    na_at_centroid = 0.0
                    net_doping = 0.0
                epsilon_val = MaterialDB.PROPS[assigned_region]['eps']
                
                new_element = Element(
                    id=element_id,
                    nodes=[n0, n1, n2, n3],
                    region=assigned_region,
                    center_x=cx,
                    center_y=cy,
                    dx=round(dx, 9),
                    dy=round(dy, 9),
                    area=round(el_area, 12),
                    N_D=nd_at_centroid,
                    N_A=na_at_centroid,
                    doping=net_doping,
                    epsilon=epsilon_val
                )
            
                self.elements.append(new_element)
                element_id += 1
                
        return self.elements
    
    def generate_edges(self):
        """Extract unique edges from elements for FVM solver"""
        if not self.elements:
            raise ValueError("Error: Elements must be generated first!")
            
        unique_edges = {}
        Nx = len(self.x_lines) - 1
        

        
        for el in self.elements:
            n0, n1, n2, n3 = el.nodes
            mat_current = el.region
        
            e_bottom = tuple(sorted((n0, n1)))
            e_left = tuple(sorted((n3, n0)))
            
            if e_bottom not in unique_edges:
                unique_edges[e_bottom] = check_metal_contact(n0, n1, mat_current, self.nodes, MaterialDB)
            if e_left not in unique_edges:
                unique_edges[e_left] = check_metal_contact(n3, n0, mat_current, self.nodes, MaterialDB)

            mat_right = None
            if (el.id + 1) % Nx != 0 and (el.id + 1) < len(self.elements):
                mat_right = self.elements[el.id + 1].region
                
            mat_top = None
            if (el.id + Nx) < len(self.elements):
                mat_top = self.elements[el.id + Nx].region

            e_right = tuple(sorted((n1, n2)))
            metal_code_right = check_metal_contact(n1, n2, mat_current, self.nodes, MaterialDB)
            if metal_code_right != 0:
                unique_edges[e_right] = metal_code_right
            elif mat_right is not None and mat_right != mat_current:
                cat1 = MaterialDB.PROPS[mat_current]['category']
                cat2 = MaterialDB.PROPS[mat_right]['category']
                pair = tuple(sorted([cat1, cat2])) 
                unique_edges[e_right] = MaterialDB.BOUNDARY_CODES.get(pair, 0)
            else:
                if e_right not in unique_edges:
                    unique_edges[e_right] = 0

            e_top = tuple(sorted((n2, n3)))
            metal_code_top = check_metal_contact(n2, n3, mat_current, self.nodes, MaterialDB)
            if metal_code_top != 0:
                unique_edges[e_top] = metal_code_top
            elif mat_top is not None and mat_top != mat_current:
                cat1 = MaterialDB.PROPS[mat_current]['category']
                cat2 = MaterialDB.PROPS[mat_top]['category']
                pair = tuple(sorted([cat1, cat2])) 
                
                edge_code = MaterialDB.BOUNDARY_CODES.get(pair, 0)
                unique_edges[e_top] = edge_code
            else:
                if e_top not in unique_edges:
                    unique_edges[e_top] = 0

        self.edges = []
        
        # Extract domain boundaries for Neumann condition detection
        min_x, max_x = min(self.x_lines), max(self.x_lines)
        min_y, max_y = min(self.y_lines), max(self.y_lines)
        tol = 1e-9  # Tolerance for floating-point coordinate comparisons
        
        for edge_nodes, code in sorted(unique_edges.items()):
            n1_idx, n2_idx = edge_nodes[0], edge_nodes[1]
            
            x1, y1 = self.nodes[n1_idx].x, self.nodes[n1_idx].y
            x2, y2 = self.nodes[n2_idx].x, self.nodes[n2_idx].y
            
            edge_length = abs(x2 - x1) + abs(y2 - y1)
            is_horizontal = abs(y1 - y2) < tol
            
            # ====================================================
            # Identify if the edge is exposed to the outer environment (Air/Vacuum)
            # ====================================================
            exposed_to = None
            
            if is_horizontal:
                # If horizontal, check if it lies on the top or bottom boundary
                if abs(y1 - min_y) < tol:
                    exposed_to = 'TOP'
                elif abs(y1 - max_y) < tol:
                    exposed_to = 'BOTTOM'
            else:
                # If vertical, check if it lies on the left or right boundary
                if abs(x1 - min_x) < tol:
                    exposed_to = 'LEFT'
                elif abs(x1 - max_x) < tol:
                    exposed_to = 'RIGHT'


            new_edge = Edge(
                node1=edge_nodes[0],
                node2=edge_nodes[1],
                length=edge_length,
                is_horizontal='H' if is_horizontal else 'V',
                boundary_code=code,
                is_interface=(code != 0),
                is_outer_boundary=(exposed_to is not None),
                exposed_to=exposed_to,
            )
            self.edges.append(new_edge)
        return self.edges
        # def add_node_physical_properties(self, physics_engine):
        #     """Calculate and assign physical properties to nodes and edges."""
        #     node_doping_sum = {node.id: 0.0 for node in self.nodes}
        #     node_el_count = {node.id: 0 for node in self.nodes}
        #     self.edge_epsilon = {}
        #     self.edge_Dn = {}
        #     self.edge_Dp = {}


        #     for el in self.elements:
        #         el_region = el.region
        #         region_category = MaterialDB.PROPS.get(el_region)['category']
        #         region_type = region_category.lower()
        #         epsilon_val = MaterialDB.PROPS.get(el_region, {'eps': MaterialDB.EPSILON_0})['eps']
        #         el_doping = el.doping
        #         n0, n1, n2, n3 = el.nodes
                

        #         # Compute the mobility and diffusion coefficients
        #         # according to the material type.
        #         if region_type not in ['oxide', 'vacuum', 'insulator']:
        #             for n_idx in el.nodes:
        #                 node_doping_sum[n_idx] += el_doping
        #                 node_el_count[n_idx] += 1
                
        #             el_mu_n = physics_engine.get_low_field_mobility(el_doping, 'n')
        #             el_mu_p = physics_engine.get_low_field_mobility(el_doping, 'p')
        #             edge_Dn_val = calculate_node_diffusion_coefficient(el_mu_n)
        #             edge_Dp_val = calculate_node_diffusion_coefficient(el_mu_p)

        #         else:
        #             el_mu_n = 0.0
        #             el_mu_p = 0.0
        #             edge_Dn_val = 0.0
        #             edge_Dp_val = 0.0
                
        #         # Store the diffusion coefficients for the four edges
        #         # of the element using (node_A, node_B) tuples.
        #         edges_of_element = [
        #             tuple(sorted((n0, n1))),  # Bottom edge
        #             tuple(sorted((n1, n2))),  # Right edge
        #             tuple(sorted((n2, n3))),  # Top edge
        #             tuple(sorted((n3, n0)))   # Left edge
        #         ]

        #         for edge_pair in edges_of_element:
        #             if self.edge_epsilon.get(edge_pair) is None:
        #                 self.edge_epsilon[edge_pair] = epsilon_val
        #             else:
        #                 self.edge_epsilon[edge_pair] = (self.edge_epsilon[edge_pair] + epsilon_val) / 2.0

        #             if self.edge_Dn.get(edge_pair) is None:
        #                 self.edge_Dn[edge_pair] = edge_Dn_val
        #                 self.edge_Dp[edge_pair] = edge_Dp_val
        #             else:
        #                 if edge_Dn_val > 0.0:
        #                     self.edge_Dn[edge_pair] = edge_Dn_val
        #                 else:
        #                     self.edge_Dn[edge_pair] = self.edge_Dn[edge_pair]
        #                 if edge_Dp_val > 0.0:
        #                     self.edge_Dp[edge_pair] = edge_Dp_val
        #                 else:
        #                     self.edge_Dp[edge_pair] = self.edge_Dp[edge_pair]

        #     for node in self.nodes:
        #         if node_el_count[node.id] > 0:
        #             node.doping = node_doping_sum[node.id] / node_el_count[node.id]
        #             node.nie = physics_engine.get_nie_node(node.doping)
        #             node.tau_n, node.tau_p = physics_engine.get_lifetimes(node.doping)
        #         else:
        #             node.doping = 0.0
        #             node.nie = 0.0
        #             node.tau_n= 0.0
        #             node.tau_p = 0.0

        #     if hasattr(self, 'edges') and self.edges:
        #         for edge in self.edges:
        #             # Create a tuple using the same node ordering used above.
        #             pair = tuple(sorted((edge.node1, edge.node2)))
        #             # Transfer the values from the dictionaries to the Edge object.
        #             edge.edge_epsilon = self.edge_epsilon.get(pair,MaterialDB.EPSILON_0)
        #             edge.edge_Dn = self.edge_Dn.get(pair, 0.0)
        #             edge.edge_Dp = self.edge_Dp.get(pair, 0.0)
