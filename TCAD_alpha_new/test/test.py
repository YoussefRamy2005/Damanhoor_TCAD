import numpy as np
import math
import matplotlib.pyplot as plt
import matplotlib.patches as patches

class DeviceMesher:
    def __init__(self):
        self.x_lines = []          # Stores X-axis grid lines
        self.y_lines = []          # Stores Y-axis grid lines
        self.nodes = []            # Stores node data: id, x, y, net_doping, contact
        self.elements = []         # Stores element data (Quad4)
        self.regions = []          # Stores material data and bounding boxes
        self.doping_regions = []   # Stores doping profile data
        self.edges = []            # Stores edges for the solver equations
        self.contacts = []         # Stores contact information for boundary conditions
        
    def _calculate_segment(self, start, end, h1, ratio=1.0):
        """Mathematical Engine to calculate grid points"""
        width = end - start
        if width <= 0: return []

        if ratio == 1.0:
            nspaces = int(round(width / h1))
            if nspaces == 0:
                nspaces = 1
            dx = width / nspaces
        else:
            temp = 1.0 - (1.0 - ratio) * width / h1
            if temp <= 0:
                nspaces = 1
            else:
                nspaces = int(round(math.log(temp) / math.log(ratio)))
            
            if nspaces == 0: nspaces = 1
            dx = width * (ratio - 1.0) / (math.pow(ratio, nspaces) - 1.0)

        points = [start]
        current_x = start
        current_dx = dx
        for _ in range(nspaces):
            current_x += current_dx
            points.append(round(current_x, 6))
            current_dx *= ratio
        return points

    # If a new region is added, the new points are appended to the existing list of lines. 
    # To avoid duplicates (if adjacent regions touch), we convert the list to a set and back to a sorted list. 
    def add_x_region(self, start, end, h1, ratio=1.0):
        """Add grid lines along X-axis"""
        pts = self._calculate_segment(start, end, h1, ratio)
        self.x_lines.extend(pts)
        self.x_lines = sorted(list(set(self.x_lines)))

    def add_y_region(self, start, end, h1, ratio=1.0):
        """Add grid lines along Y-axis"""
        pts = self._calculate_segment(start, end, h1, ratio)
        self.y_lines.extend(pts)
        self.y_lines = sorted(list(set(self.y_lines)))

    # ==========================================
    # 1. Dynamic Material Definition
    # ==========================================
    def add_device_region(self, name, x_min, x_max, y_min, y_max, color='lightgrey'):
        """Define a material using Bounding Box and assign a custom Color"""
        self.regions.append({
            'name': name,
            'color': color,  # Stores the default color for the material
            'x_min': x_min, 'x_max': x_max,
            'y_min': y_min, 'y_max': y_max
        })
        self.x_lines = sorted(list(set([round(x, 6) for x in self.x_lines + [x_min, x_max]])))
        self.y_lines = sorted(list(set([round(y, 6) for y in self.y_lines + [y_min, y_max]])))


    # ==========================================
    # 2. Doping Profile Definition
    # ==========================================
    def add_doping_region(self, doping_type, concentration, x_min, x_max, y_min, y_max):
        """Define N-type or P-type Doping region"""
        # P-type is represented with negative concentration, N-type with positive
        net_conc = concentration if doping_type.upper() == 'N' else -concentration
        self.doping_regions.append({
            'type': doping_type.upper(),
            'net_conc': net_conc,
            'x_min': x_min, 'x_max': x_max,
            'y_min': y_min, 'y_max': y_max
        })
    def add_contact(self, name, x_min, x_max, y_min, y_max, tolerance=1e-5):
        """
        Define a Contact Line or Box.
        To define a horizontal line: set y_min = y_max
        To define a vertical line: set x_min = x_max
        Tolerance is added implicitly to fix floating-point rounding errors.
        """
        self.contacts.append({
            'name': name,
            'x_min': x_min - tolerance, 
            'x_max': x_max + tolerance,
            'y_min': y_min - tolerance, 
            'y_max': y_max + tolerance
        })
        self.x_lines = sorted(list(set([round(x, 6) for x in self.x_lines + [x_min, x_max]])))
        self.y_lines = sorted(list(set([round(y, 6) for y in self.y_lines + [y_min, y_max]])))

    def generate_nodes(self):
        """Generate Nodes, calculate Net Doping, and detect Contacts"""
        if not self.x_lines or not self.y_lines:
            raise ValueError("Error: X and Y regions must be defined first!")
            
        min_x, max_x = min(self.x_lines), max(self.x_lines)
        min_y, max_y = min(self.y_lines), max(self.y_lines)
        Nx_total = len(self.x_lines)
        Ny_total = len(self.y_lines)
        self.nodes = []
        node_id = 0 
        
        for j,y in enumerate(self.y_lines):
            for i,x in enumerate(self.x_lines):
                # Calculate the Net Doping for each node based on defined doping regions
                net_doping = 0
                for dop in self.doping_regions:
                    if (dop['x_min'] <= x <= dop['x_max']) and (dop['y_min'] <= y <= dop['y_max']):
                       net_doping = dop['net_conc']
                
                # Smart Contact Detection: checks if the node falls within a contact bounding box
                contact_name = None
                for c in self.contacts:
                    if (c['x_min'] <= x <= c['x_max']) and (c['y_min'] <= y <= c['y_max']):
                        contact_name = c['name']
                        break
                dx_right = self.x_lines[i + 1] - x if i < Nx_total - 1 else 0.0
                dx_left = x - self.x_lines[i - 1] if i > 0 else 0.0
                cv_dx = (dx_right + dx_left) / 2.0
                dy_bottom = self.y_lines[j + 1] - y if j < Ny_total - 1 else 0.0
                dy_top = y - self.y_lines[j - 1] if j > 0 else 0.0
                cv_dy = (dy_top + dy_bottom) / 2.0
                # Assign the node data with doping and contact information
                self.nodes.append({
                    'id': node_id, 
                    'x': x, 
                    'y': y, 
                    'doping': net_doping,
                    'contact': contact_name,
                    'cv_dx': round(cv_dx, 8),
                    'cv_dy': round(cv_dy, 8),
                })
                node_id += 1
                
        return self.nodes

    def generate_elements(self):
        """Assemble Quad4 elements and tag Materials using Centroid"""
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
                
                x0, y0 = self.nodes[n0]['x'], self.nodes[n0]['y']
                x1, y1 = self.nodes[n1]['x'], self.nodes[n1]['y']
                x2, y2 = self.nodes[n2]['x'], self.nodes[n2]['y']
                x3, y3 = self.nodes[n3]['x'], self.nodes[n3]['y']

                # Calculate the centroid of the element to determine its material region
                cx = (x0 + x1 + x2 + x3) / 4.0
                cy = (y0 + y1 + y2 + y3) / 4.0
                
                assigned_region = "Vacuum" 
                for reg in self.regions:
                    if (reg['x_min'] <= cx <= reg['x_max']) and (reg['y_min'] <= cy <= reg['y_max']):
                        assigned_region = reg['name']
                      
                
                self.elements.append({
                    'id': element_id,
                    'nodes': [n0, n1, n2, n3],
                    'region': assigned_region
                    })
                element_id += 1
                
        return self.elements

    def generate_edges(self):
        """Extract unique edges from elements for FVM solver"""
        if not self.elements:
            raise ValueError("Error: Elements must be generated first!")
        material_category = {
            'Silicon': 'Semiconductor',
            'Germanium': 'Semiconductor',
            'Oxide': 'Oxide',
            'SiO2': 'Oxide',
            'Aluminum': 'Metal',
            'Copper': 'Metal'
        }
        
        boundary_codes = {
            ('Oxide', 'Semiconductor'): 1,    # O before S
            ('Metal', 'Semiconductor'): 2,    # M before S
            ('Metal', 'Oxide'): 3,            # M before O
            ('Semiconductor', 'Semiconductor'): 4,
        }
        unique_edges = {}
        Nx = len(self.x_lines) - 1
        def check_metal_contact(n_a, n_b, current_mat):
            c_a = self.nodes[n_a]['contact']
            c_b = self.nodes[n_b]['contact']
            if c_a is not None and c_a == c_b:
                cat1 = material_category.get(current_mat, 'Unknown')
                cat2 = 'Metal'
                return boundary_codes.get(tuple(sorted([cat1, cat2])), 0)
            return 0
        for el in self.elements:
            n0, n1, n2, n3 = el['nodes']
            mat_current = el['region']
           
            # To ensure uniqueness, we sort the node pairs before adding to the set
            # unique_edges.add(tuple(sorted((n0, n1))))
            # unique_edges.add(tuple(sorted((n3, n0))))
            e_bottom = tuple(sorted((n0, n1)))
            e_left = tuple(sorted((n3, n0)))
            if e_bottom not in unique_edges:
                unique_edges[e_bottom] = check_metal_contact(n0, n1, mat_current)
            if e_left not in unique_edges:
                unique_edges[e_left] = check_metal_contact(n3, n0, mat_current)


            mat_right = None
            if (el['id'] + 1) % Nx != 0 and (el['id'] + 1) < len(self.elements):
                mat_right = self.elements[el['id'] + 1]['region']
                
            mat_top = None
            if (el['id'] + Nx) < len(self.elements):
                mat_top = self.elements[el['id'] + Nx]['region']


            e_right = tuple(sorted((n1, n2)))
            metal_code_right = check_metal_contact(n1, n2, mat_current)
            if metal_code_right != 0:
                unique_edges[e_right] = metal_code_right
            elif mat_right is not None and mat_right != mat_current:
                cat1 = material_category.get(mat_current, 'Unknown')
                cat2 = material_category.get(mat_right, 'Unknown')
                pair = tuple(sorted([cat1, cat2])) 
                unique_edges[e_right] = boundary_codes.get(pair, 0)
            else:
                if e_right not in unique_edges:
                    unique_edges[e_right] = 0

            e_top = tuple(sorted((n2, n3)))
            metal_code_top = check_metal_contact(n2, n3, mat_current)
            if metal_code_top != 0:
                unique_edges[e_top] = metal_code_top
            elif mat_top is not None and mat_top != mat_current:
                cat1 = material_category.get(mat_current, 'Unknown')
                cat2 = material_category.get(mat_top, 'Unknown')
                pair = tuple(sorted([cat1, cat2])) 
                
                edge_code = boundary_codes.get(pair, 0)
                unique_edges[e_top] = edge_code
            else:
                if e_top not in unique_edges:
                    unique_edges[e_top] = 0

        self.edges = []
        for edge_nodes, code in sorted(unique_edges.items()):
            n1_idx, n2_idx = edge_nodes[0], edge_nodes[1]
            
            x1, y1 = self.nodes[n1_idx]['x'], self.nodes[n1_idx]['y']
            x2, y2 = self.nodes[n2_idx]['x'], self.nodes[n2_idx]['y']
            
            edge_length = abs(x2 - x1) + abs(y2 - y1)
            is_horizontal = (y1 == y2)
            self.edges.append({
                'node1': edge_nodes[0],
                'node2': edge_nodes[1],
                'length': edge_length,
                'is_horizontal': 'H' if is_horizontal else 'V',
                'boundary_code': code,
                'is_interface': (code != 0)
            })
        for edge in self.edges:
            if edge['boundary_code'] != 0:
             print(edge)
        return self.edges



    def plot_elements(self):
        """Visualize the Mesh showing Doping Concentration levels and Contacts"""
        if not self.elements:
            return

        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 2. Setup Colormap for Doping
        all_doping = [n['doping'] for n in self.nodes if n['doping'] != 0]
        if all_doping:
            max_log_dop = math.log10(max([abs(d) for d in all_doping]))
        else:
            max_log_dop = 1 
            
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors
        
        # Custom Colormap: Blue for P-type, White for Intrinsic, Orange for N-type
        colors = ['blue', 'white', 'orange']
        cmap = mcolors.LinearSegmentedColormap.from_list('BlueOrange', colors)
        
        norm = mcolors.Normalize(vmin=-max_log_dop, vmax=max_log_dop)

        # 3. Draw Elements and apply Doping Colors
        for el in self.elements:
            n0, n1, n2, n3 = el['nodes']
            pts = [
                (self.nodes[n0]['x'], self.nodes[n0]['y']),
                (self.nodes[n1]['x'], self.nodes[n1]['y']),
                (self.nodes[n2]['x'], self.nodes[n2]['y']),
                (self.nodes[n3]['x'], self.nodes[n3]['y'])
            ]
            
            avg_doping = (self.nodes[n0]['doping'] + self.nodes[n1]['doping'] + 
                          self.nodes[n2]['doping'] + self.nodes[n3]['doping']) / 4.0
            
            if el['region'] == 'Oxide':
                face_color = 'lightgrey' 
            elif avg_doping == 0:
                 face_color = 'white'    
            else:
                log_val = math.log10(abs(avg_doping)) * (1 if avg_doping > 0 else -1)
                face_color = cmap(norm(log_val))

            polygon = patches.Polygon(pts, closed=True, facecolor=face_color, edgecolor='black', linewidth=0.3, alpha=0.9)
            ax.add_patch(polygon)

        # 4. Draw Contacts as Gold Rectangles
        has_contacts = len(self.contacts) > 0
        for c in self.contacts:
            x_min, x_max = round(c['x_min'], 3), round(c['x_max'], 3)
            y_min, y_max = round(c['y_min'], 3), round(c['y_max'], 3)
            
            w = x_max - x_min
            h = y_max - y_min
            x, y = x_min, y_min
            
            if h <= 0.002:
                visual_h = 0.02
                if y_min == min(self.y_lines):
                    y = y_min - visual_h 
                elif y_min == max(self.y_lines):
                    y = y_min            
                else:
                    y = y_min - (visual_h/2) 
                h = visual_h
                
            elif w <= 0.002:
                visual_w = 0.04
                if x_min == min(self.x_lines):
                    x = x_min - visual_w
                elif x_min == max(self.x_lines):
                    x = x_min
                else:
                    x = x_min - (visual_w/2)
                w = visual_w

            rect = patches.Rectangle((x, y), w, h, linewidth=1, edgecolor='black', facecolor='gold', zorder=10)
            ax.add_patch(rect)

        # 5. Adjust Plot Limits and Invert Y-Axis
        ax.set_xlim(min(self.x_lines) - 0.05, max(self.x_lines) + 0.05)
        ax.set_ylim(min(self.y_lines) - 0.05, max(self.y_lines) + 0.05)
        ax.invert_yaxis() 
        
        plt.title('TCAD Mesh: Net Doping Concentration (Log Scale)')
        plt.xlabel('Width (um)')
        plt.ylabel('Depth (um)')
        
        # 6. Add Colorbar 
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Log10(Net Doping) [cm^-3]\n(+N-type: Orange, -P-type: Blue)')
        
        # 7. Build the Legend (Placed in its own dedicated space on the right)
        legend_handles = []
        if has_contacts:
            legend_handles.append(patches.Patch(color='gold', label='Contacts'))
            
        legend_handles.append(patches.Patch(color='lightgrey', label='Oxide / Insulator'))
        legend_handles.append(patches.Patch(facecolor='none', edgecolor='black', label='Silicon Substrate\n(Colored by Doping)'))
        
        ax.legend(handles=legend_handles, loc='upper left', bbox_to_anchor=(1.18, 1), borderaxespad=0.)
            

        plt.tight_layout() 
        plt.show()

# ==========================================
# Main Execution (User Script)
# ==========================================
if __name__ == "__main__":
    mesher = DeviceMesher()

    # 1. Define Grid (Mesh Density) along X and Y axes
    mesher.add_x_region(start=0.0, end =.5, h1=0.05, ratio=1.1)
    mesher.add_x_region(start=0.5, end=1.5, h1=0.005, ratio=1)
    mesher.add_x_region(start=1.5, end=2.0, h1=0.05, ratio=1.1)


    mesher.add_y_region(start=0.0, end=0.1, h1=0.05, ratio=1.0) # Gate Oxide layer
    mesher.add_y_region(start=0.1, end=0.4, h1=0.01, ratio=1.0) # Gate Oxide layer
    mesher.add_y_region(start=0.4, end=1.0, h1=0.4, ratio=1.2) # Silicon Substrate layer

    # 2. Add Material Regions with Custom Colors (Colors overridden by doping for silicon)
    mesher.add_device_region(name="Oxide", x_min=0.0, x_max=2.0, y_min=0.0, y_max=0.1, color="lightcoral")
    mesher.add_device_region(name="Silicon", x_min=0.0, x_max=2.0, y_min=0.1, y_max=1.0, color="lightblue")

    # 3. Add Doping Profiles
    # Bulk P-type Substrate
    mesher.add_doping_region('P', 1e15, x_min=0.0, x_max=2.0, y_min=0.1, y_max=1.0)
    
    # N-type Source & Drain pockets
    mesher.add_doping_region('N', 1e19, x_min=0.0, x_max=0.5, y_min=0.1, y_max=0.3) 
    mesher.add_doping_region('N', 1e19, x_min=1.5, x_max=2.0, y_min=0.1, y_max=0.3) 

    # 4. Add Contacts 
    mesher.add_contact("Gate", x_min=0.8, x_max=1.2, y_min=0.0, y_max=0.0)    # Top surface (Oxide)
    mesher.add_contact("Source", x_min=0.0, x_max=0.5, y_min=0.0, y_max=0.05) # Top surface (Source side)
    mesher.add_contact("Drain", x_min=1.5, x_max=2.0, y_min=0.0, y_max=0.05)  # Top surface (Drain side)
    mesher.add_contact("Body", x_min=0.0, x_max=2.0, y_min=1.0, y_max=1.0)    # Bottom surface (Bulk)

    # 5. Generate Mesh Data (Nodes, Elements, Edges)
    mesher.generate_nodes()
    mesher.generate_elements()
    mesher.generate_edges()
    
    # 6. Visualize
    mesher.plot_elements()