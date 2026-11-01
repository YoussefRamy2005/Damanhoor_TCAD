import math
from matplotlib.pylab import norm
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import numpy as np
import scipy.constants as constants
from matplotlib.collections import PolyCollection

class Visualizer:

    def plot_elements(self):
        """
        Professional TCAD Mesh Visualization showing Doping Profile and Materials.
        Optimized for massive meshes using PolyCollection and SymLogNorm.
        """
        if getattr(self, 'elements', None) is None or len(self.elements) == 0:
            print("⚠️ Warning: No elements to plot. Please generate mesh first.")
            return

        # 1. Figure Setup (Higher DPI for crisp, publication-ready graphics)
        fig, ax = plt.subplots(figsize=(10, 6), dpi=120)

        # 2. Advanced Colormap & Normalization (SymLogNorm)
        # Using pre-calculated el.doping (Huge performance boost: no geometric recalculation)
        all_doping = [el.doping for el in self.elements if abs(el.doping) > 0]
        max_dop = max([abs(d) for d in all_doping]) if all_doping else 1e15

        # SymLogNorm is the professional standard for signed logarithmic physical values
        # linthresh: The linear region around 0 (intrinsic carrier concentration level ~1e10)
        norm = mcolors.SymLogNorm(
            linthresh=1e10, linscale=1, 
            vmin=-max_dop, vmax=max_dop, base=10
        )
        
        # Refined diverging colormap: Deep Blue (-P) -> White (Intrinsic) -> Deep Orange (+N)
        colors = ['#0033a0', '#ffffff', '#d2691e'] 
        cmap = mcolors.LinearSegmentedColormap.from_list('TCAD_Doping', colors)

        # 3. Vectorized Mesh Rendering (Massive Speedup via PolyCollection)
        verts = []
        facecolors = []
        
        for el in self.elements:
            n0, n1, n2, n3 = el.nodes
            # Extract coordinates for the 4 corners of the element
            pts = [
                (self.nodes[n0].x, self.nodes[n0].y),
                (self.nodes[n1].x, self.nodes[n1].y),
                (self.nodes[n2].x, self.nodes[n2].y),
                (self.nodes[n3].x, self.nodes[n3].y)
            ]
            verts.append(pts)
            
            region_upper = el.region.upper() if el.region else "UNKNOWN"

            # Dynamic Coloring based on Region & Doping
            if region_upper in ['OXIDE', 'SIO2', 'INSULATOR'] or el.epsilon < 4e-14:
                facecolors.append('green')
            elif region_upper == 'VACUUM':
                facecolors.append('white')
            else:
                # Apply the colormap to the semiconductor doping
                facecolors.append(cmap(norm(el.doping)))

        # Create a single Collection for all elements (Professional Matplotlib technique)
        mesh_collection = PolyCollection(
            verts, 
            facecolors=facecolors, 
            edgecolors='black', 
            linewidths=0.2,  # Thinner, sharper grid lines
            alpha=0.9
        )
        ax.add_collection(mesh_collection)

        # 4. Draw Contacts dynamically scaled
        has_contacts = hasattr(self, 'contacts') and len(self.contacts) > 0
        if has_contacts:
            # Dynamic thickness: 2% of the total device depth/width
            dev_width = max(self.x_lines) - min(self.x_lines)
            dev_depth = max(self.y_lines) - min(self.y_lines)
            thick_x = dev_width * 0.02
            thick_y = dev_depth * 0.02

            for c in self.contacts:
                loc = c['location'].upper()
                p_min, p_max = c['min_pos'], c['max_pos']

                if loc == 'TOP':
                    x, y, w, h = (p_min, min(self.y_lines) - thick_y, p_max - p_min, thick_y)
                elif loc == 'BOTTOM':
                    x, y, w, h = (p_min, max(self.y_lines), p_max - p_min, thick_y)
                elif loc == 'LEFT':
                    x, y, w, h = (min(self.x_lines) - thick_x, p_min, thick_x, p_max - p_min)
                elif loc == 'RIGHT':
                    x, y, w, h = (max(self.x_lines), p_min, thick_x, p_max - p_min)
                else:
                    continue

                rect = patches.Rectangle(
                    (x, y), w, h, 
                    linewidth=1, edgecolor='black', facecolor='gold', zorder=10
                )
                ax.add_patch(rect)

        # 5. Dynamic Plot Limits and Formatting
        # 5% padding around the device dynamically
        pad_x = dev_width * 0.05 if dev_width > 0 else 0.5
        pad_y = dev_depth * 0.05 if dev_depth > 0 else 0.5

        ax.set_xlim(min(self.x_lines) - pad_x, max(self.x_lines) + pad_x)
        ax.set_ylim(min(self.y_lines) - pad_y, max(self.y_lines) + pad_y)
        ax.invert_yaxis()  # Standard in TCAD: Depth increases downwards

        ax.set_title('TCAD Mesh: Net Doping Profile', fontsize=14, fontweight='bold', pad=15)
        ax.set_xlabel(r'Width ($\mu$m)', fontsize=12)  # LaTeX formatting
        ax.set_ylabel(r'Depth ($\mu$m)', fontsize=12)

        # 6. Advanced colorbar setup with explicit ticks
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])

        # ========================================================
        # Calculate the doping exponents and force the colorbar
        # to display them explicitly
        # ========================================================

        # Get the highest exponent present in the doping values.
        # For example, if the maximum doping is 1e16, max_power will be 16.
        max_power = int(np.ceil(np.log10(max_dop)))

        # Manually generate the tick values, including zero,
        # positive values, and negative values.
        cbar_ticks = [0.0]

        for p in range(10, max_power + 1):
            cbar_ticks.append(1e1**p)
            cbar_ticks.append(-1e1**p)

        cbar_ticks.sort()  # Sort the values from negative to positive

        # Pass the tick values explicitly to the colorbar
        cbar = fig.colorbar(
            sm,
            ax=ax,
            fraction=0.046,
            pad=0.04,
            ticks=cbar_ticks  # Explicitly specify the colorbar tick positions
        )

        # ========================================================

        cbar.set_label(
            r'Net Doping Concentration [cm$^{-3}$]' + '\n(- P-type | + N-type)',
            fontsize=11
        )

        # 7. Sleek Legend
        legend_handles = []
        if has_contacts:
            legend_handles.append(patches.Patch(color='gold', label='Metal Contacts'))
        
        legend_handles.append(patches.Patch(color='lightgrey', label='Insulator / Oxide'))
        legend_handles.append(patches.Patch(facecolor='none', edgecolor='black', linewidth=0.5, label='Silicon (Colored by Doping)'))

        ax.legend(
            handles=legend_handles, 
            loc='upper center',           
            bbox_to_anchor=(0.5, -0.15),   
            ncol=3,                        
            borderaxespad=0.,
            frameon=True, 
            shadow=True
        ) 

        plt.tight_layout()
        plt.show()

    def plot_potential(self, phi, device_type='PN'):
        """
        Visualize the solved Potential (V) distribution.
        
        Args:
            phi (numpy.ndarray): The 1D solution vector of potentials.
            device_type (str): 'PN' for horizontal slice, 'MOS' for vertical slice.
        """
        
        # 1. Extract Dimensions and Coordinates
        Nx = len(self.x_lines)
        Ny = len(self.y_lines)
        x = np.array(self.x_lines) 
        y = np.array(self.y_lines)
        
        try:
            phi_2d = phi.reshape((Ny, Nx))
        except ValueError:
            print(f"Error: Solution vector length does not match mesh grid.")
            return

        X, Y = np.meshgrid(x, y)
        fig_1d, ax_1d = plt.subplots(figsize=(8, 6))
        

        mid_y_idx = Ny // 2
        center_y_val = y[mid_y_idx]
            
        ax_1d.plot(x, phi_2d[0, :], color='blue', linewidth=2.5, label=f'Profile at Y = {center_y_val:.2f} um')
        ax_1d.set_xlabel('Width (um)')

        # Common 1D Plot Settings
        ax_1d.set_title(f'1D Potential Profile ({device_type.upper()} Device)')
        ax_1d.set_ylabel('Voltage (V)')
        ax_1d.grid(True, linestyle='--', alpha=0.7)
        ax_1d.legend()
        
     # ==========================================
        # Plot 2: 3D Surface Plot (Smooth Vertical Gradient)
        # ==========================================
        fig_3d = plt.figure('3D Potential Surface', figsize=(10, 7))
        ax_3d = fig_3d.add_subplot(111, projection='3d')
        
        # 1. import Interpolation
        from scipy.interpolate import RegularGridInterpolator
        
        # 2. build the interpolation function based on the 2D potential data
        interp_func = RegularGridInterpolator((y, x), phi_2d)
        
        # 3. Generate a dense grid for smooth surface plotting
        x_dense = np.linspace(x.min(), x.max(), 200)
        y_dense = np.linspace(y.min(), y.max(), 200)
        X_dense, Y_dense = np.meshgrid(x_dense, y_dense)
        
        # 4. Evaluate the interpolated potential on the dense grid
        phi_dense = interp_func((Y_dense, X_dense))
        
        # 5. Plot the 3D surface
        surf = ax_3d.plot_surface(X_dense, Y_dense, phi_dense, cmap='jet', antialiased=False, alpha=0.9)
        fig_3d.colorbar(surf, label='Voltage (V)', ax=ax_3d, pad=0.1)
        
        ax_3d.set_title(f'3D Potential Surface ({device_type.upper()})')
        ax_3d.set_xlabel('Width (um)')
        ax_3d.set_ylabel('Depth (um)')
        ax_3d.set_zlabel('Voltage (V)')
        
        ax_3d.invert_yaxis()
        ax_3d.view_init(elev=30, azim=-45) 
        
        plt.tight_layout()
        plt.show()


    def plot_carriers(self, n, p):
        
        #Visualize Electron (n) and Hole (p) concentrations in a 1D cross-section.
        
        Nx = len(self.x_lines)
        Ny = len(self.y_lines)
        x = np.array(self.x_lines)   # Convert back to um
        
        n_2d = n.reshape((Ny, Nx))
        p_2d = p.reshape((Ny, Nx))
        
        # Take a 1D slice across Width (X-axis) at center Depth (Y-axis)
        mid_y_idx = Ny // 2
        center_y_val = np.array(self.y_lines)[mid_y_idx]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # We use a semilogy scale because carrier concentrations vary by many orders of magnitude
        ax.semilogy(x, n_2d[mid_y_idx, :], 'b-', linewidth=2.5, label='Electrons (n)')
        ax.semilogy(x, p_2d[mid_y_idx, :], 'r-', linewidth=2.5, label='Holes (p)')
        
        ax.set_title(f'Carrier Concentrations across Junction (Y = {center_y_val:.2f} um)')
        ax.set_xlabel('Width (um)')
        ax.set_ylabel('Carrier Concentration (cm^-3)')
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.legend()
        
        plt.tight_layout()
        plt.show()



    def plot_currents(self, currents_data):
        """
        Visualize the Scharfetter-Gummel current densities.
        """
        x = np.array(self.x_lines) 
        
        # Currents are calculated at the edges (midpoints) between nodes
        x_edges = 0.5 * (x[:-1] + x[1:])
        
        mid_y_idx = len(self.y_lines) // 2
        center_y_val = np.array(self.y_lines)[mid_y_idx] 
        
        # Extract the middle slice for X-directed currents using dictionary keys
        Jn = currents_data['Jn_x'][mid_y_idx, :]
        Jp = currents_data['Jp_x'][mid_y_idx, :]
        Jtot = currents_data['J_tot_x'][mid_y_idx, :]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        ax.plot(x_edges, Jn, 'b-', linewidth=2.5, label='Electron Current (Jn)')
        ax.plot(x_edges, Jp, 'r-', linewidth=2.5, label='Hole Current (Jp)')
        ax.plot(x_edges, Jtot, 'k--', linewidth=2.5, label='Total Current (J_tot)')
        
        ax.set_title(f'Current Density across Junction (Y = {center_y_val:.1f} um)')
        ax.set_xlabel('Width (um)')
        ax.set_ylabel('Current Density (A/cm^2)')
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.legend()
        
        plt.tight_layout()
        plt.show()




    def plot_currents_3d(self, current_data, log_scale=True):
        """
        Visualize the 3D spatial distribution of the X-directed Current Densities
        with interpolation for non-uniform grids and optional logarithmic scaling.
        """
        from scipy.interpolate import RegularGridInterpolator
        
        # 1. Extract Dimensions and Coordinates
        x = np.array(self.x_lines) 
        y = np.array(self.y_lines)
        
        # Currents are calculated at the edges (midpoints) between nodes
        x_edges = 0.5 * (x[:-1] + x[1:])
        
        # Extract the X-directed currents from the current_data
        Jtot_x = current_data['J_tot_x']
        
        # Apply logarithmic scaling to visualize orders of magnitude
        if log_scale:
            # Take log10 of the absolute current, adding a tiny floor to prevent log(0)
            plot_data = np.log10(np.abs(Jtot_x) + 1e-20)
            z_label = 'Log10 |Total X-Current Density|'
        else:
            plot_data = Jtot_x
            z_label = 'Total X-Current Density (A/cm^2)'
            
        fig_3d = plt.figure('3D Current Surface', figsize=(10, 7))
        ax_3d = fig_3d.add_subplot(111, projection='3d')
        
        # 2. Build the interpolation function based on the non-uniform 2D current data
        interp_func = RegularGridInterpolator((y, x_edges), plot_data, bounds_error=False, fill_value=None)
        
        # 3. Generate a dense, uniform grid for smooth surface plotting
        x_dense = np.linspace(x_edges.min(), x_edges.max(), 200)
        y_dense = np.linspace(y.min(), y.max(), 200)
        X_dense, Y_dense = np.meshgrid(x_dense, y_dense)
        
        # 4. Evaluate the interpolated current on the dense grid
        J_dense = interp_func((Y_dense, X_dense))
        
        # 5. Plot the 3D surface
        surf = ax_3d.plot_surface(X_dense, Y_dense, J_dense, cmap='jet', antialiased=False, alpha=0.9)
        fig_3d.colorbar(surf, label=z_label, ax=ax_3d, pad=0.1)
        
        ax_3d.set_title('3D Total Current Density Distribution (X-Direction)')
        ax_3d.set_xlabel('Width (um)')
        ax_3d.set_ylabel('Depth (um)')
        ax_3d.set_zlabel(z_label)
        
        # Invert the Y-axis so the surface (top) is oriented correctly
        ax_3d.invert_yaxis()
        ax_3d.view_init(elev=30, azim=-45) 
        
        plt.tight_layout()
        plt.show()



    def plot_iv_curve(self, voltages, currents):
        """
        Visualize the Current-Voltage (I-V) curve extracted from the DC Sweep.
        
        Args:
            voltages (list or array): Array of applied voltages.
            currents (list or array): Array of calculated terminal currents.
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Plot the curve with circular markers at the simulation points
        ax.plot(voltages, currents, 'b-o', linewidth=2.5, markersize=6, label='I-V Curve')
        
        ax.set_title('Device I-V Characteristics')
        ax.set_xlabel('Applied Voltage (V)')
        
        # Current unit depends on the device dimensions (here we assume A/cm since we are in 2D)
        ax.set_ylabel('Terminal Current (A)') 
        
        # Draw zero lines (main axes) to highlight intersection points
        ax.axhline(0, color='black', linewidth=1.2)
        ax.axvline(0, color='black', linewidth=1.2)
        
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.legend()
        
        plt.tight_layout()
        plt.show()