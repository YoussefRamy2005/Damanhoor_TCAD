# import os
# import pandas as pd
# import matplotlib.pyplot as plt
# import numpy as np
# import tkinter as tk
# from tkinter import filedialog
# import mplcursors  # Library responsible for point interaction

# def select_files(title):
#     root = tk.Tk()
#     root.withdraw()
#     root.attributes('-topmost', True)
#     file_paths = filedialog.askopenfilenames(title=title, filetypes=[("Data files", "*.csv *.CSV *.log *.LOG *.dat"), ("All files", "*.*")])
#     root.destroy()
#     return root.tk.splitlist(file_paths)

# def plot_iv_comparison(file_paths):
#     if not file_paths:
#         print("No files were selected.")
#         return

#     print(f"Selected {len(file_paths)} files to plot.")
    
#     plt.figure(figsize=(10, 6))
    
#     # Store plotted lines so they can be connected to the mouse
#     plotted_lines = []

#     for file_path in file_paths:
#         filename = os.path.basename(file_path)
#         print(f"Processing: {filename}")

#         try:
#             with open(file_path, 'r') as f:
#                 first_line = f.readline()
            
#             v_data = []
#             i_data = []
            
#             if "TONYPLOT" in first_line or "d " in first_line or len(first_line.split(',')) == 1:
#                 with open(file_path, 'r') as f:
#                     for line in f:
#                         if line.startswith('d '):
#                             parts = line.split()
#                             v_data.append(float(parts[4]))  
#                             i_data.append(float(parts[6]))  
#                 v_data = np.array(v_data)
#                 i_data = np.abs(np.array(i_data))
#                 marker_style = '--' 
#             else:
#                 df = pd.read_csv(file_path)
#                 v_data = df.iloc[:, 0].values
#                 i_data = np.abs(df.iloc[:, 1].values)
#                 marker_style = '-o' 

#             # Plot the curve and store it in the line variable
#             line, = plt.plot(v_data, i_data, marker_style, label=filename, linewidth=2, markersize=4)
#             plotted_lines.append(line)
            
#         except Exception as e:
#             print(f"Error reading {filename}: {e}")

#     plt.xlabel('Drain Voltage (V)', fontsize=12, fontweight='bold')
#     plt.ylabel('Drain Current (A/um)', fontsize=12, fontweight='bold')
#     plt.title('Multi-Device I-V Curve Comparison (Click on points!)', fontsize=14)
#     plt.legend(fontsize=10)
#     plt.grid(True, linestyle='--', alpha=0.7)
#     plt.tight_layout()
    
#     # Enable mouse selection of points
#     # multiple=True allows multiple points to be selected and remain visible
#     cursor = mplcursors.cursor(plotted_lines, multiple=True)
    
#     # Configure the annotation box that appears when a point is clicked
#     @cursor.connect("add")
#     def on_add(sel):
#         # sel.artist.get_label() returns the file name
#         # sel.target[0] is the X value
#         # sel.target[1] is the Y value
#         sel.annotation.set_text(
#             f"{sel.artist.get_label()}\n"
#             f"V: {sel.target[0]:.3f} V\n"
#             f"I: {sel.target[1]:.4e} A/um"
#         )
#         sel.annotation.get_bbox_patch().set(fc="white", alpha=0.9)

#     plt.show()

# if __name__ == "__main__":
#     print("=== Multi-File TCAD IV Curve Plotter ===")
#     print("Please select the files you want to plot (Hold 'Ctrl' to select multiple files)...")
    
#     files_to_plot = select_files("Select files to compare (Hold Ctrl to select multiple)")
    
#     if files_to_plot:
#         plot_iv_comparison(files_to_plot)
#     else:
#         print("File selection cancelled.")



















import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import tkinter as tk
from tkinter import filedialog
import mplcursors  # Library responsible for point interaction



log_plot = False

def select_files(title):
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    file_paths = filedialog.askopenfilenames(title=title, filetypes=[("Data files", "*.csv *.CSV *.log *.LOG *.dat"), ("All files", "*.*")])
    root.destroy()
    return root.tk.splitlist(file_paths)

def plot_iv_comparison(file_paths):
    if not file_paths:
        print("No files were selected.")
        return

    print(f"Selected {len(file_paths)} files to plot.")
    
    plt.figure(figsize=(10, 6))
    
    # Store plotted lines so they can be connected to the mouse
    plotted_lines = []

    for file_path in file_paths:
        filename = os.path.basename(file_path)
        print(f"Processing: {filename}")

        try:
            with open(file_path, 'r') as f:
                first_line = f.readline()
            
            if "TONYPLOT" in first_line or "d " in first_line or len(first_line.split(',')) == 1:
                v_data = []
                i_data = []
                with open(file_path, 'r') as f:
                    for line in f:
                        if line.startswith('d '):
                            parts = line.split()
                            v_data.append(float(parts[4]))  
                            i_data.append(float(parts[6]))  
                v_data = np.array(v_data)
                i_data = np.log10(np.abs(np.array(i_data))) if log_plot else np.abs(np.array(i_data))

                line, = plt.plot(v_data, i_data, '--', label=filename, linewidth=2, markersize=4)
                plotted_lines.append(line)
            else:
                df = pd.read_csv(file_path)

                if df.shape[1] >= 3:
                    # Multi-curve CSV: col 0 = sweep parameter (e.g., Gate Voltage), col 1 = V, col 2 = I
                    param_col = df.columns[0]
                    for param_val, group in df.groupby(param_col):
                        v_data = group.iloc[:, 1].values
                        i_data = np.log10(np.abs(group.iloc[:, 2].values)) if log_plot else np.abs(group.iloc[:, 2].values)
                        val_str = f"{param_val:.2f}" if isinstance(param_val, (int, float, np.number)) else str(param_val)
                        label = f"{filename} ({param_col}={val_str})"

                        line, = plt.plot(v_data, i_data, '-o', label=label, linewidth=2, markersize=4)
                        plotted_lines.append(line)
                else:
                    # Standard 2-column CSV: col 0 = V, col 1 = I
                    v_data = df.iloc[:, 0].values
                    i_data = np.log10(np.abs(df.iloc[:, 1].values)) if log_plot else np.abs(df.iloc[:, 1].values)

                    line, = plt.plot(v_data, i_data, '-o', label=filename, linewidth=2, markersize=4)
                    plotted_lines.append(line)
            
        except Exception as e:
            print(f"Error reading {filename}: {e}")

    plt.xlabel('Drain Voltage (V)', fontsize=12, fontweight='bold')
    plt.ylabel('Drain Current (A/um)', fontsize=12, fontweight='bold')
    plt.title('Multi-Device I-V Curve Comparison (Click on points!)', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    # Enable mouse selection of points
    cursor = mplcursors.cursor(plotted_lines, multiple=True)
    
    @cursor.connect("add")
    def on_add(sel):
        sel.annotation.set_text(
            f"{sel.artist.get_label()}\n"
            f"V: {sel.target[0]:.3f} V\n"
            f"I: {sel.target[1]:.4e} A/um"
        )
        sel.annotation.get_bbox_patch().set(fc="white", alpha=0.9)

    plt.show()

if __name__ == "__main__":
    print("=== Multi-File TCAD IV Curve Plotter ===")
    print("Please select the files you want to plot (Hold 'Ctrl' to select multiple files)...")
    
    files_to_plot = select_files("Select files to compare (Hold Ctrl to select multiple)")
    
    if files_to_plot:
        plot_iv_comparison(files_to_plot)
    else:
        print("File selection cancelled.")