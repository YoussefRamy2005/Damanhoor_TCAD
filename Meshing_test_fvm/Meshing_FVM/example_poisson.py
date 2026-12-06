# """First FVM example: a 1 um rectangle between 0 V and 1 V boundaries.

# Run from this directory:
#     python example_poisson.py
#     python example_poisson.py --plot
# The top and bottom boundaries are insulating; the exact solution is phi=x/L.
# """

# import argparse
# from pathlib import Path
# import sys

# import numpy as np

# if __package__ in (None, ""):
#     sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# from Meshing_FVM.Device_Mesher import DeviceMesher
# from Meshing_FVM.Poisson_Solver import PoissonSolver


# def build_rectangle(spacing_um=0.05, layered=False):
#     """Use our existing mesher, including its triangular CV geometry."""

#     # Build the rectangular benchmark with the same mesh pipeline as the DD solver.
#     mesher = DeviceMesher()
#     mesher.add_x_mesh(0.0, 1.0, spacing_um)
#     mesher.add_y_mesh(0.0, 0.5, spacing_um)

#     # Optionally split the rectangle into two materials so the mesh includes a fitted interface.
#     if layered:
#         mesher.add_device_region("LEFT", "SILICON", 0.0, 0.5, 0.0, 0.5)
#         mesher.add_device_region("RIGHT", "OXIDE", 0.5, 1.0, 0.0, 0.5)
#     else:
#         mesher.add_device_region("BODY", "SILICON", 0.0, 1.0, 0.0, 0.5)

#     # Build the triangles and their control volumes after defining the region boundaries.
#     mesher.build_mesh()
#     return mesher


# def end_potentials(mesher, left_v=0.0, right_v=1.0):
#     """Explicit electrostatic boundary nodes for this rectangular example."""

#     # Set the left and right potentials explicitly. The remaining exterior sides have zero normal
#     # flux.
#     values = {}

#     for node in mesher.nodes:
#         if np.isclose(node["x"], 0.0, rtol=0.0, atol=1e-12):
#             values[node["id"]] = left_v
#         elif np.isclose(node["x"], 1.0, rtol=0.0, atol=1e-12):
#             values[node["id"]] = right_v

#     return values


# def main():
#     parser = argparse.ArgumentParser(description=__doc__)
#     parser.add_argument("--plot", action="store_true", help="Show the potential and a cutline")
#     parser.add_argument("--save", help="Save the figure to this path")
#     args = parser.parse_args()

#     # Run the zero-charge rectangle so its numerical potential can be checked against phi = x/L.
#     mesher = build_rectangle()
#     solver = PoissonSolver(mesher)
#     result = solver.solve(end_potentials(mesher))

#     # Compare the nodal result with the analytic linear profile.
#     xy_um = solver.coordinates_cm / 1e-4
#     exact = xy_um[:, 0] / 1.0
#     maximum_error = np.max(np.abs(result.potential_v - exact))
#     print(f"Nodes: {len(mesher.nodes)}; triangles: {len(mesher.elements)}")
#     print(f"Maximum potential error: {maximum_error:.3e} V")
#     print(f"Relative free-node residual: {result.relative_residual:.3e}")
#     print("Boundary potentials: left=0 V, right=1 V; top/bottom=zero flux")

#     # Check both the analytic potential and the residual of the assembled equations.
#     if maximum_error > 1e-10 or result.relative_residual > 1e-12:
#         raise RuntimeError("The Laplace benchmark did not meet its tolerances.")

#     if args.plot or args.save:
#         import matplotlib.pyplot as plt
#         from matplotlib.tri import Triangulation

#         # Draw the potential on the actual triangles before taking a horizontal cut.
#         triangles = [element["nodes"] for element in mesher.elements]
#         triangulation = Triangulation(xy_um[:, 0], xy_um[:, 1], triangles)
#         fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
#         image = axes[0].tripcolor(triangulation, result.potential_v, shading="gouraud")
#         axes[0].triplot(triangulation, color="black", linewidth=0.2, alpha=0.3)
#         axes[0].set(xlabel="x (um)", ylabel="y (um)", title="FVM potential (V)", aspect="equal")
#         fig.colorbar(image, ax=axes[0], label="Potential (V)")

#         # Select the centerline nodes and plot them against the analytic profile.
#         cutline = np.flatnonzero(np.isclose(xy_um[:, 1], 0.25))
#         axes[1].plot(xy_um[cutline, 0], exact[cutline], label="Exact: x/L")
#         axes[1].plot(xy_um[cutline, 0], result.potential_v[cutline], "o", ms=4, label="FVM")
#         axes[1].set(xlabel="x (um)", ylabel="Potential (V)", title="Cutline at y = 0.25 um")
#         axes[1].legend()

#         # Save or show the completed figure according to the command-line options.
#         if args.save:
#             fig.savefig(args.save, dpi=160)

#         if args.plot:
#             plt.show()

#         plt.close(fig)


# if __name__ == "__main__":
#     main()
