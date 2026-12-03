import math
from pathlib import Path
import sys

import numpy as np

# Allow this deck to be run directly from the Examples folder.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from DC_Suite.DC_Sweep import DCSweep
from Examples import layered_mesh
from Meshing_FVM.Device_Mesher import DeviceMesher
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine


def build_moscap_mesh(structured=None, *, mesh_scale=1.0):
    """Place a voltage-only gate on the oxide and an ohmic contact on silicon."""

    if not math.isfinite(mesh_scale) or mesh_scale <= 0:
        raise ValueError("Mesh scale must be finite and positive.")

    # Set the oxide thickness and assign separate tags to the two materials.
    device_length, device_height = 0.4, 0.2  # µm
    oxide_thickness = 0.04
    oxide_region, silicon_region = 10, 20

    # Doping belongs only to the P-type semiconductor. The oxide contributes
    # to the electrostatic flux without introducing carrier unknowns.
    mesher = DeviceMesher()
    mesher.add_device_region("GATE-OXIDE", "SIO2", 0.0, oxide_thickness, 0.0, device_height, oxide_region, "lightgray")
    mesher.add_device_region("P-BODY", "SILICON", oxide_thickness, device_length, 0.0, device_height,
                             silicon_region, "lightcoral")
    mesher.add_doping_region("P", 1e16, region_id=silicon_region)

    # Use the coordinate grid when the optional irregular example is disabled.
    load_irregular = getattr(layered_mesh, "load_layered_example", None)

    if structured is None:
        structured = load_irregular is None

    if not structured and load_irregular is None:
        raise RuntimeError("The irregular MOS capacitor example is disabled. Use structured=True or load your own tagged mesh.")

    # Choose a coordinate grid or load tagged triangles for the same capacitor geometry.
    if structured:
        mesher.add_contact("GATE", "LEFT", 0.0, device_height, "GATE")
        mesher.add_contact("BULK", "RIGHT", 0.0, device_height)

        # Use fine oxide spacing and concentrate the silicon grid lines near the interface.
        mesher.add_x_region(0.0, oxide_thickness, 0.01 * mesh_scale)
        mesher.add_x_region(oxide_thickness, device_length, 0.01 * mesh_scale, method="erfc",
                            center=oxide_thickness, h_max=0.018 * mesh_scale, encroach=5.0)
        mesher.add_y_mesh(0.0, device_height, 0.04 * mesh_scale)
        mesher.build_mesh()

    else:
        mesher.add_contact("GATE", contact_type="GATE")
        mesher.add_contact("BULK")

        # Fit the irregular mesh to the oxide interface, with the gate and bulk on opposite sides.
        oxide_steps = math.ceil(4 / mesh_scale)
        silicon_steps = math.ceil(36 / mesh_scale)
        y_steps = math.ceil(5 / mesh_scale)
        x_lines = np.concatenate((np.linspace(0.0, oxide_thickness, oxide_steps + 1),
                                  np.linspace(oxide_thickness, device_length, silicon_steps + 1)[1:]))
        load_irregular(mesher, x_lines, np.linspace(0, device_height, y_steps + 1), oxide_thickness,
                       (oxide_region, silicon_region), ("GATE", "BULK"))

    return mesher


def run_moscap(structured=None, v_stop=0.100, num_steps=4, *, mesh_scale=1.0, verbose=False):
    """Sweep the gate and collect its electrostatic charge at each bias."""

    mesher = build_moscap_mesh(structured, mesh_scale=mesh_scale)

    # Select the silicon models used by the small capacitor benchmark.
    config = PhysicsConfig(doping_dependent_mobility=True, field_dependent_mobility=True,
                           con_srh_recombination=True, direct_recombination=True)

    # Sweep gate voltage while the silicon bulk terminal stays grounded.
    sweep = DCSweep(mesher, PhysicsEngine(config))
    results = sweep.run_sweep("GATE", 0.0, v_stop, num_steps, verbose=verbose)
    return mesher, results


def run_moscap_reference(v_stop=3.0, num_steps=30, *, mesh_scale=1.0, verbose=False):
    """Run the team's side-by-side oxide and silicon MOS capacitor."""

    # Refine the 100 nm oxide interface on both sides of the material boundary.
    mesher = DeviceMesher()
    mesher.add_x_region(0.0, 1.0, 0.005 * mesh_scale, method="erfc",
                        center=0.1, h_max=0.01 * mesh_scale, encroach=5.0)
    mesher.add_y_region(0.0, 1.0, 0.1 * mesh_scale)

    # Place the 100 nm oxide next to the P-type silicon body.
    mesher.add_device_region("OXIDE", "SIO2", 0.0, 0.1, 0.0, 1.0, color="lightblue")
    mesher.add_device_region("SILICON", "SILICON", 0.1, 1.0, 0.0, 1.0, color="lightcoral")
    mesher.add_doping_region("P", 1e16, 0.1, 1.0, 0.0, 1.0)

    # Set the oxide gate voltage and connect the far end of the silicon to its carrier reservoir.
    mesher.add_contact("GATE", "LEFT", 0.0, 1.0, "GATE")
    mesher.add_contact("BASE", "RIGHT", 0.0, 1.0)
    mesher.build_mesh()

    # An oxide gate prescribes voltage only. The silicon base is the carrier reservoir.
    config = PhysicsConfig(doping_dependent_mobility=True, con_srh_recombination=True, bgn_KLAASSEN=True)
    sweep = DCSweep(mesher, PhysicsEngine(config), solving_method="GUMMEL")
    results = sweep.run_sweep("GATE", 0.0, v_stop, num_steps, max_steps=100, verbose=verbose)
    return mesher, results


if __name__ == "__main__":
    from Meshing_FVM.main import main
    main(["moscap", *sys.argv[1:]])
