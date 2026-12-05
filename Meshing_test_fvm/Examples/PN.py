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


def build_pn_mesh(structured=None, *, mesh_scale=1.0):
    """Build the original silicon PN benchmark on a regular or irregular mesh."""

    if not math.isfinite(mesh_scale) or mesh_scale <= 0:
        raise ValueError("Mesh scale must be finite and positive.")

    # Set the benchmark dimensions and the tags for each side of the junction.
    device_length, device_height = 2.0, 0.2  # µm
    junction = 1.0
    p_region, n_region = 10, 20

    # The material is silicon on both sides. Separate region tags keep the
    # abrupt change of doping fitted to triangle edges.
    mesher = DeviceMesher()
    mesher.add_device_region("P-SILICON", "SILICON", 0.0, junction, 0.0, device_height, p_region, "lightcoral")
    mesher.add_device_region("N-SILICON", "SILICON", junction, device_length, 0.0, device_height, n_region, "skyblue")

    # Apply one uniform doping value to each tagged half of the diode.
    mesher.add_doping_region("P", 1e16, region_id=p_region)
    mesher.add_doping_region("N", 1e16, region_id=n_region)

    # Use the coordinate grid when the optional irregular example is disabled.
    load_irregular = getattr(layered_mesh, "load_layered_example", None)

    if structured is None:
        structured = load_irregular is None

    if not structured and load_irregular is None:
        raise RuntimeError("The irregular PN example is disabled. Use structured=True or load your own tagged mesh.")

    # Use the same spacings and fitted junction for either mesh path.
    mesher.add_x_mesh(0.0, device_length, 0.02 * mesh_scale)
    mesher.add_y_mesh(0.0, device_height, 0.05 * mesh_scale)

    # Both mesh paths use the same left anode and right cathode.
    if structured:
        mesher.add_contact("ANODE", "LEFT", 0.0, device_height)
        mesher.add_contact("CATHODE", "RIGHT", 0.0, device_height)

        # Build the fitted coordinate grid after defining both contacts.
        mesher.build_mesh()

    else:
        # The perturbed mesh is a separate fixture for testing supplied connectivity.
        mesher.add_contact("ANODE")
        mesher.add_contact("CATHODE")

        # Load an irregular mesh of the same device with explicit connectivity and node IDs.
        mesher.enforce_physical_boundaries()
        load_irregular(mesher, np.asarray(mesher.x_lines), np.asarray(mesher.y_lines),
                       junction, (p_region, n_region), ("ANODE", "CATHODE"))

    return mesher


def run_biased_pn_junction(structured=None, v_stop=0.100, num_steps=4, *, mesh_scale=1.0, config=None, verbose=False):
    """Ramp the anode from equilibrium while the cathode stays grounded."""

    mesher = build_pn_mesh(structured, mesh_scale=mesh_scale)

    if config is None:
        # These values reproduce the fixed-mobility PN comparison already checked
        config = PhysicsConfig(intrinsic_concentration=1e10, electron_diffusivity=24.0, hole_diffusivity=12.0)

    # Start with equilibrium, then change the anode voltage while the cathode stays grounded.
    sweep = DCSweep(mesher, PhysicsEngine(config))
    results = sweep.run_sweep("ANODE", 0.0, v_stop, num_steps, verbose=verbose)
    return mesher, results


def run_pn_reference(v_stop=-20.0, num_steps=200, *, mesh_scale=1.0, verbose=False, impact_ionization=False):
    """Run the team's reverse-bias diode with bandgap narrowing and SRH."""

    # The device is 10 µm long and 1 µm high. Fit the abrupt junction
    # to a mesh line so its doping can be integrated on both sides.
    mesher = DeviceMesher()
    mesher.add_x_region(0.0, 5.0, 0.01 * mesh_scale)
    mesher.add_x_region(5.0, 10.0, 0.01 * mesh_scale)
    mesher.add_y_region(0.0, 1.0, 0.1 * mesh_scale)

    # Use silicon on both sides of the abrupt doping junction.
    mesher.add_device_region("SILICON", "SILICON", 0.0, 10.0, 0.0, 1.0, color="lightcoral")
    mesher.add_doping_region("P", 1e17, 0.0, 5.0, 0.0, 1.0)
    mesher.add_doping_region("N", 1e17, 5.0, 10.0, 0.0, 1.0)

    # Place an ohmic terminal at each end of the reference diode.
    mesher.add_contact("ANODE", "LEFT", 0.0, 1.0)
    mesher.add_contact("CATHODE", "RIGHT", 0.0, 1.0)
    mesher.build_mesh()

    # Use the reference mobility, SRH and bandgap-narrowing settings for reverse bias.
    config = PhysicsConfig(doping_dependent_mobility=True, con_srh_recombination=True, bgn_KLAASSEN=True,
                           linear_impact_ionization=impact_ionization)
    sweep = DCSweep(mesher, PhysicsEngine(config), solving_method="NEWTON", solving_variable="LOGARITHMIC")
    # Allow any inserted cutback points in addition to the requested voltage list.
    results = sweep.run_sweep("ANODE", 0.0, v_stop, num_steps, max_steps=2 * num_steps + 1, guess_strategy="FIRST_ORDER",
                              return_partial=True, verbose=verbose)
    return mesher, results


if __name__ == "__main__":
    from Meshing_FVM.main import main
    main(["pn", *sys.argv[1:]])
