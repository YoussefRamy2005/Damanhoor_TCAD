from pathlib import Path
import sys

# Allow this transistor deck to be run directly from the Examples folder.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from DC_Suite.DC_Sweep import DCSweep
from Meshing_FVM.Device_Mesher import DeviceMesher
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine


def run_npn(v_stop=3.0, num_steps=30, *, mesh_scale=1.0, verbose=False):
    """Sweep the collector of the team's open-base NPN structure."""

    # Fit the mesh to both abrupt junctions. The lightly doped base is 0.5 µm wide.
    mesher = DeviceMesher()

    for start, end in ((0.0, 2.0), (2.0, 2.5), (2.5, 10.0)):
        mesher.add_x_region(start, end, 0.01 * mesh_scale)

    mesher.add_y_region(0.0, 1.0, 0.1 * mesh_scale)

    # Define the emitter, base and collector by their doping within one silicon material.
    mesher.add_device_region("SILICON", "SILICON", 0.0, 10.0, 0.0, 1.0, color="lightcoral")
    mesher.add_doping_region("N", 1e19, 0.0, 2.0, 0.0, 1.0)
    mesher.add_doping_region("P", 1e15, 2.0, 2.5, 0.0, 1.0)
    mesher.add_doping_region("N", 1e15, 2.5, 10.0, 0.0, 1.0)

    # Only the emitter and collector are contacted. The base remains floating.
    mesher.add_contact("EMITTER", "LEFT", 0.0, 1.0)
    mesher.add_contact("COLLECTOR", "RIGHT", 0.0, 1.0)
    mesher.build_mesh()

    # Enable the reference silicon mobility, SRH and bandgap-narrowing models.
    config = PhysicsConfig(doping_dependent_mobility=True, con_srh_recombination=True, bgn_KLAASSEN=True)
    sweep = DCSweep(mesher, PhysicsEngine(config), solving_method="GUMMEL_NEWTON", solving_variable="LOGARITHMIC")

    # Hold the emitter at ground and take the collector through the requested biases.
    results = sweep.run_sweep("COLLECTOR", 0.0, v_stop, num_steps, max_steps=201, verbose=verbose)
    return mesher, results


if __name__ == "__main__":
    from Meshing_FVM.main import main
    main(["npn", *sys.argv[1:]])
