from pathlib import Path
import sys

# Allow the thin-oxide reference deck to be launched directly.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Examples.MOSFET import DEFAULT_OUTPUT_DIR, build_mosfet_mesh, run_mosfet_sweeps
from Physics.models_config import PhysicsConfig


# The command-line example uses these voltages and step counts unless you pass overrides.
def run_mosfet_output(gate_voltage=2.5, drain_voltage=2.0, gate_steps=10, drain_steps=20, *,
                      mesh_scale=1.0, verbose=False, channel_length=3.0, bulk_voltage=0.0,
                      output_dir=DEFAULT_OUTPUT_DIR, impact_ionization=False):
    """Run the thin-oxide MOSFET and sweep the drain with the channel on."""

    # This reference deck has a 10 nm oxide and more heavily doped body.
    mesher = build_mosfet_mesh(mesh_scale, channel_length=channel_length, oxide_thickness=0.01, body_doping=1e17,
                               x_min_spacing=0.01, oxide_spacing=0.002, y_min_spacing=0.005, y_max_spacing=0.15)

    mesher.set_contact_voltage("BULK", bulk_voltage)

    # Use doping-dependent mobility and impurity-dependent SRH lifetimes for this reference.
    config = PhysicsConfig(doping_dependent_mobility=True, con_srh_recombination=True,
                           linear_impact_ionization=impact_ionization)

    # Bring the gate into inversion first, then vary the drain with the gate held fixed.
    return run_mosfet_sweeps(mesher, config, "GUMMEL_NEWTON", ("GATE", gate_voltage, gate_steps),
                             ("DRAIN", drain_voltage, drain_steps), verbose=verbose, output_dir=output_dir)


if __name__ == "__main__":
    from Meshing_FVM.main import main
    main(["mosfet-output", *sys.argv[1:]])
