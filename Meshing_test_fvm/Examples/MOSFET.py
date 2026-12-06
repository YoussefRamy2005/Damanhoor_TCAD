"""Double-gate NMOS device and five consecutive terminal ramps."""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from DC_Suite.DC_Sweep import DCSweep
from Examples.MOSFET_ORIGINAL import DEFAULT_OUTPUT_DIR, build_mosfet_mesh, run_mosfet, run_mosfet_sweeps
from Meshing_FVM.Device_Mesher import DeviceMesher
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from Plot.save_data import save_iv_csv, save_sweep_csv, save_sweep_states


def build_double_gate_mesh(mesh_scale=1.0):
    mesher = DeviceMesher()

    # 1. Spatial Grid (L = 10 um, Tox1 = Tox2 = 250 A = 0.025 um, Tsi = 0.05 um)
    # 1. Source region (0.0 to 1.0 um): Pulls mesh towards junction at x = 1.0
    mesher.add_x_region(start=0.0, end=1.0, h1=0.005 * mesh_scale, method='erfc', center=1.0, h_max=0.1 * mesh_scale, encroach=2.0)

    # 2. Channel Left Half (1.0 to 6.0 um): Pulls mesh towards junction at x = 1.0
    mesher.add_x_region(start=1.0, end=6.0, h1=0.005 * mesh_scale, method='erfc', center=1.0, h_max=0.1 * mesh_scale, encroach=2.0)

    # 3. Channel Right Half (6.0 to 11.0 um): Pulls mesh towards junction at x = 11.0
    mesher.add_x_region(start=6.0, end=11.0, h1=0.005 * mesh_scale, method='erfc', center=11.0, h_max=0.1 * mesh_scale, encroach=2.0)

    # 4. Drain region (11.0 to 12.0 um): Pulls mesh towards junction at x = 11.0
    mesher.add_x_region(start=11.0, end=12.0, h1=0.005 * mesh_scale, method='erfc', center=11.0, h_max=0.1 * mesh_scale, encroach=2.0)

    # --- Y-Axis Meshing ---
    # Top Oxide layer: Tox1 = 250 A = 0.025 um
    mesher.add_y_region(start=-0.025, end=0.0, h1=0.001 * mesh_scale, ratio=1.0)

    # Silicon Film Top Half: Dense at Top Oxide-Silicon interface (center=0.0)
    mesher.add_y_region(start=0.0, end=0.025, h1=0.001 * mesh_scale, method='erfc', center=0.0, h_max=0.005 * mesh_scale, encroach=2.0)

    # Silicon Film Bottom Half: Dense at Bottom Oxide-Silicon interface (center=0.05)
    mesher.add_y_region(start=0.025, end=0.05, h1=0.001 * mesh_scale, method='erfc', center=0.05, h_max=0.005 * mesh_scale, encroach=2.0)

    # Bottom Oxide layer: Tox2 = 250 A = 0.025 um
    mesher.add_y_region(start=0.05, end=0.075, h1=0.001 * mesh_scale, ratio=1.0)

    # 2. Add Material Regions
    # Top Oxide isolates Gate_Top from the 10 um channel
    mesher.add_device_region(material="SIO2", name="Oxide", x_min=1.0, x_max=11.0, y_min=-0.025, y_max=0.0, color="lightblue")
    # Thin Silicon Film (50 nm)
    mesher.add_device_region(material="SILICON", name="Silicon", x_min=0.0, x_max=12.0, y_min=0.0, y_max=0.05, color="lightcoral")
    # Bottom Oxide isolates Gate_Bot from the 10 um channel
    mesher.add_device_region(material="SIO2", name="Oxide", x_min=1.0, x_max=11.0, y_min=0.05, y_max=0.075, color="lightblue")

    # Outside the channel, the rectangular grid contains vacuum above and below the film.
    for side, x_min, x_max in (("SOURCE", 0.0, 1.0), ("DRAIN", 11.0, 12.0)):
        mesher.add_device_region(side + " TOP", "VACUUM", x_min, x_max, -0.025, 0.0)
        mesher.add_device_region(side + " BOTTOM", "VACUUM", x_min, x_max, 0.05, 0.075)

    # Body acceptors and source/drain donors are specified in cm^-3.
    # P-Type Thin Body
    mesher.add_doping_region(doping_type='P', concentration=1e16, profile='UNIFORM', x_min=0.0, x_max=12.0, y_min=0.0, y_max=0.05)

    # Source: N+ heavily doped across full film thickness
    mesher.add_doping_region(doping_type='N', concentration=1e21, profile='UNIFORM', x_min=0.0, x_max=1.0, y_min=0.0, y_max=0.05)

    # Drain: N+ heavily doped across full film thickness
    mesher.add_doping_region(doping_type='N', concentration=1e21, profile='UNIFORM', x_min=11.0, x_max=12.0, y_min=0.0, y_max=0.05)

    # 4. Add Contacts (4-Terminal Double-Gate Device)
    mesher.add_contact("Source", x_min=0.0, x_max=0.0, y_min=0.0, y_max=0.05, contact_type='OHMIC')
    mesher.add_contact("Drain", x_min=12.0, x_max=12.0, y_min=0.0, y_max=0.05, contact_type='OHMIC')
    mesher.add_contact("Gate_Top", x_min=1.0, x_max=11.0, y_min=-0.025, y_max=-0.025, contact_type='GATE')
    mesher.add_contact("Gate_Bot", x_min=1.0, x_max=11.0, y_min=0.075, y_max=0.075, contact_type='GATE')
    mesher.build_mesh()
    return mesher


def run_double_gate(*, mesh_scale=1.0, drain_voltage=0.1, gate_start=-2.0, gate_stop=4.0,
                    drain_steps=8, setup_steps=30, gate_steps=100, output_dir=DEFAULT_OUTPUT_DIR):
    mesher = build_double_gate_mesh(mesh_scale)
    config = PhysicsConfig(doping_dependent_mobility=True, field_dependent_mobility=False,
                           srh_recombination=True, con_srh_recombination=True,
                           Eg_universal_model_temperature_dependence=False, DOS_temperature_dependence=False)
    sweeper = DCSweep(mesher, PhysicsEngine(config), solving_method="NEWTON", solving_variable="QUASI_FERMI")

    # Each ramp inherits all fixed terminal biases from the last converged state.
    stages = (("DRAIN", 0, drain_voltage, drain_steps, 8),
              ("GATE_TOP", 0, gate_start, setup_steps, 4),
              ("GATE_BOT", 0, gate_start, setup_steps, 4),
              ("GATE_TOP", gate_start, gate_stop, gate_steps, 4),
              ("GATE_BOT", gate_start, gate_stop, gate_steps, 4))
    state = None
    histories = []
    for contact, start, stop, steps, cutbacks in stages:
        points = sweeper.run_sweep(contact, start, stop, steps, max_steps=201, max_cutbacks=cutbacks,
                                   initial_state=state)
        histories.append(points)
        state = points[-1]["state_data"]

    if output_dir is not None:
        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        save_sweep_csv(folder / "double_gate_drain_setup.csv", histories[0])
        save_sweep_csv(folder / "double_gate_sweep.csv", points)
        save_iv_csv(folder / "double_gate_iv.csv", points, "GATE_BOT", "DRAIN", current_units="A/um")
        save_sweep_states(folder / "double_gate_states.npz", mesher, points,
                          {"swept_contact": "GATE_BOT", "current_contact": "DRAIN", "title": "Double-gate NMOS"})
    return mesher, histories


if __name__ == "__main__":
    # Preserve the existing single-gate command line and opt into the five-ramp deck.
    if "--double-gate" not in sys.argv:
        from Meshing_FVM.main import main
        main(["mosfet", *sys.argv[1:]])
        sys.exit(0)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--double-gate", action="store_true")
    parser.add_argument("--mesh-scale", type=float, default=1.0)
    parser.add_argument("--drain-voltage", type=float, default=0.1)
    parser.add_argument("--gate-start", type=float, default=-2.0)
    parser.add_argument("--gate-stop", type=float, default=4.0)
    parser.add_argument("--drain-steps", type=int, default=8)
    parser.add_argument("--setup-steps", type=int, default=30)
    parser.add_argument("--gate-steps", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    options = vars(args)
    options.pop("double_gate")
    mesh, histories = run_double_gate(**options)
    print(f"Completed all five double-gate ramps on {len(mesh.nodes)} nodes.")
