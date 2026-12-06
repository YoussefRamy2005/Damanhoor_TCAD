import math
from dataclasses import replace
from pathlib import Path
import sys

# Allow this device deck to use the shared command-line launcher.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from DC_Suite.DC_Sweep import DCSweep
from Meshing_FVM.Device_Mesher import DeviceMesher
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from Plot.save_data import save_iv_csv, save_sweep_csv


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "output"


def build_mosfet_mesh(mesh_scale=1.0, *, oxide_thickness=0.05, body_doping=1e15,
                      channel_length=3.0, implant_concentration=1e19,
                      x_min_spacing=0.005, oxide_spacing=0.001, y_min_spacing=0.001, y_max_spacing=0.2):
    """Build the team's four-terminal NMOS on the graded triangular grid."""

    if not math.isfinite(mesh_scale) or mesh_scale <= 0:
        raise ValueError("Mesh scale must be finite and positive.")

    # Device dimensions in µm. Positive y points down into the substrate.
    if not math.isfinite(channel_length) or channel_length <= 0:
        raise ValueError("The channel length must be finite and positive.")

    width = 2.0 + channel_length
    body_depth = 1.5
    oxide_surface = -oxide_thickness
    source_end, drain_start = 1.0, 1.0 + channel_length
    junction_depth = 0.2

    mesher = DeviceMesher()

    # =========================================================
    # 1. Spatial grid
    # =========================================================

    # Grade both sides of the source and drain junctions. The finest X spacing
    # is at x = 1 and x = 4, where the implanted regions meet the channel.
    x_min_step, x_max_step = x_min_spacing * mesh_scale, 0.1 * mesh_scale
    channel_middle = 0.5 * (source_end + drain_start)

    mesher.add_x_region(0.0, source_end, x_min_step, method="erfc",
                        center=source_end, h_max=x_max_step, encroach=2.0)
    mesher.add_x_region(source_end, channel_middle, x_min_step, method="erfc",
                        center=source_end, h_max=x_max_step, encroach=2.0)

    # Grade the remaining channel and drain intervals toward the drain junction.
    mesher.add_x_region(channel_middle, drain_start, x_min_step, method="erfc",
                        center=drain_start, h_max=x_max_step, encroach=2.0)
    mesher.add_x_region(drain_start, width, x_min_step, method="erfc",
                        center=drain_start, h_max=x_max_step, encroach=2.0)

    # A fine oxide grid resolves the dielectric. The silicon starts fine at
    # the channel surface and opens up toward the bulk terminal.
    y_min_step, y_max_step = y_min_spacing * mesh_scale, y_max_spacing * mesh_scale
    mesher.add_y_region(oxide_surface, 0.0, oxide_spacing * mesh_scale)
    mesher.add_y_region(0.0, body_depth, y_min_step, method="erfc",
                        center=0.0, h_max=y_max_step, encroach=3.0)

    # =========================================================
    # 2. Material regions and implants
    # =========================================================

    # Put the gate oxide above the channel and the silicon body below y = 0.
    mesher.add_device_region("GATE OXIDE", "SIO2", source_end, drain_start, oxide_surface, 0.0, color="lightblue")
    mesher.add_device_region("SILICON", "SILICON", 0.0, width, 0.0, body_depth, color="lightcoral")

    # The reference mesher fills the space above source and drain with vacuum.
    # Declare those regions explicitly so their permittivity enters Poisson.
    mesher.add_device_region("SOURCE VACUUM", "VACUUM", 0.0, source_end, oxide_surface, 0.0, color="whitesmoke")
    mesher.add_device_region("DRAIN VACUUM", "VACUUM", drain_start, width, oxide_surface, 0.0, color="whitesmoke")

    # The two uniform donor implants add to the P-type background.
    mesher.add_doping_region("P", body_doping, 0.0, width, 0.0, body_depth)
    mesher.add_doping_region("N", implant_concentration, 0.0, source_end, 0.0, junction_depth)
    mesher.add_doping_region("N", implant_concentration, drain_start, width, 0.0, junction_depth)

    # =========================================================
    # 3. Contact edges and mesh construction
    # =========================================================

    # Source and drain lie on silicon/vacuum edges. The gate applies potential
    # to the oxide only, so it has no carrier boundary conditions.
    mesher.add_contact("SOURCE", x_min=0.0, x_max=source_end, y_min=0.0, y_max=0.0)
    mesher.add_contact("DRAIN", x_min=drain_start, x_max=width, y_min=0.0, y_max=0.0)
    mesher.add_contact("GATE", contact_type="GATE", x_min=source_end, x_max=drain_start,
                       y_min=oxide_surface, y_max=oxide_surface)
    mesher.add_contact("BULK", x_min=0.0, x_max=width, y_min=body_depth, y_max=body_depth)

    # Generate and classify the triangles after defining the materials and electrodes.
    mesher.build_mesh()
    return mesher


# The command-line example uses these voltages and step counts unless you pass overrides.
def run_mosfet(drain_voltage=4, gate_voltage=2.0, drain_steps=4, gate_steps=40, *,
               mesh_scale=1.0, solving_method="NEWTON", config=None, verbose=False,
               channel_length=3.0, bulk_voltage=0.0, output_dir=DEFAULT_OUTPUT_DIR, impact_ionization=False):
    """Bias the drain first, then obtain I_DV_G while holding that drain bias."""

    # Use the same active silicon models as the team's MOSFET example.
    if config is None:
        config = PhysicsConfig(doping_dependent_mobility=True, field_dependent_mobility=False,
                               srh_recombination=True, con_srh_recombination=True,
                               Eg_universal_model_temperature_dependence=False, DOS_temperature_dependence=False)

    if impact_ionization:
        config = replace(config, linear_impact_ionization=True)

    # Use the same mesh for both stages of the bias sequence.
    mesher = build_mosfet_mesh(mesh_scale, channel_length=channel_length)
    mesher.set_contact_voltage("BULK", bulk_voltage)
    return run_mosfet_sweeps(mesher, config, solving_method, ("DRAIN", drain_voltage, drain_steps),
                             ("GATE", gate_voltage, gate_steps), setup_cutbacks=8, verbose=verbose, output_dir=output_dir)


def run_mosfet_sweeps(mesher, config, solving_method, setup, measurement, *, setup_cutbacks=4,
                      return_partial=False, verbose=False,
                      output_dir=DEFAULT_OUTPUT_DIR):
    """Ramp the first terminal, then hold it fixed for the second sweep."""

    # Reuse one sweep driver so the second ramp can start from the first ramp's solution.
    sweeper = DCSweep(mesher, PhysicsEngine(config), solving_method=solving_method, solving_variable="QUASI_FERMI")
    setup_contact, setup_voltage, setup_steps = setup
    sweep_contact, sweep_voltage, sweep_steps = measurement

    # Stage 1. Bring one terminal to its fixed bias from thermal equilibrium.
    setup_points = sweeper.run_sweep(setup_contact, 0.0, setup_voltage, setup_steps, max_cutbacks=setup_cutbacks,
                                   return_partial=return_partial, verbose=verbose)

    # A partial setup ramp cannot establish the requested fixed bias for the measurement.
    if sweeper.failed_target is not None:
        return mesher, setup_points, []

    # Stage 2. Start from that exact state and leave the setup terminal fixed.
    final_setup = setup_points[-1]["state_data"]
    points = sweeper.run_sweep(sweep_contact, 0.0, sweep_voltage, sweep_steps, initial_state=final_setup,
                               return_partial=return_partial, verbose=verbose)

    # Save CSV outputs for both the setup ramp and the measurement sweep.
    if output_dir is not None:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        if setup_points:
            save_sweep_csv(output_path / f"mosfet_{setup_contact.lower()}_setup.csv", setup_points)
        if points:
            save_sweep_csv(output_path / "mosfet_sweep.csv", points)
            save_iv_csv(output_path / "mosfet_iv.csv", points, sweep_contact, "DRAIN", current_units="A/um")

    # Return the two histories separately for plotting and export.
    return mesher, setup_points, points


if __name__ == "__main__":
    from Meshing_FVM.main import main
    main(["mosfet", *sys.argv[1:]])