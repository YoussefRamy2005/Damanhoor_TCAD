"""Shared device builders, sweep helpers, and result-saving utilities for Regression_Testing."""

import math
import os
import sys

REGRESSION_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(REGRESSION_DIR)
RESULTS_DIR = os.path.join(REGRESSION_DIR, "Results")

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from Mesh.Interface_handling import InterfaceHandler
from Mesh.Property_Assigner import PropertyAssigner
from Mesh.mesher import DeviceMesher
from Physics import constants
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from solver.Post_Processor import PostProcessor
from solver.tcad_adapter import TCADDataAdapter


def get_results_dir():
    """Return the active output directory (supports REGRESSION_RESULTS_DIR override)."""
    return os.environ.get("REGRESSION_RESULTS_DIR") or RESULTS_DIR


def get_result_path(case_name):
    """Return csv_path inside the active results directory and ensure it exists."""
    out_dir = get_results_dir()
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, f"{case_name}.csv")


def create_dr_wael_physics_config():
    """Return the exact PhysicsConfig used by Examples/MOSFET_DrWael.py."""
    return PhysicsConfig(
        doping_dependent_mobility=True,
        field_dependent_mobility=True,
        srh_recombination=True,
        con_srh_recombination=True,
        auger_recombination=False,
        direct_recombination=False,
        surface_recombination=False,
        Eg_universal_model_temperature_dependence=True,
        Eg_Passler_model_temperature_dependence=False,
        DOS_temperature_dependence=True,
        bgn_KLAASSEN=False,
        bgn_SLOOTBOOM=False,
    )


SILVACO_L_MID_SPAC = {0.2: 0.02, 0.7: 0.05, 2.0: 0.1}


def _add_silvaco_segment(add_region_fn, start, end, h_start, h_end):
    """Add a geometric-ratio grid segment matching Silvaco ATLAS loc/spac interpolation."""
    width = float(end) - float(start)
    if abs(float(h_start) - float(h_end)) < 1e-12:
        add_region_fn(start=start, end=end, h1=h_start, ratio=1.0)
    else:
        ratio = (width - float(h_start)) / (width - float(h_end))
        add_region_fn(start=start, end=end, h1=h_start, ratio=ratio)


def build_dr_wael_mosfet(
    channel_length=10.0,
    temperature=300.0,
    physics_config=None,
    mesh_mode='erfc',
):
    """
    Build the MOSFET_DrWael structure, mesh, and solver adapter.

    Geometry and doping match Examples/MOSFET_DrWael.py (Tox = 250 A = 0.025 um,
    Tsi = 1.5 um, Na = 1e16 cm^-3, Nd = 1e22 cm^-3, ohmic S/D/G/B contacts),
    parameterized by channel_length (um), temperature (K), and mesh_mode ('erfc' or 'silvaco').
    """
    constants.SimState.update_temperature(float(temperature))
    config = physics_config if physics_config is not None else create_dr_wael_physics_config()
    physics_engine = PhysicsEngine(config)
    mesher = DeviceMesher()

    L = float(channel_length)
    x_src_end = 1.0
    x_mid = x_src_end + 0.5 * L
    x_drn_start = x_src_end + L
    x_total = x_drn_start + 1.0

    # 1. Spatial Grid (X: Source, Channel Left, Channel Right, Drain; Y: Oxide, Silicon)
    if mesh_mode == 'silvaco':
        mid_spac = SILVACO_L_MID_SPAC.get(round(L, 6), min(0.1, round(0.1 * L, 4)))
        _add_silvaco_segment(mesher.add_x_region, 0.0, x_src_end, 0.1, 0.005)
        _add_silvaco_segment(mesher.add_x_region, x_src_end, x_mid, 0.005, mid_spac)
        _add_silvaco_segment(mesher.add_x_region, x_mid, x_drn_start, mid_spac, 0.005)
        _add_silvaco_segment(mesher.add_x_region, x_drn_start, x_total, 0.005, 0.1)

        _add_silvaco_segment(mesher.add_y_region, -0.025, 0.0, 0.001, 0.001)
        _add_silvaco_segment(mesher.add_y_region, 0.0, 1.5, 0.001, 0.2)
    elif mesh_mode == 'erfc':
        mesher.add_x_region(start=0.0, end=x_src_end, h1=0.005, method='erfc', center=x_src_end, h_max=0.1, encroach=2.0)
        mesher.add_x_region(start=x_src_end, end=x_mid, h1=0.005, method='erfc', center=x_src_end, h_max=0.1, encroach=2.0)
        mesher.add_x_region(start=x_mid, end=x_drn_start, h1=0.005, method='erfc', center=x_drn_start, h_max=0.1, encroach=2.0)
        mesher.add_x_region(start=x_drn_start, end=x_total, h1=0.005, method='erfc', center=x_drn_start, h_max=0.1, encroach=2.0)

        # Y-Axis: Tox = 250 A = 0.025 um, Silicon substrate = 1.5 um
        mesher.add_y_region(start=-0.025, end=0.0, h1=0.001, ratio=1.0)
        mesher.add_y_region(start=0.0, end=1.5, h1=0.001, method='erfc', center=0.0, h_max=0.2, encroach=3.0)
    else:
        raise ValueError(f"Unsupported mesh_mode '{mesh_mode}'. Expected 'erfc' or 'silvaco'.")

    # 2. Material Regions
    mesher.add_device_region(name="Oxide", x_min=x_src_end, x_max=x_drn_start, y_min=-0.025, y_max=0.0, color="lightblue")
    mesher.add_device_region(name="Silicon", x_min=0.0, x_max=x_total, y_min=0.0, y_max=1.5, color="lightcoral")

    # 3. Doping Profiles (N-Channel: Na = 1e16, Nd = 1e22)
    mesher.add_doping_region(doping_type='P', conc=1e16, profile='UNIFORM', x_min=0.0, x_max=x_total, y_min=0.0, y_max=1.5)
    mesher.add_doping_region(doping_type='N', conc=1e22, profile='UNIFORM', x_min=0.0, x_max=x_src_end, y_min=0.0, y_max=0.2)
    mesher.add_doping_region(doping_type='N', conc=1e22, profile='UNIFORM', x_min=x_drn_start, x_max=x_total, y_min=0.0, y_max=0.2)

    # 4. Contacts (4-Terminal Device)
    mesher.add_contact("Source", x_min=0.0, x_max=x_src_end, y_min=0.0, y_max=0.0, type='ohmic')
    mesher.add_contact("Drain", x_min=x_drn_start, x_max=x_total, y_min=0.0, y_max=0.0, type='ohmic')
    mesher.add_contact("Gate", x_min=x_src_end, x_max=x_drn_start, y_min=-0.025, y_max=-0.025, type='ohmic')
    mesher.add_contact("Bulk", x_min=0.0, x_max=x_total, y_min=1.5, y_max=1.5, type='ohmic')

    # 5. Generate Mesh & Assign FVM Properties
    mesher.generate_nodes()
    mesher.generate_elements()
    mesher.generate_edges()

    assigner = PropertyAssigner(mesh=mesher, physics_engine=physics_engine)
    assigner.assign_properties()

    print("--- Processing Interfaces & Effective Properties ---")
    interface_handler = InterfaceHandler(mesh=mesher)
    interface_handler.process_interfaces()

    adapter = TCADDataAdapter(mesher_obj=mesher)
    return mesher, physics_engine, adapter


def require_converged(sweep_results, label, expected_stop=None, tol=1e-4):
    """Ensure a DC sweep converged and reached expected_stop (if specified)."""
    if not sweep_results:
        raise RuntimeError(f"Sweep '{label}' failed to converge at any bias point.")
    if expected_stop is not None:
        last_v = float(sweep_results[-1]['voltage'])
        if abs(last_v - float(expected_stop)) > tol:
            raise RuntimeError(
                f"Sweep '{label}' stopped early at {last_v:.4f} V (expected {expected_stop:.4f} V)."
            )
    return sweep_results


def ramp_contact_states(
    sweeper,
    contact_name,
    target_voltages,
    num_steps=10,
    max_step_v=0.05,
    max_steps=201,
    cutback_ratio=2,
    max_cutback=8,
    guess_strategy='ZERO_ORDER',
    solving_variable='quasi_fermi',
    initial_state=None,
):
    """
    Sequentially ramp a contact through target_voltages from 0 V and return the
    converged DeviceState at each target voltage.
    """
    states = []
    v_last = 0.0
    ext_guess = initial_state

    for target_v in target_voltages:
        target_v = float(target_v)
        dv = abs(target_v - v_last)
        if dv < 1e-12 and ext_guess is not None:
            states.append(ext_guess)
            continue

        segment_steps = max(int(num_steps), int(math.ceil(dv / max_step_v))) if max_step_v else int(num_steps)
        segment_steps = max(1, segment_steps)

        sweep = require_converged(
            sweeper.run_sweep(
                contact_name=contact_name,
                v_start=v_last,
                v_stop=target_v,
                num_steps=segment_steps,
                max_steps=max_steps,
                cutback_config=True,
                cutback_ratio=cutback_ratio,
                max_cutback=max_cutback,
                guess_strategy=guess_strategy,
                solving_variable=solving_variable,
                ext_initial_guess=ext_guess,
            ),
            f"{contact_name} ramp {v_last} -> {target_v}",
            expected_stop=target_v,
        )
        ext_guess = sweep[-1]['state_data']
        states.append(ext_guess)
        v_last = target_v

    return states


def run_dr_wael_gate_sweep(
    sweeper,
    drain_voltage,
    gate_start=-2.0,
    gate_stop=4.0,
    pre_steps=30,
    sweep_steps=50,
    drain_guess=None,
    max_steps=201,
    max_cutback=6,
):
    """
    Fix Drain at drain_voltage, ramp Gate from 0 V to gate_start if needed,
    and sweep Gate from gate_start to gate_stop.
    """
    sweeper.adapter.contacts['DRAIN']['voltage'] = float(drain_voltage)
    sweeper.adapter.contacts['GATE']['voltage'] = 0.0

    start_guess = drain_guess
    if abs(gate_start) > 1e-12:
        gate_neg = require_converged(
            sweeper.run_sweep(
                contact_name="gate",
                v_start=0.0,
                v_stop=float(gate_start),
                num_steps=pre_steps,
                max_steps=max_steps,
                cutback_config=True,
                cutback_ratio=2,
                max_cutback=max_cutback,
                guess_strategy='ZERO_ORDER',
                solving_variable='quasi_fermi',
                ext_initial_guess=drain_guess,
            ),
            f"gate pre-ramp 0 -> {gate_start} at VD={drain_voltage}",
            expected_stop=gate_start,
        )
        start_guess = gate_neg[-1]['state_data']

    return require_converged(
        sweeper.run_sweep(
            contact_name="gate",
            v_start=float(gate_start),
            v_stop=float(gate_stop),
            num_steps=sweep_steps,
            max_steps=max_steps,
            cutback_config=True,
            cutback_ratio=2,
            max_cutback=max_cutback,
            guess_strategy='ZERO_ORDER',
            solving_variable='quasi_fermi',
            ext_initial_guess=start_guess,
        ),
        f"gate sweep {gate_start} -> {gate_stop} at VD={drain_voltage}",
        expected_stop=gate_stop,
    )


def save_test_outputs(case_name, iv_dataframe, mesher=None, sweep_results=None, voltages=None, currents=None):
    """Save CSV results into the active results directory (no .dat files saved)."""
    if sweep_results is not None:
        require_converged(sweep_results, case_name)
        PostProcessor().calculate_currents(sweep_results[-1]['state_data'])

    csv_path = get_result_path(case_name)
    iv_dataframe.to_csv(csv_path, index=False)
    print(f"[SUCCESS] CSV saved to '{csv_path}' ({len(iv_dataframe)} rows)")
    return csv_path
