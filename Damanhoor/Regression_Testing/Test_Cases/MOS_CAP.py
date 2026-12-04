import os
import sys
import pandas as pd

REGRESSION_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REGRESSION_DIR not in sys.path:
    sys.path.insert(0, REGRESSION_DIR)

from benchmark_utils import BASE_DIR, require_converged, save_test_outputs

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from DC_Suite.DC_Sweep import DCSweep
from Mesh.Interface_handling import InterfaceHandler
from Mesh.Property_Assigner import PropertyAssigner
from Mesh.mesher import DeviceMesher
from Physics import constants
from Physics.models_config import PhysicsConfig
from Physics.physics_engine import PhysicsEngine
from solver.tcad_adapter import TCADDataAdapter


def run_moscap_regression():
    constants.SimState.update_temperature(300.0)

    enabled_models = PhysicsConfig(
        doping_dependent_mobility=True,
        field_dependent_mobility=False,
        srh_recombination=True,
        con_srh_recombination=True,
        auger_recombination=False,
        direct_recombination=False,
        surface_recombination=False,
        Eg_universal_model_temperature_dependence=True,
        Eg_Passler_model_temperature_dependence=False,
        DOS_temperature_dependence=True,
        bgn_KLAASSEN=True,
        bgn_SLOOTBOOM=False,
    )

    physics_engine = PhysicsEngine(enabled_models)
    mesher = DeviceMesher()

    # 1. Spatial Grid
    mesher.add_x_region(start=0.0, end=1.0, h1=0.005, method='erfc', center=0.1, h_max=0.01, encroach=5.0)
    mesher.add_y_region(start=0.0, end=1.0, h1=0.1, ratio=1.0)

    # 2. Material Regions
    mesher.add_device_region(name="Oxide", x_min=0.0, x_max=0.1, y_min=0.0, y_max=1.0, color="lightblue")
    mesher.add_device_region(name="Silicon", x_min=0.1, x_max=1.0, y_min=0.0, y_max=1.0, color="lightcoral")

    # 3. Doping Profile (P-type Silicon substrate)
    mesher.add_doping_region(doping_type='P', conc=1e16, profile='UNIFORM', x_min=0.1, x_max=1.0, y_min=0.0, y_max=1.0)

    # 4. Contacts
    mesher.add_contact("Gate", x_min=0.0, x_max=0.0, y_min=0.0, y_max=1.0, type='ohmic')
    mesher.add_contact("Base", x_min=1.0, x_max=1.0, y_min=0.0, y_max=1.0, type='ohmic')

    # 5. Generate Mesh & Assign Properties
    mesher.generate_nodes()
    mesher.generate_elements()
    mesher.generate_edges()

    assigner = PropertyAssigner(mesh=mesher, physics_engine=physics_engine)
    assigner.assign_properties()

    print("--- Processing Interfaces & Effective Properties ---")
    interface_handler = InterfaceHandler(mesh=mesher)
    interface_handler.process_interfaces()

    adapter = TCADDataAdapter(mesher_obj=mesher)
    sweeper = DCSweep(adapter=adapter, solving_method='Gummel', physics_engine=physics_engine)

    # Stop at 2.5 V where Gummel converges reliably without hitting cutback abort at ~2.91 V
    gate_bias = require_converged(
        sweeper.run_sweep(
            contact_name="Gate",
            v_start=0.0,
            v_stop=2.5,
            num_steps=25,
            max_steps=100,
            cutback_config=True,
            cutback_ratio=2,
            max_cutback=4,
            guess_strategy='ZERO_ORDER',
            solving_variable='logarithmic',
            ext_initial_guess=None,
        ),
        "MOS_CAP Gate sweep 0 -> 2.5 V",
        expected_stop=2.5,
    )

    voltages, currents = sweeper.extract_iv_data(gate_bias, 'Gate')
    iv_df = pd.DataFrame({
        'Gate Voltage': voltages,
        'Gate Current': currents,
    })

    save_test_outputs("MOS_CAP", iv_df, mesher, gate_bias, voltages, currents)


if __name__ == "__main__":
    run_moscap_regression()
