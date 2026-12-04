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


def run_pn_regression():
    constants.SimState.update_temperature(300.0)

    enabled_models = PhysicsConfig(
        doping_dependent_mobility=True,
        field_dependent_mobility=False,
        srh_recombination=False,
        con_srh_recombination=True,
        auger_recombination=False,
        direct_recombination=False,
        surface_recombination=False,
        linear_impact_ionization=True,
        Eg_universal_model_temperature_dependence=True,
        Eg_Passler_model_temperature_dependence=False,
        DOS_temperature_dependence=True,
        bgn_KLAASSEN=True,
        bgn_SLOOTBOOM=False,
    )

    physics_engine = PhysicsEngine(enabled_models)
    mesher = DeviceMesher()

    # 1. Spatial Grid
    mesher.add_x_region(start=0.0, end=10.0, h1=0.01, ratio=1.0)
    mesher.add_y_region(start=0.0, end=1.0, h1=0.1, ratio=1.0)

    # 2. Material Regions
    mesher.add_device_region(name="Silicon", x_min=0.0, x_max=10.0, y_min=0.0, y_max=1.0, color="lightcoral")

    # 3. Doping Profiles (P - N)
    mesher.add_doping_region(doping_type='P', conc=1e17, profile='UNIFORM', x_min=0.0, x_max=5.0, y_min=0.0, y_max=1.0)
    mesher.add_doping_region(doping_type='N', conc=1e17, profile='UNIFORM', x_min=5.0, x_max=10.0, y_min=0.0, y_max=1.0)

    # 4. Contacts
    mesher.add_contact("Anode", x_min=0.0, x_max=0.0, y_min=0.0, y_max=1.0, type='ohmic')
    mesher.add_contact("Cathode", x_min=10.0, x_max=10.0, y_min=0.0, y_max=1.0, type='ohmic')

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
    sweeper = DCSweep(adapter=adapter, solving_method='newton', physics_engine=physics_engine)

    anode_bias = require_converged(
        sweeper.run_sweep(
            contact_name="Anode",
            v_start=0.0,
            v_stop=1.0,
            num_steps=50,
            max_steps=201,
            cutback_config=True,
            cutback_ratio=2,
            max_cutback=4,
            guess_strategy='FIRST_ORDER',
            solving_variable='logarithmic',
            ext_initial_guess=None,
        ),
        "PN Anode sweep 0 -> 1 V",
        expected_stop=1.0,
    )

    voltages, currents = sweeper.extract_iv_data(anode_bias, 'Anode')
    iv_df = pd.DataFrame({
        'Anode Voltage': voltages,
        'Anode Current': currents,
    })

    save_test_outputs("PN", iv_df, mesher, anode_bias, voltages, currents)


if __name__ == "__main__":
    run_pn_regression()
