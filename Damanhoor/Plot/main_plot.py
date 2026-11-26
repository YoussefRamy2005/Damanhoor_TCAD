# plot/main_plot.py
import os
import sys
import matplotlib.pyplot as plt

# 1. Configure the project root path before importing project modules.
sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

# 2. Import plotting functions and helper utilities.
from save_data import load_simulation
from element_plot import plot_device_elements
from potential_1D import plot_potential_1d
from potential_3D import plot_potential_3d
from energy_bands import plot_energy_bands
from carriers_1D import plot_carriers_1d
from currents_1D import plot_currents_1d
from currents_3D import plot_currents_3d
from iv_curve import plot_iv_curve


def run_post_processing():
    # 3. Build the data file path dynamically so that
    # the simulation data can always be found in the project root.
    base_dir = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )

    data_file = os.path.join(
        base_dir,
        "baraa_tests/MOSFET_basetest.dat"
    )
    data_file_new = os.path.join(
        base_dir,
        "baraa_tests/MOSFET_ID_VG_VD0.8.dat"
    )

    # 4. Load the simulation data.
    data = load_simulation(data_file)

    if not data:
        return

    # 5. Extract the simulation data objects.
    mesher = data['mesher']
    sweep_results = data['sweep_results']
    voltages = data['voltages']
    currents = data['currents']

    final_state = sweep_results[-1]['state_data']

    print("\n--- Generating Plots ---")

    # ==========================================
    # Plot Control Panel: Enable or disable plots
    # ==========================================

    # [1] Plot the device structure and doping profile.
    plot_device_elements(mesher)

    # [2] Plot the potential profiles
    # Horizontal, vertical, and 3D potential plots.
    plot_potential_1d(
        mesher,
        final_state.phi,
        cut_axis='y',
        cut_pos=0.01,
        device_type='PN Junction'
    )
    plot_potential_1d(
        mesher,
        final_state.phi,
        cut_axis='x',
        cut_pos=0.5,
        device_type='PN Junction'
    )

    plot_potential_1d(
        mesher,
        final_state.phi,
        cut_axis='x',
        cut_pos=2.5,
        device_type='PN Junction'
    )

    plot_potential_3d(
        mesher,
        final_state.phi,
        device_type='PN Junction'
    )

    # [3] Plot the energy bands.
    plot_energy_bands(
        mesher,
        final_state.phi,
        n=final_state.n,
        p=final_state.p,
        nie=final_state.nie,
        cut_axis='y',
        cut_pos=0.02,
    )

    # [4] Plot the carrier concentrations using a logarithmic scale.
    plot_carriers_1d(
        mesher,
        final_state.n,
        final_state.p,
        cut_axis='y',
        cut_pos=0.02
    )

    # [5] Plot the 1D and 3D current densities.
    # Make sure the required current data is available in the saved file.
    final_current_data = data.get('final_current_data')

    if final_current_data:
        plot_currents_1d(
            mesher,
            final_current_data,
            cut_axis='y',
            cut_pos=0.5,
        )

        plot_currents_3d(
            mesher,
            final_current_data,
            direction='y',
            log_scale=False
        )
        

    # [6] Plot the I-V characteristic.
    plot_iv_curve(
        voltages,
        currents,
        title='MOSFET_simulation.dat',
        log_scale=True
    )

    # ==========================================

    # Display all generated figures at once.
    plt.show()


if __name__ == "__main__":
    run_post_processing()