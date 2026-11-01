# plot/save_data.py
import pickle
import os


def save_simulation(filename, mesher, sweep_results, voltages, currents):
    """
    Save all simulation results into a single binary file.
    """
    data = {
        'mesher': mesher,
        'sweep_results': sweep_results,
        'voltages': voltages,
        'currents': currents
    }
    # Save the data to a binary file using pickle
    with open(filename, 'wb') as f:
        pickle.dump(data, f)

    print(
        f"\n[SUCCESS] Simulation data saved successfully to '{filename}'"
    )


def load_simulation(filename):
    """
    Load previously saved simulation data for plotting.
    """
    if not os.path.exists(filename):
        print(f"\n[ERROR] File '{filename}' not found!")
        return None

    with open(filename, 'rb') as f:
        data = pickle.load(f)

    print(
        f"\n[LOADED] Simulation data extracted from '{filename}'"
    )

    return data