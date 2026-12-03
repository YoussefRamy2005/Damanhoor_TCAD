import matplotlib.pyplot as plt
import numpy as np

from Plot.cuts import label_cut, line_through_mesh
from Solver_FVM.Post_Processor import PostProcessor


def plot_energy_bands(mesher, state, physics, cut_axis="y", cut_pos=None):
    """Plot the band edges and the two carrier quasi-Fermi energies in silicon."""

    processor = PostProcessor(mesher)
    start, end, coordinate = line_through_mesh(processor, cut_axis, cut_pos)

    # Evaluate the local gap and intrinsic density only for the semiconductor energy calculations.
    active = state.semiconductor_area > 0
    intrinsic_density = physics.get_intrinsic_density(state)
    gap = physics.bandgap - 2 * state.bandgap_shift

    # Use the intrinsic level at zero potential as the energy reference.
    intrinsic = -state.potential

    # The two bands have different densities of states, so the intrinsic level can sit away from
    # midgap.
    nc, nv = physics.density_of_states
    band_center = intrinsic + 0.5 * physics.thermal_voltage * np.log(nc / nv)

    # Recover the electron and hole quasi-Fermi levels from their respective Boltzmann relations.
    electron_fermi = intrinsic.copy()
    hole_fermi = intrinsic.copy()
    electron_fermi[active] += physics.thermal_voltage * np.log(state.n[active] / intrinsic_density[active])
    hole_fermi[active] -= physics.thermal_voltage * np.log(state.p[active] / intrinsic_density[active])

    # Sample both band edges and the quasi-Fermi levels along the same silicon cut.
    fig, ax = plt.subplots(layout="constrained")

    for values, label, style in (
        (band_center + gap / 2, "Conduction band", "k-"),
        (intrinsic, "Intrinsic level", "k--"),
        (band_center - gap / 2, "Valence band", "k-"),
        (electron_fermi, "Electron quasi-Fermi", "b-."),
        (hole_fermi, "Hole quasi-Fermi", "r-.")
    ):
        points, energies = processor.sample_line(values, start, end, num_points=None, semiconductor_only=True)
        ax.plot(points[:, coordinate], energies, style, label=label)

    label_cut(ax, coordinate, start, "Energy bands", "Energy (eV)")
    ax.legend()
    return fig
