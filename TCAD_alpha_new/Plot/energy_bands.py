import numpy as np
import matplotlib.pyplot as plt

def plot_energy_bands(
    mesher,
    phi,
    n=None,
    p=None,
    nie=None,  # <-- استقبال مصفوفة nie الحقيقية
    cut_axis='x',
    cut_pos=None
):
    """
    Visualize the energy band diagram (Ec, Ev, Ei, and Fermi levels)
    across a specific 1D slice, handling insulators cleanly.
    """
    Nx = len(mesher.x_lines)
    Ny = len(mesher.y_lines)

    x_lines = np.array(mesher.x_lines)
    y_lines = np.array(mesher.y_lines)

    try:
        phi_2d = phi.reshape((Ny, Nx))
        if n is not None and p is not None:
            n_2d = n.reshape((Ny, Nx))
            p_2d = p.reshape((Ny, Nx))
            if nie is not None:
                nie_2d = nie.reshape((Ny, Nx))
    except ValueError:
        print("[ERROR] Solution vector length does not match mesh grid.")
        return

    fig, ax = plt.subplots(figsize=(8, 6), dpi=120)

    # ==========================================
    # 1. Determine the slice axis
    # ==========================================
    if cut_axis == 'y':
        idx = Ny // 2 if cut_pos is None else (np.abs(y_lines - cut_pos)).argmin()
        actual_pos = y_lines[idx]
        axis_vals = x_lines
        phi_slice = phi_2d[idx, :]

        n_slice = n_2d[idx, :] if n is not None else None
        p_slice = p_2d[idx, :] if p is not None else None
        nie_slice = nie_2d[idx, :] if nie is not None else 1.45e10

        xlabel = r'Width (X) [$\mu$m]'
        cut_title = fr'Y-Cut at {actual_pos:.3f} $\mu$m'

    elif cut_axis == 'x':
        idx = Nx // 2 if cut_pos is None else (np.abs(x_lines - cut_pos)).argmin()
        actual_pos = x_lines[idx]
        axis_vals = y_lines
        phi_slice = phi_2d[:, idx]

        n_slice = n_2d[:, idx] if n is not None else None
        p_slice = p_2d[:, idx] if p is not None else None
        nie_slice = nie_2d[:, idx] if nie is not None else 1.45e10

        xlabel = r'Depth (Y) [$\mu$m]'
        cut_title = fr'X-Cut at {actual_pos:.3f} $\mu$m'
    else:
        print("[ERROR] cut_axis must be 'x' or 'y'.")
        return

    # ==========================================
    # 2. Calculate the energy levels (eV)
    # ==========================================
    Ei = -phi_slice
    Eg = 1.08
    Ec = Ei + (Eg / 2.0)
    Ev = Ei - (Eg / 2.0)

    # ==========================================
    # 3. Plot the energy bands
    # ==========================================
    ax.plot(axis_vals, Ec, 'k-', linewidth=2.5, label='Conduction Band ($E_c$)')
    ax.plot(axis_vals, Ei, 'k--', linewidth=1.5, alpha=0.7, label='Intrinsic Level ($E_i$)')
    ax.plot(axis_vals, Ev, 'k-', linewidth=2.5, label='Valence Band ($E_v$)')

    # Plot the quasi-Fermi levels if carrier concentrations are provided
    if n_slice is not None and p_slice is not None:
        VT = 0.0259  # Thermal voltage at 300 K

        # TCAD Trick: Mask out insulator regions (where nie < 1e-10)
        # By setting them to np.nan, Matplotlib skips drawing them!
        valid_semi = (nie_slice > 1e-10) if isinstance(nie_slice, np.ndarray) else np.ones_like(n_slice, dtype=bool)

        n_safe = np.where(valid_semi, np.abs(n_slice) + 1e-20, np.nan)
        p_safe = np.where(valid_semi, np.abs(p_slice) + 1e-20, np.nan)
        ni_safe = np.where(valid_semi, nie_slice, np.nan)

        EFn = Ei + VT * np.log(n_safe / ni_safe)
        EFp = Ei - VT * np.log(p_safe / ni_safe)

        ax.plot(axis_vals, EFn, 'b-.', linewidth=2, label='Electron Quasi-Fermi ($E_{Fn}$)')
        ax.plot(axis_vals, EFp, 'r-.', linewidth=2, label='Hole Quasi-Fermi ($E_{Fp}$)')

    ax.fill_between(axis_vals, Ev, Ec, color='lightgrey', alpha=0.2)
    ax.set_title(f'Energy Band Diagram ({cut_title})', fontweight='bold')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Energy (eV)')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='best')
    plt.tight_layout()