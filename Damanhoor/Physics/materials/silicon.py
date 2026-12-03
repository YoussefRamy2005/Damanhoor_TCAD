# materials/silicon.py

# --- Basic Properties ---
ni = 1.45e10       # cm^-3
Eg_300 = 1.08      # eV  
Eg_alpha = 4.73e-4 # eV/K
Eg_beta = 636      # K 
Nc_300 = 2.8e19    # cm^-3
Nv_300 = 1.04e19   # cm^-3
affinity = 4.17    # eV (electron affinity chi_s, ATLAS default)

# --- Schottky Thermionic Emission (Effective Richardson Constants) ---
A_richardson_n = 110.0  # A / (cm^2 * K^2)
A_richardson_p = 30.0   # A / (cm^2 * K^2)

# --- Recombination Constants ---
tau_n0 = 1.0e-7    # s (0.1 microsecond for electrons)    
tau_p0 = 1.0e-7    # s (0.1 microsecond for holes)
N_ref_tau = 5.0e16 # cm^-3 (reference concentration for lifetime degradation)
E_trap = 0.0  # eV (ETRAP, ATLAS Table 3-84)

# Auger Recombination Constants (Typical Si defaults)
Cn_auger = 2.8e-31 # cm^6/s
Cp_auger = 9.9e-32 # cm^6/s

# Direct (Radiative) Recombination Constant
C_direct = 1.0e-14 # cm^3/s

# Surface Recombination Velocities (Example defaults)
Sn_surface = 1.0e3 # cm/s
Sp_surface = 1.0e3 # cm/s 


# Generation constants (for impact ionization)
# Chynoweth Model Parameters for Silicon   
An_ii = 7.03e5     # cm^-1
Bn_ii = 1.231e6    # V/cm  
Ap_ii = 1.582e6     # cm^-1
Bp_ii = 2.036e6    # V/cm
beta_n_ii = 1.0
beta_p_ii = 1.0

# --- Mobility Constants (Arora - ATLAS Table 3-46) ---
arora_n = {
    'mu1': 88.0,          # MU1N.ARORA (cm^2/Vs)
    'mu2': 1252.0,        # MU2N.ARORA (cm^2/Vs)
    'alpha': -0.57,       # ALPHAN.ARORA
    'beta': -2.33,        # BETAN.ARORA 
    'gamma': 2.546,       # GAMMAN.ARORA 
    'N_crit': 1.432e17    # NCRITN.ARORA (cm^-3)
}
arora_p = {
    'mu1': 54.3,          # MU1P.ARORA (cm^2/Vs)
    'mu2': 407.0,         # MU2P.ARORA (cm^2/Vs)
    'alpha': -0.57,       # ALPHAP.ARORA
    'beta': -2.33,        # BETAP.ARORA
    'gamma': 2.546,       # GAMMAP.ARORA
    'N_crit': 2.67e17     # NCRITP.ARORA (cm^-3)
}


# --- Bandgap Narrowing (BGN) Constants ---
SLOOTBOOM = {
    'BGN_E' : 9.0e-3,  # eV
    'BGN_N' : 1.0e17,  # cm^-3
    'BGN_C' : 0.5      
}

KLAASSEN = {
    'BGN_E' : 6.92e-3, # eV
    'BGN_N' : 1.3e17,  # cm^-3
    'BGN_C' : 0.5      
}

# --- Passler Model Constants ---
PASSLER = {
    'Passler_alpha': 3.18e-4, # A.PASSLER (eV/K)
    'Passler_theta': 406.0,   # T.PASSLER (K)
    'Passler_p': 2.33         # P.PASSLER
}

# --- Velocity Saturation Parameters (ATLAS Table 3-78) ---
beta_n = 2.0
beta_p = 1.0
alpha_fld_n, theta_fld_n, tnom_fld_n = 2.4e7, 0.8, 600.0
alpha_fld_p, theta_fld_p, tnom_fld_p = 2.4e7, 0.8, 600.0

# Canali optional parameters
n_beta0, n_betaexp = 1.109, 0.66
p_beta0, p_betaexp = 1.213, 0.17

v_sat_n = 10349391.06  # cm/s
v_sat_p = 10349391.06 # cm/s

# =====================================================================
# Energy Balance / Hydrodynamic Transport Parameters (ATLAS Section 3.4)
# =====================================================================
# Energy relaxation times used in the energy-loss rate W_n, W_p
# (ATLAS Eqs. 3-158, 3-159 / Table 3-25: TAUREL.EL, TAUREL.HO)
taurel_el = 4.0e-13   # s
taurel_ho = 4.0e-13   # s

# Relaxation times used in the carrier-temperature dependent mobility
# (ATLAS Eqs. 3-347, 3-348 / Table 3-79: TAUMOB.EL, TAUMOB.HO)
taumob_el = 2.5e-13   # s
taumob_ho = 2.5e-13   # s

# Scattering-law exponents xi_n, xi_p (ATLAS KSN, KSP, Eqs. 3-150..3-154)
#   -1 -> Energy Balance model (ATLAS default)
#    0 -> simplified Hydrodynamic model
ksn = -1.0
ksp = -1.0

# Regularisation concentration for the energy-relaxation term (ATLAS CLIM.EB).
# Where n << CLIM.EB the carrier temperature relaxes to the lattice temperature.
clim_eb = 1.0e8       # cm^-3

# Gonzalez energy relaxation time model (ATLAS Eqs. 3-164..3-166, Table 3-28, Si)
GONZALEZ = {
    'TAUN0': 1.0e-12,     # s
    'TAUN1': -0.538e-12,  # s
    'C0': 0.0,
    'C1': 0.0015,
    'C2': -0.09,
    'C3': 0.17,
    'TAUP0': 0.4e-12,     # s
}

# Toyabe carrier-temperature impact ionization (ATLAS Eqs. 3-486..3-491).
# AN, BN, AP, BP default to the Selberherr AN1/BN1/AP1/BP1 values (Table 3-102).
toyabe = {
    'AN': 7.03e5,   # cm^-1
    'BN': 1.231e6,  # V/cm
    'AP': 6.71e5,   # cm^-1
    'BP': 1.693e6,  # V/cm
    # Energy relaxation lengths LREL = VSAT * TAUS (Eq. 3-490/3-491).
    # None -> computed from the saturation velocity and taurel_el / taurel_ho.
    'LREL_EL': None,  # cm
    'LREL_HO': None,  # cm
}
