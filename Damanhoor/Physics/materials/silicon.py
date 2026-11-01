# materials/silicon.py

# --- Basic Properties ---
ni = 1.44e10       # cm^-3
Eg_300 = 1.08      # eV  
Eg_alpha = 4.73e-4 # eV/K
Eg_beta = 636      # K 
Nc_300 = 2.8e19    # cm^-3
Nv_300 = 1.04e19   # cm^-3

# --- Recombination Constants ---
tau_n0 = 1.0e-7    # s (0.1 microsecond for electrons)    
tau_p0 = 1.0e-7    # s (0.1 microsecond for holes)
N_ref_tau = 5.0e16 # cm^-3 (reference concentration for lifetime degradation)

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

# --- Mobility Constants (Arora) ---
arora_n = {
    'mu_min': 88,      # cm^2/Vs
    'mu_max': 1340.0,    # cm^2/Vs
    'N_ref': 1.432e17,    # cm^-3
    'alpha': 0.88
}

arora_p = {
    'mu_min': 54.3,      # cm^2/Vs
    'mu_max': 461.3,     # cm^2/Vs
    'N_ref': 2.67e17,    # cm^-3
    'alpha': 0.88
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
    'Passler_theta': 419.0, # Effective Debye temperature in Kelvin
    'Passler_p': 2.33       # Power parameter
}

# --- Velocity Saturation Parameters ---
beta_n = 2.0
beta_p = 1.0
v_sat_n = 10349391.06  # cm/s
v_sat_p = 10349391.06 # cm/s