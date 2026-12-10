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
Sn_surface = 0 # cm/s
Sp_surface = 0 # cm/s 


# Generation constants (for impact ionization)
# Selberherr / Chynoweth Model Parameters for Silicon (300 K, CGS)
An_ii = 7.03e5      # cm^-1 (legacy alias)
Bn_ii = 1.231e6     # V/cm  (legacy alias)
Ap_ii = 1.582e6     # cm^-1 (legacy alias)
Bp_ii = 2.036e6     # V/cm  (legacy alias)
beta_n_ii = 1.0
beta_p_ii = 1.0

# Selberherr piecewise parameters switching at E_gran (ATLAS Table 3-102)
E_gran_ii = 4.0e5   # V/cm
# High field (E_eff >= E_gran)
An1_ii = 7.03e5     # cm^-1
Bn1_ii = 1.231e6    # V/cm
Ap1_ii = 6.71e5     # cm^-1
Bp1_ii = 1.693e6    # V/cm
# Low field (E_eff < E_gran)
An2_ii = 7.03e5     # cm^-1
Bn2_ii = 1.231e6    # V/cm
Ap2_ii = 1.58e6     # cm^-1
Bp2_ii = 2.036e6    # V/cm

# Selberherr temperature coefficients for Silicon (ATLAS Table 3-103, Eq. 3-432 to 3-435)
A_nt_ii = 0.588     # A.NT
B_nt_ii = 0.248     # B.NT
A_pt_ii = 0.588     # A.PT
B_pt_ii = 0.248     # B.PT
M_ant_ii = 1.0      # M.ANT
M_bnt_ii = 1.0      # M.BNT
M_apt_ii = 1.0      # M.APT
M_bpt_ii = 1.0      # M.BPT

# Numerical guards for impact ionization
I_crit_ii = 1.0e-12 # A/cm^2 (minimum current floor before E.DIR division)
E_min_ii = 1.0e3    # V/cm   (minimum effective field floor)

# --- Mobility Constants (Constant Model - ATLAS Table 3-43) ---
mun_const = 1000.0  # MUN (cm^2/(V*s))
mup_const = 500.0   # MUP (cm^2/(V*s))
tmun = 1.5          # TMUN
tmup = 1.5          # TMUP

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