# Set the reference silicon bandgap, its Varshni parameters and the band densities of states.
EG_300 = 1.08       # eV
EG_ALPHA = 4.73e-4  # eV/K
EG_BETA = 636.0     # K
NC_300 = 2.8e19     # cm^-3
NV_300 = 1.04e19    # cm^-3

# Store the low-doping SRH lifetimes and the impurity concentration that controls their reduction.
TAU_N0 = 1e-7       # s
TAU_P0 = 1e-7       # s
N_REF_TAU = 5e16    # cm^-3
TRAP_ENERGY = 0.0   # eV relative to the intrinsic level

# Store the radiative coefficient and the electron and hole coefficients for Auger loss.
C_DIRECT = 1e-14    # cm^3/s
C_AUGER_N = 2.8e-31  # cm^6/s
C_AUGER_P = 9.9e-32  # cm^6/s

# Optional bandgap models. Pässler uses (eV/K, K, dimensionless exponent).
PASSLER = (3.18e-4, 406.0, 2.33)

# The narrowing fits use a bandgap scale, a reference concentration and a curvature parameter.
KLAASSEN = (6.92e-3, 1.3e17, 0.5)
SLOTBOOM = (9.0e-3, 1.0e17, 0.5)

# Schottky-Mott barrier and effective Richardson constants for silicon.
ELECTRON_AFFINITY = 4.17  # eV
RICHARDSON_N = 110.0  # A/(cm^2 K^2)
RICHARDSON_P = 30.0

# Arora low-field parameters. Mobilities are in cm^2/(V s).
ARORA_N = {"mu1": 88.0, "mu2": 1252.0, "alpha": -0.57, "beta": -2.33, "gamma": 2.546, "N_crit": 1.432e17}
ARORA_P = {"mu1": 54.3, "mu2": 407.0, "alpha": -0.57, "beta": -2.33, "gamma": 2.546, "N_crit": 2.67e17}

# Caughey–Thomas velocity saturation. The velocity scale is in cm/s.
VELOCITY_SCALE = 2.4e7
VELOCITY_THETA = 0.8
VELOCITY_TEMPERATURE = 600.0  # K

# Use separate exponents for electron and hole velocity saturation.
FIELD_BETA_N = 2.0
FIELD_BETA_P = 1.0

# Chynoweth prefactor (cm^-1) and critical field (V/cm) from the reference silicon model.
IMPACT_N = (7.03e5, 1.231e6)
IMPACT_P = (1.582e6, 2.036e6)
