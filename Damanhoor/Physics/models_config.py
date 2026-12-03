# config/models_config.py

from dataclasses import dataclass

@dataclass
class PhysicsConfig:
    """
    Centralized configuration holding ON/OFF flags for all physical models.
    """
    doping_dependent_mobility: bool = True 
    field_dependent_mobility: bool = True 

    # Canali temperature-dependent BETAN/BETAP for the Caughey-Thomas
    # velocity saturation model (ATLAS N.CANALI / P.CANALI, Eq. 3-341).
    # Uses the lattice temperature in both drift-diffusion and hydrodynamic runs.
    canali_beta: bool = False
    
    # Recombination Models
    srh_recombination: bool = False 
    con_srh_recombination: bool = True
    auger_recombination: bool = False 
    direct_recombination: bool = False
    surface_recombination: bool = False

    # Generation Models
    linear_impact_ionization: bool = False
    
    # Bandgap Temperature Dependence
    Eg_universal_model_temperature_dependence: bool = True 
    Eg_Passler_model_temperature_dependence: bool = False 

    # Density of States Temperature Dependence
    DOS_temperature_dependence: bool = True
    
    # Bandgap Narrowing Models
    bgn_KLAASSEN: bool = True
    bgn_SLOOTBOOM: bool = False 

    # =========================================================
    # Hydrodynamic / Energy Balance Transport (ATLAS Section 3.4)
    # =========================================================
    # Solve the electron / hole carrier-temperature equations
    # (ATLAS HCTE.EL / HCTE.HO). When either flag is True the solver director
    # routes GUMMEL / NEWTON / GUMMEL_NEWTON to the hydrodynamic engines.
    hydrodynamic_electrons: bool = False
    hydrodynamic_holes: bool = False

    # Scattering-law exponents (ATLAS KSN/KSP): -1 energy balance, 0 hydrodynamic.
    # None -> use the material default in silicon.py.
    ksn: float = None
    ksp: float = None

    # Energy relaxation time model: 'CONSTANT' (TAUREL.EL/HO) or
    # 'GONZALEZ' (ATLAS E.TAUR.GONZALEZ / H.TAUR.GONZALEZ, Eqs. 3-164..3-166).
    energy_relaxation_model: str = 'CONSTANT'

    # When True (and the carrier is hydrodynamic), impact ionization uses the
    # Toyabe carrier-temperature model (Eqs. 3-486..3-491) instead of the
    # local electric-field Chynoweth model. Enabled by linear_impact_ionization.
    toyabe_impact_ionization: bool = True

    @property
    def hydrodynamic(self):
        return self.hydrodynamic_electrons or self.hydrodynamic_holes
