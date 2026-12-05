# config/models_config.py

from dataclasses import dataclass

@dataclass
class PhysicsConfig:
    """
    Centralized configuration for physical models.
    """
    doping_dependent_mobility: bool = True 
    field_dependent_mobility: bool = True 
    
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

    # Carrier statistics for the thermal equilibrium solver.
    carrier_statistics: str = "boltzmann"

    def __post_init__(self):
        if isinstance(self.carrier_statistics, str):
            self.carrier_statistics = self.carrier_statistics.strip().lower()
        if self.carrier_statistics not in ("boltzmann", "fermi"):
            raise ValueError("carrier_statistics must be 'boltzmann' or 'fermi'.")
