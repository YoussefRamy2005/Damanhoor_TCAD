# config/models_config.py

from dataclasses import dataclass
import math

@dataclass
class PhysicsConfig:
    """
    Centralized configuration for physical models.
    """
    # Mobility Models
    doping_dependent_mobility: bool = True 
    temperature_dependent_mobility: bool = True
    field_dependent_mobility: bool = True 
    field_dependent_mobility_quasi: bool = False
    field_dependent_mobility_zak: bool = False

    # Field-Mobility Newton Linearization Controls (apply to all field-mobility models)
    linearize_field_mobility: bool = True
    field_mobility_skip_derivative_iters: int = 0
    field_mobility_adaptive_derivatives: bool | None = None
    
    # Recombination Models
    srh_recombination: bool = False 
    con_srh_recombination: bool = True
    auger_recombination: bool = False 
    direct_recombination: bool = False
    surface_recombination: bool = False
    Sn_surface: float | None = None
    Sp_surface: float | None = None

    # Generation Models
    linear_impact_ionization: bool = False
    impact_ionization_warmup_iters: int = 3
    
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
        if not isinstance(self.field_mobility_skip_derivative_iters, int) or isinstance(self.field_mobility_skip_derivative_iters, bool) or self.field_mobility_skip_derivative_iters < 0:
            raise ValueError("field_mobility_skip_derivative_iters must be a non-negative integer.")
        if not isinstance(self.impact_ionization_warmup_iters, int) or isinstance(self.impact_ionization_warmup_iters, bool) or self.impact_ionization_warmup_iters < 0:
            raise ValueError("impact_ionization_warmup_iters must be a non-negative integer.")
        if self.field_mobility_adaptive_derivatives is not None and not isinstance(self.field_mobility_adaptive_derivatives, bool):
            raise ValueError("field_mobility_adaptive_derivatives must be True, False, or None.")
        if self.Eg_universal_model_temperature_dependence and self.Eg_Passler_model_temperature_dependence:
            raise ValueError(
                "Eg_universal_model_temperature_dependence and Eg_Passler_model_temperature_dependence "
                "are mutually exclusive; disable one before enabling the other."
            )
        if self.bgn_KLAASSEN and self.bgn_SLOOTBOOM:
            raise ValueError(
                "bgn_KLAASSEN and bgn_SLOOTBOOM are mutually exclusive; "
                "set bgn_KLAASSEN=False when enabling bgn_SLOOTBOOM."
            )
        for name in ("Sn_surface", "Sp_surface"):
            val = getattr(self, name)
            if val is None:
                continue
            if isinstance(val, bool):
                raise ValueError(f"{name} must be a finite, non-negative number in cm/s (or None).")
            try:
                num = float(val)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{name} must be a finite, non-negative number in cm/s (or None).") from error
            if not math.isfinite(num) or num < 0.0:
                raise ValueError(f"{name} must be a finite, non-negative number in cm/s (or None).")
            setattr(self, name, num)

    @property
    def has_field_dependent_mobility(self) -> bool:
        """True if any field-dependent mobility model is enabled."""
        return bool(
            self.field_dependent_mobility
            or self.field_dependent_mobility_quasi
            or self.field_dependent_mobility_zak
        )

    @property
    def use_adaptive_field_mobility_derivatives(self) -> bool:
        """Resolve adaptive derivative gating (defaults to True for quasi/Zakhleniuk mobility, False otherwise)."""
        if self.field_mobility_adaptive_derivatives is None:
            return bool(self.field_dependent_mobility_quasi or self.field_dependent_mobility_zak)
        return self.field_mobility_adaptive_derivatives
