from dataclasses import dataclass

from Physics.materials import silicon


@dataclass(frozen=True)
class PhysicsConfig:
    """Material and transport settings for one simulation."""

    # Temperature and optional reference values
    temperature: float = 300.0                   # K
    intrinsic_concentration: float | None = None  # cm^-3, override for reference cases
    electron_diffusivity: float | None = None     # cm^2/s, optional low-field override
    hole_diffusivity: float | None = None         # cm^2/s, optional low-field override

    # Bandgap, density of states and impurity-dependent gap reduction
    # Choose the bulk bandgap law. Pässler takes precedence when both settings are enabled.
    Eg_universal_model_temperature_dependence: bool = True
    Eg_Passler_model_temperature_dependence: bool = False
    DOS_temperature_dependence: bool = True

    # Choose one impurity-dependent fit when the bulk gap needs a local correction.
    bgn_KLAASSEN: bool = False
    bgn_SLOOTBOOM: bool = False

    # Low-field Arora mobility and velocity saturation
    doping_dependent_mobility: bool = False
    field_dependent_mobility: bool = False

    # Enable the bulk pair-loss terms used by the continuity equations.
    srh_recombination: bool = False
    con_srh_recombination: bool = False
    direct_recombination: bool = False
    auger_recombination: bool = False

    # Use surface velocities to add an SRH pair-loss term along exposed silicon boundaries.
    surface_recombination: bool = False
    surface_velocity_n: float = 1e3  # cm/s
    surface_velocity_p: float = 1e3  # cm/s

    # Cartesian Chynoweth generation from silicon field and particle-flux components
    linear_impact_ionization: bool = False

    # Keep the metal-contact material reference with saved physics settings.
    electron_affinity: float = silicon.ELECTRON_AFFINITY  # eV
    richardson_n: float = silicon.RICHARDSON_N            # A/(cm^2 K^2)
    richardson_p: float = silicon.RICHARDSON_P
