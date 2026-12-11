from dataclasses import dataclass

import numpy as np

from solver.Mathematical_functions.Fermi_Dirac import normalized_fermi_dirac_integral


@dataclass(frozen=True)
class EquilibriumCarrierModel:
    """Precomputed semiconductor parameters for equilibrium carrier evaluation."""

    statistics: str
    semiconductor_idx: np.ndarray
    nie: np.ndarray
    Nc: np.ndarray | None = None
    Nv: np.ndarray | None = None
    eta_n0: np.ndarray | None = None
    eta_p0: np.ndarray | None = None


def is_fermi_statistics(physics_engine) -> bool:
    """Return True when the physics engine is configured for Fermi-Dirac statistics."""
    return (
        physics_engine is not None
        and physics_engine.config.carrier_statistics == "fermi"
    )


def get_carrier_statistics(physics_engine) -> str:
    """Return the active equilibrium carrier statistics name ('boltzmann' or 'fermi')."""
    return "fermi" if is_fermi_statistics(physics_engine) else "boltzmann"


def resolve_semiconductor_dos(state, physics_engine=None, nodes=None):
    """
    Resolve effective densities of states (Nc, Nv) on the requested semiconductor nodes.

    Falls back to uniform material DOS from ``physics_engine`` for legacy payloads
    that omit ``Nc_col`` / ``Nv_col``.
    """
    node_idx = state.non_oxide_idx if nodes is None else np.asarray(nodes, dtype=int)
    if node_idx.size == 0:
        empty = np.array([], dtype=float)
        return empty, empty.copy()

    if state.Nc is None or state.Nv is None:
        if physics_engine is None:
            raise ValueError(
                "Fermi statistics require state Nc/Nv arrays or a physics_engine."
            )
        physics_engine.update_temperature_dependent_parameters()

    Nc_source = physics_engine.Nc if state.Nc is None else state.Nc
    Nv_source = physics_engine.Nv if state.Nv is None else state.Nv
    Nc = np.asarray(np.broadcast_to(Nc_source, state.phi.shape)[node_idx], dtype=float)
    Nv = np.asarray(np.broadcast_to(Nv_source, state.phi.shape)[node_idx], dtype=float)
    nie = np.asarray(state.nie[node_idx], dtype=float)

    if not all(np.all(np.isfinite(values) & (values > 0.0)) for values in (nie, Nc, Nv)):
        raise ValueError(
            "Fermi equilibrium requires positive, finite nie, Nc, and Nv on semiconductor nodes."
        )

    return Nc, Nv


def fermi_reference_offsets(nie, Nc, Nv):
    """
    Return reduced band-edge offsets ``(eta_n0, eta_p0)`` for the intrinsic potential reference.

    With symmetric bandgap narrowing these offsets recover ``nie * exp(+-phi / VT)``
    in the non-degenerate limit.
    """
    nie_arr = np.asarray(nie, dtype=float)
    Nc_arr = np.asarray(Nc, dtype=float)
    Nv_arr = np.asarray(Nv, dtype=float)
    if not all(
        np.all(np.isfinite(values) & (values > 0.0))
        for values in (nie_arr, Nc_arr, Nv_arr)
    ):
        raise ValueError(
            "Fermi equilibrium requires positive, finite nie, Nc, and Nv on semiconductor nodes."
        )

    log_nie = np.log(nie_arr)
    return log_nie - np.log(Nc_arr), log_nie - np.log(Nv_arr)


def prepare_equilibrium_carrier_model(state, physics_engine=None) -> EquilibriumCarrierModel:
    """Precompute static semiconductor arrays for equilibrium carrier/slope evaluations."""
    semiconductor = state.non_oxide_idx
    nie = np.asarray(state.nie[semiconductor], dtype=float)
    statistics = get_carrier_statistics(physics_engine)
    if statistics != "fermi":
        return EquilibriumCarrierModel(
            statistics="boltzmann",
            semiconductor_idx=semiconductor,
            nie=nie,
        )

    Nc, Nv = resolve_semiconductor_dos(state, physics_engine, semiconductor)
    eta_n0, eta_p0 = fermi_reference_offsets(nie, Nc, Nv)
    return EquilibriumCarrierModel(
        statistics="fermi",
        semiconductor_idx=semiconductor,
        nie=nie,
        Nc=Nc,
        Nv=Nv,
        eta_n0=eta_n0,
        eta_p0=eta_p0,
    )


def equilibrium_carriers_and_slope(
    phi,
    VT,
    nie,
    *,
    statistics="boltzmann",
    Nc=None,
    Nv=None,
    eta_n0=None,
    eta_p0=None,
):
    """
    Compute equilibrium carrier densities and screening slope on semiconductor nodes.

    Returns
    -------
    tuple[ndarray, ndarray, ndarray]
        ``(n, p, density_slope)`` where ``density_slope = d(n - p) / d(phi / VT)``.
    """
    phi_arr = np.asarray(phi, dtype=float)
    nie_arr = np.asarray(nie, dtype=float)
    reduced_potential = phi_arr / VT

    if statistics == "boltzmann":
        n = nie_arr * np.exp(reduced_potential)
        p = nie_arr * np.exp(-reduced_potential)
        density_slope = n + p
        return n, p, density_slope

    if statistics != "fermi":
        raise ValueError(f"Unsupported carrier statistics '{statistics}'.")

    if Nc is None or Nv is None:
        raise ValueError("Fermi statistics require Nc and Nv.")
    Nc_arr = np.asarray(Nc, dtype=float)
    Nv_arr = np.asarray(Nv, dtype=float)

    if eta_n0 is None or eta_p0 is None:
        eta_n0, eta_p0 = fermi_reference_offsets(nie_arr, Nc_arr, Nv_arr)

    eta_n = eta_n0 + reduced_potential
    eta_p = eta_p0 - reduced_potential
    n = Nc_arr * normalized_fermi_dirac_integral(0.5, eta_n)
    p = Nv_arr * normalized_fermi_dirac_integral(0.5, eta_p)
    density_slope = (
        Nc_arr * normalized_fermi_dirac_integral(-0.5, eta_n)
        + Nv_arr * normalized_fermi_dirac_integral(-0.5, eta_p)
    )
    return n, p, density_slope


def evaluate_state_equilibrium_carriers(state, VT, model: EquilibriumCarrierModel):
    """
    Evaluate full-grid equilibrium ``(n, p, density_slope)``, masking oxide nodes to 0.
    """
    n = np.zeros_like(state.phi, dtype=float)
    p = np.zeros_like(state.phi, dtype=float)
    density_slope = np.zeros_like(state.phi, dtype=float)

    semiconductor = model.semiconductor_idx
    if semiconductor.size == 0:
        return n, p, density_slope

    n_semi, p_semi, slope_semi = equilibrium_carriers_and_slope(
        state.phi[semiconductor],
        VT,
        model.nie,
        statistics=model.statistics,
        Nc=model.Nc,
        Nv=model.Nv,
        eta_n0=model.eta_n0,
        eta_p0=model.eta_p0,
    )
    n[semiconductor] = n_semi
    p[semiconductor] = p_semi
    density_slope[semiconductor] = slope_semi
    return n, p, density_slope
