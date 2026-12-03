# physical_models/energy_balance.py
"""
Carrier energy-balance (hydrodynamic) source-term models.

Implements the energy density loss rates of the ATLAS Energy Balance Transport
Model (Section 3.4.3, Eqs. 3-157..3-161) and the energy relaxation time models
of Section 3.4.4 (constant TAUREL and the Gonzalez model, Eqs. 3-164..3-166).

All energies are expressed in Joules by multiplying k_B[eV/K] or Eg[eV] by q,
so that the energy equation residual is in W/cm^3.

The functions only use analytic numpy operations so the hydrodynamic Jacobian
can differentiate them with the complex-step method.
"""
import numpy as np
from Physics import constants
from Physics.materials import silicon


def energy_relaxation_time(T_carrier, carrier_type='n', model='CONSTANT', T_lattice=None):
    """
    Energy relaxation time tau_w(T) for electrons ('n') or holes ('p').

    CONSTANT : TAUREL.EL / TAUREL.HO (Table 3-25)
    GONZALEZ : tau_wn = TAUN0 + TAUN1 * exp(F(Tn, TL))                 (3-164)
               F = C1 (Tn/300 + C0)^2 + C2 (Tn/300 + C0) + C3 TL/300  (3-165)
               tau_wp = TAUP0                                          (3-166)
    """
    model = (model or 'CONSTANT').upper()
    ones = np.ones_like(T_carrier)
    if model == 'CONSTANT':
        tau = silicon.taurel_el if carrier_type == 'n' else silicon.taurel_ho
        return tau * ones
    if model == 'GONZALEZ':
        g = silicon.GONZALEZ
        if carrier_type == 'p':
            return g['TAUP0'] * ones
        TL = constants.SimState.T if T_lattice is None else T_lattice
        t = T_carrier / 300.0 + g['C0']
        F = g['C1'] * t * t + g['C2'] * t + g['C3'] * TL / 300.0
        return g['TAUN0'] + g['TAUN1'] * np.exp(F)
    raise ValueError(f"Unknown energy relaxation model '{model}'")


def energy_loss_rate(c, T_carrier, R_srh, G_ii, R_auger, carrier_type='n',
                     model='CONSTANT', Eg=None, clim_eb=None, T_lattice=None):
    """
    Energy density loss rate W_n / W_p in W/cm^3 (ATLAS Eqs. 3-158, 3-159,
    Boltzmann statistics so lambda_n = lambda_p = 1):

        W = 3/2 * c * k (T - TL) / tau_w  +  3/2 * k T * R_srh  +  Eg * (G - R_auger)

    c        : carrier concentration of this carrier type (cm^-3)
    R_srh    : SRH net recombination rate (cm^-3 s^-1)
    G_ii     : impact ionization generation initiated by this carrier (cm^-3 s^-1)
    R_auger  : Auger recombination rate attributed to this carrier (cm^-3 s^-1)
    clim_eb  : ATLAS CLIM.EB regularisation; the relaxation term uses (c + clim_eb)
               so that T -> TL where the carrier density is negligible.
    """
    q = constants.q
    TL = constants.SimState.T if T_lattice is None else T_lattice
    if clim_eb is None:
        clim_eb = silicon.clim_eb
    if Eg is None:
        Eg = silicon.Eg_300
    tau_w = energy_relaxation_time(T_carrier, carrier_type, model, TL)
    W_relax = 1.5 * q * constants.K_B * (c + clim_eb) * (T_carrier - TL) / tau_w
    W_srh = 1.5 * q * constants.K_B * T_carrier * R_srh
    W_ii = q * Eg * (G_ii - R_auger)
    return W_relax + W_srh + W_ii
