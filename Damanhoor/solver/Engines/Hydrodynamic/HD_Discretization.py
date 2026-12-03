"""
Edge discretization of the Energy Balance / Hydrodynamic transport model.

Governing equations (ATLAS User's Manual, Section 3.4.1, Boltzmann statistics,
steady state, lambda* = 1):

    Electrons
        J_n = q mu_n [ u_n grad(n) + (1 + xi_n) n grad(u_n) - n grad(psi) ]      (3-130, 3-135, 3-137)
        S_n = -K_n grad(T_n) - (k delta_n / q) J_n T_n                            (3-131)
        div S_n = J_n . E - W_n                                                   (3-129)
    Holes
        J_p = -q mu_p [ u_p grad(p) + (1 + xi_p) p grad(u_p) + p grad(psi) ]      (3-133, 3-142, 3-144)
        S_p = -K_p grad(T_p) + (k delta_p / q) J_p T_p                            (3-134)
        div S_p = J_p . E - W_p                                                   (3-132)

    with u = k T / q (the carrier thermal voltage), delta = 5/2 + xi (3-150),
    K = q c mu (k/q)^2 delta T (3-139 with Delta = delta), xi = KSN / KSP.

(The ATLAS equations are written with energies in eV; here they are multiplied by q
so that S is in W/cm^2 and the energy residual in W/cm^3.)

Current discretization - generalized Scharfetter-Gummel
-------------------------------------------------------
Along an edge i -> j of length h, the carrier temperature in the diffusion
coefficient is frozen at its edge average u_bar, and the effective potential
psi_eff = psi -/+ (1 + xi) u is taken linear. The current is then the classical
Scharfetter-Gummel flux with VT -> u_bar:

    J_n = (q mu u_bar / h) [ n_j B(d_n) - n_i B(-d_n) ],  d_n = (dpsi - (1+xi) du) / u_bar
    J_p = (q mu u_bar / h) [ p_i B(d_p) - p_j B(-d_p) ],  d_p = (dpsi + (1+xi) du) / u_bar

which reduces exactly to the drift-diffusion engines when T = T_L.

Energy flux discretization - exponential fitting
------------------------------------------------
Writing the energy flux as a convection-diffusion flux for the variable u,

    S = -D_u du/dx + v u,   D_u = delta q mu c_bar u_bar,   v = delta q Gamma

(Gamma is the particle flux: -J_n/q for electrons, +J_p/q for holes) and assuming
S and the coefficients constant along the edge gives the exponentially fitted
(Scharfetter-Gummel type) energy flux

    S = (D_u / h) [ B(P) u_i - B(-P) u_j ],   P = -Gamma h / (mu c_bar u_bar)

which is upwinded automatically when convection dominates (|P| >> 1) and reduces
to central heat conduction when |P| << 1.

Joule heating J.E is integrated over the two half-edges of the box:
each end node receives H/2 with H = -J dpsi (W/cm^2 per unit edge cross section).

All functions here are analytic in their arguments so that the Jacobian can be
obtained to machine precision with the complex-step method.
"""
import numpy as np
from Physics import constants


def bernoulli_cs(x):
    """
    Complex-step safe Bernoulli function B(x) = x / (exp(x) - 1).
    Branch selection uses the real part only, so derivatives obtained with a
    tiny imaginary perturbation are exact.
    """
    x = np.asarray(x)
    xr = x.real
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        taylor = 1.0 - x / 2.0 + x * x / 12.0 - x ** 4 / 720.0 + x ** 6 / 30240.0
        pos = x * np.exp(-x) / (-np.expm1(-x))   # stable for x > 0
        neg = x / np.expm1(x)                    # stable for x < 0
        out = np.where(np.abs(xr) < 1e-3, taylor, np.where(xr > 0, pos, neg))
    return out


def carrier_edge_fluxes(psi_i, psi_j, c_i, c_j, T_i, T_j, mu_e, h, carrier,
                        xi, hydrodynamic, mobility_fn=None):
    """
    Edge current density J (A/cm^2, positive in the i -> j direction), energy
    flux S (W/cm^2, positive i -> j) and Joule heating H = -J * dpsi (W/cm^2)
    for one carrier type on a set of edges.

    mu_e         : low-field (or lagged field dependent) edge mobility, cm^2/Vs
    carrier      : 'n' or 'p'
    xi           : scattering-law exponent (KSN / KSP)
    hydrodynamic : whether this carrier has a temperature equation
    mobility_fn  : mu(mu_e, T_edge) for hydrodynamic carriers (complex-step safe)
    """
    q = constants.q
    kB = constants.K_B
    u_i = kB * T_i
    u_j = kB * T_j
    u_bar = 0.5 * (u_i + u_j)
    dpsi = psi_j - psi_i
    du = u_j - u_i

    if hydrodynamic and mobility_fn is not None:
        mu = mobility_fn(mu_e, 0.5 * (T_i + T_j))
    else:
        mu = mu_e + 0.0 * T_i

    pref = q * mu * u_bar / h
    if carrier == 'n':
        d = (dpsi - (1.0 + xi) * du) / u_bar
        J = pref * (c_j * bernoulli_cs(d) - c_i * bernoulli_cs(-d))
        gamma = -J / q
    else:
        d = (dpsi + (1.0 + xi) * du) / u_bar
        J = pref * (c_i * bernoulli_cs(d) - c_j * bernoulli_cs(-d))
        gamma = J / q

    H = -J * dpsi

    if hydrodynamic:
        delta = 2.5 + xi
        c_bar = 0.5 * (c_i + c_j) + 1e-30
        D_u = delta * q * mu * c_bar * u_bar
        P = -gamma * h / (mu * c_bar * u_bar)
        S = (D_u / h) * (bernoulli_cs(P) * u_i - bernoulli_cs(-P) * u_j)
    else:
        S = 0.0 * J

    return J, S, H


def complex_step_jacobian(fn, inputs, wrt):
    """
    Evaluate a vectorized function and its derivatives with respect to selected
    inputs using the complex-step method.

    fn     : callable(*inputs) -> tuple of output arrays
    inputs : list of real arrays (same length)
    wrt    : list of input positions to differentiate with respect to
    Returns (values, derivs) where values is the tuple of real outputs and
    derivs[k] is a tuple of d(output)/d(inputs[wrt[k]]).
    """
    values = tuple(np.real(v) for v in fn(*inputs))
    derivs = []
    for k in wrt:
        x = inputs[k]
        step = 1e-20 * np.maximum(np.abs(x), 1e-200)
        perturbed = [np.asarray(v, dtype=complex) for v in inputs]
        perturbed[k] = x + 1j * step
        out = fn(*perturbed)
        derivs.append(tuple(np.imag(o) / step for o in out))
    return values, derivs
