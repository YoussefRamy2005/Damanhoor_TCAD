import numpy as np
from solver.Engines.rhs_utils import format_silvaco_log

TABLE_WIDTH = 119


def mobility_name(config):
    """Return short display tag for the active field-dependent mobility model."""
    if config.field_dependent_mobility_zak:
        return "zak"
    if config.field_dependent_mobility_quasi:
        return "quasi"
    if config.field_dependent_mobility:
        return "efld"
    return "none"


def format_sf(val):
    return f"{val:.3f}" if val >= 0.01 else f"{val:.2e}"


def format_raw_log(val):
    return f"{val:.2f}" if val < 100.0 else f"{val:.2e}"


def print_header(
    config,
    solving_variable,
    tol_phi,
    tol_n_var,
    tol_p_var,
    rhs_cfg,
    mob_policy,
    ii_policy,
):
    t_phi_log = np.log10(tol_phi) if tol_phi > 0 else -30.0
    t_n_log   = np.log10(tol_n_var) if tol_n_var > 0 else -30.0
    t_p_log   = np.log10(tol_p_var) if tol_p_var > 0 else -30.0

    print(
        f"\nNewton settings: mob={mobility_name(config)} | lin={'ON' if config.linearize_field_mobility else 'OFF'} "
        f"| skip={mob_policy.skip_deriv_iters} | adaptive={'ON' if mob_policy.adaptive_derivs else 'OFF'} "
        f"| ii={'ON' if ii_policy.orig_enabled else 'OFF'}(warm={ii_policy.warmup_iters}) | var={solving_variable}"
    )
    print("prev            psi      n        p        psi_rhs  n_rhs    p_rhs    sf        limit     raw|dln|  mob_d     ii")
    print(
        f"   i      m {t_phi_log:6.2f}*  {t_n_log:6.2f}*  {t_p_log:6.2f}*  "
        f"{rhs_cfg.phi_log:6.2f}*  {rhs_cfg.n_log:6.2f}*  {rhs_cfg.p_log:6.2f}*"
    )
    print("-" * TABLE_WIDTH)


def log_iteration(
    newton,
    err_phi,
    err_n,
    err_p,
    tol_phi,
    tol_n_var,
    tol_p_var,
    rhs,
    rhs_cfg,
    step,
    mob_d_status,
    ii_status,
):
    log_phi     = format_silvaco_log(err_phi, tol_phi)
    log_n       = format_silvaco_log(err_n, tol_n_var)
    log_p       = format_silvaco_log(err_p, tol_p_var)
    log_phi_rhs = format_silvaco_log(rhs.err_phi, rhs_cfg.phi_abs, converged=rhs.phi_ok)
    log_n_rhs   = format_silvaco_log(rhs.err_n, rhs_cfg.n_abs, converged=rhs.n_ok)
    log_p_rhs   = format_silvaco_log(rhs.err_p, rhs_cfg.p_abs, converged=rhs.p_ok)

    print(
        f"{newton:4d}      N  {log_phi:<7}  {log_n:<7}  {log_p:<7}  "
        f"{log_phi_rhs:<7}  {log_n_rhs:<7}  {log_p_rhs:<7}  "
        f"{format_sf(step['step_fraction']):<8}  {step['limit_reason']:<8}  "
        f"{format_raw_log(step['largest_log_step']):<8}  "
        f"{mob_d_status:<8}  {ii_status}"
    )


def log_retry_failure(newton, fail_reason):
    print(f"{newton:4d}      N  RETRY ({fail_reason}) -> mob_d=OFF(fb)")


def log_retry_overshoot(newton, step):
    print(
        f"{newton:4d}      N  RETRY (overshoot: sf={format_sf(step['step_fraction'])}, "
        f"limit={step['limit_reason']}, raw|dln|={format_raw_log(step['largest_log_step'])}) -> mob_d=OFF(fb)"
    )


def log_failure(fail_reason):
    print(f"Newton failed: {fail_reason}.")


def print_footer():
    print("-" * TABLE_WIDTH)
