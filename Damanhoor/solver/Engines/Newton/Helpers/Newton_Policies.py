class MobilityDerivativePolicy:
    """
    Controls field-dependent mobility Jacobian linearization across Newton
    iterations (initial skip count, adaptive enable threshold, and fallback
    retry when exact mobility derivatives cause failure or overshoot).
    """
    def __init__(self, config):
        self.config = config
        self.has_field_mobility = config.has_field_dependent_mobility
        self.allow_mob_derivs = self.has_field_mobility and config.linearize_field_mobility
        self.skip_deriv_iters = config.field_mobility_skip_derivative_iters
        self.adaptive_derivs = self.allow_mob_derivs and config.use_adaptive_field_mobility_derivatives
        self.adaptive_ready = not self.adaptive_derivs
        self.derivs_disabled_after_overshoot = False

    def begin_iter(self, newton):
        """Return (linearize_transport, status_label) for the current iteration."""
        linearize = (
            self.allow_mob_derivs
            and (newton > self.skip_deriv_iters)
            and self.adaptive_ready
            and not self.derivs_disabled_after_overshoot
        )
        if linearize:
            return True, "ON"
        if not self.has_field_mobility:
            return False, "OFF"
        if not self.config.linearize_field_mobility:
            return False, "OFF(cfg)"
        if self.derivs_disabled_after_overshoot:
            return False, "OFF(fb)"
        if newton <= self.skip_deriv_iters:
            return False, "OFF(skip)"
        return False, "OFF(wait)"

    def should_retry_on_failure(self, linearize_transport):
        """Disable adaptive mobility derivatives and signal a clean retry if active."""
        if self.adaptive_derivs and linearize_transport:
            self.derivs_disabled_after_overshoot = True
            return True
        return False

    def should_retry_on_overshoot(self, linearize_transport, step_fraction):
        """Disable adaptive mobility derivatives and signal retry on step overshoot."""
        if self.adaptive_derivs and linearize_transport and step_fraction < 1.0:
            self.derivs_disabled_after_overshoot = True
            return True
        return False

    def update_after_step(self, newton, step, err_phi, err_n, err_p, VT, mob_d_status):
        """Unlock adaptive mobility derivatives once Newton enters the quadratic basin."""
        if (
            self.adaptive_derivs
            and not self.adaptive_ready
            and not self.derivs_disabled_after_overshoot
            and step['step_fraction'] == 1.0
            and err_phi < VT
            and err_n < 0.1
            and err_p < 0.1
            and step['largest_log_step'] < 1.0
        ):
            self.adaptive_ready = True
            if newton >= self.skip_deriv_iters:
                return f"{mob_d_status}->ON"
        return mob_d_status


class ImpactWarmupPolicy:
    """
    Holds impact ionization off during initial warmup iterations until abrupt
    contact voltage steps diffuse into the device, then enables coupled II and
    prevents premature convergence before II has been active.
    """
    def __init__(self, config):
        self.config = config
        self.orig_enabled = bool(config.linear_impact_ionization)
        self.warmup_iters = config.impact_ionization_warmup_iters
        self.active = self.orig_enabled and (self.warmup_iters == 0)
        self.active_this_iter = False

    def begin_iter(self):
        """Update config flag for this iteration and return (active_this_iter, status_label)."""
        self.active_this_iter = self.orig_enabled and self.active
        self.config.linear_impact_ionization = self.active_this_iter
        if not self.orig_enabled:
            return False, "OFF"
        if self.active_this_iter:
            return True, "ON"
        return False, "OFF(warm)"

    def update_after_step(self, newton, x_ok, step, VT, ii_status):
        """Enable impact ionization once the voltage jump has diffused or no-II converged."""
        if self.orig_enabled and not self.active:
            if x_ok or (
                newton >= self.warmup_iters
                and step['step_fraction'] == 1.0
                and step['raw_max_dphi'] < 5.0 * VT
            ):
                self.active = True
                return f"{ii_status}->ON"
        return ii_status

    def can_converge(self):
        """Never declare convergence while impact ionization is still warming up."""
        return (not self.orig_enabled) or self.active_this_iter

    def restore(self):
        """Restore the caller's original impact ionization config flag."""
        self.config.linear_impact_ionization = self.orig_enabled
