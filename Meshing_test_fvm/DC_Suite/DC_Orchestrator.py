import math


class MultiSweep:
    """Generate a family of curves with one contact fixed per curve."""

    def __init__(self, sweeper):

        # Reuse the single-sweep driver for each setup and measurement ramp.
        self.sweeper = sweeper

    def extract_family_of_curves(self, stepped_contact, step_values, swept_contact, sweep_range,
                                 *, setup_steps=8, sweep_steps=20, **sweep_options):

        # Use one contact to define the curve and a different one as its sweep axis.
        stepped_contact, swept_contact = stepped_contact.upper(), swept_contact.upper()

        if stepped_contact == swept_contact:
            raise ValueError("A family of curves needs two different contacts.")

        # Use each fixed bias as a unique key in the resulting curve family.
        fixed_voltages = list(step_values)

        if len(fixed_voltages) != len(set(fixed_voltages)) or not all(map(math.isfinite, fixed_voltages)):
            raise ValueError("Family bias values must be finite and unique.")

        if not fixed_voltages:
            return {}

        # Each curve starts from a known baseline, independent of the previous curve.
        equilibrium = self.sweeper.run_sweep(stepped_contact, 0.0, 0.0, 0, **sweep_options)[-1]["state_data"]
        start, stop = sweep_range
        family = {}

        for voltage in fixed_voltages:
            # Finish the fixed-terminal ramp before measuring this curve.
            setup = self.sweeper.run_sweep(stepped_contact, 0.0, voltage, setup_steps,
                                           initial_state=equilibrium, **sweep_options)

            if setup[-1]["voltage"] != voltage:
                raise RuntimeError(f"Could not establish {stepped_contact} = {voltage:g} V for the curve family.")

            # Take the measurement from the established fixed-bias solution for this curve.
            family[voltage] = self.sweeper.run_sweep(swept_contact, start, stop, sweep_steps,
                                                    initial_state=setup[-1]["state_data"], **sweep_options)

        return family
