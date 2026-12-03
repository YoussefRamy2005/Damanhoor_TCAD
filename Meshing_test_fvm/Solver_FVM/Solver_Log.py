import math


class ConsoleLogFile:
    """Copy console text to the run log while keeping the table visible."""

    def __init__(self, console, log_file):

        # Store both destinations so each console line can also be saved in the run log.
        self.console = console
        self.log_file = log_file

    def write(self, value):
        self.console.write(value)
        self.log_file.write(value)
        return len(value)

    def flush(self):

        # Flush both streams so the live iteration appears promptly.
        self.console.flush()
        self.log_file.flush()


class SolverLog:
    """Print Silvaco-style iteration tables using the FVM convergence measures."""

    def __init__(self, stage, potential_tolerance, carrier_tolerance, charge_tolerance):
        self.subiteration = 0
        self.heading = " i     j  m"

        # Show only the potential columns for an equilibrium step. Include both carrier equations
        # for drift-diffusion.
        self.columns = (0, 3) if carrier_tolerance is None else tuple(range(6))
        tolerances = (potential_tolerance, carrier_tolerance, carrier_tolerance,
                      charge_tolerance, carrier_tolerance, carrier_tolerance)
        self.tolerances = [tolerances[column] for column in self.columns]

        # The columns report the measured update and the residual separately.
        print(f"\n{stage}  log10 errors  (* at tolerance)", flush=True)
        print("  psi x [V], psi rhs [C/cm]" + (", carrier x and rhs scaled" if carrier_tolerance is not None else ""), flush=True)
        names = ("psi", "n", "p", "psi", "n", "p")
        measures = ("x", "x", "x", "rhs", "rhs", "rhs")
        print(" " * len(self.heading) + self._columns(names[column] for column in self.columns), flush=True)
        print(self.heading + self._columns(measures[column] for column in self.columns), flush=True)

        # Print the convergence thresholds under the same headings as the measured errors.
        target_columns = [self._value(tolerance, tolerance) for tolerance in self.tolerances]
        print("     target" + self._columns(target_columns), flush=True)
        print("-" * (len(self.heading) + 11 * len(self.columns)), flush=True)

    @staticmethod
    def _columns(values):
        return "".join(f"{value:>11}" for value in values)

    @staticmethod
    def _value(error, tolerance):
        # Leave equations that were not solved in this subiteration blank.
        if error is None:
            return ""

        if not math.isfinite(error):
            return str(error)

        # Apply a floor only to the displayed logarithm. Test the original error against the real
        # tolerance.
        magnitude = math.log10(max(abs(error), 1e-30))
        mark = "*" if abs(error) <= tolerance else ""
        return f"{magnitude:.2f}{mark}"

    def row(self, iteration, method, *, potential=None, electron=None, hole=None,
            charge=None, electron_rhs=None, hole_rhs=None):

        # Number every reported substep and use the same column order as the table header.
        self.subiteration += 1
        errors = (potential, electron, hole, charge, electron_rhs, hole_rhs)
        values = [self._value(errors[column], tolerance) for column, tolerance in zip(self.columns, self.tolerances)]
        print(f"{iteration:2d} {self.subiteration:5d}  {method}" + self._columns(values), flush=True)
