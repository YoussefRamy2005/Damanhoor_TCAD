import math

# constants.py

# 1. Universal Constants (Never change)
EPSILON_0 = 8.854187817e-14  # F/cm
K_B = 8.617e-5               # eV/K
q = 1.60218e-19              # C

# Numerical density floor (cm^-3) shared across contacts, solvers, and models.
# Keeps real minority densities intact under extreme doping/temperature (e.g. 1e22 at 200 K,
# 1e21 at 77 K) while staying well inside IEEE-754 float64 normal range for c^2 and (1/c)^2.
CARRIER_FLOOR = 1e-100

# 2. Dynamic Simulation State (Supports Temperature Sweep)
class SimState:
    T = 300.0  # Default initial temperature in Kelvin
    VT = K_B * T  # Default thermal voltage in V
    
    @classmethod
    def update_temperature(cls, new_temp):
        """
        Call this function from your main simulation loop to update 
        the temperature globally across all physical models.
        Example: constants.SimState.update_temperature(350.0)
        """
        if isinstance(new_temp, bool):
            raise ValueError("Temperature must be a finite, positive number in Kelvin.")
        try:
            temp = float(new_temp)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Temperature must be a finite, positive number in Kelvin.") from error
        if not math.isfinite(temp) or temp <= 0.0:
            raise ValueError("Temperature must be a finite, positive number in Kelvin.")

        cls.T = temp
        cls.VT = K_B * temp