from Solver_FVM.Boundaries.Boundary_Manager import BoundaryManager


"""This file does absolutely nothing, I'll remove it later."""

def initialize_ohmic_contacts(mesher, state, intrinsic_concentration, temperature=300.0):
    """Set the boundary targets before solving. Kept for existing FVM callers."""

    # Apply the existing contact definitions through the boundary manager used by the main solver.
    BoundaryManager(mesher, intrinsic_concentration, temperature).apply_bias(state)
