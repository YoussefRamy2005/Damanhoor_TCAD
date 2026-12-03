import math

import numpy as np
from scipy.sparse.linalg import spsolve

from Physics.constants import ELEMENTARY_CHARGE, thermal_voltage
from Solver_FVM.Poisson_Assembly import assemble_poisson_charge, assemble_poisson_matrix, calculate_edge_transmissibilities
from Solver_FVM.Solver_Log import SolverLog


def update_equilibrium_carriers(mesher, state, intrinsic_concentration, temperature=300.0, *, reference_voltage=0.0):
    """Update Boltzmann carrier densities in cm^-3 at a common reservoir voltage."""

    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive.")

    if not math.isfinite(intrinsic_concentration) or intrinsic_concentration <= 0:
        raise ValueError("Intrinsic concentration must be finite and positive.")

    vt = thermal_voltage(temperature)

    # Combine the Boltzmann factors in logarithmic form before taking the exponential.
    log_intrinsic = math.log(intrinsic_concentration)

    for node in mesher.nodes:
        node_id = node["id"]

        # Only the silicon portion of the control volume supports carriers.
        if "SEMICONDUCTOR" not in node["categories"]:
            state.n[node_id] = 0.0
            state.p[node_id] = 0.0
            continue

        # Keep the reservoir densities at ohmic contacts.
        if node_id in state.n_bc:
            state.n[node_id] = state.n_bc[node_id]
            state.p[node_id] = state.p_bc[node_id]
            continue

        # At a common reservoir voltage the thermionic targets satisfy detailed balance exactly.
        if node_id in state.schottky_n and state.potential[node_id] == state.potential_bc[node_id]:
            state.n[node_id] = state.schottky_n[node_id][1]
            state.p[node_id] = state.schottky_p[node_id][1]
            continue

        # Read the trial voltage at an unconstrained semiconductor node.
        potential = state.potential[node_id]

        if not math.isfinite(potential):
            raise ValueError(f"Node {node_id} has a non-finite potential.")

        # Both quasi-Fermi levels are fixed by the common reservoir. Bandgap
        # narrowing increases the local intrinsic density for both populations.
        scaled_potential = (potential - reference_voltage) / vt
        local_log_intrinsic = log_intrinsic + state.bandgap_shift[node_id] / vt

        try:
            state.n[node_id] = math.exp(local_log_intrinsic + scaled_potential)
            state.p[node_id] = math.exp(local_log_intrinsic - scaled_potential)
        except OverflowError:
            raise FloatingPointError(f"Carrier calculation overflowed at node {node_id}. "
                                     "The trial potential needs a smaller update.") from None


def calculate_poisson_residual(mesher, state, poisson_matrix, intrinsic_concentration, temperature=300.0,
                               *, reference_voltage=0.0):
    """Return Poisson errors in C/cm at free nodes and in V on prescribed rows."""

    # Update the potential-dependent charge using the current trial potential.
    update_equilibrium_carriers(mesher, state, intrinsic_concentration, temperature,
                                reference_voltage=reference_voltage)

    # Compare integrated displacement and charge while retaining units of C/cm on free rows.
    charge = assemble_poisson_charge(mesher, state)
    residual = poisson_matrix @ state.potential - charge

    # Use a voltage error in place of charge on rows with a prescribed potential.
    for node_id, prescribed in state.potential_bc.items():
        residual[node_id] = state.potential[node_id] - prescribed

    return residual


def assemble_poisson_jacobian(mesher, state, poisson_matrix, temperature=300.0):
    """Add the carrier response at equilibrium or fixed quasi-Fermi levels."""

    if state.mesher is not mesher:
        raise ValueError("The device state must belong to the supplied mesh.")

    # The Poisson residual is A*potential - Q. The carrier derivative is added
    # only over semiconductor area where dn/dphi = n/VT and dp/dphi = -p/VT.
    vt = thermal_voltage(temperature)
    carrier_diagonal = ELEMENTARY_CHARGE * state.semiconductor_area * (state.n + state.p) / vt

    # Add the local charge derivative to the Poisson row diagonal and stamp the fixed voltage rows.
    jacobian = poisson_matrix.tolil(copy=True)
    jacobian.setdiag(poisson_matrix.diagonal() + carrier_diagonal)

    for node_id in state.potential_bc:
        jacobian.rows[node_id] = [node_id]
        jacobian.data[node_id] = [1.0]

    return jacobian.tocsr()


def poisson_newton_step(mesher, state, poisson_matrix, intrinsic_concentration, temperature=300.0,
                        max_potential_step=0.1, *, reference_voltage=0.0):
    """Apply one damped Newton correction to the equilibrium Poisson equation."""

    if not math.isfinite(max_potential_step) or max_potential_step <= 0:
        raise ValueError("The maximum potential step must be finite and positive.")

    # Evaluate the charge and its Jacobian at the same trial potential.
    for node_id, prescribed in state.potential_bc.items():
        state.potential[node_id] = prescribed

    residual = calculate_poisson_residual(mesher, state, poisson_matrix, intrinsic_concentration, temperature,
                                          reference_voltage=reference_voltage)
    jacobian = assemble_poisson_jacobian(mesher, state, poisson_matrix, temperature)

    # Solve for the Newton correction that cancels the current residual to first order.
    correction = spsolve(jacobian, -residual)

    if not np.all(np.isfinite(correction)):
        raise FloatingPointError("The Newton solve produced a non-finite potential correction.")

    # Scale the entire direction when a node would take too large a step.
    largest_correction = np.max(np.abs(correction))
    damping_factor = max_potential_step / max(max_potential_step, largest_correction)
    update = damping_factor * correction
    state.potential += update

    # Keep prescribed voltages exact after applying the damped interior correction.
    for node_id, prescribed in state.potential_bc.items():
        state.potential[node_id] = prescribed
        update[node_id] = 0.0

    update_equilibrium_carriers(mesher, state, intrinsic_concentration, temperature,
                                reference_voltage=reference_voltage)
    return update, damping_factor


def solve_thermal_equilibrium(mesher, state, intrinsic_concentration, temperature=300.0, max_iterations=100,
                              potential_tolerance=1e-8, charge_tolerance=1e-20, max_potential_step=0.1, verbose=True,
                              *, reference_voltage=None, poisson_matrix=None):
    """Solve nonlinear Poisson at zero bias or with one common carrier reservoir voltage."""

    if max_iterations < 1:
        raise ValueError("The maximum number of iterations must be positive.")

    if not all(math.isfinite(value) and value > 0 for value in (potential_tolerance, charge_tolerance)):
        raise ValueError("Convergence tolerances must be finite and positive.")

    if not state.potential_bc:
        raise ValueError("Initialize the prescribed contact values before solving.")

    # In the biased case, a gate can change electrostatic potential without
    # driving a DC current. This solution requires all carrier contacts to agree.
    voltages = state.applied_voltages

    if voltages is None:
        voltages = {contact["name"]: contact["voltage"] for contact in mesher.contacts}

    stage = "init"

    if reference_voltage is None:
        if any(voltage != 0.0 for voltage in voltages.values()):
            raise ValueError("Thermal equilibrium requires zero applied contact bias.")

        reference_voltage = 0.0
    else:
        if not math.isfinite(reference_voltage) or any(
            voltages[contact["name"]] != reference_voltage for contact in mesher.contacts if contact["type"] != "GATE"
        ):
            raise ValueError("Carrier equilibrium requires a common voltage at the carrier contacts.")

        stage = "carrier equilibrium"

    # Use the same geometry for the entire nonlinear solve.
    if poisson_matrix is None:
        transmissibility = calculate_edge_transmissibilities(mesher)
        poisson_matrix = assemble_poisson_matrix(mesher, transmissibility)

    # Separate the voltage constraints from the integrated charge rows for convergence checks.
    contact_mask = np.zeros(state.num_nodes, dtype=bool)
    contact_mask[list(state.potential_bc)] = True
    log = SolverLog(stage, potential_tolerance, None, charge_tolerance) if verbose else None

    for iteration in range(1, max_iterations + 1):
        update, _ = poisson_newton_step(mesher, state, poisson_matrix, intrinsic_concentration, temperature,
                                        max_potential_step, reference_voltage=reference_voltage)

        # Check the residual after the applied update, with the refreshed charge.
        residual = calculate_poisson_residual(mesher, state, poisson_matrix, intrinsic_concentration, temperature,
                                              reference_voltage=reference_voltage)

        if not np.all(np.isfinite(residual)):
            raise FloatingPointError("The Poisson residual contains non-finite values.")

        # Measure the largest voltage update and the largest residual in each type of row.
        maximum_update = np.max(np.abs(update))
        charge_error = np.max(np.abs(residual[~contact_mask]), initial=0.0)
        contact_error = np.max(np.abs(residual[contact_mask]), initial=0.0)

        if log:
            log.row(iteration, "G", potential=maximum_update, charge=charge_error)

        # Potential updates and contact residuals are in V. Poisson error is in C/cm.
        if maximum_update <= potential_tolerance and charge_error <= charge_tolerance and contact_error <= potential_tolerance:
            return {"converged": True, "iterations": iteration, "maximum_update": maximum_update,
                    "maximum_charge_residual": charge_error, "maximum_contact_residual": contact_error}

    raise RuntimeError(f"Equilibrium Poisson did not converge after {max_iterations} iterations. "
                       f"Last update {maximum_update:.3e} V, charge residual {charge_error:.3e} C/cm.")
