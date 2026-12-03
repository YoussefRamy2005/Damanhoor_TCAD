import math

import numpy as np
from scipy.sparse import coo_matrix

from Physics.constants import ELEMENTARY_CHARGE


def calculate_edge_transmissibilities(mesher):
    """Return one Poisson transmissibility (F/cm) per edge, in mesh order.

    Mesh lengths are in µm and triangle permittivities are in F/m.
    """

    # Allocate one coefficient per primal edge in mesh order.
    edge_transmissibility = np.zeros(len(mesher.edges), dtype=float)

    for edge_index, edge in enumerate(mesher.edges):

        primal_length = edge["primal_length"]

        if not math.isfinite(primal_length) or primal_length <= 0:
            raise ValueError("Primal edge length must be positive.")

        if not edge["dual_contributions"]:
            raise ValueError(f"Edge {edge['id']} is missing its dual geometry.")

        # Use each triangle's part of the dual face with its own permittivity.
        weighted_dual_length = 0.0
        contribution_magnitude = 0.0
        maximum_epsilon = 0.0

        for contribution in edge["dual_contributions"]:

            triangle_id = contribution["triangle_id"]
            triangle = mesher.elements[triangle_id]
            epsilon = triangle["epsilon"] * 1e-2  # F/m to F/cm
            dual_length = contribution["length"]

            if not math.isfinite(epsilon) or epsilon <= 0:
                raise ValueError(f"Triangle {triangle_id} has an invalid permittivity.")

            if not math.isfinite(dual_length):
                raise ValueError(f"Edge {edge['id']} has an invalid dual length.")

            weighted_contribution = epsilon * dual_length
            weighted_dual_length += weighted_contribution
            contribution_magnitude += abs(weighted_contribution)
            maximum_epsilon = max(maximum_epsilon, epsilon)

        # A negative total produces a non-monotone two-point stencil. Allow
        # roundoff when opposite signed contributions cancel on a valid mesh.
        tolerance = 1e-12 * max(contribution_magnitude, maximum_epsilon * primal_length)

        if weighted_dual_length < -tolerance:
            raise ValueError(f"Edge {edge['id']} has negative Poisson transmissibility. Improve the local triangulation.")

        # Both lengths are in µm, so the transmissibility stays in F/cm.
        edge_transmissibility[edge_index] = max(weighted_dual_length, 0.0) / primal_length

    return edge_transmissibility


def assemble_poisson_matrix(mesher, edge_transmissibility):
    """Assemble the integrated Poisson matrix in F/cm before boundary conditions."""

    # Get the total number of nodes and edges
    number_of_nodes = len(mesher.nodes)
    number_of_edges = len(mesher.edges)

    edge_transmissibility = np.asarray(edge_transmissibility, dtype=float)

    if edge_transmissibility.shape != (number_of_edges,):
        raise ValueError("The number of transmissibility values must match the number of edges.")

    if not np.all(np.isfinite(edge_transmissibility) & (edge_transmissibility >= 0)):
        raise ValueError("Poisson transmissibilities must be finite and nonnegative.")

    # Collect row, column and value triplets for sparse assembly.
    row_indices = []
    column_indices = []
    coefficient_values = []

    # Loop through each generated edge
    for edge_index, edge in enumerate(mesher.edges):

        # Get the two node IDs connected by this edge
        node_1, node_2 = edge["nodes"]

        # Get the transmissibility of the edge
        transmissibility = edge_transmissibility[edge_index]

        # Add T*(phi_1 - phi_2) to the first nodal balance.
        row_indices.extend([node_1, node_1])
        column_indices.extend([node_1, node_2])
        coefficient_values.extend([transmissibility, -transmissibility])

        # Add the opposite flux to the second row so the shared face cancels in a device-wide
        # balance.
        row_indices.extend([node_2, node_2])
        column_indices.extend([node_1, node_2])
        coefficient_values.extend([-transmissibility, transmissibility])

    # Build the sparse matrix using the collected entries
    poisson_matrix = coo_matrix(
        (coefficient_values, (row_indices, column_indices)),
        shape=(number_of_nodes, number_of_nodes)
    )

    # Convert to CSR so entries contributed by multiple faces are added into the same row and
    # column.
    poisson_matrix = poisson_matrix.tocsr()

    # Remove stored zeros, including edges with zero transmissibility
    poisson_matrix.eliminate_zeros()

    return poisson_matrix


def assemble_poisson_charge(mesher, state):
    """Return the node control-volume charge, in C/cm of device depth."""

    if state.mesher is not mesher:
        raise ValueError("The device state must belong to the supplied mesh.")

    # Mobile charge occupies only the semiconductor part of a control volume.
    # The net dopant contribution is already integrated, in cm^-1.
    mobile_charge = (state.p - state.n) * state.semiconductor_area

    # Multiply the integrated carrier and dopant counts by q to obtain C/cm of device depth.
    return ELEMENTARY_CHARGE * (mobile_charge + state.net_doping_integral)


def final_poisson_assembly(mesher, state):
    """Build the direct-potential system with interior charge rows and fixed contact voltages."""

    # Calculate the edge transmissibilities
    edge_transmissibility = calculate_edge_transmissibilities(mesher)

    # Assemble the Poisson matrix before boundary conditions
    poisson_matrix = assemble_poisson_matrix(mesher, edge_transmissibility)

    # Assemble the integrated charge vector
    right_hand_side = assemble_poisson_charge(mesher, state)

    # Convert to LIL format for replacing complete rows
    poisson_matrix = poisson_matrix.tolil()

    # For a prescribed node, replace its charge balance with a voltage equation.
    for node_id, prescribed_potential in state.potential_bc.items():

        # Replace the entire row with a single diagonal coefficient
        poisson_matrix.rows[node_id] = [node_id]
        poisson_matrix.data[node_id] = [1.0]

        # Replace the charge balance with the prescribed potential
        right_hand_side[node_id] = prescribed_potential

    # Return the matrix in CSR format for solving
    poisson_matrix = poisson_matrix.tocsr()

    return poisson_matrix, right_hand_side
