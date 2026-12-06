import numpy as np
from Physics import constants

def verify_mesh_results(nodes, edges, interface_node_ids):
    print("\n" + "="*70)
    print(" VERIFICATION: ALL NODES & EDGES DATA MAPPING")
    print("="*70)

    # ==========================================
    # 1. Print all nodes
    # ==========================================
    print("\n" + "-"*30 + " ALL NODES " + "-"*30)

    for node in nodes:
        if node.id in interface_node_ids:
            node_type = "INTERFACE NODE"
        # else:
        #     node_type = "BULK/BOUNDARY NODE"

            print(f"\n[{node_type}] (ID: {node.id})")
            print(f"  - Region(s) : {node.region_name}")
            print(f"  - Doping    : {node.doping}")
            print(f"  - Epsilon   : {node.epsilon}")
            print(f"  - Neighbours: {node.neighbour_nodes}")

    # ==========================================
    # 2. Print all edges
    # ==========================================
    print("\n" + "-"*30 + " ALL EDGES " + "-"*30)

    for edge in edges:
        if edge.is_interface:
            edge_type = "INTERFACE EDGE"
        elif edge.is_outer_boundary:
            edge_type = "OUTER BOUNDARY EDGE"
        else:
            edge_type = "BULK EDGE"

        print(f"\n[{edge_type}] (Nodes: {edge.node1} -> {edge.node2})")
        print(
            f"  - Orientation  : "
            f"{'Horizontal (H)' if edge.is_horizontal == 'H' else 'Vertical (V)'}"
        )
        print(f"  - Material(s)  : {edge.edge_material}")
        print(f"  - Epsilon      : {edge.edge_epsilon}")

    print("\n" + "="*70 + "\n")


def verify_payload_results(payload):
    # ==========================================
    # Pre-Solver Sanity Check
    # ==========================================
    print("\n" + "="*50)
    print("  TCAD ADAPTER PAYLOAD SUMMARY ")
    print("="*50)

    print(
        f"Grid Size: {payload['grid']['Nx']} x "
        f"{payload['grid']['Ny']} = {payload['grid']['N_unk']} Nodes"
    )

    physics = payload['physics']

    print("\n--- Node Physics (1D Arrays) ---")

    for key in ['C_net_col', 'eps_x', 'nie_col', 'tau_n_col', 'tau_p_col']:
        arr = physics[key]
        unique_vals = np.unique(arr)

        print(
            f"{key:<12} | Min: {np.min(arr):.2e} | "
            f"Max: {np.max(arr):.2e} | "
            f"Unique Values: {len(unique_vals)}"
        )

        # Print the actual values if there are only a few unique values
        if len(unique_vals) <= 5:
            print(f"             -> Values: {unique_vals}")

    print("\n--- Edge Physics (Staggered Arrays) ---")

    for key in ['eps_x', 'eps_y', 'Dn_x', 'Dn_y', 'mu_n_x', 'mu_n_y']:
        if key in physics:  # Check whether the mobility has been added yet
            arr = physics[key]
            print(
                f"{key:<12} | Min: {np.min(arr):.2e} | "
                f"Max: {np.max(arr):.2e}"
            )

    print("\n--- Boundary Conditions ---")

    contacts = payload.get('contacts')
    if contacts is None:
        contacts = {**payload['ohmic_contacts'], **payload['schottky_contacts']}

    for name, data in contacts.items():
        print(
            f"Contact '{name}' | Voltage: {data['voltage']}V | "
            f"Type: {data['type']} | "
            f"Nodes count: {len(data['nodes'])}"
        )

    print("="*50 + "\n")
