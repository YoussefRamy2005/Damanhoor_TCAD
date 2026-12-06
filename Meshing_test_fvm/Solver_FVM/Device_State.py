from copy import copy

import numpy as np

from Meshing_FVM.Material_DB import MaterialDB
from Physics.constants import UM_TO_CM, UM2_TO_CM2


class DeviceState:
    """Nodal unknowns for an already generated device mesh."""

    def __init__(self, mesher):
        # The mesh maps external node IDs to these dense array indices
        self.mesher = mesher
        self.num_nodes = len(mesher.nodes)

        # Store the three nodal solution fields. Zero here just allocates the arrays.
        self.potential = np.zeros(self.num_nodes, dtype=float)  # V
        self.n = np.zeros(self.num_nodes, dtype=float)          # cm^-3
        self.p = np.zeros(self.num_nodes, dtype=float)          # cm^-3

        # Prescribed contact values are separate from the evolving solution
        self.contact_nodes = np.array([], dtype=int)
        self.potential_bc = {}  # Node ID -> prescribed potential in V
        self.n_bc = {}          # Node ID -> prescribed electrons in cm^-3
        self.p_bc = {}          # Node ID -> prescribed holes in cm^-3

        # Record the bias and model settings together with each solution.
        self.applied_voltages = None
        self.physics_config = None

        # Keep finite-rate exchange targets separate from the fixed ohmic carrier values.
        self.schottky_n = {}    # Node ID -> (exchange velocity * length, reservoir density)
        self.schottky_p = {}

        # Store semiconductor-only control-volume data in centimetre units
        self.semiconductor_area = np.zeros(self.num_nodes)  # cm^2
        self.net_doping_integral = np.zeros(self.num_nodes)  # cm^-1
        total_impurity_integral = np.zeros(self.num_nodes)   # cm^-1

        # Identify which regional area and doping integrals belong in the semiconductor equations.
        semiconductor_regions = {region["id"] for region in mesher.regions
                                 if MaterialDB.get_material(region["material"])["category"] == "SEMICONDUCTOR"}

        for node in mesher.nodes:
            node_id = node["id"]

            # A node can touch both silicon and dielectric. Accumulate only the semiconductor portions here.
            for region_id, area in node["region_areas"].items():
                if region_id in semiconductor_regions:
                    doping = node["region_doping_integrals"][region_id]
                    self.semiconductor_area[node_id] += area * UM2_TO_CM2
                    self.net_doping_integral[node_id] += doping["net"] * UM2_TO_CM2
                    total_impurity_integral[node_id] += (doping["donor"] + doping["acceptor"]) * UM2_TO_CM2

        # Divide by silicon area only when a model needs average concentration.
        active = self.semiconductor_area > 0
        self.net_doping = np.zeros(self.num_nodes)      # cm^-3
        self.total_impurity = np.zeros(self.num_nodes)  # cm^-3
        self.net_doping[active] = self.net_doping_integral[active] / self.semiconductor_area[active]
        self.total_impurity[active] = total_impurity_integral[active] / self.semiconductor_area[active]

        # Reserve the local band-edge shift that the selected physics model will supply.
        self.bandgap_shift = np.zeros(self.num_nodes)  # Unit --> volts, half of the bandgap reduction

        # Surface pair loss is a line source in this 2D cross-section. Divide
        # each exposed silicon edge between the two endpoint control volumes.
        self.surface_length = np.zeros(self.num_nodes)  # cm

        # Collect exposed silicon and silicon/dielectric lengths for surface recombination.
        for edge in mesher.edges:
            if "SEMICONDUCTOR" not in edge["categories"] or edge["contacts"]:
                continue

            if edge["topology"] == "BOUNDARY" or {"OXIDE", "INSULATOR"}.intersection(edge["categories"]):
                self.surface_length[edge["nodes"]] += 0.5 * edge["primal_length"] * UM_TO_CM

    def copy_solution(self):
        """Make an independent solution snapshot on the same prepared mesh."""

        state = copy(self)

        # Bias trials share the fixed mesh and doping data, but own their solution
        # arrays and boundary values so an unsuccessful trial can be discarded.
        state.potential = self.potential.copy()
        state.n = self.n.copy()
        state.p = self.p.copy()

        # Copy the boundary targets with the fields so a trial can change bias independently.
        state.contact_nodes = self.contact_nodes.copy()
        state.potential_bc = self.potential_bc.copy()
        state.n_bc = self.n_bc.copy()
        state.p_bc = self.p_bc.copy()
        state.schottky_n = self.schottky_n.copy()
        state.schottky_p = self.schottky_p.copy()

        if self.applied_voltages is not None:
            state.applied_voltages = self.applied_voltages.copy()

        return state
