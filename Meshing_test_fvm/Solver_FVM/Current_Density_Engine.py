import numpy as np

from Physics.constants import ELEMENTARY_CHARGE, UM_TO_CM
from Solver_FVM.Engines.Gummel.Continuity_Engine import ContinuityEngine
from Solver_FVM.Engines.Transport_Assembly import EdgeTransport


class CurrentDensityEngine:
    """Reconstruct spatial current density from the semiconductor dual-face flows."""

    def __init__(self, mesher, physics_engine):
        self.mesher = mesher
        self.physics = physics_engine
        self.transport = EdgeTransport(mesher, *physics_engine.get_element_diffusivities(mesher))
        self.continuity = ContinuityEngine(edge_nodes=self.transport.endpoints)
        self.triangles = np.array([element["nodes"] for element in mesher.elements], dtype=int).reshape(-1, 3)
        self.semiconductor = np.array([element["category"] == "SEMICONDUCTOR" for element in mesher.elements], dtype=bool)

        # The primal edge points along the normal of its dual face. Sum the signed
        # lengths of the semiconductor portions before forming that face's measure.
        points = np.array([(node["x"], node["y"]) for node in mesher.nodes])
        left, right = self.transport.endpoints.T
        directions = (points[right] - points[left]) / self.transport.lengths[:, None]
        face_lengths = np.bincount(self.transport.side_edges, self.transport.dual_lengths, minlength=len(left))
        face_vectors = directions * (face_lengths * UM_TO_CM)[:, None]

        # Both endpoints use the same orientation. A diagonal whose dual face
        # has zero semiconductor length gives no measurement.
        node_edges = [[] for _ in mesher.nodes]

        for edge in np.flatnonzero(face_lengths > 0.0):
            node_edges[left[edge]].append(edge)
            node_edges[right[edge]].append(edge)

        # Fit J dot (face length * unit normal) to the integrated current on each
        # incident face. Fitting the current directly avoids dividing by short faces.
        self.node_fits = [(node, edges, np.linalg.pinv(face_vectors[edges]))
                          for node, edges in enumerate(node_edges) if edges]

    def calculate_currents(self, state, *, at_nodes=False):
        """Return electron, hole and total x-y currents in A/cm² at nodes or triangle centres."""

        if state.mesher is not self.mesher:
            raise ValueError("The current-density reconstruction and state must use the same mesh.")

        electron_coefficients, hole_coefficients, _, _ = self.transport.calculate(self.physics, state.potential)
        edge_currents = np.zeros((len(self.transport.endpoints), 2))

        # Take the SG flows from the continuity equation and apply the carrier charge in coulombs.
        carriers = (("electron", electron_coefficients, -1), ("hole", hole_coefficients, 1))

        for column, (carrier, coefficients, charge_sign) in enumerate(carriers):
            active, _, _, flow = self.continuity.calculate_edge_flows(state, coefficients, self.physics.thermal_voltage, carrier)
            edge_currents[active, column] = charge_sign * ELEMENTARY_CHARGE * flow

        # Reconstruct both carrier columns together. Nodes without a semiconductor face stay undefined.
        nodal = np.full((self.transport.num_nodes, 2, 2), np.nan)

        for node, edges, fit in self.node_fits:
            nodal[node] = fit @ edge_currents[edges]

        if at_nodes:
            vectors = nodal
        else:
            # The mean of the three vertex values gives the same field at the triangle centre.
            vectors = np.full((len(self.triangles), 2, 2), np.nan)
            vectors[self.semiconductor] = nodal[self.triangles[self.semiconductor]].mean(axis=1)

        electron, hole = vectors[:, :, 0], vectors[:, :, 1]
        return {"n": electron, "p": hole, "total": electron + hole}
