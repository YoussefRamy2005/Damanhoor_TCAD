from typing import List
from .Grid_Manager import GridManager
from .Device_Manager import PhysicsManager
from .mesh_gen import MeshGenerator
from Plotting import Visualizer

class DeviceMesher(GridManager, PhysicsManager, MeshGenerator, Visualizer):
    def __init__(self):
        self.x_lines = []
        self.y_lines = []
        self.nodes = []
        self.elements = []
        self.regions = []
        self.doping_regions = []
        self.edges = []
        self.contacts = []

        ## Initialize lists for interfaces & boundaries
        self.interface_nodes: List[int] = []
        self.Outer_boundary_nodes: List[int] = []
        self.contact_nodes = []

        self.interface_edges = []
        self.Outer_boundary_edges = []