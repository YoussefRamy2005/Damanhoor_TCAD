"""Small n-MOSFET used by the hydrodynamic solver tests and example."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Mesh.mesher import DeviceMesher
from Mesh.Property_Assigner import PropertyAssigner
from Mesh.Interface_handling import InterfaceHandler
from solver.tcad_adapter import TCADDataAdapter


def build_short_nmos(physics_engine, L=0.5, h_fine=0.01, quiet=True):
    """0.5 um n-MOSFET: N+ source/drain 1e20, P body 1e17, tox = 10 nm."""
    import contextlib, io
    sink = io.StringIO() if quiet else None
    ctx = contextlib.redirect_stdout(sink) if quiet else contextlib.nullcontext()
    with ctx:
        m = DeviceMesher()
        xs, xd, W = 0.3, 0.3 + L, 0.6 + L
        m.add_x_region(start=0.0, end=xs, h1=h_fine, method='erfc', center=xs, h_max=0.05, encroach=2.0)
        m.add_x_region(start=xs, end=xs + L / 2, h1=h_fine, method='erfc', center=xs, h_max=0.05, encroach=2.0)
        m.add_x_region(start=xs + L / 2, end=xd, h1=h_fine, method='erfc', center=xd, h_max=0.05, encroach=2.0)
        m.add_x_region(start=xd, end=W, h1=h_fine, method='erfc', center=xd, h_max=0.05, encroach=2.0)
        m.add_y_region(start=-0.01, end=0.0, h1=0.0025, ratio=1.0)
        m.add_y_region(start=0.0, end=0.4, h1=0.002, method='erfc', center=0.0, h_max=0.08, encroach=3.0)

        m.add_device_region(name="Oxide", x_min=xs, x_max=xd, y_min=-0.01, y_max=0.0, color="lightblue")
        m.add_device_region(name="Silicon", x_min=0.0, x_max=W, y_min=0.0, y_max=0.4, color="lightcoral")

        m.add_doping_region(doping_type='P', conc=1e17, profile='UNIFORM', x_min=0.0, x_max=W, y_min=0.0, y_max=0.4)
        m.add_doping_region(doping_type='N', conc=1e20, profile='UNIFORM', x_min=0.0, x_max=xs, y_min=0.0, y_max=0.08)
        m.add_doping_region(doping_type='N', conc=1e20, profile='UNIFORM', x_min=xd, x_max=W, y_min=0.0, y_max=0.08)

        m.add_contact("Source", x_min=0.0, x_max=xs, y_min=0.0, y_max=0.0, type='ohmic')
        m.add_contact("Drain", x_min=xd, x_max=W, y_min=0.0, y_max=0.0, type='ohmic')
        m.add_contact("Gate", x_min=xs, x_max=xd, y_min=-0.01, y_max=-0.01, type='schottky')
        m.add_contact("Bulk", x_min=0.0, x_max=W, y_min=0.4, y_max=0.4, type='ohmic')

        m.generate_nodes(); m.generate_elements(); m.generate_edges()
        PropertyAssigner(mesh=m, physics_engine=physics_engine).assign_properties()
        InterfaceHandler(mesh=m).process_interfaces()
        adapter = TCADDataAdapter(mesher_obj=m)
    return m, adapter
