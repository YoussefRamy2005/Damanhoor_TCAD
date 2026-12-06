"""Compare planar Schottky and PN devices and interface transport with the sibling FDM checkout."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

import numpy as np


def interface_diffusivities():
    """Compare a tangential field across two differently doped silicon face portions."""
    from Physics.models_config import PhysicsConfig
    from Physics.physics_engine import PhysicsEngine
    config = PhysicsConfig(doping_dependent_mobility=True, field_dependent_mobility=True)
    physics = PhysicsEngine(config)
    reference = Path.cwd().name == "Damanhoor"
    if reference:
        from Mesh.mesher import DeviceMesher
    else:
        from Meshing_FVM.Device_Mesher import DeviceMesher

    mesh = DeviceMesher()
    mesh.add_x_region(0, 1, 0.5)
    mesh.add_y_region(0, 0.1, 0.1)
    mesh.add_y_region(0.1, 0.4, 0.3)
    if reference:
        mesh.add_device_region("SILICON", 0, 1, 0, 0.4)
    else:
        mesh.add_device_region("BODY", "SILICON", 0, 1, 0, 0.4)
    mesh.add_doping_region("N", 1e15, 0, 1, 0, 0.1)
    mesh.add_doping_region("N", 1e19, 0, 1, 0.1, 0.4)

    # On the horizontal edge from node 3 to 4, the silicon widths are 0.05 and 0.15 µm.
    if reference:
        from Mesh.Property_Assigner import PropertyAssigner
        from Mesh.Interface_handling import InterfaceHandler
        from solver.tcad_adapter import TCADDataAdapter
        from solver.Device_State import DeviceState
        from Physics.state_dependent_models import StateDependentModels
        mesh.generate_nodes()
        mesh.generate_elements()
        mesh.generate_edges()
        PropertyAssigner(mesh, physics).assign_properties()
        InterfaceHandler(mesh).process_interfaces()
        adapter = TCADDataAdapter(mesh)
        state = DeviceState(adapter.get_solver_payload())
        phi = np.array([3 * node.x + 7 * node.y for node in mesh.nodes])
        model = StateDependentModels(state, config, adapter)
        dn, _, dp, _ = model.update_transport_coefficients(phi)
        return [dn[3], dp[3]]

    from Solver_FVM.Engines.Transport_Assembly import EdgeTransport
    mesh.build_mesh()
    phi = np.array([3 * node["x"] + 7 * node["y"] for node in mesh.nodes])
    transport = EdgeTransport(mesh, *physics.get_element_diffusivities(mesh))
    dn, dp, _, _ = transport.calculate(physics, phi)
    edge = next(edge for edge in mesh.edges if list(edge["nodes"]) == [3, 4])
    length_ratio = edge["primal_length"] / edge["dual_length"]
    return [dn[edge["id"]] * length_ratio, dp[edge["id"]] * length_ratio]


def pn_curve():
    from DC_Suite.DC_Sweep import DCSweep
    from Physics.models_config import PhysicsConfig
    from Physics.physics_engine import PhysicsEngine
    reference = Path.cwd().name == "Damanhoor"
    if reference:
        from Mesh.mesher import DeviceMesher
    else:
        from Meshing_FVM.Device_Mesher import DeviceMesher
    mesh = DeviceMesher()
    mesh.add_x_region(0, 2, 0.1)
    mesh.add_y_region(0, 0.2, 0.1)
    if reference:
        mesh.add_device_region("SILICON", 0, 2, 0, 0.2)
    else:
        mesh.add_device_region("BODY", "SILICON", 0, 2, 0, 0.2)
    mesh.add_doping_region("P", 1e15, 0, 1, 0, 0.2)
    mesh.add_doping_region("N", 1e15, 1, 2, 0, 0.2)
    mesh.add_contact("ANODE", x_min=0, x_max=0, y_min=0, y_max=0.2)
    mesh.add_contact("CATHODE", x_min=2, x_max=2, y_min=0, y_max=0.2)
    config = PhysicsConfig(doping_dependent_mobility=True, field_dependent_mobility=True,
                           con_srh_recombination=False, bgn_KLAASSEN=False)
    physics = PhysicsEngine(config)
    if reference:
        from Mesh.Property_Assigner import PropertyAssigner
        from Mesh.Interface_handling import InterfaceHandler
        from solver.tcad_adapter import TCADDataAdapter
        mesh.generate_nodes()
        mesh.generate_elements()
        mesh.generate_edges()
        PropertyAssigner(mesh, physics).assign_properties()
        InterfaceHandler(mesh).process_interfaces()
        sweep = DCSweep(TCADDataAdapter(mesh), "NEWTON", physics)
        points = sweep.run_sweep("ANODE", 0, 0.1, 4, solving_variable="logarithmic")
        voltage, amps = sweep.extract_iv_data(points, "ANODE")
        current = np.asarray(amps) / 0.0014
        phi = points[-1]["state_data"].phi
    else:
        mesh.build_mesh()
        sweep = DCSweep(mesh, physics, "NEWTON", "LOGARITHMIC")
        points = sweep.run_sweep("ANODE", 0, 0.1, 4)
        voltage, current = sweep.extract_iv_data(points, "ANODE")
        phi = points[-1]["state_data"].potential
    return voltage, current, phi


def solve(output):
    # Each checkout has top-level packages named Physics and DC_Suite.
    # Use a fresh interpreter with only the selected checkout on its import path.
    sys.path.insert(0, str(Path.cwd()))
    from DC_Suite.DC_Sweep import DCSweep

    if Path.cwd().name == "Damanhoor":
        sys.path.insert(0, str(Path.cwd() / "test"))
        from test_schottky import SchottkyContactTests
        physics, adapter = SchottkyContactTests().make_diode(v_surf_n=2e6, v_surf_p=1e6)
        with redirect_stdout(StringIO()):
            sweep = DCSweep(adapter, "newton", physics)
            points = sweep.run_sweep("anode", -0.1, 0.1, 4, solving_variable="logarithmic")
            voltage, amps = sweep.extract_iv_data(points, "anode")

        current = np.asarray(amps) / 0.0014  # FDM assumes 14 µm of device depth.
        potential = [point["state_data"].phi for point in points]
    else:
        from Meshing_FVM.Device_Mesher import DeviceMesher
        from Physics.models_config import PhysicsConfig
        from Physics.physics_engine import PhysicsEngine

        mesh = DeviceMesher()
        mesh.add_x_region(0, 1, 0.1)
        mesh.add_y_region(0, 1, 0.1)
        mesh.add_device_region("BODY", "SILICON", 0, 1, 0, 1)
        mesh.add_doping_region("N", 1e16, 0, 1, 0, 1)
        mesh.add_contact("ANODE", "LEFT", 0, 1, "SCHOTTKY", barrier_height=0.7, v_surf_n=2e6, v_surf_p=1e6)
        mesh.add_contact("CATHODE", "RIGHT", 0, 1)
        mesh.build_mesh()

        physics = PhysicsEngine(PhysicsConfig(doping_dependent_mobility=True))
        sweep = DCSweep(mesh, physics, "NEWTON", "LOGARITHMIC")
        points = sweep.run_sweep("ANODE", -0.1, 0.1, 4)
        voltage, current = sweep.extract_iv_data(points, "ANODE")
        potential = [point["state_data"].potential for point in points]

    with redirect_stdout(StringIO()):
        diffusivities = interface_diffusivities()
        pn_voltage, pn_current, pn_phi = pn_curve()
    np.savez(output, voltage=voltage, current=current, phi=potential, interface_D=diffusivities,
             pn_voltage=pn_voltage, pn_current=pn_current, pn_phi=pn_phi,
             n=[point["state_data"].n for point in points], p=[point["state_data"].p for point in points])


def compare():
    root = Path(__file__).resolve().parents[2]
    with TemporaryDirectory() as folder:
        paths = []
        for checkout in ("Damanhoor", "Meshing_test_fvm"):
            archive = Path(folder) / (checkout + ".npz")
            subprocess.run([sys.executable, "-B", __file__, str(archive)], cwd=root / checkout, check=True)
            paths.append(archive)

        with np.load(paths[0]) as fd, np.load(paths[1]) as fv:
            print("Saturated interface Dn,Dp [cm²/s], FDM", fd["interface_D"], "FVM", fv["interface_D"])
            np.testing.assert_allclose(fd["interface_D"], fv["interface_D"], rtol=1e-4)
            np.testing.assert_allclose(fv["pn_voltage"], np.linspace(0, 0.1, 5), atol=1e-12)
            np.testing.assert_allclose(fd["pn_voltage"], fv["pn_voltage"], atol=1e-12)
            pn_error = np.max(np.abs(fv["pn_current"][1:] / fd["pn_current"][1:] - 1))
            pn_phi_error = np.max(np.abs(fv["pn_phi"] - fd["pn_phi"]))
            print(f"PN biased current relative error {pn_error:.6g}, final potential error {pn_phi_error:.6g} V")
            assert pn_error < 0.005 and pn_phi_error < 1e-4
            np.testing.assert_allclose(fv["pn_current"][0], fd["pn_current"][0], atol=1e-15)
            np.testing.assert_allclose(fd["voltage"], fv["voltage"], atol=1e-12)
            np.testing.assert_allclose(fv["voltage"], np.linspace(-0.1, 0.1, 5), atol=1e-12)
            biased = np.abs(fd["voltage"]) > 1e-12
            for key in ("current", "phi", "n", "p"):
                if key == "phi":
                    error = np.max(abs(fv[key] - fd[key]))
                    tolerance = 1e-4  # V
                else:
                    mask = biased if key == "current" else slice(None)
                    error = np.max(abs(fv[key][mask] / fd[key][mask] - 1))
                    tolerance = 0.005
                print(f"{key}: maximum error {error:.6g}, tolerance {tolerance:g}")
                assert error < tolerance, key
            np.testing.assert_allclose(fv["current"][~biased], fd["current"][~biased], atol=1e-15)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        solve(sys.argv[1])
    else:
        compare()
