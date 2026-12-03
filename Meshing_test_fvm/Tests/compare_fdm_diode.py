"""Compare a planar 0.7 eV Schottky diode with the sibling FDM checkout."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

import numpy as np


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

    np.savez(output, voltage=voltage, current=current, phi=potential,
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
            np.testing.assert_allclose(fd["voltage"], fv["voltage"], atol=1e-12)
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
