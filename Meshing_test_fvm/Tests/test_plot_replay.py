from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from Examples.MOSCAP import build_moscap_mesh
from Examples.MOSFET import run_mosfet
from Examples.PN import build_pn_mesh
from Meshing_FVM.main import main as run_example
from Plot import main_plot, save_data


class PlotReplayTests(unittest.TestCase):

    def test_small_example_mesh_scale_is_applied(self):
        for make_mesh in (build_pn_mesh, build_moscap_mesh):
            with self.subTest(example=make_mesh.__name__):
                regular = make_mesh(structured=True)
                coarse = make_mesh(structured=True, mesh_scale=2.0)
                self.assertLess(len(coarse.nodes), len(regular.nodes))

    def test_mosfet_launcher_uses_the_example_voltage_and_step_defaults(self):
        options = ["mosfet", "--mesh-scale", "4", "--no-show", "--quiet"]

        with TemporaryDirectory() as folder:
            archive = Path(folder) / "latest_run.npz"

            # Change the example's defaults and launch without voltage or step flags.
            with patch.object(save_data, "LATEST_RUN", archive), patch.object(run_mosfet, "__defaults__", (0.05, 0.75, 2, 3)):
                with redirect_stdout(StringIO()) as output:
                    run_example(options)

            # The gate ramp has three intervals and the drain holds its configured voltage.
            points = save_data.load_simulation(archive)["sweep_results"]
            requested_voltages = [point["voltage"] for point in points if point["requested"]]
            self.assertEqual(requested_voltages, [0.0, 0.25, 0.5, 0.75])
            self.assertTrue(all(point["state_data"].applied_voltages["DRAIN"] == 0.05 for point in points))
            self.assertIn("Setup on DRAIN from 0 to 0.05 V in 2 requested steps.", output.getvalue())

    def test_default_plotter_uses_the_latest_mosfet_bias(self):
        options = ["mosfet", "--setup-voltage", "0.05", "--setup-steps", "4", "--steps", "16",
                   "--mesh-scale", "4", "--no-show", "--quiet"]

        # Use a temporary archive so this test leaves the user's latest run available.
        with TemporaryDirectory() as folder:
            archive = Path(folder) / "latest_run.npz"
            currents = []

            with patch.object(save_data, "LATEST_RUN", archive), patch.object(main_plot, "LATEST_RUN", archive):
                for gate in (1.5, 2.0):
                    with redirect_stdout(StringIO()):
                        run_example([*options, "--stop-voltage", str(gate)])

                    # Inspect the state used to draw the figures without opening a window.
                    with patch.object(main_plot, "generate_plots", return_value={}) as plot, redirect_stdout(StringIO()):
                        main_plot.run_post_processing(["--no-show", "--plots", "currents"])

                    _, points = plot.call_args.args
                    point = points[plot.call_args.kwargs["bias_index"]]
                    self.assertEqual(point["state_data"].applied_voltages["GATE"], gate)
                    currents.append(point["terminal_currents"]["DRAIN"])

            self.assertGreater(currents[1], currents[0])
