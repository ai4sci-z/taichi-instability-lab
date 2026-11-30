from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from openfoam_bridge import export_taichi_npz, read_openfoam_case


ROOT = Path(__file__).resolve().parents[2] / "src" / "taichi_flow" / "_runtime"
HAS_RUNTIME = all(
    importlib.util.find_spec(name) is not None for name in ("taichi", "matplotlib")
)


@unittest.skipUnless(HAS_RUNTIME, "Taichi and matplotlib are required")
class OpenFOAMCouplingIntegrationTests(unittest.TestCase):
    def test_cpu_run_honours_time_controls_and_preserves_input(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "rayleigh_taylor_initial.npz"
            case_dir = root / "input-case"
            output_dir = root / "output"
            nx, ny = 4, 12
            x = (np.arange(nx, dtype=np.float64) + 0.5) * 0.5 / nx
            y = -0.75 + (np.arange(ny, dtype=np.float64) + 0.5) * 1.5 / ny
            xx, yy = np.meshgrid(x, y, indexing="ij")
            density = np.where(yy > 0.0, 2.0, 1.0)
            velocity_x = np.zeros_like(density)
            velocity_y = (
                0.01
                / 4.0
                * (1.0 + np.cos(2.0 * math.pi * xx / 0.5))
                * (1.0 + np.cos(2.0 * math.pi * yy / 1.5))
            )
            pressure = 2.5 - density * yy
            np.savez_compressed(
                source,
                x=x,
                y=y,
                density=density,
                velocity_x=velocity_x,
                velocity_y=velocity_y,
                pressure=pressure,
                simulation_time=np.asarray(0.0),
            )
            export_taichi_npz(
                source,
                case_dir,
                case_kind="rayleigh_taylor",
                gamma=1.4,
                time_value=0.0,
            )
            control = """FoamFile
{
    format ascii;
    class dictionary;
    object controlDict;
}
application taichiFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime 0.02;
deltaT 0.01;
writeControl timeStep;
writeInterval 1;
runTimeModifiable false;
"""
            taichi = f"""FoamFile
{{
    format ascii;
    class dictionary;
    object taichiDict;
}}
solver rt;
maxSteps 10;
cfl 0.5;
arch cpu;
precision f64;
checkEvery 1;
outputDir \"{output_dir}\";
nativeValidation false;
"""
            (case_dir / "system" / "controlDict").write_text(control)
            (case_dir / "system" / "taichiDict").write_text(taichi)
            input_before = {
                name: (case_dir / "0" / name).read_bytes()
                for name in ("rho", "U", "p")
            }
            environment = os.environ.copy()
            environment["MPLCONFIGDIR"] = str(root / "matplotlib-cache")
            completed = subprocess.run(
                [sys.executable, str(ROOT / "taichi_foam.py"), "-case", str(case_dir)],
                cwd=ROOT,
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=120,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout)

            summary = json.loads((output_dir / "coupling_summary.json").read_text())
            self.assertEqual(summary["status"], "ok")
            self.assertEqual(summary["completed_steps"], 2)
            self.assertEqual(summary["simulation_time"], 0.02)
            self.assertEqual(summary["end_time"], 0.02)
            self.assertLessEqual(summary["max_observed_dt"], 0.01)
            self.assertEqual(
                [layer["openfoam_time"] for layer in summary["written_time_layers"]],
                ["0", "0.01", "0.02"],
            )
            for time_name in ("0", "0.01", "0.02"):
                self.assertTrue((output_dir / "openfoam" / time_name / "rho").is_file())
            for name, original in input_before.items():
                self.assertEqual((case_dir / "0" / name).read_bytes(), original)

            final_case = read_openfoam_case(
                output_dir / "openfoam", time_name="latest", gamma=1.4
            )
            with np.load(summary["outputs"]["npz"], allow_pickle=False) as archive:
                np.testing.assert_array_equal(final_case.density, archive["density"])
                np.testing.assert_array_equal(final_case.pressure, archive["pressure"])


if __name__ == "__main__":
    unittest.main()
