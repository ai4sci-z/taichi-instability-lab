from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from recover_fixed_time_postprocessing import recover_output
from run_fixed_time import sha256


class RecoveryTests(unittest.TestCase):
    @staticmethod
    def _write_state(path: Path, nx: int, ny: int) -> None:
        conserved = np.zeros((nx, ny, 4), dtype=np.float64)
        conserved[..., 0] = 2.0
        conserved[..., 1] = 0.5
        conserved[..., 2] = -0.25
        conserved[..., 3] = 5.0
        np.savez(
            path,
            conserved=conserved,
            x=(np.arange(nx, dtype=np.float64) + 0.5) * (0.5 / nx),
            y=-0.75 + (np.arange(ny, dtype=np.float64) + 0.5) * (1.5 / ny),
        )

    def test_recovers_comparison_without_changing_npz_or_summary(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            root = Path(raw_directory)
            output = root / "output"
            reference_dir = root / "reference"
            output.mkdir()
            reference_dir.mkdir()
            candidate = output / "rayleigh_taylor_final.npz"
            reference = reference_dir / "rayleigh_taylor_final.npz"
            self._write_state(candidate, 3, 9)
            self._write_state(reference, 6, 18)
            summary = {
                "status": "ok",
                "nx": 3,
                "ny": 9,
                "gamma": 1.4,
                "simulation_time": 2.0,
                "completed_steps": 42,
            }
            (output / "rayleigh_taylor_summary.json").write_text(
                json.dumps(summary), encoding="utf-8"
            )
            manifest = {
                "status": "failed",
                "error_type": "KeyError",
                "error": "dx is not a file in the archive",
                "solver": "rayleigh-taylor",
                "solver_exit_code": 0,
                "nx": 3,
                "ny": 9,
                "target_time": 2.0,
                "reference_npz": str(reference),
                "reference_evidence": {
                    "npz_sha256": sha256(reference),
                    "gamma": 1.4,
                },
            }
            (output / "fixed_time_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            immutable_hashes = {
                "candidate": sha256(candidate),
                "summary": sha256(output / "rayleigh_taylor_summary.json"),
                "reference": sha256(reference),
            }

            recovery = recover_output(output)

            recovered_manifest = json.loads(
                (output / "fixed_time_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(recovery["status"], "ok")
            self.assertEqual(recovered_manifest["status"], "ok")
            self.assertTrue(
                recovered_manifest["comparison_recovered_without_solver_rerun"]
            )
            prior = recovered_manifest["postprocessing_recovery_history"][0][
                "recovered_manifest_state"
            ]
            self.assertEqual(prior["status"], "failed")
            self.assertEqual(prior["error_type"], "KeyError")
            self.assertEqual(sha256(candidate), immutable_hashes["candidate"])
            self.assertEqual(
                sha256(output / "rayleigh_taylor_summary.json"),
                immutable_hashes["summary"],
            )
            self.assertEqual(sha256(reference), immutable_hashes["reference"])


if __name__ == "__main__":
    unittest.main()
