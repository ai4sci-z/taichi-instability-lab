from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from run_fixed_time import compare_with_reference
from runnable.checkpointing import atomic_save_checkpoint, load_checkpoint


class CheckpointTests(unittest.TestCase):
    def test_round_trip_and_invalid_state_preserves_last_good_file(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            path = Path(raw_directory) / "latest.npz"
            state = np.arange(8 * 6 * 4, dtype=np.float64).reshape(8, 6, 4)
            config = {
                "solver": "test",
                "nx": 2,
                "gamma": 1.4,
                "target_time": 1.0,
            }
            saved = atomic_save_checkpoint(path, state, 0.25, 7, config)
            loaded, simulation_time, completed_steps, evidence = load_checkpoint(
                path, config
            )

            np.testing.assert_array_equal(loaded, state)
            self.assertEqual(simulation_time, 0.25)
            self.assertEqual(completed_steps, 7)
            self.assertEqual(saved["sha256"], evidence["sha256"])

            good_contents = path.read_bytes()
            invalid_state = state.copy()
            invalid_state[0, 0, 0] = np.nan
            with self.assertRaisesRegex(ValueError, "non-finite"):
                atomic_save_checkpoint(path, invalid_state, 0.5, 8, config)
            self.assertEqual(path.read_bytes(), good_contents)

    def test_resume_rejects_configuration_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            path = Path(raw_directory) / "latest.npz"
            state = np.ones((8, 6, 4), dtype=np.float64)
            atomic_save_checkpoint(
                path,
                state,
                0.25,
                7,
                {"solver": "test", "nx": 2, "target_time": 1.0},
            )
            with self.assertRaisesRegex(ValueError, "target_time"):
                load_checkpoint(
                    path,
                    {"solver": "test", "nx": 2, "target_time": 2.0},
                )


class FixedTimeComparisonTests(unittest.TestCase):
    @staticmethod
    def _write_uniform_state(path: Path, nx: int, ny: int) -> None:
        conserved = np.zeros((nx, ny, 4), dtype=np.float64)
        conserved[..., 0] = 2.0
        conserved[..., 1] = 0.5
        conserved[..., 2] = -0.25
        conserved[..., 3] = 5.0
        np.savez(
            path,
            conserved=conserved,
            x=(np.arange(nx, dtype=np.float64) + 0.5) / nx,
            y=(np.arange(ny, dtype=np.float64) + 0.5) / ny,
            dx=np.asarray(1.0 / nx),
            dy=np.asarray(1.0 / ny),
        )

    @staticmethod
    def _write_rt_state_without_spacing(path: Path, nx: int, ny: int) -> None:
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

    def test_block_averages_whichever_side_is_finer(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            root = Path(raw_directory)
            coarse = root / "coarse.npz"
            fine = root / "fine.npz"
            self._write_uniform_state(coarse, 2, 3)
            self._write_uniform_state(fine, 4, 6)

            candidate_finer = compare_with_reference(fine, coarse, 1.4)
            reference_finer = compare_with_reference(coarse, fine, 1.4)

            self.assertEqual(
                candidate_finer["block_averaged_side"], "candidate"
            )
            self.assertEqual(
                reference_finer["block_averaged_side"], "reference"
            )
            self.assertEqual(candidate_finer["norms"]["rho"]["l2"], 0.0)
            self.assertEqual(reference_finer["norms"]["rho"]["l2"], 0.0)

    def test_infers_missing_rt_spacing_from_uniform_cell_centers(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            root = Path(raw_directory)
            coarse = root / "coarse.npz"
            fine = root / "fine.npz"
            self._write_rt_state_without_spacing(coarse, 3, 9)
            self._write_rt_state_without_spacing(fine, 6, 18)

            comparison = compare_with_reference(coarse, fine, 1.4)

            self.assertEqual(comparison["block_averaged_side"], "reference")
            self.assertEqual(comparison["refinement_ratio"], [2, 2])
            for name, nx, ny in (
                ("candidate_grid", 3, 9),
                ("reference_grid", 6, 18),
            ):
                grid = comparison[name]
                self.assertEqual(grid["dx_source"], "coordinates")
                self.assertEqual(grid["dy_source"], "coordinates")
                self.assertAlmostEqual(grid["dx"], 0.5 / nx)
                self.assertAlmostEqual(grid["dy"], 1.5 / ny)
                self.assertAlmostEqual(grid["x_min_edge"], 0.0)
                self.assertAlmostEqual(grid["x_max_edge"], 0.5)
                self.assertAlmostEqual(grid["y_min_edge"], -0.75)
                self.assertAlmostEqual(grid["y_max_edge"], 0.75)
            self.assertEqual(comparison["norms"]["rho"]["l2"], 0.0)

    def test_rejects_nonuniform_coordinates_when_spacing_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            root = Path(raw_directory)
            candidate = root / "candidate.npz"
            reference = root / "reference.npz"
            self._write_rt_state_without_spacing(candidate, 3, 9)
            self._write_rt_state_without_spacing(reference, 6, 18)
            with np.load(candidate) as data:
                values = {key: data[key] for key in data.files}
            values["x"] = values["x"].copy()
            values["x"][1] += 0.01
            np.savez(candidate, **values)

            with self.assertRaisesRegex(ValueError, "not uniformly spaced"):
                compare_with_reference(candidate, reference, 1.4)

    def test_rejects_missing_spacing_for_single_cell_axis(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            path = Path(raw_directory) / "single-cell.npz"
            self._write_rt_state_without_spacing(path, 1, 3)
            with self.assertRaisesRegex(ValueError, "cannot infer dx"):
                compare_with_reference(path, path, 1.4)

    def test_rejects_stored_spacing_inconsistent_with_coordinates(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            path = Path(raw_directory) / "bad-spacing.npz"
            self._write_uniform_state(path, 3, 9)
            with np.load(path) as data:
                values = {key: data[key] for key in data.files}
            values["dx"] = np.asarray(0.25)
            np.savez(path, **values)

            with self.assertRaisesRegex(ValueError, "inconsistent with coordinates"):
                compare_with_reference(path, path, 1.4)


if __name__ == "__main__":
    unittest.main()
