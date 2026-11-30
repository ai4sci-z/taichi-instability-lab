from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from openfoam_bridge import export_taichi_npz, read_openfoam_case
import pinn_foam
from pinn_kh_case import CASE_CONFIG, initial_primitive_numpy


class PinnFoamContractTests(unittest.TestCase):
    def make_case(self, root: Path, nx: int = 4, ny: int = 4):
        x = (np.arange(nx, dtype=np.float64) + 0.5) * CASE_CONFIG["lx"] / nx
        y = (np.arange(ny, dtype=np.float64) + 0.5) * CASE_CONFIG["ly"] / ny
        xx, yy = np.meshgrid(x, y, indexing="ij")
        fields = initial_primitive_numpy(xx, yy)
        source = root / "initial.npz"
        np.savez_compressed(source, x=x, y=y, simulation_time=np.asarray(0.0), **fields)
        case_dir = root / "case"
        export_taichi_npz(
            source,
            case_dir,
            case_kind="kelvin_helmholtz",
            gamma=CASE_CONFIG["gamma"],
            time_value=0.0,
        )
        return case_dir, read_openfoam_case(case_dir, time_name="0")

    def test_accepts_exact_training_problem(self):
        with tempfile.TemporaryDirectory() as temporary:
            case_dir, case = self.make_case(Path(temporary))
            gamma, source = pinn_foam.resolve_case_gamma(case_dir, None)
            self.assertEqual(source, "taichiBridge.json")
            self.assertAlmostEqual(gamma, CASE_CONFIG["gamma"])
            errors = pinn_foam.validate_initial_case(case)
            self.assertEqual(set(errors), {"density", "pressure", "velocity_x", "velocity_y"})
            self.assertLessEqual(max(errors.values()), 1.0e-15)

    def test_native_case_requires_explicit_gamma_without_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            case_dir, _ = self.make_case(Path(temporary))
            (case_dir / "constant" / "taichiBridge.json").unlink()
            with self.assertRaisesRegex(ValueError, "do not declare gamma"):
                pinn_foam.resolve_case_gamma(case_dir, None)
            gamma, source = pinn_foam.resolve_case_gamma(case_dir, CASE_CONFIG["gamma"])
            self.assertEqual(source, "command_line")
            self.assertAlmostEqual(gamma, CASE_CONFIG["gamma"])

    def test_rejects_conflicting_gamma_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            case_dir, _ = self.make_case(Path(temporary))
            with self.assertRaisesRegex(ValueError, "conflicts"):
                pinn_foam.resolve_case_gamma(case_dir, 1.4)
            metadata_path = case_dir / "constant" / "taichiBridge.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["gamma"] = "not-a-number"
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must be numeric"):
                pinn_foam.resolve_case_gamma(case_dir, None)

    def test_rejects_nonuniform_or_incomplete_mesh(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, case = self.make_case(Path(temporary))
            for name, points, message in (
                (
                    "nonuniform",
                    np.where(
                        np.isclose(case.mesh.points[:, 0], 0.75),
                        0.70,
                        case.mesh.points[:, 0],
                    ),
                    "uniform",
                ),
                (
                    "incomplete",
                    case.mesh.points[:, 0] * 0.9,
                    "complete x domain",
                ),
            ):
                with self.subTest(name=name):
                    changed_points = case.mesh.points.copy()
                    changed_points[:, 0] = points
                    changed_mesh = dataclasses.replace(case.mesh, points=changed_points)
                    changed_case = dataclasses.replace(case, mesh=changed_mesh)
                    with self.assertRaisesRegex(ValueError, message):
                        pinn_foam.validate_initial_case(changed_case)

    def test_rejects_wrong_mesh_and_field_boundary_conditions(self):
        with tempfile.TemporaryDirectory() as temporary:
            case_dir, case = self.make_case(Path(temporary))
            boundary = {name: dict(config) for name, config in case.mesh.boundary.items()}
            boundary["left"]["type"] = "patch"
            changed_mesh = dataclasses.replace(case.mesh, boundary=boundary)
            with self.assertRaisesRegex(ValueError, "paired cyclic"):
                pinn_foam.validate_initial_case(dataclasses.replace(case, mesh=changed_mesh))

            rho_path = case_dir / "0" / "rho"
            text = rho_path.read_text(encoding="utf-8")
            marker = "bottom\n    {\n        type fixedValue;"
            self.assertIn(marker, text)
            rho_path.write_text(
                text.replace(marker, "bottom\n    {\n        type zeroGradient;", 1),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "rho/bottom: expected fixedValue"):
                pinn_foam.validate_initial_case(case)

    def test_auto_dispatches_causal_checkpoint_to_v2_cli(self):
        v1_failure = mock.Mock(returncode=2, stdout="", stderr='{"status":"failed"}\n')
        v2_metadata = {
            "schema_version": 2,
            "method": "causal-curriculum-reference-free-physics-informed-neural-network-v2",
            "trained_time_max": 0.1,
            "completed_stage_index": 2,
        }
        v2_success = mock.Mock(
            returncode=0, stdout=json.dumps(v2_metadata), stderr=""
        )
        with mock.patch.object(
            pinn_foam.subprocess, "run", side_effect=(v1_failure, v2_success)
        ) as run:
            selected = pinn_foam.resolve_pinn_implementation(
                Path("model.pt"), "auto", python_executable="python-test"
            )
        self.assertEqual(selected["name"], "causal-v2")
        self.assertEqual(selected["trained_time_max"], 0.1)
        self.assertEqual(run.call_count, 2)
        command = pinn_foam.build_prediction_command(
            selected, Path("model.pt"), Path("grid.npz"), 0.1,
            Path("prediction.npz"), "cpu"
        )
        self.assertEqual(Path(command[1]).name, "pinn_kh_causal.py")
        self.assertIn("predict", command)

    def test_explicit_v1_dispatch_validates_method_and_schema(self):
        metadata = {
            "schema_version": 1,
            "method": "reference-free-physics-informed-neural-network",
            "validity_scope": {"t": [0.0, 0.5]},
        }
        success = mock.Mock(returncode=0, stdout=json.dumps(metadata), stderr="")
        with mock.patch.object(pinn_foam.subprocess, "run", return_value=success):
            selected = pinn_foam.resolve_pinn_implementation(
                Path("model.pt"), "v1", python_executable="python-test"
            )
        self.assertEqual(selected["schema_version"], 1)
        self.assertEqual(selected["trained_time_max"], 0.5)
        self.assertEqual(selected["script"].name, "pinn_kh.py")

    def test_dispatch_rejects_unknown_or_malformed_checkpoint(self):
        failure = mock.Mock(returncode=2, stdout="", stderr="not this method\n")
        malformed = mock.Mock(returncode=0, stdout="not-json", stderr="")
        with mock.patch.object(
            pinn_foam.subprocess, "run", side_effect=(failure, malformed)
        ):
            with self.assertRaisesRegex(ValueError, "not supported"):
                pinn_foam.resolve_pinn_implementation(
                    Path("unknown.pt"), "auto", python_executable="python-test"
                )

    def test_dispatch_rejects_false_method_claim(self):
        metadata = {
            "schema_version": 2,
            "method": "reference-free-physics-informed-neural-network",
            "trained_time_max": 0.5,
        }
        success = mock.Mock(returncode=0, stdout=json.dumps(metadata), stderr="")
        with mock.patch.object(pinn_foam.subprocess, "run", return_value=success):
            with self.assertRaisesRegex(ValueError, "not supported"):
                pinn_foam.resolve_pinn_implementation(
                    Path("model.pt"), "causal-v2", python_executable="python-test"
                )


if __name__ == "__main__":
    unittest.main()
