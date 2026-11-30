#!/usr/bin/env python3
"""Validate one immutable PINN checkpoint against two held-out CFD grids."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

for _thread_variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_variable] = "2"
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "pinn-validation-mpl")
)

import numpy as np

from evaluate_pinn_reference import (
    REFERENCE_ROLE,
    _atomic_write_json,
    _axis,
    _load_npz,
    _norms,
    _optional_scalar,
    _primitive_fields,
    _scalar,
    _velocity_vector_norms,
    evaluate,
)
from pinn_kh_case import CASE_CONFIG
from render_pinn_comparison import render


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _atomic_save_npz(path: Path, arrays: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(temporary, **arrays)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_text(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _run_logged(
    command: list[str], log_path: Path, *, timeout_seconds: float
) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    result = subprocess.run(
        command,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout_seconds,
        check=False,
    )
    _atomic_write_text(log_path, result.stdout)
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed with exit code {result.returncode}; see {log_path}"
        )
    return result


def _parse_json_output(output: str, label: str) -> dict[str, Any]:
    start = output.find("{")
    if start < 0:
        raise ValueError(f"{label} emitted no JSON object")
    try:
        value = json.loads(output[start:])
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} emitted invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} JSON is not an object")
    return value


def _snapshot_loss(
    source: Path, destination: Path, checkpoint_step: int
) -> dict[str, Any]:
    raw = source.read_text(encoding="utf-8")
    complete_lines = [
        line
        for line in raw.splitlines(keepends=True)
        if line.endswith(("\n", "\r")) and line.strip()
    ]
    selected: list[dict[str, Any]] = []
    previous_step = -1
    for line_number, line in enumerate(complete_lines, start=1):
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"complete loss line {line_number} is invalid JSON"
            ) from exc
        if not isinstance(event, dict) or event.get("event") != "pinn_training_progress":
            raise ValueError(f"unexpected loss record at line {line_number}")
        step = event.get("step")
        if isinstance(step, bool) or not isinstance(step, int):
            raise ValueError(f"invalid loss step at line {line_number}")
        if step <= previous_step:
            raise ValueError("training loss steps are not strictly increasing")
        previous_step = step
        if step <= checkpoint_step:
            selected.append(event)
    if not selected:
        raise ValueError("no complete loss records exist at or before checkpoint")
    serialized = "".join(
        json.dumps(event, sort_keys=True, allow_nan=False) + "\n"
        for event in selected
    )
    _atomic_write_text(destination, serialized)
    return {
        "source": _artifact(source),
        "snapshot": _artifact(destination),
        "checkpoint_step": checkpoint_step,
        "first_step": int(selected[0]["step"]),
        "last_step": int(selected[-1]["step"]),
        "record_count": len(selected),
    }


def _validated_reference(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    # A reference compared with itself exercises the complete public evaluator
    # contract without creating or trusting a synthetic prediction.
    validation = evaluate(path, path)
    if any(
        norms["max_abs"] != 0.0
        for norms in validation["field_error_norms"].values()
    ):
        raise AssertionError("self-comparison of CFD reference was not exact")
    return _load_npz(path), validation


def _primitive_from_conserved(
    conserved: np.ndarray, gamma: float
) -> dict[str, np.ndarray]:
    density = conserved[..., 0]
    velocity_x = conserved[..., 1] / density
    velocity_y = conserved[..., 2] / density
    pressure = (gamma - 1.0) * (
        conserved[..., 3]
        - 0.5
        * (conserved[..., 1] ** 2 + conserved[..., 2] ** 2)
        / density
    )
    result = {
        "density": density,
        "velocity_x": velocity_x,
        "velocity_y": velocity_y,
        "pressure": pressure,
    }
    if not all(np.isfinite(field).all() for field in result.values()):
        raise FloatingPointError("block-averaged CFD reference is non-finite")
    if np.any(density <= 0.0) or np.any(pressure <= 0.0):
        raise FloatingPointError(
            "block-averaged CFD reference has nonpositive density or pressure"
        )
    return result


def _block_average_reference(
    fine: dict[str, np.ndarray],
    coarse: dict[str, np.ndarray],
    fine_path: Path,
    output: Path,
) -> dict[str, Any]:
    fine_conserved = np.asarray(fine.get("conserved"), dtype=np.float64)
    coarse_conserved = np.asarray(coarse.get("conserved"), dtype=np.float64)
    if fine_conserved.ndim != 3 or fine_conserved.shape[-1] != 4:
        raise ValueError("fine CFD reference lacks conserved state (nx, ny, 4)")
    if coarse_conserved.ndim != 3 or coarse_conserved.shape[-1] != 4:
        raise ValueError("coarse CFD reference lacks conserved state (nx, ny, 4)")
    coarse_shape = coarse_conserved.shape[:2]
    fine_shape = fine_conserved.shape[:2]
    if any(fine_size % coarse_size for fine_size, coarse_size in zip(fine_shape, coarse_shape)):
        raise ValueError("fine CFD dimensions are not integer multiples of coarse grid")
    ratio_x = fine_shape[0] // coarse_shape[0]
    ratio_y = fine_shape[1] // coarse_shape[1]
    if (ratio_x, ratio_y) != (2, 2):
        raise ValueError(
            f"expected 600x200 to 300x100 ratio (2, 2); got {(ratio_x, ratio_y)}"
        )
    averaged = fine_conserved.reshape(
        coarse_shape[0], ratio_x, coarse_shape[1], ratio_y, 4
    ).mean(axis=(1, 3), dtype=np.float64)
    gamma = float(_scalar(fine, "gamma"))
    primitive = _primitive_from_conserved(averaged, gamma)
    stacked = np.stack(
        (
            primitive["density"],
            primitive["velocity_x"],
            primitive["velocity_y"],
            primitive["pressure"],
        ),
        axis=-1,
    )
    coarse_fields = _primitive_fields(coarse)
    coarse_x = _axis(coarse, "x", coarse_fields["rho"].shape)
    coarse_y = _axis(coarse, "y", coarse_fields["rho"].shape)
    fine_fields = _primitive_fields(fine)
    fine_x = _axis(fine, "x", fine_fields["rho"].shape)
    fine_y = _axis(fine, "y", fine_fields["rho"].shape)
    averaged_x = fine_x.reshape(coarse_shape[0], ratio_x).mean(axis=1)
    averaged_y = fine_y.reshape(coarse_shape[1], ratio_y).mean(axis=1)
    np.testing.assert_allclose(averaged_x, coarse_x, rtol=0.0, atol=1.0e-13)
    np.testing.assert_allclose(averaged_y, coarse_y, rtol=0.0, atol=1.0e-13)
    simulation_time = float(_scalar(fine, "simulation_time"))
    target_time = float(_scalar(fine, "target_time"))
    arrays: dict[str, Any] = {
        "case_id": np.asarray(str(_scalar(fine, "case_id"))),
        "case_config_sha256": np.asarray(
            str(_scalar(fine, "case_config_sha256"))
        ),
        "role": np.asarray(REFERENCE_ROLE),
        "training_data": np.asarray(False),
        "status": np.asarray("ok"),
        "target_time_reached": np.asarray(True),
        "conserved": averaged,
        "primitive": stacked,
        "primitive_names": np.asarray(
            "density,velocity_x,velocity_y,pressure"
        ),
        **primitive,
        "x": coarse_x,
        "y": coarse_y,
        "dx": np.asarray(float(np.mean(np.diff(coarse_x)))),
        "dy": np.asarray(float(np.mean(np.diff(coarse_y)))),
        "gamma": np.asarray(gamma),
        "simulation_time": np.asarray(simulation_time),
        "target_time": np.asarray(target_time),
        "completed_steps": np.asarray(
            int(_optional_scalar(fine, ("completed_steps",)) or 0),
            dtype=np.int64,
        ),
        "derived_by": np.asarray("conservative_2x2_block_average"),
        "source_reference_sha256": np.asarray(_sha256(fine_path)),
        "source_grid": np.asarray(fine_shape, dtype=np.int64),
        "block_average_ratio": np.asarray((ratio_x, ratio_y), dtype=np.int64),
    }
    _atomic_save_npz(output, arrays)
    return {
        "method": "2x2 arithmetic block average of conserved variables, then primitive recovery",
        "source_grid": list(fine_shape),
        "target_grid": list(coarse_shape),
        "ratio": [ratio_x, ratio_y],
        "artifact": _artifact(output),
    }


def _reference_discrepancy(
    coarse: dict[str, np.ndarray], averaged_fine: dict[str, np.ndarray]
) -> dict[str, Any]:
    coarse_fields = _primitive_fields(coarse)
    fine_fields = _primitive_fields(averaged_fine)
    field_norms = {
        name: _norms(coarse_fields[name], fine_fields[name])
        for name in ("rho", "u", "v", "p")
    }
    field_norms["velocity_vector"] = _velocity_vector_norms(
        coarse_fields["u"],
        coarse_fields["v"],
        fine_fields["u"],
        fine_fields["v"],
    )
    return {
        "status": "ok",
        "case_id": str(CASE_CONFIG["case_id"]),
        "comparison_time": float(_scalar(coarse, "simulation_time")),
        "candidate": "native CFD 300x100",
        "reference": "CFD 600x200 conservatively block-averaged to 300x100",
        "field_error_norms": field_norms,
        "conserved_error_norms": _norms(
            np.asarray(coarse["conserved"], dtype=np.float64),
            np.asarray(averaged_fine["conserved"], dtype=np.float64),
        ),
        "claim_limit": (
            "This is a two-grid numerical-reference discrepancy, not an exact "
            "error estimate or a demonstrated convergence order."
        ),
    }


def _validate(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(__file__).resolve().parent
    runtime = root.parent / "src" / "taichi_flow" / "_runtime"
    implementation = "pinn_kh_causal.py" if args.pinn_method == "v2" else "pinn_kh.py"
    checkpoint = args.checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    coarse_reference = (
        root
        / "results"
        / "smooth-kh-references-v1"
        / "300x100"
        / "smooth_kh_final.npz"
    )
    fine_reference = (
        root
        / "results"
        / "smooth-kh-references-v1"
        / "600x200"
        / "smooth_kh_final.npz"
    )
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint}")
    for reference in (coarse_reference, fine_reference):
        if not reference.is_file():
            raise FileNotFoundError(f"CFD reference does not exist: {reference}")
    if output_dir.exists():
        raise FileExistsError(f"output directory must be new: {output_dir}")

    immutable_inputs = {
        "checkpoint": _artifact(checkpoint),
        "cfd_300x100": _artifact(coarse_reference),
        "cfd_600x200": _artifact(fine_reference),
    }
    coarse, coarse_self_check = _validated_reference(coarse_reference)
    fine, fine_self_check = _validated_reference(fine_reference)
    coarse_time = float(_scalar(coarse, "simulation_time"))
    fine_time = float(_scalar(fine, "simulation_time"))
    if not math.isclose(coarse_time, fine_time, rel_tol=0.0, abs_tol=1.0e-13):
        raise ValueError(
            f"CFD reference times differ: coarse={coarse_time}, fine={fine_time}"
        )

    output_dir.mkdir(parents=True)
    status_path = output_dir / "snapshot_validation.json"
    inspect_log = output_dir / "checkpoint_inspect.log"
    inspect_result = _run_logged(
        [
            sys.executable,
            str(runtime / implementation),
            "inspect",
            "--checkpoint",
            str(checkpoint),
        ],
        inspect_log,
        timeout_seconds=180.0,
    )
    checkpoint_metadata = _parse_json_output(
        inspect_result.stdout, "checkpoint inspection"
    )
    if checkpoint_metadata.get("case_config", {}).get("case_id") != CASE_CONFIG["case_id"]:
        raise ValueError("checkpoint belongs to a different case")
    if bool(checkpoint_metadata.get("reference_data_used_for_training", True)):
        raise ValueError("checkpoint is not marked reference-free")
    trained_time_max = float(checkpoint_metadata.get(
        "trained_time_max", checkpoint_metadata["case_config"]["time_max"]))
    if trained_time_max + 1.0e-13 < coarse_time:
        raise ValueError("CFD comparison time lies outside PINN training interval")
    checkpoint_step = int(checkpoint_metadata["step"])
    _atomic_write_json(
        output_dir / "checkpoint_metadata.json", checkpoint_metadata
    )

    loss_source = checkpoint.parent.parent / "loss.jsonl"
    if not loss_source.is_file():
        raise FileNotFoundError(f"training loss JSONL does not exist: {loss_source}")
    loss_snapshot = output_dir / "loss_through_checkpoint.jsonl"
    loss_evidence = _snapshot_loss(
        loss_source, loss_snapshot, checkpoint_step
    )

    prediction = output_dir / "pinn_prediction_300x100.npz"
    prediction_summary = output_dir / "pinn_prediction_summary.json"
    prediction_log = output_dir / "pinn_predict.log"
    _run_logged(
        [
            sys.executable,
            str(runtime / implementation),
            "predict",
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(prediction),
            "--summary",
            str(prediction_summary),
            "--time",
            format(coarse_time, ".17g"),
            "--coordinates-npz",
            str(coarse_reference),
            "--batch-size",
            "32768",
            "--device",
            "cpu",
        ],
        prediction_log,
        timeout_seconds=600.0,
    )
    coarse_evaluation = evaluate(prediction, coarse_reference)
    coarse_evaluation_path = output_dir / "pinn_vs_cfd_300x100.json"
    _atomic_write_json(coarse_evaluation_path, coarse_evaluation)

    averaged_path = output_dir / "cfd_600x200_block_average_300x100.npz"
    block_average = _block_average_reference(
        fine, coarse, fine_reference, averaged_path
    )
    averaged = _load_npz(averaged_path)
    fine_evaluation = evaluate(prediction, averaged_path)
    fine_evaluation_path = (
        output_dir / "pinn_vs_cfd_600x200_block_average.json"
    )
    _atomic_write_json(fine_evaluation_path, fine_evaluation)
    discrepancy = _reference_discrepancy(coarse, averaged)
    discrepancy_path = output_dir / "cfd_two_grid_discrepancy.json"
    _atomic_write_json(discrepancy_path, discrepancy)

    figures_dir = output_dir / "figures"
    render_summary = render(
        prediction,
        coarse_reference,
        figures_dir,
        loss_snapshot,
        140,
    )
    if render_summary["rendering"]["image_count"] != 4:
        raise AssertionError("snapshot validation did not produce four images")

    for name, original in immutable_inputs.items():
        path = Path(original["path"])
        current = _artifact(path)
        if current["size_bytes"] != original["size_bytes"] or current["sha256"] != original["sha256"]:
            raise RuntimeError(f"immutable input changed during validation: {name}")

    output_artifacts = [
        _artifact(path)
        for path in (
            output_dir / "checkpoint_metadata.json",
            loss_snapshot,
            prediction,
            prediction_summary,
            averaged_path,
            coarse_evaluation_path,
            fine_evaluation_path,
            discrepancy_path,
            prediction_log,
            inspect_log,
            *sorted(figures_dir.glob("*.png")),
        )
    ]
    result = {
        "schema_version": 1,
        "status": "ok",
        "created_utc": _utc_now(),
        "case_id": CASE_CONFIG["case_id"],
        "checkpoint_step": checkpoint_step,
        "comparison_time": coarse_time,
        "execution": {
            "python": sys.executable,
            "inference_device": "cpu",
            "cpu_threads": {
                name: os.environ[name]
                for name in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                )
            },
        },
        "immutable_inputs": immutable_inputs,
        "loss_snapshot": loss_evidence,
        "reference_self_checks": {
            "300x100": coarse_self_check["status"],
            "600x200": fine_self_check["status"],
        },
        "block_average": block_average,
        "pinn_vs_cfd_300x100": coarse_evaluation["field_error_norms"],
        "pinn_vs_cfd_600x200_block_average": fine_evaluation[
            "field_error_norms"
        ],
        "cfd_two_grid_discrepancy": discrepancy["field_error_norms"],
        "render": render_summary,
        "outputs": output_artifacts,
        "claim_limit": (
            "All reported differences are against numerical CFD references. "
            "The two-grid discrepancy is not an exact error estimate and no "
            "convergence order is claimed."
        ),
    }
    _atomic_write_json(status_path, result)
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pinn-method", choices=("v1", "v2"), default="v1")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        result = _validate(args)
    except Exception as exc:
        failure = {
            "schema_version": 1,
            "status": "failed",
            "created_utc": _utc_now(),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        output_dir = args.output_dir.expanduser().resolve()
        if output_dir.is_dir():
            try:
                _atomic_write_json(
                    output_dir / "snapshot_validation.json", failure
                )
            except Exception:
                pass
        print(json.dumps(failure, sort_keys=True), file=sys.stderr, flush=True)
        return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
