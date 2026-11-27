#!/usr/bin/env python3
"""Run one solver to an exact physical time and compare with a fine-grid state."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent
SOLVERS = {
    "rayleigh-taylor": {
        "script": ROOT / "runnable" / "rayleigh_taylor.py",
        "summary": "rayleigh_taylor_summary.json",
        "npz": "rayleigh_taylor_final.npz",
        "check_option": "--check-interval",
        "time_key": "simulation_time",
        "checkpoint": "rayleigh_taylor_checkpoint.npz",
        "supports_checkpoint": True,
    },
    "kelvin-helmholtz-baseline": {
        "script": ROOT / "runnable" / "kelvin_helmholtz_baseline.py",
        "summary": "kelvin_helmholtz_summary.json",
        "npz": "kelvin_helmholtz_final.npz",
        "check_option": "--check-every",
        "time_key": "simulated_time",
        "checkpoint": "kelvin_helmholtz_checkpoint.npz",
        "supports_checkpoint": True,
    },
    "kelvin-helmholtz-enhanced": {
        "script": ROOT / "runnable" / "kelvin_helmholtz_enhanced.py",
        "summary": "kelvin_helmholtz_summary.json",
        "npz": "kelvin_helmholtz_final.npz",
        "check_option": "--check-every",
        "time_key": "simulated_time",
        "checkpoint": None,
        "supports_checkpoint": False,
    },
}


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def capture_source_snapshot(output_dir: Path, solver_script: Path) -> dict[str, Any]:
    snapshot_id = (
        dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        + f"-pid{os.getpid()}"
    )
    snapshot_dir = output_dir / "source_snapshots" / snapshot_id
    runnable_dir = snapshot_dir / "runnable"
    runnable_dir.mkdir(parents=True, exist_ok=True)
    wrapper_copy = snapshot_dir / Path(__file__).name
    solver_copy = runnable_dir / solver_script.name
    shutil.copy2(Path(__file__).resolve(), wrapper_copy)
    shutil.copy2(solver_script.resolve(), solver_copy)
    checkpoint_source = ROOT / "runnable" / "checkpointing.py"
    copied_files = [wrapper_copy, solver_copy]
    if checkpoint_source.is_file():
        checkpoint_copy = runnable_dir / checkpoint_source.name
        shutil.copy2(checkpoint_source.resolve(), checkpoint_copy)
        copied_files.append(checkpoint_copy)
    return {
        "snapshot_id": snapshot_id,
        "directory": str(snapshot_dir),
        "captured_utc": utc_now(),
        "capture_relation": "before_solver_launch",
        "files": {str(path): sha256(path) for path in copied_files},
    }


def load_reference_evidence(
    reference_npz: Path,
    summary_name: str,
    time_key: str,
    target_time: float,
) -> dict[str, Any]:
    summary_path = reference_npz.parent / summary_name
    if not summary_path.is_file():
        raise ValueError(f"reference summary does not exist: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "ok":
        raise ValueError(f"reference summary status is {summary.get('status')!r}")
    reference_time = float(summary[time_key])
    tolerance = max(1.0e-12, abs(target_time) * 1.0e-12)
    if abs(reference_time - target_time) > tolerance:
        raise ValueError(
            f"reference time {reference_time} does not match target {target_time}"
        )
    gamma = float(summary["gamma"])
    if not math.isfinite(gamma) or gamma <= 1.0:
        raise ValueError(f"invalid reference gamma {gamma}")
    return {
        "npz": str(reference_npz.resolve()),
        "npz_sha256": sha256(reference_npz),
        "summary": str(summary_path.resolve()),
        "summary_sha256": sha256(summary_path),
        "status": summary["status"],
        "time": reference_time,
        "time_key": time_key,
        "gamma": gamma,
        "nx": int(summary["nx"]),
        "ny": int(summary["ny"]),
        "completed_steps": int(summary["completed_steps"]),
    }


class GpuTelemetry:
    """Sample whole-device counters and whether the target PID owns CUDA state."""

    def __init__(self, output: Path, target_pid: int, interval_ms: int) -> None:
        self.output = output
        self.target_pid = target_pid
        self.interval_seconds = interval_ms / 1000.0
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=max(5.0, 2.0 * self.interval_seconds))

    @staticmethod
    def _query(command: list[str]) -> list[str]:
        try:
            result = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            return []
        if result.returncode != 0:
            return []
        return [line.strip() for line in result.stdout.splitlines() if line.strip()]

    def _sample(self) -> list[str]:
        gpu_rows = self._query(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,power.draw,"
                "power.limit,temperature.gpu",
                "--format=csv,noheader,nounits",
            ]
        )
        process_rows = self._query(
            [
                "nvidia-smi",
                "--query-compute-apps=pid",
                "--format=csv,noheader,nounits",
            ]
        )
        compute_pids = sorted(
            {
                int(row.split(",", 1)[0].strip())
                for row in process_rows
                if row.split(",", 1)[0].strip().isdigit()
            }
        )
        active = self.target_pid in compute_pids
        if not gpu_rows:
            return [
                utc_now(),
                str(self.target_pid),
                str(active).lower(),
                ";".join(str(pid) for pid in compute_pids),
                "",
                "",
                "",
                "",
                "",
                "",
                "",
            ]
        values = [value.strip() for value in gpu_rows[0].split(",")]
        values += [""] * (7 - len(values))
        return [
            utc_now(),
            str(self.target_pid),
            str(active).lower(),
            ";".join(str(pid) for pid in compute_pids),
            *values[:7],
        ]

    def _run(self) -> None:
        self.output.parent.mkdir(parents=True, exist_ok=True)
        with self.output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "timestamp_utc",
                    "target_pid",
                    "target_pid_active",
                    "compute_pids",
                    "gpu_index",
                    "gpu_name",
                    "gpu_utilization_percent",
                    "memory_used_mib",
                    "power_draw_w",
                    "power_limit_w",
                    "temperature_c",
                ]
            )
            while not self.stop_event.is_set():
                writer.writerow(self._sample())
                stream.flush()
                self.stop_event.wait(self.interval_seconds)
            writer.writerow(self._sample())
            stream.flush()


def block_average_conserved(
    fine: np.ndarray, coarse_shape: tuple[int, int]
) -> tuple[np.ndarray, tuple[int, int]]:
    if fine.ndim != 3 or fine.shape[2] != 4:
        raise ValueError(f"expected conserved[nx, ny, 4], got {fine.shape}")
    coarse_nx, coarse_ny = coarse_shape
    fine_nx, fine_ny = fine.shape[:2]
    if fine_nx % coarse_nx != 0 or fine_ny % coarse_ny != 0:
        raise ValueError(
            f"fine grid {fine_nx}x{fine_ny} is not an integer refinement of "
            f"{coarse_nx}x{coarse_ny}"
        )
    ratio_x = fine_nx // coarse_nx
    ratio_y = fine_ny // coarse_ny
    averaged = fine.reshape(
        coarse_nx, ratio_x, coarse_ny, ratio_y, 4
    ).mean(axis=(1, 3), dtype=np.float64)
    return averaged, (ratio_x, ratio_y)


def primitive(conserved: np.ndarray, gamma: float) -> dict[str, np.ndarray]:
    rho = conserved[..., 0]
    velocity_x = conserved[..., 1] / rho
    velocity_y = conserved[..., 2] / rho
    pressure = (gamma - 1.0) * (
        conserved[..., 3]
        - 0.5
        * (conserved[..., 1] ** 2 + conserved[..., 2] ** 2)
        / rho
    )
    return {
        "rho": rho,
        "pressure": pressure,
        "velocity_x": velocity_x,
        "velocity_y": velocity_y,
    }


def scalar_norms(candidate: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    difference = np.asarray(candidate, dtype=np.float64) - np.asarray(
        reference, dtype=np.float64
    )
    l1 = float(np.mean(np.abs(difference)))
    l2 = float(np.sqrt(np.mean(difference * difference)))
    reference_l1 = float(np.mean(np.abs(reference)))
    reference_l2 = float(np.sqrt(np.mean(np.asarray(reference) ** 2)))
    tiny = np.finfo(np.float64).tiny
    return {
        "l1": l1,
        "l2": l2,
        "relative_l1": l1 / max(reference_l1, tiny),
        "relative_l2": l2 / max(reference_l2, tiny),
        "max_abs": float(np.max(np.abs(difference))),
    }


def vector_norms(
    candidate_x: np.ndarray,
    candidate_y: np.ndarray,
    reference_x: np.ndarray,
    reference_y: np.ndarray,
) -> dict[str, float]:
    difference_x = np.asarray(candidate_x, dtype=np.float64) - np.asarray(
        reference_x, dtype=np.float64
    )
    difference_y = np.asarray(candidate_y, dtype=np.float64) - np.asarray(
        reference_y, dtype=np.float64
    )
    difference_norm = np.sqrt(difference_x**2 + difference_y**2)
    reference_norm = np.sqrt(
        np.asarray(reference_x, dtype=np.float64) ** 2
        + np.asarray(reference_y, dtype=np.float64) ** 2
    )
    l1 = float(np.mean(difference_norm))
    l2 = float(np.sqrt(np.mean(difference_norm**2)))
    reference_l1 = float(np.mean(reference_norm))
    reference_l2 = float(np.sqrt(np.mean(reference_norm**2)))
    tiny = np.finfo(np.float64).tiny
    return {
        "l1": l1,
        "l2": l2,
        "relative_l1": l1 / max(reference_l1, tiny),
        "relative_l2": l2 / max(reference_l2, tiny),
        "max_abs": float(np.max(difference_norm)),
    }


def axis_spacing(
    data: Any,
    coordinate: np.ndarray,
    spacing_key: str,
) -> tuple[float, str]:
    tolerance = 64.0 * np.finfo(np.float64).eps
    differences = np.diff(coordinate)
    if differences.size and np.any(differences <= 0.0):
        raise ValueError(f"{spacing_key[1]} coordinates are not strictly increasing")
    inferred_spacing = (
        float((coordinate[-1] - coordinate[0]) / (coordinate.size - 1))
        if coordinate.size > 1
        else None
    )
    if spacing_key in data.files:
        raw_spacing = np.asarray(data[spacing_key], dtype=np.float64)
        if raw_spacing.size != 1:
            raise ValueError(f"{spacing_key} must be a scalar")
        spacing = float(raw_spacing.reshape(()))
        source = "npz"
    else:
        if inferred_spacing is None:
            raise ValueError(
                f"cannot infer {spacing_key} from fewer than two coordinates"
            )
        spacing = inferred_spacing
        source = "coordinates"
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError(f"invalid grid spacing {spacing_key}={spacing}")
    if inferred_spacing is not None and not math.isclose(
        spacing,
        inferred_spacing,
        rel_tol=tolerance,
        abs_tol=tolerance,
    ):
        raise ValueError(
            f"stored {spacing_key}={spacing} is inconsistent with coordinates "
            f"({inferred_spacing})"
        )
    if differences.size and not np.allclose(
        differences,
        spacing,
        rtol=tolerance,
        atol=tolerance,
    ):
        raise ValueError(
            f"{spacing_key[1]} coordinates are not uniformly spaced by {spacing_key}"
        )
    return spacing, source


def grid_metadata(data: Any, conserved: np.ndarray) -> dict[str, Any]:
    x = np.asarray(data["x"], dtype=np.float64)
    y = np.asarray(data["y"], dtype=np.float64)
    if x.shape != (conserved.shape[0],) or y.shape != (conserved.shape[1],):
        raise ValueError(
            f"coordinate shapes {x.shape}/{y.shape} do not match state {conserved.shape}"
        )
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("grid coordinates contain non-finite values")
    dx, dx_source = axis_spacing(data, x, "dx")
    dy, dy_source = axis_spacing(data, y, "dy")
    return {
        "nx": int(conserved.shape[0]),
        "ny": int(conserved.shape[1]),
        "dx": dx,
        "dy": dy,
        "dx_source": dx_source,
        "dy_source": dy_source,
        "x_min_edge": float(x[0] - 0.5 * dx),
        "x_max_edge": float(x[-1] + 0.5 * dx),
        "y_min_edge": float(y[0] - 0.5 * dy),
        "y_max_edge": float(y[-1] + 0.5 * dy),
    }


def compare_with_reference(
    candidate_path: Path,
    reference_path: Path,
    gamma: float,
) -> dict[str, Any]:
    with np.load(candidate_path) as candidate_data:
        candidate = np.asarray(candidate_data["conserved"], dtype=np.float64)
        candidate_grid = grid_metadata(candidate_data, candidate)
    with np.load(reference_path) as reference_data:
        reference = np.asarray(reference_data["conserved"], dtype=np.float64)
        reference_grid = grid_metadata(reference_data, reference)
    for edge in ("x_min_edge", "x_max_edge", "y_min_edge", "y_max_edge"):
        if not math.isclose(
            candidate_grid[edge],
            reference_grid[edge],
            rel_tol=1.0e-12,
            abs_tol=1.0e-12,
        ):
            raise ValueError(
                f"candidate/reference domains differ at {edge}: "
                f"{candidate_grid[edge]} versus {reference_grid[edge]}"
            )
    candidate_shape = candidate.shape[:2]
    reference_shape = reference.shape[:2]
    if candidate_shape == reference_shape:
        comparison_candidate = candidate
        comparison_reference = reference
        ratios = (1, 1)
        block_averaged_side = "none"
    elif all(
        reference_size >= candidate_size
        and reference_size % candidate_size == 0
        for reference_size, candidate_size in zip(
            reference_shape, candidate_shape
        )
    ):
        comparison_candidate = candidate
        comparison_reference, ratios = block_average_conserved(
            reference, candidate_shape
        )
        block_averaged_side = "reference"
        if not math.isclose(
            candidate_grid["dx"],
            reference_grid["dx"] * ratios[0],
            rel_tol=1.0e-12,
            abs_tol=1.0e-12,
        ) or not math.isclose(
            candidate_grid["dy"],
            reference_grid["dy"] * ratios[1],
            rel_tol=1.0e-12,
            abs_tol=1.0e-12,
        ):
            raise ValueError(
                "candidate spacing is inconsistent with refinement ratio"
            )
    elif all(
        candidate_size >= reference_size
        and candidate_size % reference_size == 0
        for candidate_size, reference_size in zip(
            candidate_shape, reference_shape
        )
    ):
        comparison_candidate, ratios = block_average_conserved(
            candidate, reference_shape
        )
        comparison_reference = reference
        block_averaged_side = "candidate"
        if not math.isclose(
            candidate_grid["dx"] * ratios[0],
            reference_grid["dx"],
            rel_tol=1.0e-12,
            abs_tol=1.0e-12,
        ) or not math.isclose(
            candidate_grid["dy"] * ratios[1],
            reference_grid["dy"],
            rel_tol=1.0e-12,
            abs_tol=1.0e-12,
        ):
            raise ValueError(
                "reference spacing is inconsistent with refinement ratio"
            )
    else:
        raise ValueError(
            f"candidate/reference grids {candidate_shape}/{reference_shape} "
            "do not have an integer refinement relationship"
        )
    candidate_primitive = primitive(comparison_candidate, gamma)
    reference_primitive = primitive(comparison_reference, gamma)
    return {
        "status": "ok",
        "method": "fine conserved state block-averaged before primitive recovery",
        "block_averaged_side": block_averaged_side,
        "interpretation": (
            "Differences to a finer numerical result at the same physical time; "
            "this is not an error against an exact solution."
        ),
        "candidate_npz": str(candidate_path.resolve()),
        "reference_npz": str(reference_path.resolve()),
        "candidate_shape": list(candidate.shape),
        "reference_shape": list(reference.shape),
        "candidate_grid": candidate_grid,
        "reference_grid": reference_grid,
        "comparison_shape": list(comparison_candidate.shape),
        "refinement_ratio": list(ratios),
        "gamma": gamma,
        "norms": {
            "rho": scalar_norms(
                candidate_primitive["rho"], reference_primitive["rho"]
            ),
            "pressure": scalar_norms(
                candidate_primitive["pressure"],
                reference_primitive["pressure"],
            ),
            "U": vector_norms(
                candidate_primitive["velocity_x"],
                candidate_primitive["velocity_y"],
                reference_primitive["velocity_x"],
                reference_primitive["velocity_y"],
            ),
            "velocity_x": scalar_norms(
                candidate_primitive["velocity_x"],
                reference_primitive["velocity_x"],
            ),
            "velocity_y": scalar_norms(
                candidate_primitive["velocity_y"],
                reference_primitive["velocity_y"],
            ),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=tuple(SOLVERS), required=True)
    parser.add_argument("--nx", type=positive_int, required=True)
    parser.add_argument("--ny", type=positive_int, required=True)
    parser.add_argument("--target-time", type=positive_float, required=True)
    parser.add_argument("--max-steps", type=positive_int, default=1_000_000)
    parser.add_argument("--arch", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--precision", choices=("f32", "f64"), default="f64")
    parser.add_argument("--block-dim", type=int, choices=(64, 128, 256, 512))
    parser.add_argument("--cfl", type=positive_float)
    parser.add_argument("--max-dt", type=positive_float)
    parser.add_argument("--progress-every", type=positive_int, default=500)
    parser.add_argument("--telemetry-ms", type=positive_int, default=1000)
    parser.add_argument("--checkpoint-every-seconds", type=positive_float)
    parser.add_argument("--checkpoint-path", type=Path)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--wall-time-limit-seconds", type=positive_float)
    parser.add_argument("--reference-npz", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = SOLVERS[args.solver]
    script = Path(config["script"])
    if not script.is_file():
        raise SystemExit(f"solver script does not exist: {script}")
    if args.reference_npz is not None and not args.reference_npz.is_file():
        raise SystemExit(f"reference NPZ does not exist: {args.reference_npz}")
    if args.resume_from is not None and not args.resume_from.is_file():
        raise SystemExit(f"checkpoint does not exist: {args.resume_from}")
    for option, path in (
        ("--checkpoint-path", args.checkpoint_path),
        ("--resume-from", args.resume_from),
    ):
        if path is not None and path.suffix != ".npz":
            raise SystemExit(f"{option} must end in .npz")
    checkpoint_requested = any(
        value is not None
        for value in (
            args.checkpoint_every_seconds,
            args.checkpoint_path,
            args.resume_from,
            args.wall_time_limit_seconds,
        )
    )
    if checkpoint_requested and not bool(config["supports_checkpoint"]):
        raise SystemExit(f"{args.solver} does not support checkpoint/resume")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = None
    if checkpoint_requested:
        checkpoint_path = (
            args.checkpoint_path.expanduser().resolve()
            if args.checkpoint_path is not None
            else args.resume_from.expanduser().resolve()
            if args.resume_from is not None
            else (output_dir / str(config["checkpoint"])).resolve()
        )
    reference_evidence = (
        load_reference_evidence(
            args.reference_npz.resolve(),
            str(config["summary"]),
            str(config["time_key"]),
            args.target_time,
        )
        if args.reference_npz is not None
        else None
    )
    source_snapshot = capture_source_snapshot(output_dir, script)
    command = [
        sys.executable,
        str(script),
        "--arch",
        args.arch,
        "--precision",
        args.precision,
        "--nx",
        str(args.nx),
        "--ny",
        str(args.ny),
        "--steps",
        str(args.max_steps),
        "--target-time",
        repr(args.target_time),
        str(config["check_option"]),
        str(args.progress_every),
        "--output-dir",
        str(output_dir),
    ]
    if args.block_dim is not None:
        command.extend(("--block-dim", str(args.block_dim)))
    if args.cfl is not None:
        command.extend(("--cfl", repr(args.cfl)))
    if args.max_dt is not None:
        command.extend(("--max-dt", repr(args.max_dt)))
    if args.checkpoint_every_seconds is not None:
        command.extend(
            (
                "--checkpoint-every-seconds",
                repr(args.checkpoint_every_seconds),
            )
        )
    if checkpoint_path is not None:
        command.extend(("--checkpoint-path", str(checkpoint_path)))
    if args.resume_from is not None:
        command.extend(("--resume-from", str(args.resume_from.resolve())))
    if args.wall_time_limit_seconds is not None:
        command.extend(
            (
                "--wall-time-limit-seconds",
                repr(args.wall_time_limit_seconds),
            )
        )

    manifest_path = output_dir / "fixed_time_manifest.json"
    log_path = output_dir / "solver.log"
    telemetry_path = output_dir / "gpu_telemetry.csv"
    comparison_path = output_dir / "fixed_time_comparison.json"
    manifest: dict[str, Any] = {
        "status": "starting",
        "created_utc": utc_now(),
        "host_pid": os.getpid(),
        "solver": args.solver,
        "nx": args.nx,
        "ny": args.ny,
        "target_time": args.target_time,
        "max_steps": args.max_steps,
        "arch": args.arch,
        "precision": args.precision,
        "block_dim": args.block_dim,
        "cfl": args.cfl,
        "max_dt": args.max_dt,
        "checkpoint_every_seconds": args.checkpoint_every_seconds,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
        "resume_from": (
            str(args.resume_from.resolve()) if args.resume_from else None
        ),
        "wall_time_limit_seconds": args.wall_time_limit_seconds,
        "progress_every": args.progress_every,
        "reference_npz": (
            str(args.reference_npz.resolve()) if args.reference_npz else None
        ),
        "reference_evidence": reference_evidence,
        "command": command,
        "source_sha256_before_run": {
            str(path): sha256(path)
            for path in (
                Path(__file__).resolve(),
                script.resolve(),
                (ROOT / "runnable" / "checkpointing.py").resolve(),
            )
            if path.is_file()
        },
        "source_snapshot": source_snapshot,
        "outputs": {
            "manifest": str(manifest_path),
            "log": str(log_path),
            "telemetry": str(telemetry_path),
            "comparison": str(comparison_path),
        },
    }
    write_json(manifest_path, manifest)

    started = time.perf_counter()
    with log_path.open("a", encoding="utf-8") as log:
        log.write(
            json.dumps(
                {
                    "event": "fixed_time_invocation",
                    "created_utc": manifest["created_utc"],
                    "command": command,
                },
                sort_keys=True,
            )
            + "\n"
        )
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        manifest["status"] = "running"
        manifest["solver_pid"] = process.pid
        manifest["started_utc"] = utc_now()
        write_json(manifest_path, manifest)
        print(
            json.dumps(
                {
                    "event": "fixed_time_started",
                    "solver": args.solver,
                    "pid": process.pid,
                    "output_dir": str(output_dir),
                    "source_sha256": manifest["source_sha256_before_run"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        telemetry = GpuTelemetry(telemetry_path, process.pid, args.telemetry_ms)
        telemetry.start()
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        exit_code = process.wait()
        telemetry.stop()

    manifest["solver_exit_code"] = exit_code
    manifest["elapsed_seconds"] = time.perf_counter() - started
    manifest["finished_utc"] = utc_now()
    summary_path = output_dir / str(config["summary"])
    candidate_path = output_dir / str(config["npz"])
    try:
        if exit_code not in (0, 75):
            raise RuntimeError(f"solver exited with status {exit_code}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected_status = "checkpointed" if exit_code == 75 else "ok"
        if summary.get("status") != expected_status:
            raise RuntimeError(
                f"solver summary status is {summary.get('status')!r}; "
                f"expected {expected_status!r} for exit code {exit_code}"
            )
        actual_time = float(summary[str(config["time_key"])])
        tolerance = max(1.0e-12, abs(args.target_time) * 1.0e-12)
        if expected_status == "ok" and abs(actual_time - args.target_time) > tolerance:
            raise RuntimeError(
                f"solver stopped at {actual_time}, expected {args.target_time}"
            )
        if int(summary["nx"]) != args.nx or int(summary["ny"]) != args.ny:
            raise RuntimeError("solver summary grid does not match requested grid")
        if reference_evidence is not None and not math.isclose(
            float(summary["gamma"]),
            float(reference_evidence["gamma"]),
            rel_tol=0.0,
            abs_tol=1.0e-14,
        ):
            raise RuntimeError(
                f"candidate gamma {summary['gamma']} does not match reference "
                f"{reference_evidence['gamma']}"
            )
        manifest["solver_summary"] = str(summary_path)
        manifest["actual_time"] = actual_time
        manifest["completed_steps"] = summary.get("completed_steps")
        if expected_status == "checkpointed":
            latest_checkpoint = summary.get("latest_checkpoint")
            if not isinstance(latest_checkpoint, dict):
                raise RuntimeError("checkpointed solver did not report checkpoint evidence")
            saved_checkpoint = Path(str(latest_checkpoint.get("path", "")))
            if not saved_checkpoint.is_file():
                raise RuntimeError(
                    f"reported checkpoint does not exist: {saved_checkpoint}"
                )
            actual_checkpoint_sha = sha256(saved_checkpoint)
            if actual_checkpoint_sha != latest_checkpoint.get("sha256"):
                raise RuntimeError("checkpoint SHA-256 does not match solver summary")
            manifest["checkpoint"] = latest_checkpoint
            manifest["comparison_status"] = "deferred_until_target_time"
            manifest["status"] = "checkpointed"
        elif args.reference_npz is not None:
            comparison = compare_with_reference(
                candidate_path,
                args.reference_npz,
                float(summary["gamma"]),
            )
            write_json(comparison_path, comparison)
            manifest["comparison_status"] = comparison["status"]
        else:
            manifest["comparison_status"] = "not_requested"
        if expected_status == "ok":
            manifest["status"] = "ok"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error_type"] = type(exc).__name__
        manifest["error"] = str(exc)
    write_json(manifest_path, manifest)
    print(json.dumps(manifest, sort_keys=True), flush=True)
    if manifest["status"] == "ok":
        return 0
    if manifest["status"] == "checkpointed":
        return 75
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
