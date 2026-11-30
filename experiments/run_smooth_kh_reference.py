#!/usr/bin/env python3
"""Generate a validation-only CFD reference for the shared smooth KH case."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import time
from typing import Any

import numpy as np

from pinn_kh_case import CASE_CONFIG, conserved_numpy, initial_primitive_numpy


REFERENCE_ROLE = "validation_reference_only_not_training_data"
INITIAL_NAME = "smooth_kh_initial.npz"
FINAL_NAME = "smooth_kh_final.npz"
SUMMARY_NAME = "smooth_kh_reference_summary.json"


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _case_config_json() -> str:
    return json.dumps(
        CASE_CONFIG,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _case_config_sha256() -> str:
    return hashlib.sha256(_case_config_json().encode("ascii")).hexdigest()


def _atomic_save_npz(path: Path, arrays: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(temporary, **arrays)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(
                payload,
                stream,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _primitive_from_conserved(
    conserved: np.ndarray, gamma: float
) -> dict[str, np.ndarray]:
    state = np.asarray(conserved)
    density = state[..., 0]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        velocity_x = state[..., 1] / density
        velocity_y = state[..., 2] / density
        pressure = (gamma - 1.0) * (
            state[..., 3]
            - 0.5
            * (state[..., 1] ** 2 + state[..., 2] ** 2)
            / density
        )
    return {
        "density": density,
        "velocity_x": velocity_x,
        "velocity_y": velocity_y,
        "pressure": pressure,
    }


def _finite_extreme(values: np.ndarray, *, minimum: bool) -> float | None:
    finite = np.asarray(values)[np.isfinite(values)]
    if finite.size == 0:
        return None
    return float(np.min(finite) if minimum else np.max(finite))


def _state_metrics(
    conserved: np.ndarray, gamma: float, dx: float, dy: float
) -> dict[str, Any]:
    state = np.asarray(conserved)
    primitive = _primitive_from_conserved(state, gamma)
    density = primitive["density"]
    pressure = primitive["pressure"]
    velocity_y = primitive["velocity_y"]
    all_finite = bool(
        np.isfinite(state).all()
        and all(np.isfinite(value).all() for value in primitive.values())
    )
    return {
        "all_finite": all_finite,
        "nonfinite_conserved_values": int(np.count_nonzero(~np.isfinite(state))),
        "nonpositive_density_cells": int(np.count_nonzero(density <= 0.0)),
        "nonpositive_pressure_cells": int(np.count_nonzero(pressure <= 0.0)),
        "density_min": _finite_extreme(density, minimum=True),
        "density_max": _finite_extreme(density, minimum=False),
        "pressure_min": _finite_extreme(pressure, minimum=True),
        "pressure_max": _finite_extreme(pressure, minimum=False),
        "mass": float(np.sum(density, dtype=np.float64) * dx * dy),
        "total_energy": float(
            np.sum(state[..., 3], dtype=np.float64) * dx * dy
        ),
        "transverse_perturbation_energy": float(
            0.5
            * np.sum(density * velocity_y * velocity_y, dtype=np.float64)
            * dx
            * dy
        ),
    }


def _healthy(metrics: dict[str, Any]) -> bool:
    return bool(
        metrics["all_finite"]
        and metrics["nonpositive_density_cells"] == 0
        and metrics["nonpositive_pressure_cells"] == 0
    )


def _grid(nx: int, ny: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    dx = float(CASE_CONFIG["lx"]) / nx
    dy = float(CASE_CONFIG["ly"]) / ny
    x = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    y = (np.arange(ny, dtype=np.float64) + 0.5) * dy
    return x, y, dx, dy


def _initial_interior(
    nx: int, ny: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    x, y, dx, dy = _grid(nx, ny)
    primitive = initial_primitive_numpy(x[:, None], y[None, :])
    return conserved_numpy(primitive), x, y, dx, dy


def _initial_with_ghosts(nx: int, ny: int, dx: float, dy: float) -> np.ndarray:
    x = (np.arange(nx + 6, dtype=np.float64) - 2.5) * dx
    y = (np.arange(ny + 6, dtype=np.float64) - 2.5) * dy
    return conserved_numpy(initial_primitive_numpy(x[:, None], y[None, :]))


def _snapshot_arrays(
    conserved: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    dx: float,
    dy: float,
    simulation_time: float,
    target_time: float,
    completed_steps: int,
    status: str,
    target_time_reached: bool,
) -> dict[str, Any]:
    gamma = float(CASE_CONFIG["gamma"])
    primitive = _primitive_from_conserved(conserved, gamma)
    stacked_primitive = np.stack(
        (
            primitive["density"],
            primitive["velocity_x"],
            primitive["velocity_y"],
            primitive["pressure"],
        ),
        axis=-1,
    )
    return {
        "case_id": np.asarray(CASE_CONFIG["case_id"]),
        "case_config_json": np.asarray(_case_config_json()),
        "case_config_sha256": np.asarray(_case_config_sha256()),
        "role": np.asarray(REFERENCE_ROLE),
        "training_data": np.asarray(False),
        "status": np.asarray(status),
        "target_time_reached": np.asarray(target_time_reached),
        "conserved": np.asarray(conserved),
        "primitive": stacked_primitive,
        "primitive_names": np.asarray("density,velocity_x,velocity_y,pressure"),
        "density": primitive["density"],
        "velocity_x": primitive["velocity_x"],
        "velocity_y": primitive["velocity_y"],
        "pressure": primitive["pressure"],
        "x": x,
        "y": y,
        "dx": np.asarray(dx, dtype=np.float64),
        "dy": np.asarray(dy, dtype=np.float64),
        "gamma": np.asarray(gamma, dtype=np.float64),
        "simulation_time": np.asarray(simulation_time, dtype=np.float64),
        "target_time": np.asarray(target_time, dtype=np.float64),
        "completed_steps": np.asarray(completed_steps, dtype=np.int64),
    }


def _artifact(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=_positive_int, default=384)
    parser.add_argument("--ny", type=_positive_int, default=128)
    parser.add_argument("--target-time", type=_positive_float, required=True)
    parser.add_argument("--arch", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cfl", type=float, default=0.3)
    parser.add_argument("--max-steps", type=_positive_int, default=1_000_000)
    parser.add_argument("--wall-seconds", type=_positive_float, default=14_400.0)
    parser.add_argument("--progress-every", type=_positive_int, default=500)
    return parser


def _run(args: argparse.Namespace) -> dict[str, Any]:
    if args.nx < 4 or args.ny < 4:
        raise ValueError("nx and ny must both be at least 4")
    if not math.isfinite(args.cfl) or not 0.0 < args.cfl < 1.0:
        raise ValueError("cfl must be finite and strictly between zero and one")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "initial": output_dir / INITIAL_NAME,
        "final": output_dir / FINAL_NAME,
        "summary": output_dir / SUMMARY_NAME,
    }
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite existing reference artifacts: "
            + ", ".join(existing)
        )

    runtime = Path(__file__).resolve().parents[1] / "src" / "taichi_flow" / "_runtime"
    source_paths = {
        "run_smooth_kh_reference.py": Path(__file__).resolve(),
        "pinn_kh_case.py": runtime / "pinn_kh_case.py",
        "runnable/kelvin_helmholtz_enhanced.py": (
            runtime / "runnable" / "kelvin_helmholtz_enhanced.py"
        ),
    }
    source_sha256 = {
        name: _sha256(path) for name, path in source_paths.items()
    }

    initial, x, y, dx, dy = _initial_interior(args.nx, args.ny)
    initial_metrics = _state_metrics(
        initial, float(CASE_CONFIG["gamma"]), dx, dy
    )
    if not _healthy(initial_metrics):
        raise RuntimeError("shared initial condition is not physically admissible")
    _atomic_save_npz(
        paths["initial"],
        _snapshot_arrays(
            initial,
            x,
            y,
            dx,
            dy,
            simulation_time=0.0,
            target_time=args.target_time,
            completed_steps=0,
            status="initial",
            target_time_reached=False,
        ),
    )

    summary: dict[str, Any] = {
        "status": "running",
        "case_id": CASE_CONFIG["case_id"],
        "case_config": CASE_CONFIG,
        "case_config_sha256": _case_config_sha256(),
        "reference_role": REFERENCE_ROLE,
        "training_data": False,
        "validation_scope": (
            "Numerical CFD reference for out-of-sample PINN validation; "
            "not an exact solution and not PINN training data."
        ),
        "solver": "kelvin_helmholtz_jameson_contact_sensor_enhanced",
        "precision": "f64",
        "requested_arch": args.arch,
        "nx": args.nx,
        "ny": args.ny,
        "dx": dx,
        "dy": dy,
        "gamma": float(CASE_CONFIG["gamma"]),
        "cfl": args.cfl,
        "target_time": args.target_time,
        "max_steps": args.max_steps,
        "wall_seconds": args.wall_seconds,
        "initial_metrics": initial_metrics,
        "source_sha256": source_sha256,
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
        },
        "outputs": {"initial": _artifact(paths["initial"])},
    }

    solver = None
    final_state: np.ndarray | None = None
    simulated_time = 0.0
    completed_steps = 0
    target_time_reached = False
    stop_reason: str | None = None
    error: Exception | None = None
    solve_started = time.monotonic()
    try:
        import taichi as ti
        from runnable.kelvin_helmholtz_enhanced import KelvinHelmholtzSolver

        taichi_version = ".".join(str(part) for part in ti.__version__)
        if taichi_version != "1.7.4":
            raise RuntimeError(
                f"Taichi 1.7.4 is required; found {taichi_version}"
            )
        requested_arch = {"cuda": ti.cuda, "cpu": ti.cpu}[args.arch]
        ti.init(
            arch=requested_arch,
            default_fp=ti.f64,
            default_ip=ti.i32,
            offline_cache=False,
            enable_fallback=False,
        )
        solver = KelvinHelmholtzSolver(
            nx=args.nx,
            ny=args.ny,
            real=ti.f64,
            precision_name="f64",
            cfl=args.cfl,
            gamma=float(CASE_CONFIG["gamma"]),
        )
        solver.w.from_numpy(_initial_with_ghosts(args.nx, args.ny, dx, dy))
        solver.apply_boundary()
        loaded_initial = solver.interior_numpy()
        np.testing.assert_array_equal(loaded_initial, initial)
        initial_solver_metrics = solver.validate_numpy(step=0, check_dt=False)
        resolved_arch = ti.lang.impl.current_cfg().arch
        if resolved_arch != requested_arch:
            raise RuntimeError(
                f"requested {requested_arch} but Taichi resolved {resolved_arch}"
            )
        summary["resolved_arch"] = str(resolved_arch)
        summary["environment"]["taichi_version"] = taichi_version
        summary["initial_solver_metrics"] = initial_solver_metrics

        tolerance = max(1.0e-13, abs(args.target_time) * 1.0e-12)
        for step in range(1, args.max_steps + 1):
            if time.monotonic() - solve_started >= args.wall_seconds:
                stop_reason = "wall_seconds"
                break
            remaining = args.target_time - simulated_time
            if remaining <= tolerance:
                simulated_time = args.target_time
                target_time_reached = True
                break
            step_dt = float(solver.advance_one_step(step, max_dt=remaining))
            if not math.isfinite(step_dt) or step_dt <= 0.0:
                raise FloatingPointError(f"step {step}: invalid dt {step_dt}")
            if step_dt > remaining + tolerance:
                raise FloatingPointError(
                    f"step {step}: dt {step_dt} exceeds remaining time {remaining}"
                )
            simulated_time += step_dt
            completed_steps = step
            if simulated_time >= args.target_time - tolerance:
                simulated_time = args.target_time
                target_time_reached = True
            if step % args.progress_every == 0 or target_time_reached:
                print(
                    json.dumps(
                        {
                            "event": "smooth_kh_reference_progress",
                            "step": step,
                            "simulation_time": simulated_time,
                            "target_time": args.target_time,
                            "dt": step_dt,
                        },
                        sort_keys=True,
                        allow_nan=False,
                    ),
                    flush=True,
                )
            if target_time_reached:
                break
        else:
            stop_reason = "max_steps"

        final_state = solver.interior_numpy()
        final_metrics = _state_metrics(
            final_state, float(CASE_CONFIG["gamma"]), dx, dy
        )
        if not _healthy(final_metrics):
            raise FloatingPointError("terminal CFD state is not physically admissible")
        summary["final_metrics"] = final_metrics
        if target_time_reached:
            summary["status"] = "ok"
        else:
            summary["status"] = "incomplete"
            stop_reason = stop_reason or "target_time_not_reached"
    except Exception as exc:
        error = exc
        summary.update(
            status="error",
            error_type=type(exc).__name__,
            error=str(exc),
        )
        if solver is not None:
            try:
                final_state = solver.interior_numpy()
                summary["failure_metrics"] = _state_metrics(
                    final_state, float(CASE_CONFIG["gamma"]), dx, dy
                )
            except Exception as state_exc:
                summary["failure_state_error"] = str(state_exc)
    finally:
        elapsed_seconds = time.monotonic() - solve_started
        summary.update(
            completed_steps=completed_steps,
            simulated_time=simulated_time,
            target_time_reached=target_time_reached,
            stop_reason=stop_reason,
            elapsed_seconds=elapsed_seconds,
        )
        if final_state is not None:
            _atomic_save_npz(
                paths["final"],
                _snapshot_arrays(
                    final_state,
                    x,
                    y,
                    dx,
                    dy,
                    simulation_time=simulated_time,
                    target_time=args.target_time,
                    completed_steps=completed_steps,
                    status=str(summary["status"]),
                    target_time_reached=target_time_reached,
                ),
            )
            summary["outputs"]["final"] = _artifact(paths["final"])
        summary["outputs"]["summary"] = {"path": str(paths["summary"])}
        _atomic_write_json(paths["summary"], summary)

    if error is not None:
        return summary
    return summary


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        summary = _run(args)
    except Exception as exc:
        print(f"reference setup failed: {type(exc).__name__}: {exc}")
        return 2
    print(json.dumps(summary, sort_keys=True, allow_nan=False), flush=True)
    if summary["status"] == "ok" and summary["target_time_reached"]:
        return 0
    return 75 if summary["status"] == "incomplete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
