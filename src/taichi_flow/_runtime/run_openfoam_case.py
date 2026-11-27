#!/usr/bin/env python3
"""Advance a supported OpenFOAM RT/KH case using the Taichi CUDA solver.

This executable provides file-based solver coupling. It accepts the original
single-layer uniform RT/KH domains and boundary conditions, loads rho/U/p,
advances the existing numerical solver, and writes a separate OpenFOAM case.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from openfoam_bridge import (
    append_openfoam_time_layer,
    export_taichi_npz,
    read_openfoam_case,
)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def field_patch(path: Path, name: str) -> dict[str, str]:
    text = re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(), flags=re.S)
    match = re.search(r"\b" + re.escape(name) + r"\s*\{([^{}]*)\}", text)
    if match is None:
        raise ValueError(f"{path}: missing supported patch {name}")
    return dict(re.findall(r"\b(\w+)\s+([^;]+);", match.group(1)))


def validate_input(case, kind: str) -> None:
    nx, ny = len(case.x), len(case.y)
    if min(nx, ny) < 4:
        raise ValueError("each grid dimension must have at least four cells")
    width, height, ymin = (0.5, 1.5, -0.75) if kind == "rt" else (3.0, 1.0, 0.0)
    expected_x = (np.arange(nx) + 0.5) * width / nx
    expected_y = ymin + (np.arange(ny) + 0.5) * height / ny
    if not np.allclose(case.x, expected_x, rtol=0, atol=1e-10) or not np.allclose(
        case.y, expected_y, rtol=0, atol=1e-10
    ):
        raise ValueError("this solver supports only its original uniform RT/KH domain")
    expected_gamma = 1.4 if kind == "rt" else 5.0 / 3.0
    if not math.isclose(case.gamma, expected_gamma, rel_tol=1e-12):
        raise ValueError("input gamma does not match the selected RT/KH solver")
    patches = case.mesh.boundary
    if set(patches) != {"left", "right", "bottom", "top", "frontAndBack"}:
        raise ValueError("case must use the supported left/right/bottom/top/frontAndBack patches")
    for name, other in (("left", "right"), ("right", "left")):
        if patches[name]["type"] != "cyclic" or patches[name].get("neighbourPatch") != other:
            raise ValueError("x boundaries must be a paired cyclic boundary")
    if patches["frontAndBack"]["type"] != "empty":
        raise ValueError("frontAndBack must be empty for the two-dimensional solver")
    expected_y_patch = "wall" if kind == "rt" else "patch"
    for name in ("bottom", "top"):
        if patches[name]["type"] != expected_y_patch:
            raise ValueError(f"{name} mesh patch must have type {expected_y_patch}")
    dimensions = {"rho": "1 -3 0 0 0 0 0", "U": "0 1 -1 0 0 0 0", "p": "1 -1 -2 0 0 0 0"}
    for field, dims in dimensions.items():
        path = case.case_dir / case.time_name / field
        dim_match = re.search(r"\bdimensions\s*\[([^]]+)\]", path.read_text())
        if dim_match is None or dim_match.group(1).split() != dims.split():
            raise ValueError(f"{field}: incompatible physical dimensions")
        for name in ("left", "right", "frontAndBack"):
            expected = "empty" if name == "frontAndBack" else "cyclic"
            if field_patch(path, name).get("type", "").strip() != expected:
                raise ValueError(f"{field}/{name}: unsupported boundary condition")
        for name in ("bottom", "top"):
            bc = field_patch(path, name)
            expected_type = ("slip" if field == "U" else "zeroGradient") if kind == "rt" else "fixedValue"
            if bc.get("type", "").strip() != expected_type:
                raise ValueError(f"{field}/{name}: expected {expected_type}")
            if kind == "kh":
                value = bc.get("value", "").strip()
                if not value.startswith("uniform "):
                    raise ValueError(f"{field}/{name}: expected a uniform fixed value")
                values = [float(v) for v in value[8:].strip(" ()").split()]
                expected_values = ([2.0 if name == "bottom" else 1.0] if field == "rho" else
                                   [0.5 if name == "bottom" else -0.5, 0.0, 0.0] if field == "U" else [2.5])
                if len(values) != len(expected_values) or not np.allclose(values, expected_values, rtol=0, atol=1e-12):
                    raise ValueError(f"{field}/{name}: fixed value differs from the original KH model")


def _time_tolerance(end_time: float) -> float:
    return max(1.0e-12, abs(end_time) * 1.0e-12)


def validate_time_controls(
    input_time: float,
    end_time: float,
    max_dt: float,
    max_steps: int,
    write_interval: int,
) -> None:
    values = {"input time": input_time, "endTime": end_time, "deltaT": max_dt}
    for name, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if input_time < 0.0:
        raise ValueError("input time must be non-negative")
    if end_time <= input_time:
        raise ValueError(
            f"endTime ({end_time}) must be greater than input time ({input_time})"
        )
    if max_dt <= 0.0:
        raise ValueError("deltaT must be positive")
    if max_steps < 1:
        raise ValueError("maxSteps must be positive")
    if write_interval < 1:
        raise ValueError("writeInterval must be positive")


def advance_to_end_time(
    *,
    advance_step: Callable[[int, float], float],
    validate_step: Callable[[int, float], dict[str, Any]],
    write_layer: Callable[[int, float, str], str],
    initial_diagnostics: dict[str, Any],
    input_time: float,
    end_time: float,
    max_dt: float,
    max_steps: int,
    check_every: int,
    write_interval: int,
    started: float,
    progress_state: dict[str, Any] | None = None,
) -> tuple[int, float, dict[str, Any], list[dict[str, Any]]]:
    """Advance to an absolute time while enforcing OpenFOAM time controls."""

    validate_time_controls(input_time, end_time, max_dt, max_steps, write_interval)
    if check_every < 1:
        raise ValueError("checkEvery must be positive")

    tolerance = _time_tolerance(end_time)
    current_time = input_time
    diagnostics = initial_diagnostics
    completed = 0
    written_layers: list[dict[str, Any]] = []
    if progress_state is None:
        progress_state = {}
    progress_state.update(
        {
            "completed_steps": completed,
            "simulation_time": current_time,
            "written_time_layers": written_layers,
            "min_observed_dt": None,
            "max_observed_dt": None,
        }
    )

    def record_layer(step: int, reason: str) -> None:
        openfoam_time = write_layer(step, current_time, reason)
        written_layers.append(
            {
                "step": step,
                "simulation_time": current_time,
                "openfoam_time": openfoam_time,
                "reason": reason,
            }
        )
        progress_state["written_time_layers"] = written_layers

    record_layer(0, "initial")
    for step in range(1, max_steps + 1):
        remaining = end_time - current_time
        step_limit = min(max_dt, remaining)
        step_dt = float(advance_step(step, step_limit))
        if not math.isfinite(step_dt) or step_dt <= 0.0:
            raise RuntimeError(f"step {step}: solver returned invalid dt {step_dt}")
        dt_tolerance = max(1.0e-15, abs(step_limit) * 1.0e-12)
        if step_dt > step_limit + dt_tolerance:
            raise RuntimeError(
                f"step {step}: solver dt {step_dt} exceeded limit {step_limit}"
            )
        next_time = math.fsum((current_time, step_dt))
        if next_time <= current_time:
            raise RuntimeError(f"step {step}: physical time did not advance")
        if next_time > end_time + tolerance:
            raise RuntimeError(
                f"step {step}: solver overshot endTime {end_time} with {next_time}"
            )
        reached_end = math.isclose(
            step_dt,
            remaining,
            rel_tol=1.0e-12,
            abs_tol=1.0e-15,
        )
        current_time = end_time if reached_end else next_time
        completed = step
        progress_state["completed_steps"] = completed
        progress_state["simulation_time"] = current_time
        previous_min = progress_state["min_observed_dt"]
        previous_max = progress_state["max_observed_dt"]
        progress_state["min_observed_dt"] = (
            step_dt if previous_min is None else min(float(previous_min), step_dt)
        )
        progress_state["max_observed_dt"] = (
            step_dt if previous_max is None else max(float(previous_max), step_dt)
        )

        if step % check_every == 0 or reached_end or step == max_steps:
            diagnostics = validate_step(step, step_dt)
            print(
                json.dumps(
                    {
                        "event": "progress",
                        "step": step,
                        "time": current_time,
                        "end_time": end_time,
                        "elapsed_seconds": time.perf_counter() - started,
                    }
                ),
                flush=True,
            )
        if step % write_interval == 0 or reached_end:
            record_layer(step, "endTime" if reached_end else "writeInterval")
        if reached_end:
            break

    if current_time != end_time:
        raise RuntimeError(
            f"endTime {end_time} was not reached within maxSteps={max_steps}; "
            f"stopped at {current_time} after {completed} steps"
        )
    if not written_layers or written_layers[-1]["simulation_time"] != end_time:
        raise RuntimeError("final endTime layer was not written")
    return completed, current_time, diagnostics, written_layers


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--time", default="latest")
    parser.add_argument("--solver", choices=("rt", "kh"), required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--end-time", type=float, required=True)
    parser.add_argument("--max-dt", type=float, required=True)
    parser.add_argument("--write-interval", type=int, required=True)
    parser.add_argument("--cfl", type=float, default=0.5)
    parser.add_argument("--arch", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--check-every", type=int, default=100)
    args = parser.parse_args()
    if (
        args.max_steps < 1
        or args.write_interval < 1
        or args.check_every < 1
        or not math.isfinite(args.end_time)
        or not math.isfinite(args.max_dt)
        or args.max_dt <= 0.0
        or not 0 < args.cfl < 1
    ):
        parser.error(
            "max-steps/write-interval/check-every/max-dt must be positive, "
            "end-time must be finite, and 0 < cfl < 1"
        )
    if args.time != "latest":
        try:
            requested_time = float(args.time)
        except ValueError:
            parser.error("time must be 'latest' or a non-negative finite number")
        if not math.isfinite(requested_time) or requested_time < 0:
            parser.error("time must be 'latest' or a non-negative finite number")
    input_case = args.case.expanduser().resolve()
    if not input_case.is_dir():
        parser.error("case must be an existing OpenFOAM case directory")
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        parser.error("output-dir must be new; the input case is preserved")
    if output == input_case or input_case in output.parents:
        parser.error("output-dir must be outside the input case")
    kind = "rayleigh_taylor" if args.solver == "rt" else "kelvin_helmholtz"
    gamma = 1.4 if args.solver == "rt" else 5.0 / 3.0
    metadata_path = input_case / "constant" / "taichiBridge.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if not math.isclose(float(metadata.get("gamma", gamma)), gamma, rel_tol=1e-12):
            raise ValueError("case gamma metadata conflicts with selected solver")
        if metadata.get("case_kind", kind) != kind:
            raise ValueError("case kind metadata conflicts with selected solver")
    case = read_openfoam_case(input_case, time_name=args.time, gamma=gamma)
    validate_input(case, args.solver)
    input_time = float(case.time_name)
    validate_time_controls(
        input_time,
        args.end_time,
        args.max_dt,
        args.max_steps,
        args.write_interval,
    )
    input_field_paths = tuple(
        case.case_dir / case.time_name / name for name in ("rho", "U", "p")
    )
    input_sha256 = {
        str(path.relative_to(case.case_dir)): digest(path) for path in input_field_paths
    }

    # Import the normal solver module before Taichi initialisation so that its
    # cache-directory setup is shared with standalone runs.
    if args.solver == "rt":
        from runnable import rayleigh_taylor as module
        solver_class = module.RayleighTaylorSolver
    else:
        from runnable import kelvin_helmholtz_baseline as module
        solver_class = module.KelvinHelmholtzSolver
    import taichi as ti

    if tuple(ti.__version__) != (1, 7, 4):
        raise RuntimeError("Taichi 1.7.4 is required")
    arch = ti.cuda if args.arch == "cuda" else ti.cpu
    ti.init(arch=arch, default_fp=ti.f64, enable_fallback=False, offline_cache=False)
    if ti.lang.impl.current_cfg().arch != arch:
        raise RuntimeError("requested execution backend was not selected")
    solver = solver_class(nx=len(case.x), ny=len(case.y), real=ti.f64,
                          precision_name="f64", gamma=gamma, cfl=args.cfl)
    solver.initialize()
    field = solver.q if args.solver == "rt" else solver.w
    full_state = field.to_numpy()
    full_state[3:-3, 3:-3] = case.conserved
    field.from_numpy(full_state)
    solver.apply_boundary()
    loaded_state = (
        solver.state_numpy() if args.solver == "rt" else solver.interior_numpy()
    )
    if loaded_state.shape != case.conserved.shape:
        raise RuntimeError("solver interior shape differs from the OpenFOAM state")
    initial_state_max_abs_error = float(
        np.max(np.abs(loaded_state - case.conserved), initial=0.0)
    )
    if not np.array_equal(loaded_state, case.conserved):
        raise RuntimeError(
            "OpenFOAM state was not loaded into the solver exactly "
            f"(max abs error {initial_state_max_abs_error})"
        )
    if args.solver == "rt":
        initial_diagnostics = solver.validate_state(0, None)
    else:
        initial_diagnostics = solver.validate_numpy(0, False)
    output.mkdir(parents=True)
    initial_mass = float(np.sum(case.density) * solver.dx * solver.dy)
    started = time.perf_counter()
    completed = 0
    current_time = input_time
    written_layers: list[dict[str, Any]] = []
    progress_state: dict[str, Any] = {
        "completed_steps": completed,
        "simulation_time": current_time,
        "written_time_layers": written_layers,
        "min_observed_dt": None,
        "max_observed_dt": None,
    }
    taichi_output = output / "taichi"
    taichi_output.mkdir()
    initial_snapshot_path = taichi_output / "openfoam_initial.npz"
    output_case = output / "openfoam"

    def write_layer(step: int, simulation_time: float, reason: str) -> str:
        state = (
            solver.state_numpy()
            if args.solver == "rt"
            else solver.interior_numpy()
        )
        if step == 0:
            np.savez_compressed(
                initial_snapshot_path,
                x=case.x,
                y=case.y,
                conserved=state,
                gamma=np.asarray(gamma),
                simulation_time=np.asarray(simulation_time),
            )
            manifest = export_taichi_npz(
                initial_snapshot_path,
                output_case,
                case_kind=kind,
                gamma=gamma,
                time_value=simulation_time,
            )
            mesh_reused = False
        else:
            density = state[..., 0]
            velocity_x = state[..., 1] / density
            velocity_y = state[..., 2] / density
            pressure = (gamma - 1.0) * (
                state[..., 3]
                - 0.5
                * (state[..., 1] ** 2 + state[..., 2] ** 2)
                / density
            )
            manifest = append_openfoam_time_layer(
                output_case,
                density=density,
                velocity_x=velocity_x,
                velocity_y=velocity_y,
                pressure=pressure,
                time_value=simulation_time,
            )
            mesh_reused = True
        print(
            json.dumps(
                {
                    "event": "write_time_layer",
                    "step": step,
                    "time": manifest["time"],
                    "reason": reason,
                    "mesh_reused": mesh_reused,
                }
            ),
            flush=True,
        )
        return str(manifest["time"])

    def advance_step(step: int, step_limit: float) -> float:
        value = solver.advance_one_step(step, max_dt=step_limit)
        if value is None:
            raise RuntimeError("solver did not return a synchronized time step")
        return float(value)

    def validate_step(step: int, step_dt: float) -> dict[str, Any]:
        if args.solver == "rt":
            return solver.validate_state(step, step_dt)
        return solver.validate_numpy(step, True)

    try:
        completed, current_time, diagnostics, written_layers = advance_to_end_time(
            advance_step=advance_step,
            validate_step=validate_step,
            write_layer=write_layer,
            initial_diagnostics=initial_diagnostics,
            input_time=input_time,
            end_time=args.end_time,
            max_dt=args.max_dt,
            max_steps=args.max_steps,
            check_every=args.check_every,
            write_interval=args.write_interval,
            started=started,
            progress_state=progress_state,
        )
        summary = {"status": "ok", "solver": f"openfoam_taichi_{args.solver}_baseline",
                   "arch": args.arch, "resolved_arch": str(ti.lang.impl.current_cfg().arch),
                   "precision": "f64", "gamma": gamma, "cfl": args.cfl,
                   "nx": len(case.x), "ny": len(case.y), "completed_steps": completed,
                   "input_case": str(case.case_dir), "input_time": input_time,
                   "simulation_time": current_time,
                   "simulated_time": current_time,
                   "advanced_time": current_time - input_time,
                   "end_time": args.end_time, "target_time_reached": True,
                   "max_dt": args.max_dt, "max_steps": args.max_steps,
                   "min_observed_dt": progress_state["min_observed_dt"],
                   "max_observed_dt": progress_state["max_observed_dt"],
                   "write_interval": args.write_interval,
                   "openfoam_mesh_write_count": 1,
                   "written_time_layers": written_layers,
                   "elapsed_seconds": time.perf_counter() - started,
                   "input_mass": initial_mass, "diagnostics": diagnostics,
                   "initial_state_max_abs_error": initial_state_max_abs_error,
                   "input_sha256": input_sha256}
        current_input_sha256 = {
            str(path.relative_to(case.case_dir)): digest(path)
            for path in input_field_paths
        }
        if current_input_sha256 != input_sha256:
            raise RuntimeError("input OpenFOAM fields changed during solver execution")
        if args.solver == "rt":
            paths = module.write_outputs(solver, output / "taichi", summary)
        else:
            summary["metrics"] = diagnostics
            paths = module._write_outputs(solver, output / "taichi", summary)
        summary["output_case"] = str(output_case)
        summary["output_time"] = written_layers[-1]["openfoam_time"]
        (output / "coupling_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(json.dumps(summary, allow_nan=False), flush=True)
        return 0
    except Exception as exc:
        completed = int(progress_state["completed_steps"])
        current_time = float(progress_state["simulation_time"])
        written_layers = list(progress_state["written_time_layers"])
        failure = {"status": "error", "completed_steps": completed,
                   "input_time": input_time, "simulation_time": current_time,
                   "end_time": args.end_time, "max_dt": args.max_dt,
                   "max_steps": args.max_steps,
                   "min_observed_dt": progress_state["min_observed_dt"],
                   "max_observed_dt": progress_state["max_observed_dt"],
                   "write_interval": args.write_interval,
                   "openfoam_mesh_write_count": 1 if output_case.exists() else 0,
                   "written_time_layers": written_layers,
                   "error_type": type(exc).__name__, "error": str(exc)}
        (output / "coupling_failure.json").write_text(json.dumps(failure, indent=2) + "\n")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
