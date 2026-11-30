#!/usr/bin/env python3
"""Bounded stability diagnostic from an immutable KH baseline checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np

from runnable.checkpointing import load_checkpoint, sha256


def state_metrics(state: np.ndarray, gamma: float) -> dict:
    q = np.asarray(state)[3:-3, 3:-3]
    rho = q[..., 0]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        pressure = (gamma - 1.0) * (
            q[..., 3] - 0.5 * (q[..., 1] ** 2 + q[..., 2] ** 2) / rho
        )
        speed = np.hypot(q[..., 1], q[..., 2]) / rho

    def finite_extreme(values, minimum):
        finite = values[np.isfinite(values)]
        if not finite.size:
            return None
        return float(np.min(finite) if minimum else np.max(finite))

    return {
        "all_finite": bool(np.isfinite(state).all() and np.isfinite(pressure).all()),
        "nonfinite_conserved_values": int(np.count_nonzero(~np.isfinite(state))),
        "nonpositive_density_cells": int(np.count_nonzero(rho <= 0)),
        "nonpositive_pressure_cells": int(np.count_nonzero(pressure <= 0)),
        "min_density": finite_extreme(rho, True),
        "max_density": finite_extreme(rho, False),
        "min_pressure": finite_extreme(pressure, True),
        "max_pressure": finite_extreme(pressure, False),
        "max_speed": finite_extreme(speed, False),
    }


def healthy(metrics):
    return (
        metrics["all_finite"]
        and metrics["min_density"] is not None
        and metrics["min_pressure"] is not None
        and metrics["min_density"] > 0
        and metrics["min_pressure"] > 0
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--variant", choices=("baseline", "enhanced"), required=True)
    p.add_argument("--cfl", type=float, required=True)
    p.add_argument("--target-time", type=float, required=True)
    p.add_argument("--max-added-steps", type=int, default=2000)
    p.add_argument("--wall-seconds", type=float, default=180)
    p.add_argument("--arch", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    if not (math.isfinite(args.cfl) and 0 < args.cfl < 1):
        p.error("cfl must be finite and between zero and one")
    if not math.isfinite(args.target_time) or args.target_time <= 0:
        p.error("target-time must be finite and positive")
    if args.max_added_steps < 1 or not math.isfinite(args.wall_seconds) or args.wall_seconds <= 0:
        p.error("step and wall-time limits must be positive")
    source = args.checkpoint.resolve()
    output = args.output_dir.resolve()
    if output.exists() or output == source.parent or source.parent in output.parents:
        p.error("output-dir must be new and outside the source result directory")

    state, current_time, source_step, evidence = load_checkpoint(source, {})
    config = evidence["config"]
    if config.get("solver") != "kelvin_helmholtz_original_jameson_baseline":
        raise ValueError("only an explicit original-baseline checkpoint is accepted")
    if config.get("precision") != "f64" or state.dtype != np.float64:
        raise ValueError("the diagnostic requires an f64 checkpoint")
    nx, ny, gamma = int(config["nx"]), int(config["ny"]), float(config["gamma"])
    if nx < 4 or ny < 4 or state.shape != (nx + 6, ny + 6, 4):
        raise ValueError("checkpoint grid or state shape is inconsistent")
    if not math.isclose(gamma, 5 / 3, rel_tol=1e-13):
        raise ValueError("unexpected checkpoint gamma")
    if args.target_time <= current_time:
        raise ValueError("target time must be later than checkpoint time")
    initial_metrics = state_metrics(state, gamma)
    if not healthy(initial_metrics):
        raise ValueError("checkpoint already has an invalid physical state")

    module = importlib.import_module("runnable.kelvin_helmholtz_" + args.variant)
    output.mkdir(parents=True)
    snapshot = output / "source_snapshot"
    snapshot.mkdir()
    source_files = [Path(__file__).resolve(), Path(module.__file__).resolve(),
                    Path(module.__file__).resolve().with_name("checkpointing.py")]
    hashes = {}
    for path in source_files:
        hashes[path.name] = sha256(path)
        shutil.copy2(path, snapshot / path.name)
    result = {
        "status": "running", "purpose": "checkpoint stability diagnostic, not a full initial-value experiment",
        "source_checkpoint": evidence, "variant": args.variant, "cfl": args.cfl,
        "target_time": args.target_time, "max_added_steps": args.max_added_steps,
        "wall_seconds": args.wall_seconds, "arch": args.arch,
        "source_hashes": hashes, "initial_metrics": initial_metrics,
        "input_time": current_time, "source_step": source_step,
        "changed_parameters": {"variant": args.variant, "cfl": args.cfl},
    }
    solver = None
    added_steps = 0
    started = time.monotonic()
    exit_code = 2
    try:
        import taichi as ti
        arch = ti.cuda if args.arch == "cuda" else ti.cpu
        ti.init(arch=arch, default_fp=ti.f64, enable_fallback=False, offline_cache=False)
        if ti.lang.impl.current_cfg().arch != arch:
            raise RuntimeError("requested backend was not selected")
        result["resolved_arch"] = str(ti.lang.impl.current_cfg().arch)
        solver = module.KelvinHelmholtzSolver(nx=nx, ny=ny, real=ti.f64,
                                            precision_name="f64", gamma=gamma, cfl=args.cfl)
        solver.w.from_numpy(state)
        if hasattr(solver, "simulated_time"):
            solver.simulated_time[None] = current_time
        solver.apply_boundary()
        np.testing.assert_array_equal(solver.interior_numpy(), state[3:-3, 3:-3])
        del state
        for i in range(1, args.max_added_steps + 1):
            if time.monotonic() - started >= args.wall_seconds:
                result["limit"] = "wall_seconds"
                break
            remaining = args.target_time - current_time
            step_dt = float(solver.advance_one_step(source_step + i, max_dt=remaining))
            if not math.isfinite(step_dt) or step_dt <= 0 or step_dt > remaining + 1e-14:
                raise RuntimeError("invalid or excessive solver dt")
            next_time = current_time + step_dt
            if next_time <= current_time:
                raise RuntimeError("time no longer advances")
            current_time = args.target_time if math.isclose(step_dt, remaining, rel_tol=1e-12, abs_tol=0) else next_time
            added_steps = i
            if i % 100 == 0 or current_time == args.target_time:
                print(json.dumps({"event": "probe_progress", "added_steps": i,
                                  "time": current_time, "dt": step_dt}), flush=True)
            if current_time == args.target_time:
                break
        final_state = solver.state_numpy()
        result["final_metrics"] = state_metrics(final_state, gamma)
        if not healthy(result["final_metrics"]):
            raise FloatingPointError("invalid final state")
        result["status"] = "ok" if current_time == args.target_time else "incomplete"
        result.setdefault("limit", None if result["status"] == "ok" else "max_added_steps")
        exit_code = 0 if result["status"] == "ok" else 75
    except Exception as exc:
        result.update(status="error", error_type=type(exc).__name__, error=str(exc))
        if solver is not None:
            failure_state = solver.state_numpy()
            result["failure_metrics"] = state_metrics(failure_state, gamma)
            np.savez(output / "failure_state.npz", conserved=failure_state,
                     simulation_time=current_time, added_steps=added_steps)
    finally:
        result.update(added_steps=added_steps, final_time=current_time,
                      elapsed_seconds=time.monotonic() - started)
        result["source_checkpoint_unchanged"] = sha256(source) == evidence["sha256"]
        if not result["source_checkpoint_unchanged"]:
            result.update(status="error", error="source checkpoint changed during diagnostic")
            exit_code = 2
        temporary = output / "probe_summary.json.tmp"
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temporary.replace(output / "probe_summary.json")
        print(json.dumps(result, allow_nan=False), flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
