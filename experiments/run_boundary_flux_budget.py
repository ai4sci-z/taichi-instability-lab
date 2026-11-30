#!/usr/bin/env python3
"""Check KH conserved-state changes against integrated boundary fluxes.

The diagnostic leaves the numerical state update unchanged.  For the final
Jameson stage, where q^(n+1) = q^n + dt R(q_stage3), it integrates the same
numerical face fluxes used by the update and compares their boundary balance
with the actual change of the cell-integrated conserved state.
"""

import argparse
import hashlib
import importlib
import json
import math
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_taichi_cache_dir = Path(
    os.environ.setdefault(
        "TI_OFFLINE_CACHE_FILE_PATH",
        str(Path(tempfile.gettempdir()) / "engineering-software-taichi-cache"),
    )
).expanduser()
_taichi_cache_dir.mkdir(parents=True, exist_ok=True)
_matplotlib_cache_dir = Path(
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path(tempfile.gettempdir()) / "engineering-software-matplotlib-cache"),
    )
).expanduser()
_matplotlib_cache_dir.mkdir(parents=True, exist_ok=True)

import numpy as np
import taichi as ti


EXPECTED_TAICHI_VERSION = "1.7.4"
SOLVER_MODULES = {
    "baseline": "runnable.kelvin_helmholtz_baseline",
    "enhanced": "runnable.kelvin_helmholtz_enhanced",
}
COMPONENT_NAMES = ("mass", "momentum_x", "momentum_y", "total_energy")


def _version_string(value: Any) -> str:
    if isinstance(value, (tuple, list)):
        return ".".join(str(part) for part in value)
    return str(value)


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


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _named_vector(value: np.ndarray) -> dict[str, float]:
    flat = np.asarray(value, dtype=np.float64).reshape(4)
    return {name: float(flat[index]) for index, name in enumerate(COMPONENT_NAMES)}


def _build_budget_solver(base_class: type) -> type:
    @ti.data_oriented
    class BoundaryBudgetSolver(base_class):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.boundary_change_x = ti.Vector.field(4, dtype=ti.f64, shape=())
            self.boundary_change_y = ti.Vector.field(4, dtype=ti.f64, shape=())
            self.update_change = ti.Vector.field(4, dtype=ti.f64, shape=())

        @ti.kernel
        def reset_budget(self):
            for component in ti.static(range(4)):
                self.boundary_change_x[None][component] = 0.0
                self.boundary_change_y[None][component] = 0.0
                self.update_change[None][component] = 0.0

        @ti.kernel
        def cap_budget_dt(self, maximum_dt: ti.f64):
            self.dt[None] = ti.min(self.dt[None], maximum_dt)

        @ti.kernel
        def accumulate_boundary_change(self):
            for j in range(3, self.ny + 3):
                for component in ti.static(range(4)):
                    contribution = (
                        self.dt[None]
                        * self.dy
                        * (
                            self.f_flux[3, j][component]
                            - self.f_flux[self.nx + 3, j][component]
                        )
                    )
                    ti.atomic_add(
                        self.boundary_change_x[None][component], contribution
                    )
            for i in range(3, self.nx + 3):
                for component in ti.static(range(4)):
                    contribution = (
                        self.dt[None]
                        * self.dx
                        * (
                            self.g_flux[i, 3][component]
                            - self.g_flux[i, self.ny + 3][component]
                        )
                    )
                    ti.atomic_add(
                        self.boundary_change_y[None][component], contribution
                    )

        @ti.kernel
        def accumulate_actual_update_change(self):
            for i, j in ti.ndrange(
                (3, self.nx + 3), (3, self.ny + 3)
            ):
                difference = (
                    self.w[i, j] - self.w_old[i, j]
                ) * self.dx * self.dy
                for component in ti.static(range(4)):
                    ti.atomic_add(
                        self.update_change[None][component],
                        difference[component],
                    )

        def advance_one_step_with_budget(
            self, step: int, maximum_dt: float
        ) -> float:
            self.scan_state()
            if int(self.invalid_state_count[None]) != 0:
                raise FloatingPointError(
                    f"step {step - 1}: invalid state before time-step calculation"
                )
            self.compute_timestep()
            self.cap_budget_dt(maximum_dt)
            step_dt = float(self.dt[None])
            if not math.isfinite(step_dt) or step_dt <= 0.0:
                raise FloatingPointError(f"step {step}: invalid time step {step_dt}")

            self.copy_state()
            for stage in range(4):
                self.compute_flux(1, 0, self.f_flux)
                self.compute_flux(0, 1, self.g_flux)
                if stage == 3:
                    self.accumulate_boundary_change()
                self.update_stage(stage)
                self.apply_boundary()
            self.accumulate_actual_update_change()
            return step_dt

    return BoundaryBudgetSolver


def _integrated_state(state: np.ndarray, dx: float, dy: float) -> np.ndarray:
    return np.sum(state, axis=(0, 1), dtype=np.float64) * dx * dy


def _comparison_to_expected(
    state: np.ndarray, expected_path: Path | None
) -> dict[str, Any] | None:
    if expected_path is None:
        return None
    with np.load(expected_path, allow_pickle=False) as archive:
        if "conserved" not in archive:
            raise ValueError(f"expected NPZ has no conserved array: {expected_path}")
        expected = np.asarray(archive["conserved"])
    if expected.shape != state.shape:
        raise ValueError(
            f"expected state shape {expected.shape} does not match {state.shape}"
        )
    difference = state - expected
    return {
        "path": str(expected_path.resolve()),
        "file_sha256": _sha256(expected_path),
        "state_sha256": _array_sha256(expected),
        "shape": list(expected.shape),
        "bitwise_equal": bool(np.array_equal(state, expected)),
        "max_abs_difference": float(np.max(np.abs(difference))),
        "l2_difference": float(np.sqrt(np.mean(difference * difference))),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=tuple(SOLVER_MODULES), required=True)
    parser.add_argument("--nx", type=_positive_int, required=True)
    parser.add_argument("--ny", type=_positive_int, required=True)
    parser.add_argument("--target-time", type=_positive_float, required=True)
    parser.add_argument("--max-steps", type=_positive_int, default=1_000_000)
    parser.add_argument("--check-every", type=_positive_int, default=500)
    parser.add_argument("--progress-every", type=_positive_int, default=500)
    parser.add_argument("--cfl", type=_positive_float, default=0.5)
    parser.add_argument("--arch", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--precision", choices=("f32", "f64"), default="f64")
    parser.add_argument(
        "--block-dim", type=int, choices=(64, 128, 256, 512), default=None
    )
    parser.add_argument("--expected-final-npz", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.nx < 4 or args.ny < 4:
        raise SystemExit("nx and ny must both be at least 4")
    if not 0.0 < args.cfl < 1.0:
        raise SystemExit("--cfl must be strictly between zero and one")
    if args.expected_final_npz is not None and not args.expected_final_npz.is_file():
        raise SystemExit(
            f"expected final NPZ does not exist: {args.expected_final_npz}"
        )

    taichi_version = _version_string(ti.__version__)
    if taichi_version != EXPECTED_TAICHI_VERSION:
        raise SystemExit(
            f"Taichi {EXPECTED_TAICHI_VERSION} is required; found {taichi_version}"
        )
    module = importlib.import_module(SOLVER_MODULES[args.solver])
    solver_path = Path(module.__file__).resolve()
    solver_class = _build_budget_solver(module.KelvinHelmholtzSolver)
    real = ti.f64 if args.precision == "f64" else ti.f32
    init_options: dict[str, Any] = {
        "arch": {"cpu": ti.cpu, "cuda": ti.cuda}[args.arch],
        "default_fp": real,
        "default_ip": ti.i32,
        "offline_cache": False,
        "enable_fallback": False,
    }
    if args.block_dim is not None:
        init_options["default_gpu_block_dim"] = args.block_dim
    ti.init(**init_options)
    resolved_arch = ti.lang.impl.current_cfg().arch
    if args.arch == "cuda" and resolved_arch != ti.cuda:
        raise SystemExit(f"CUDA requested but Taichi resolved {resolved_arch}")

    solver = solver_class(
        nx=args.nx,
        ny=args.ny,
        real=real,
        precision_name=args.precision,
        cfl=args.cfl,
    )
    solver.initialize()
    solver.apply_boundary()
    solver.reset_budget()
    initial_state = solver.interior_numpy()
    initial_integral = _integrated_state(initial_state, solver.dx, solver.dy)

    tolerance = max(1.0e-14, args.target_time * 2.0e-14)
    simulated_time = 0.0
    completed_steps = 0
    started = time.perf_counter()
    for step in range(1, args.max_steps + 1):
        remaining = args.target_time - simulated_time
        if remaining <= tolerance:
            simulated_time = args.target_time
            break
        step_dt = solver.advance_one_step_with_budget(step, remaining)
        simulated_time += step_dt
        completed_steps = step
        if step % args.check_every == 0:
            solver.validate_numpy(step=step, check_dt=True)
        if step % args.progress_every == 0:
            print(
                json.dumps(
                    {
                        "event": "boundary_budget_progress",
                        "solver": args.solver,
                        "step": step,
                        "simulated_time": simulated_time,
                        "target_time": args.target_time,
                        "dt": step_dt,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        if abs(simulated_time - args.target_time) <= tolerance:
            simulated_time = args.target_time
            break
    else:
        raise RuntimeError(
            f"did not reach t={args.target_time} in {args.max_steps} steps"
        )
    if simulated_time != args.target_time:
        raise RuntimeError(
            f"stopped at t={simulated_time}, expected {args.target_time}"
        )

    health = solver.validate_numpy(step=completed_steps, check_dt=True)
    final_state = solver.interior_numpy()
    final_integral = _integrated_state(final_state, solver.dx, solver.dy)
    direct_change = final_integral - initial_integral
    boundary_x = np.asarray(solver.boundary_change_x[None], dtype=np.float64)
    boundary_y = np.asarray(solver.boundary_change_y[None], dtype=np.float64)
    boundary_total = boundary_x + boundary_y
    accumulated_update = np.asarray(solver.update_change[None], dtype=np.float64)
    update_closure = accumulated_update - boundary_total
    direct_closure = direct_change - boundary_total

    closure_scale = np.maximum(np.abs(initial_integral), 1.0)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "boundary_flux_budget.json"
    summary = {
        "status": "ok",
        "diagnostic_scope": (
            "The numerical update is unchanged. Boundary fluxes are sampled "
            "from the final Jameson stage and integrated with the same dt, dx, "
            "and dy used by q_new = q_old + dt R."
        ),
        "flux_sign_convention": (
            "dt * [dy sum_j(F_left-F_right) + "
            "dx sum_i(G_bottom-G_top)]"
        ),
        "solver": args.solver,
        "solver_module": SOLVER_MODULES[args.solver],
        "arch": args.arch,
        "resolved_arch": str(resolved_arch),
        "precision": args.precision,
        "block_dim": args.block_dim,
        "taichi_version": taichi_version,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "nx": args.nx,
        "ny": args.ny,
        "dx": solver.dx,
        "dy": solver.dy,
        "cfl": args.cfl,
        "target_time": args.target_time,
        "simulated_time": simulated_time,
        "completed_steps": completed_steps,
        "elapsed_seconds": time.perf_counter() - started,
        "health": health,
        "integrated_state": {
            "initial": _named_vector(initial_integral),
            "final": _named_vector(final_integral),
            "direct_change": _named_vector(direct_change),
        },
        "integrated_boundary_flux_change": {
            "x": _named_vector(boundary_x),
            "y": _named_vector(boundary_y),
            "total": _named_vector(boundary_total),
        },
        "accumulated_update_change": _named_vector(accumulated_update),
        "closure": {
            "accumulated_update_minus_boundary": _named_vector(update_closure),
            "direct_change_minus_boundary": _named_vector(direct_closure),
            "direct_closure_relative_to_initial_scale": _named_vector(
                direct_closure / closure_scale
            ),
            "max_abs_direct_closure": float(np.max(np.abs(direct_closure))),
        },
        "final_state_sha256": _array_sha256(final_state),
        "expected_final_comparison": _comparison_to_expected(
            final_state,
            args.expected_final_npz.resolve()
            if args.expected_final_npz is not None
            else None,
        ),
        "source_sha256": {
            str(Path(__file__).resolve()): _sha256(Path(__file__).resolve()),
            str(solver_path): _sha256(solver_path),
        },
        "outputs": {"json": str(json_path)},
    }
    _write_json(json_path, summary)
    print(json.dumps(summary, sort_keys=True, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
