#!/usr/bin/env python3
"""Verify the KH numerical flux against an analytic smooth entropy wave.

The test solves the two-dimensional Euler equations on [0, 3] x [0, 1]
with periodic boundaries.  Density is a sinusoid advected by a constant
velocity while pressure and velocity remain uniform, so the exact solution is
known at every time.  This isolates smooth-solution accuracy from the KH
initial discontinuity and its fixed top/bottom boundary states.
"""

import argparse
import csv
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import taichi as ti


ROOT = Path(__file__).resolve().parent
EXPECTED_TAICHI_VERSION = "1.7.4"
SOLVER_MODULES = {
    "baseline": "runnable.kelvin_helmholtz_baseline",
    "enhanced": "runnable.kelvin_helmholtz_enhanced",
}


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


def _grid(value: str) -> tuple[int, int]:
    try:
        nx_text, ny_text = value.lower().split("x", 1)
        nx = int(nx_text)
        ny = int(ny_text)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("grid must have the form NXxNY") from exc
    if nx < 8 or ny < 8:
        raise argparse.ArgumentTypeError("both grid dimensions must be at least 8")
    return nx, ny


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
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


def _build_entropy_solver(base_class: type) -> type:
    @ti.data_oriented
    class EntropyWaveSolver(base_class):
        @ti.kernel
        def initialize_entropy_wave(
            self,
            amplitude: ti.f64,
            velocity_x: ti.f64,
            pressure: ti.f64,
        ):
            for i, j in self.w:
                x = (i - 2.5) * self.dx
                density = 1.0 + amplitude * ti.sin(2.0 * math.pi * x / 3.0)
                self.w[i, j] = self._conserved(
                    density, velocity_x, 0.0, pressure
                )

        @ti.kernel
        def apply_boundary(self):
            # Three ghost layers are required by the Jameson fourth difference.
            for i, j in ti.ndrange(3, self.ny + 6):
                self.w[i, j] = self.w[self.nx + i, j]
            for i, j in ti.ndrange(
                (self.nx + 3, self.nx + 6), self.ny + 6
            ):
                self.w[i, j] = self.w[i - self.nx, j]
            for i, j in ti.ndrange(self.nx + 6, 3):
                self.w[i, j] = self.w[i, self.ny + j]
            for i, j in ti.ndrange(
                self.nx + 6, (self.ny + 3, self.ny + 6)
            ):
                self.w[i, j] = self.w[i, j - self.ny]

    return EntropyWaveSolver


def _exact_density(
    x: np.ndarray, target_time: float, amplitude: float, velocity_x: float
) -> np.ndarray:
    return 1.0 + amplitude * np.sin(
        2.0 * np.pi * (x - velocity_x * target_time) / 3.0
    )


def _norms(error: np.ndarray) -> dict[str, float]:
    return {
        "l1": float(np.mean(np.abs(error))),
        "l2": float(np.sqrt(np.mean(error * error))),
        "linf": float(np.max(np.abs(error))),
    }


def _run_grid(
    solver_class: type,
    nx: int,
    ny: int,
    real: Any,
    precision: str,
    cfl: float,
    gamma: float,
    target_time: float,
    amplitude: float,
    velocity_x: float,
    pressure: float,
    max_steps: int,
    check_every: int,
    output_dir: Path,
) -> dict[str, Any]:
    solver = solver_class(
        nx=nx,
        ny=ny,
        real=real,
        precision_name=precision,
        cfl=cfl,
        gamma=gamma,
    )
    solver.initialize_entropy_wave(amplitude, velocity_x, pressure)
    solver.apply_boundary()

    initial = solver.interior_numpy()
    initial_mass = float(np.sum(initial[..., 0]) * solver.dx * solver.dy)
    initial_energy = float(np.sum(initial[..., 3]) * solver.dx * solver.dy)
    simulated_time = 0.0
    completed_steps = 0
    tolerance = max(1.0e-14, abs(target_time) * 2.0e-14)
    started = time.perf_counter()

    for step in range(1, max_steps + 1):
        remaining = target_time - simulated_time
        if remaining <= tolerance:
            simulated_time = target_time
            break
        step_dt = solver.advance_one_step(step, max_dt=remaining)
        if step_dt is None or not math.isfinite(step_dt) or step_dt <= 0.0:
            raise FloatingPointError(f"step {step}: invalid time step {step_dt}")
        simulated_time += step_dt
        completed_steps = step
        if step % check_every == 0:
            solver.validate_numpy(step=step, check_dt=True)
        if abs(simulated_time - target_time) <= tolerance:
            simulated_time = target_time
            break
    else:
        raise RuntimeError(
            f"grid {nx}x{ny} did not reach t={target_time} in {max_steps} steps"
        )

    if simulated_time != target_time:
        raise RuntimeError(
            f"grid {nx}x{ny} stopped at t={simulated_time}, expected {target_time}"
        )

    health = solver.validate_numpy(step=completed_steps, check_dt=True)
    state = solver.interior_numpy()
    density = state[..., 0]
    momentum_x = state[..., 1]
    momentum_y = state[..., 2]
    energy = state[..., 3]
    numerical_pressure = (gamma - 1.0) * (
        energy
        - 0.5 * (momentum_x * momentum_x + momentum_y * momentum_y) / density
    )
    numerical_velocity_x = momentum_x / density
    numerical_velocity_y = momentum_y / density
    x = (np.arange(nx, dtype=np.float64) + 0.5) * solver.dx
    y = (np.arange(ny, dtype=np.float64) + 0.5) * solver.dy
    exact_line = _exact_density(x, target_time, amplitude, velocity_x)
    exact_density = np.broadcast_to(exact_line[:, None], density.shape)
    density_error = density - exact_density
    final_mass = float(np.sum(density) * solver.dx * solver.dy)
    final_energy = float(np.sum(energy) * solver.dx * solver.dy)
    elapsed_seconds = time.perf_counter() - started

    grid_dir = output_dir / f"{nx}x{ny}"
    grid_dir.mkdir(parents=True, exist_ok=True)
    npz_path = grid_dir / "entropy_wave_final.npz"
    np.savez_compressed(
        npz_path,
        conserved=state,
        density=density,
        density_exact=exact_density,
        density_error=density_error,
        velocity_x=numerical_velocity_x,
        velocity_y=numerical_velocity_y,
        pressure=numerical_pressure,
        x=x,
        y=y,
        dx=np.asarray(solver.dx),
        dy=np.asarray(solver.dy),
        target_time=np.asarray(target_time),
    )

    return {
        "nx": nx,
        "ny": ny,
        "dx": solver.dx,
        "dy": solver.dy,
        "completed_steps": completed_steps,
        "simulated_time": simulated_time,
        "elapsed_seconds": elapsed_seconds,
        "density_error": _norms(density_error),
        "uniform_state_drift": {
            "pressure_linf": float(np.max(np.abs(numerical_pressure - pressure))),
            "velocity_x_linf": float(
                np.max(np.abs(numerical_velocity_x - velocity_x))
            ),
            "velocity_y_linf": float(np.max(np.abs(numerical_velocity_y))),
        },
        "conservation": {
            "initial_mass": initial_mass,
            "final_mass": final_mass,
            "mass_absolute_change": final_mass - initial_mass,
            "mass_relative_change": (final_mass - initial_mass) / initial_mass,
            "initial_total_energy": initial_energy,
            "final_total_energy": final_energy,
            "total_energy_absolute_change": final_energy - initial_energy,
            "total_energy_relative_change": (
                (final_energy - initial_energy) / initial_energy
            ),
        },
        "health": health,
        "npz": str(npz_path.resolve()),
        "npz_sha256": _sha256(npz_path),
    }


def _add_observed_orders(results: list[dict[str, Any]]) -> None:
    for index, result in enumerate(results):
        result["observed_order_from_previous"] = None
        if index == 0:
            continue
        coarse = results[index - 1]
        refinement_ratio_x = float(coarse["dx"]) / float(result["dx"])
        refinement_ratio_y = float(coarse["dy"]) / float(result["dy"])
        if not math.isclose(
            refinement_ratio_x,
            refinement_ratio_y,
            rel_tol=1.0e-12,
            abs_tol=1.0e-12,
        ):
            raise ValueError("successive grids must use the same x/y refinement ratio")
        if refinement_ratio_x <= 1.0:
            raise ValueError("grids must be ordered from coarse to fine")
        orders: dict[str, float] = {}
        for norm in ("l1", "l2", "linf"):
            coarse_error = float(coarse["density_error"][norm])
            fine_error = float(result["density_error"][norm])
            if coarse_error <= 0.0 or fine_error <= 0.0:
                raise ValueError("observed order requires strictly positive errors")
            orders[norm] = math.log(coarse_error / fine_error) / math.log(
                refinement_ratio_x
            )
        result["observed_order_from_previous"] = orders


def _write_csv(path: Path, results: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "nx",
                "ny",
                "dx",
                "dy",
                "steps",
                "l1",
                "l2",
                "linf",
                "order_l1",
                "order_l2",
                "order_linf",
                "mass_relative_change",
                "energy_relative_change",
                "elapsed_seconds",
            ]
        )
        for result in results:
            order = result["observed_order_from_previous"] or {}
            writer.writerow(
                [
                    result["nx"],
                    result["ny"],
                    result["dx"],
                    result["dy"],
                    result["completed_steps"],
                    result["density_error"]["l1"],
                    result["density_error"]["l2"],
                    result["density_error"]["linf"],
                    order.get("l1", ""),
                    order.get("l2", ""),
                    order.get("linf", ""),
                    result["conservation"]["mass_relative_change"],
                    result["conservation"]["total_energy_relative_change"],
                    result["elapsed_seconds"],
                ]
            )


def _write_plot(path: Path, results: list[dict[str, Any]]) -> None:
    mesh_sizes = np.asarray([result["dx"] for result in results])
    fig, axis = plt.subplots(figsize=(6.4, 4.5), constrained_layout=True)
    markers = {"l1": "o", "l2": "s", "linf": "^"}
    for norm in ("l1", "l2", "linf"):
        values = np.asarray([result["density_error"][norm] for result in results])
        axis.loglog(mesh_sizes, values, marker=markers[norm], label=norm.upper())
    reference = results[-1]["density_error"]["l2"] * (
        mesh_sizes / mesh_sizes[-1]
    ) ** 2
    axis.loglog(mesh_sizes, reference, "--", color="0.35", label="second order")
    axis.invert_xaxis()
    axis.set_xlabel("grid spacing h = dx")
    axis.set_ylabel("density error")
    axis.grid(True, which="both", linestyle=":", linewidth=0.7)
    axis.legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=tuple(SOLVER_MODULES), required=True)
    parser.add_argument(
        "--grids",
        type=_grid,
        nargs="+",
        default=((48, 16), (96, 32), (192, 64)),
        metavar="NXxNY",
    )
    parser.add_argument("--target-time", type=_positive_float, default=3.0)
    parser.add_argument("--amplitude", type=_positive_float, default=0.1)
    parser.add_argument("--velocity-x", type=_positive_float, default=1.0)
    parser.add_argument("--pressure", type=_positive_float, default=1.0)
    parser.add_argument("--gamma", type=_positive_float, default=5.0 / 3.0)
    parser.add_argument("--cfl", type=_positive_float, default=0.5)
    parser.add_argument("--max-steps", type=_positive_int, default=100_000)
    parser.add_argument("--check-every", type=_positive_int, default=250)
    parser.add_argument("--arch", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--precision", choices=("f32", "f64"), default="f64")
    parser.add_argument(
        "--block-dim", type=int, choices=(64, 128, 256, 512), default=None
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.gamma <= 1.0:
        raise SystemExit("--gamma must be greater than one")
    if args.amplitude >= 1.0:
        raise SystemExit("--amplitude must be smaller than one")
    if not 0.0 < args.cfl < 1.0:
        raise SystemExit("--cfl must be strictly between zero and one")
    if len(args.grids) < 2:
        raise SystemExit("at least two grids are required to estimate order")

    taichi_version = _version_string(ti.__version__)
    if taichi_version != EXPECTED_TAICHI_VERSION:
        raise SystemExit(
            f"Taichi {EXPECTED_TAICHI_VERSION} is required; found {taichi_version}"
        )

    module = importlib.import_module(SOLVER_MODULES[args.solver])
    solver_path = Path(module.__file__).resolve()
    solver_class = _build_entropy_solver(module.KelvinHelmholtzSolver)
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

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    started = time.perf_counter()
    for nx, ny in args.grids:
        result = _run_grid(
            solver_class=solver_class,
            nx=nx,
            ny=ny,
            real=real,
            precision=args.precision,
            cfl=args.cfl,
            gamma=args.gamma,
            target_time=args.target_time,
            amplitude=args.amplitude,
            velocity_x=args.velocity_x,
            pressure=args.pressure,
            max_steps=args.max_steps,
            check_every=args.check_every,
            output_dir=output_dir,
        )
        results.append(result)
        print(
            json.dumps(
                {
                    "event": "entropy_wave_grid_complete",
                    "solver": args.solver,
                    "nx": nx,
                    "ny": ny,
                    "steps": result["completed_steps"],
                    "l2": result["density_error"]["l2"],
                },
                sort_keys=True,
            ),
            flush=True,
        )

    _add_observed_orders(results)
    csv_path = output_dir / "entropy_wave_convergence.csv"
    plot_path = output_dir / "entropy_wave_convergence.png"
    json_path = output_dir / "entropy_wave_convergence.json"
    _write_csv(csv_path, results)
    _write_plot(plot_path, results)
    summary = {
        "status": "ok",
        "validation_scope": (
            "Analytic smooth entropy-wave advection with periodic boundaries; "
            "validates smooth numerical-flux accuracy independently of the KH "
            "discontinuous initial/boundary-value problem."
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
        "matplotlib_version": matplotlib.__version__,
        "domain": {"x": [0.0, 3.0], "y": [0.0, 1.0]},
        "boundary_conditions": {"x": "periodic", "y": "periodic"},
        "exact_solution": {
            "density": "1 + A sin(2 pi (x - u t) / 3)",
            "velocity_x": args.velocity_x,
            "velocity_y": 0.0,
            "pressure": args.pressure,
            "amplitude": args.amplitude,
        },
        "gamma": args.gamma,
        "cfl": args.cfl,
        "target_time": args.target_time,
        "target_is_one_advection_period": math.isclose(
            args.target_time,
            3.0 / args.velocity_x,
            rel_tol=0.0,
            abs_tol=1.0e-14,
        ),
        "error_norm_definition": (
            "cell-average discrete norms: L1=mean(abs(error)), "
            "L2=sqrt(mean(error^2)), Linf=max(abs(error))"
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "source_sha256": {
            str(Path(__file__).resolve()): _sha256(Path(__file__).resolve()),
            str(solver_path): _sha256(solver_path),
        },
        "results": results,
        "outputs": {
            "json": str(json_path),
            "csv": str(csv_path),
            "plot": str(plot_path),
        },
    }
    _write_json(json_path, summary)
    print(json.dumps(summary, sort_keys=True, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
