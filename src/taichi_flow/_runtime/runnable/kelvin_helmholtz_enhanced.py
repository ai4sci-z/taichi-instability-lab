#!/usr/bin/env python3
"""Direction-consistent Kelvin-Helmholtz solver with contact sensing."""

import argparse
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


EXPECTED_TAICHI_VERSION = "1.7.4"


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


@ti.data_oriented
class KelvinHelmholtzSolver:
    """Two-dimensional Euler solver with contact-aware Jameson dissipation."""

    def __init__(
        self,
        nx: int,
        ny: int,
        real: Any,
        precision_name: str,
        cfl: float = 0.5,
        gamma: float = 5.0 / 3.0,
    ) -> None:
        self.nx = nx
        self.ny = ny
        self.real = real
        self.precision_name = precision_name
        self.dx = 3.0 / nx
        self.dy = 1.0 / ny
        self.cfl = cfl
        self.gamma = gamma
        self.k2 = 0.5
        self.k4 = 1.0 / 64.0
        self.sensor_epsilon = 1.0e-12 if precision_name == "f64" else 1.0e-6

        self.dt = ti.field(dtype=real, shape=())
        self.invalid_state_count = ti.field(dtype=ti.i32, shape=())
        self.w = ti.Vector.field(4, dtype=real, shape=(nx + 6, ny + 6))
        self.w_old = ti.Vector.field(4, dtype=real, shape=(nx + 6, ny + 6))
        self.f_flux = ti.Vector.field(4, dtype=real, shape=(nx + 4, ny + 3))
        self.g_flux = ti.Vector.field(4, dtype=real, shape=(nx + 3, ny + 4))

    @ti.func
    def _pressure(self, state):
        return (self.gamma - 1.0) * (
            state[3]
            - 0.5 * (state[1] * state[1] + state[2] * state[2]) / state[0]
        )

    @ti.func
    def _conserved(self, rho, velocity_x, velocity_y, pressure):
        return ti.Vector(
            [
                rho,
                rho * velocity_x,
                rho * velocity_y,
                pressure / (self.gamma - 1.0)
                + 0.5 * rho * (velocity_x * velocity_x + velocity_y * velocity_y),
            ]
        )

    @ti.func
    def _physical_flux(self, state, normal_x, normal_y):
        pressure = self._pressure(state)
        normal_momentum = state[1] * normal_x + state[2] * normal_y
        return ti.Vector(
            [
                normal_momentum,
                state[1] * normal_momentum / state[0] + pressure * normal_x,
                state[2] * normal_momentum / state[0] + pressure * normal_y,
                (state[3] + pressure) * normal_momentum / state[0],
            ]
        )

    @ti.func
    def _pressure_sensor(self, pressure_1, pressure_2, pressure_3):
        numerator = pressure_1 - 2.0 * pressure_2 + pressure_3
        denominator = (
            pressure_1
            + 2.0 * pressure_2
            + pressure_3
            + self.sensor_epsilon
        )
        return ti.abs(numerator / denominator)

    @ti.func
    def _density_sensor(self, density_1, density_2, density_3):
        numerator = density_1 - 2.0 * density_2 + density_3
        denominator = (
            density_1
            + 2.0 * density_2
            + density_3
            + self.sensor_epsilon
        )
        return ti.abs(numerator / denominator)

    @ti.kernel
    def initialize(self):
        for i, j in self.w:
            x = (i - 2.5) * self.dx
            y = (j - 2.5) * self.dy
            lower_layer = 0.0
            if y < 0.5:
                lower_layer = 1.0
            rho = 1.0 + lower_layer
            velocity_x = -0.5 + lower_layer
            velocity_y = (
                0.5
                * x
                * ti.sin(4.0 * math.pi * x)
                * ti.exp(-400.0 * (y - 0.5) * (y - 0.5))
            )
            self.w[i, j] = self._conserved(
                rho, velocity_x, velocity_y, 2.5
            )

    @ti.kernel
    def apply_boundary(self):
        for i, j in ti.ndrange(3, self.ny + 6):
            self.w[i, j] = self.w[self.nx + i, j]

        for i, j in ti.ndrange((self.nx + 3, self.nx + 6), self.ny + 6):
            self.w[i, j] = self.w[i - self.nx, j]

        for i, j in ti.ndrange(self.nx + 6, 3):
            self.w[i, j] = self._conserved(2.0, 0.5, 0.0, 2.5)

        for i, j in ti.ndrange(
            self.nx + 6, (self.ny + 3, self.ny + 6)
        ):
            self.w[i, j] = self._conserved(1.0, -0.5, 0.0, 2.5)

    @ti.kernel
    def compute_timestep(self):
        self.dt[None] = 1.0e5
        for i, j in self.w:
            rho = self.w[i, j][0]
            pressure = self._pressure(self.w[i, j])
            sound_speed = ti.sqrt(self.gamma * pressure / rho)
            local_dt = self.cfl / (
                (ti.abs(self.w[i, j][1] / rho) + sound_speed) / self.dx
                + (ti.abs(self.w[i, j][2] / rho) + sound_speed) / self.dy
            )
            ti.atomic_min(self.dt[None], local_dt)

    @ti.kernel
    def cap_dt(self, max_dt: ti.f64):
        self.dt[None] = ti.min(self.dt[None], max_dt)

    @ti.kernel
    def scan_state(self):
        self.invalid_state_count[None] = 0
        for i, j in self.w:
            state = self.w[i, j]
            density = state[0]
            pressure = self._pressure(state)
            invalid = 0
            if density <= 0.0 or pressure <= 0.0:
                invalid = 1
            if ti.math.isnan(pressure) or ti.math.isinf(pressure):
                invalid = 1
            for component in ti.static(range(4)):
                if ti.math.isnan(state[component]) or ti.math.isinf(
                    state[component]
                ):
                    invalid = 1
            if invalid != 0:
                ti.atomic_add(self.invalid_state_count[None], 1)

    @ti.kernel
    def copy_state(self):
        for i, j in self.w:
            self.w_old[i, j] = self.w[i, j]

    @ti.kernel
    def compute_flux(
        self,
        normal_x: ti.i32,
        normal_y: ti.i32,
        output_flux: ti.template(),
    ):
        for i, j in ti.ndrange(
            (3, self.nx + 3 + normal_x),
            (3, self.ny + 3 + normal_y),
        ):
            left_state = self.w[i - normal_x, j - normal_y]
            right_state = self.w[i, j]
            average_state = 0.5 * (left_state + right_state)

            left_flux = self._physical_flux(left_state, normal_x, normal_y)
            right_flux = self._physical_flux(right_state, normal_x, normal_y)
            central_flux = 0.5 * (left_flux + right_flux)

            left_density = left_state[0]
            right_density = right_state[0]
            left_pressure = self._pressure(left_state)
            right_pressure = self._pressure(right_state)
            left_normal_velocity = (
                left_state[1] * normal_x + left_state[2] * normal_y
            ) / left_density
            right_normal_velocity = (
                right_state[1] * normal_x + right_state[2] * normal_y
            ) / right_density
            left_sound_speed = ti.sqrt(
                self.gamma * left_pressure / left_density
            )
            right_sound_speed = ti.sqrt(
                self.gamma * right_pressure / right_density
            )
            spectral_radius = max(
                ti.abs(left_normal_velocity) + left_sound_speed,
                ti.abs(right_normal_velocity) + right_sound_speed,
            )

            pressures = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            densities = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            for k in ti.static(range(6)):
                sensor_state = self.w[
                    i + (2 - k) * normal_x,
                    j + (2 - k) * normal_y,
                ]
                pressures[k] = self._pressure(sensor_state)
                densities[k] = sensor_state[0]

            sensor_0 = self._pressure_sensor(
                pressures[0], pressures[1], pressures[2]
            )
            sensor_1 = self._pressure_sensor(
                pressures[1], pressures[2], pressures[3]
            )
            sensor_2 = self._pressure_sensor(
                pressures[2], pressures[3], pressures[4]
            )
            sensor_3 = self._pressure_sensor(
                pressures[3], pressures[4], pressures[5]
            )
            density_sensor_0 = self._density_sensor(
                densities[0], densities[1], densities[2]
            )
            density_sensor_1 = self._density_sensor(
                densities[1], densities[2], densities[3]
            )
            density_sensor_2 = self._density_sensor(
                densities[2], densities[3], densities[4]
            )
            density_sensor_3 = self._density_sensor(
                densities[3], densities[4], densities[5]
            )
            pressure_sensor = max(
                max(sensor_0, sensor_1), max(sensor_2, sensor_3)
            )
            density_sensor = max(
                max(density_sensor_0, density_sensor_1),
                max(density_sensor_2, density_sensor_3),
            )
            max_sensor = max(pressure_sensor, density_sensor)
            epsilon_2 = self.k2 * max_sensor
            epsilon_4 = max(0.0, self.k4 - epsilon_2)

            second_order_difference = right_state - left_state
            fourth_order_difference = (
                self.w[i + normal_x, j + normal_y]
                - 3.0 * right_state
                + 3.0 * left_state
                - self.w[i - 2 * normal_x, j - 2 * normal_y]
            )
            dissipation = spectral_radius * (
                epsilon_2 * second_order_difference
                - epsilon_4 * fourth_order_difference
            )
            output_flux[i, j] = central_flux - dissipation

    @ti.kernel
    def update_stage(self, stage: ti.i32):
        stage_factor = 1.0
        if stage == 0:
            stage_factor = 0.25
        elif stage == 1:
            stage_factor = 1.0 / 3.0
        elif stage == 2:
            stage_factor = 0.5

        for i, j in ti.ndrange(
            (3, self.nx + 3), (3, self.ny + 3)
        ):
            residual = (
                (self.f_flux[i, j] - self.f_flux[i + 1, j]) / self.dx
                + (self.g_flux[i, j] - self.g_flux[i, j + 1]) / self.dy
            )
            self.w[i, j] = (
                self.w_old[i, j]
                + stage_factor * self.dt[None] * residual
            )

    def advance_one_step(
        self, step: int, max_dt: float | None = None
    ) -> float:
        self.scan_state()
        if int(self.invalid_state_count[None]) != 0:
            raise FloatingPointError(
                f"step {step - 1}: invalid state before time-step calculation"
            )

        self.compute_timestep()
        if max_dt is not None:
            self.cap_dt(max_dt)
        step_dt = float(self.dt[None])
        if not math.isfinite(step_dt) or step_dt <= 0.0 or step_dt >= 0.5e5:
            raise FloatingPointError(f"step {step}: invalid time step {step_dt}")
        self.copy_state()
        for stage in range(4):
            self.compute_flux(1, 0, self.f_flux)
            self.compute_flux(0, 1, self.g_flux)
            self.update_stage(stage)
            self.apply_boundary()
        return step_dt

    def state_numpy(self) -> np.ndarray:
        return self.w.to_numpy()

    def interior_numpy(self) -> np.ndarray:
        state = self.state_numpy()
        return state[3 : self.nx + 3, 3 : self.ny + 3, :].copy()

    def validate_numpy(
        self, step: int, check_dt: bool
    ) -> dict[str, float | None]:
        state = self.state_numpy()
        if not np.isfinite(state).all():
            bad_count = int(state.size - np.count_nonzero(np.isfinite(state)))
            raise FloatingPointError(
                f"step {step}: conserved state has {bad_count} non-finite values"
            )

        density = state[..., 0]
        min_density = float(np.min(density))
        if min_density <= 0.0:
            raise FloatingPointError(
                f"step {step}: non-positive density detected ({min_density})"
            )

        momentum_x = state[..., 1]
        momentum_y = state[..., 2]
        energy = state[..., 3]
        pressure = (self.gamma - 1.0) * (
            energy
            - 0.5
            * (momentum_x * momentum_x + momentum_y * momentum_y)
            / density
        )
        if not np.isfinite(pressure).all():
            bad_count = int(
                pressure.size - np.count_nonzero(np.isfinite(pressure))
            )
            raise FloatingPointError(
                f"step {step}: pressure has {bad_count} non-finite values"
            )

        min_pressure = float(np.min(pressure))
        if min_pressure <= 0.0:
            raise FloatingPointError(
                f"step {step}: non-positive pressure detected ({min_pressure})"
            )

        dt_value = float(self.dt[None]) if check_dt else None
        if check_dt and (
            dt_value is None
            or not math.isfinite(dt_value)
            or dt_value <= 0.0
        ):
            raise FloatingPointError(
                f"step {step}: invalid time step detected ({dt_value})"
            )

        interior = state[3 : self.nx + 3, 3 : self.ny + 3, :]
        interior_density = interior[..., 0]
        interior_momentum_x = interior[..., 1]
        interior_momentum_y = interior[..., 2]
        interior_energy = interior[..., 3]
        interior_pressure = (self.gamma - 1.0) * (
            interior_energy
            - 0.5
            * (
                interior_momentum_x * interior_momentum_x
                + interior_momentum_y * interior_momentum_y
            )
            / interior_density
        )

        return {
            "dt": dt_value,
            "density_min": float(np.min(interior_density)),
            "density_max": float(np.max(interior_density)),
            "pressure_min": float(np.min(interior_pressure)),
            "pressure_max": float(np.max(interior_pressure)),
            "mass": float(np.sum(interior_density) * self.dx * self.dy),
            "total_energy": float(
                np.sum(interior_energy) * self.dx * self.dy
            ),
        }


def _normalized_density_image(
    solver: KelvinHelmholtzSolver, state: np.ndarray
) -> np.ndarray:
    density = state[3 : solver.nx + 3, 3 : solver.ny + 3, 0]
    normalized = np.clip((density - 0.8) / (2.0 - 0.8), 0.0, 1.0)
    return matplotlib.colormaps["Blues_r"](normalized).astype(np.float32)


def _write_outputs(
    solver: KelvinHelmholtzSolver,
    output_dir: Path,
    summary: dict[str, Any],
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "kelvin_helmholtz_final.png"
    npz_path = output_dir / "kelvin_helmholtz_final.npz"
    json_path = output_dir / "kelvin_helmholtz_summary.json"

    state = solver.interior_numpy()
    density = state[..., 0]
    momentum_x = state[..., 1]
    momentum_y = state[..., 2]
    energy = state[..., 3]
    velocity_x = momentum_x / density
    velocity_y = momentum_y / density
    pressure = (solver.gamma - 1.0) * (
        energy
        - 0.5 * (momentum_x * momentum_x + momentum_y * momentum_y) / density
    )
    x = (np.arange(solver.nx, dtype=np.float64) + 0.5) * solver.dx
    y = (np.arange(solver.ny, dtype=np.float64) + 0.5) * solver.dy

    plt.imsave(
        png_path,
        density.T,
        cmap="Blues_r",
        origin="lower",
        vmin=0.8,
        vmax=2.0,
    )
    np.savez_compressed(
        npz_path,
        conserved=state,
        density=density,
        velocity_x=velocity_x,
        velocity_y=velocity_y,
        pressure=pressure,
        x=x,
        y=y,
        dx=np.asarray(solver.dx),
        dy=np.asarray(solver.dy),
    )

    outputs = {
        "png": str(png_path.resolve()),
        "npz": str(npz_path.resolve()),
        "json": str(json_path.resolve()),
    }
    summary["outputs"] = outputs
    json_path.write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return outputs


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the direction-consistent, contact-aware Kelvin-Helmholtz "
            "simulation."
        )
    )
    parser.add_argument("--nx", type=_positive_int, default=96)
    parser.add_argument("--ny", type=_positive_int, default=32)
    parser.add_argument("--steps", type=_positive_int, default=2)
    parser.add_argument(
        "--arch",
        choices=("cpu", "cuda"),
        default="cuda",
        help="Taichi backend. Use cuda on an NVIDIA host and cpu as fallback.",
    )
    parser.add_argument(
        "--precision", choices=("f32", "f64"), default="f64"
    )
    parser.add_argument(
        "--block-dim",
        type=int,
        choices=(64, 128, 256, 512),
        help="Override Taichi's default GPU block size for performance tuning.",
    )
    parser.add_argument("--check-every", type=_positive_int, default=1)
    parser.add_argument("--render-every", type=_positive_int, default=1)
    parser.add_argument("--cfl", type=float, default=0.5)
    parser.add_argument(
        "--target-time",
        type=_positive_float,
        help="Stop exactly at this physical time by clipping only the final dt.",
    )
    parser.add_argument(
        "--max-dt",
        type=_positive_float,
        help="Optional upper bound for dt; omitted by default.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/kelvin_helmholtz")
    )
    parser.add_argument(
        "--show-gui",
        action="store_true",
        help="Show the legacy Taichi GUI while retaining the finite step limit.",
    )
    return parser


def _run(args: argparse.Namespace) -> dict[str, Any]:
    taichi_version = _version_string(ti.__version__)
    if taichi_version != EXPECTED_TAICHI_VERSION:
        raise RuntimeError(
            f"Taichi {EXPECTED_TAICHI_VERSION} is required; found {taichi_version}"
        )
    if args.nx < 4 or args.ny < 4:
        raise ValueError("nx and ny must both be at least 4")
    if not 0.0 < args.cfl < 1.0:
        raise ValueError("cfl must be strictly between 0 and 1")

    arch = {"cpu": ti.cpu, "cuda": ti.cuda}[args.arch]
    real = ti.f64 if args.precision == "f64" else ti.f32
    init_options = {
        "arch": arch,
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
        raise RuntimeError(
            f"CUDA was requested but Taichi resolved {resolved_arch}"
        )

    solver = KelvinHelmholtzSolver(
        nx=args.nx,
        ny=args.ny,
        real=real,
        precision_name=args.precision,
        cfl=args.cfl,
    )
    solver.initialize()
    solver.apply_boundary()
    metrics = solver.validate_numpy(step=0, check_dt=False)

    gui = None
    if args.show_gui:
        gui = ti.GUI("Kelvin-Helmholtz", (args.nx, args.ny))

    start = time.perf_counter()
    simulated_time = 0.0
    completed_steps = 0
    stopped_by_user = False
    target_tolerance = (
        max(1.0e-12, abs(args.target_time) * 1.0e-12)
        if args.target_time is not None
        else 0.0
    )
    for step in range(1, args.steps + 1):
        if gui is not None and not gui.running:
            stopped_by_user = True
            break

        remaining_time = (
            args.target_time - simulated_time
            if args.target_time is not None
            else None
        )
        if remaining_time is not None and remaining_time <= target_tolerance:
            break
        step_max_dt = args.max_dt
        if remaining_time is not None:
            step_max_dt = (
                remaining_time
                if step_max_dt is None
                else min(step_max_dt, remaining_time)
            )
        simulated_time += solver.advance_one_step(step, max_dt=step_max_dt)
        completed_steps = step
        reached_target = bool(
            args.target_time is not None
            and simulated_time >= args.target_time - target_tolerance
        )
        if step % args.check_every == 0 or step == args.steps or reached_target:
            metrics = solver.validate_numpy(step=step, check_dt=True)
            if args.target_time is not None:
                print(
                    "KH_PROGRESS "
                    + json.dumps(
                        {
                            "event": "fixed_time_progress",
                            "solver": (
                                "kelvin_helmholtz_jameson_"
                                "contact_sensor_enhanced"
                            ),
                            "step": step,
                            "simulated_time": float(simulated_time),
                            "target_time": args.target_time,
                            "dt": float(metrics["dt"]),
                        },
                        sort_keys=True,
                        allow_nan=False,
                    ),
                    flush=True,
                )

        if gui is not None and (
            step % args.render_every == 0 or step == args.steps
        ):
            gui.set_image(_normalized_density_image(solver, solver.state_numpy()))
            gui.show()
        if reached_target:
            break

    if completed_steps > 0 and completed_steps % args.check_every != 0:
        metrics = solver.validate_numpy(step=completed_steps, check_dt=True)
    target_time_reached = bool(
        args.target_time is None
        or abs(simulated_time - args.target_time) <= target_tolerance
    )
    if not stopped_by_user and not target_time_reached:
        raise RuntimeError(
            f"target time {args.target_time} was not reached within {args.steps} "
            f"steps; stopped at {simulated_time}"
        )
    elapsed_seconds = time.perf_counter() - start

    status = "stopped" if stopped_by_user else "ok"
    summary: dict[str, Any] = {
        "status": status,
        "solver": "kelvin_helmholtz_jameson_contact_sensor_enhanced",
        "taichi_version": taichi_version,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "matplotlib_version": matplotlib.__version__,
        "arch": args.arch,
        "requested_arch": args.arch,
        "resolved_arch": str(resolved_arch),
        "precision": args.precision,
        "block_dim": args.block_dim,
        "headless": not args.show_gui,
        "nx": args.nx,
        "ny": args.ny,
        "requested_steps": args.steps,
        "completed_steps": completed_steps,
        "check_every": args.check_every,
        "cfl": args.cfl,
        "target_time": args.target_time,
        "target_time_reached": target_time_reached,
        "max_dt": args.max_dt,
        "gamma": solver.gamma,
        "simulated_time": simulated_time,
        "elapsed_seconds": elapsed_seconds,
        "metrics": metrics,
    }
    _write_outputs(solver, args.output_dir, summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        summary = _run(args)
    except Exception as exc:
        failure = {
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "arch": args.arch,
            "requested_arch": args.arch,
            "precision": args.precision,
            "block_dim": args.block_dim,
            "target_time": args.target_time,
            "max_dt": args.max_dt,
            "nx": args.nx,
            "ny": args.ny,
            "requested_steps": args.steps,
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for stale_name in (
            "kelvin_helmholtz_final.png",
            "kelvin_helmholtz_final.npz",
        ):
            (args.output_dir / stale_name).unlink(missing_ok=True)
        failure_path = args.output_dir / "kelvin_helmholtz_summary.json"
        failure["outputs"] = {"json": str(failure_path.resolve())}
        failure_path.write_text(
            json.dumps(
                failure,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            "KH_SUMMARY "
            + json.dumps(failure, sort_keys=True, allow_nan=False)
        )
        return 2

    print(
        "KH_SUMMARY " + json.dumps(summary, sort_keys=True, allow_nan=False)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
