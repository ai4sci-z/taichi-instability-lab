"""Headless, finite-step runner for the legacy Rayleigh-Taylor solver.

The numerical path intentionally preserves the legacy component-wise WENO-Z
reconstruction, Roe-like scalar-dissipation flux, SSP-RK3 update, boundary
conditions, and gravitational source term. It is a reproducible baseline, not
a corrected Roe implementation.
"""

import argparse
import json
import os
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version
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

try:
    from .checkpointing import atomic_save_checkpoint, load_checkpoint
except ImportError:
    from checkpointing import atomic_save_checkpoint, load_checkpoint


REQUIRED_TAICHI_VERSION = "1.7.4"
SUMMARY_EVENT = "rayleigh_taylor_summary"


class SimulationValidationError(RuntimeError):
    """Raised when the numerical state is no longer physically admissible."""

    def __init__(self, diagnostics: dict[str, Any]):
        self.diagnostics = diagnostics
        super().__init__(json.dumps(diagnostics, sort_keys=True))


@ti.data_oriented
class RayleighTaylorSolver:
    """Legacy two-dimensional compressible Euler Rayleigh-Taylor solver."""

    ghost_cells = 3

    def __init__(
        self,
        nx: int,
        ny: int,
        real: Any,
        precision_name: str,
        gamma: float = 1.4,
        cfl: float = 0.5,
    ) -> None:
        self.nx = nx
        self.ny = ny
        self.real = real
        self.precision_name = precision_name
        self.gamma = gamma
        self.cfl = cfl
        self.weno_epsilon = 1.0e-20 if precision_name == "f64" else 1.0e-6
        self.pi = 3.141592653589793
        self.domain_width = 0.5
        self.domain_height = 1.5
        self.y_min = -0.75
        self.dx = self.domain_width / nx
        self.dy = self.domain_height / ny

        shape = (nx + 2 * self.ghost_cells, ny + 2 * self.ghost_cells)
        self.dt = ti.field(dtype=real, shape=())
        self.simulated_time = ti.field(dtype=ti.f64, shape=())
        self.invalid_state_count = ti.field(dtype=ti.i32, shape=())
        self.coord = ti.Vector.field(2, dtype=real, shape=shape)
        self.q = ti.Vector.field(4, dtype=real, shape=shape)
        self.q_old = ti.Vector.field(4, dtype=real, shape=shape)
        self.flux_x = ti.Vector.field(4, dtype=real, shape=shape)
        self.flux_y = ti.Vector.field(4, dtype=real, shape=shape)
        self.source = ti.Vector.field(4, dtype=real, shape=shape)
        self.residual = ti.Vector.field(4, dtype=real, shape=shape)

    @ti.kernel
    def initialize(self):
        self.simulated_time[None] = 0.0
        for i, j in self.q:
            x = (i - 2.5) * self.dx
            y = (j - 2.5) * self.dy + self.y_min
            rho = 1.0
            if y > 0.0:
                rho = 2.0

            perturbation = (
                0.01
                / 4.0
                * (1.0 + ti.cos(2.0 * self.pi * x / self.domain_width))
                * (1.0 + ti.cos(2.0 * self.pi * y / self.domain_height))
            )
            momentum_x = 0.0
            momentum_y = rho * perturbation
            pressure = 2.5 - rho * y
            total_energy = pressure / (self.gamma - 1.0) + 0.5 * (
                momentum_x**2 + momentum_y**2
            ) / rho

            self.coord[i, j] = ti.Vector([x, y])
            self.q[i, j] = ti.Vector(
                [rho, momentum_x, momentum_y, total_energy]
            )

    @ti.kernel
    def apply_boundary(self):
        # Periodic x boundary.
        for i, j in ti.ndrange(3, self.ny + 6):
            for component in ti.static(range(4)):
                self.q[i, j][component] = self.q[self.nx + i, j][component]

        for i, j in ti.ndrange((self.nx + 3, self.nx + 6), self.ny + 6):
            for component in ti.static(range(4)):
                self.q[i, j][component] = self.q[i - self.nx, j][component]

        # Slip walls in y: mirror density, x momentum, and energy; reverse y momentum.
        for i, j in ti.ndrange(self.nx + 6, 3):
            self.q[i, j][0] = self.q[i, 5 - j][0]
            self.q[i, j][1] = self.q[i, 5 - j][1]
            self.q[i, j][2] = -self.q[i, 5 - j][2]
            self.q[i, j][3] = self.q[i, 5 - j][3]

        for i, j in ti.ndrange(self.nx + 6, (self.ny + 3, self.ny + 6)):
            self.q[i, j][0] = self.q[i, 2 * self.ny + 5 - j][0]
            self.q[i, j][1] = self.q[i, 2 * self.ny + 5 - j][1]
            self.q[i, j][2] = -self.q[i, 2 * self.ny + 5 - j][2]
            self.q[i, j][3] = self.q[i, 2 * self.ny + 5 - j][3]

    @ti.func
    def pressure(self, state):
        return (self.gamma - 1.0) * (
            state[3] - 0.5 * (state[1] ** 2 + state[2] ** 2) / state[0]
        )

    @ti.kernel
    def compute_dt(self):
        self.dt[None] = 1.0e5
        for i, j in self.q:
            state = self.q[i, j]
            rho = state[0]
            velocity_x = state[1] / rho
            velocity_y = state[2] / rho
            pressure = self.pressure(state)
            sound_speed = ti.sqrt(self.gamma * pressure / rho)
            local_dt = self.cfl / (
                (ti.abs(velocity_x) + sound_speed) / self.dx
                + (ti.abs(velocity_y) + sound_speed) / self.dy
            )
            ti.atomic_min(self.dt[None], local_dt)

    @ti.kernel
    def cap_dt(self, max_dt: ti.f64):
        self.dt[None] = ti.min(self.dt[None], max_dt)

    @ti.kernel
    def accumulate_simulated_time(self):
        self.simulated_time[None] += self.dt[None]

    @ti.kernel
    def scan_state(self):
        self.invalid_state_count[None] = 0
        for i, j in self.q:
            state = self.q[i, j]
            density = state[0]
            pressure = self.pressure(state)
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
    def save_old_state(self):
        for i, j in self.q:
            self.q_old[i, j] = self.q[i, j]

    @ti.func
    def roe_like_flux(self, q_left, q_right, normal):
        normal_x = normal[0]
        normal_y = normal[1]

        rho_left = q_left[0]
        velocity_x_left = q_left[1] / rho_left
        velocity_y_left = q_left[2] / rho_left
        pressure_left = self.pressure(q_left)
        normal_velocity_left = (
            velocity_x_left * normal_x + velocity_y_left * normal_y
        )
        enthalpy_left = (q_left[3] + pressure_left) / rho_left

        rho_right = q_right[0]
        velocity_x_right = q_right[1] / rho_right
        velocity_y_right = q_right[2] / rho_right
        pressure_right = self.pressure(q_right)
        normal_velocity_right = (
            velocity_x_right * normal_x + velocity_y_right * normal_y
        )
        enthalpy_right = (q_right[3] + pressure_right) / rho_right

        flux_left = ti.Vector(
            [
                rho_left * normal_velocity_left,
                rho_left * normal_velocity_left * velocity_x_left
                + pressure_left * normal_x,
                rho_left * normal_velocity_left * velocity_y_left
                + pressure_left * normal_y,
                rho_left * normal_velocity_left * enthalpy_left,
            ]
        )
        flux_right = ti.Vector(
            [
                rho_right * normal_velocity_right,
                rho_right * normal_velocity_right * velocity_x_right
                + pressure_right * normal_x,
                rho_right * normal_velocity_right * velocity_y_right
                + pressure_right * normal_y,
                rho_right * normal_velocity_right * enthalpy_right,
            ]
        )

        density_ratio_sqrt = ti.sqrt(rho_right / rho_left)
        roe_velocity_x = (
            velocity_x_left + density_ratio_sqrt * velocity_x_right
        ) / (1.0 + density_ratio_sqrt)
        roe_velocity_y = (
            velocity_y_left + density_ratio_sqrt * velocity_y_right
        ) / (1.0 + density_ratio_sqrt)
        roe_enthalpy = (
            enthalpy_left + density_ratio_sqrt * enthalpy_right
        ) / (1.0 + density_ratio_sqrt)
        roe_sound_speed = ti.sqrt(
            (self.gamma - 1.0)
            * (
                roe_enthalpy
                - 0.5 * (roe_velocity_x**2 + roe_velocity_y**2)
            )
        )
        roe_normal_velocity = (
            roe_velocity_x * normal_x + roe_velocity_y * normal_y
        )

        # Retained for fidelity with the legacy function. These entropy-fixed
        # eigenvalues do not enter the legacy scalar-dissipation flux below.
        entropy_epsilon = 0.2 * roe_sound_speed
        eigenvalues = ti.Vector(
            [
                ti.abs(roe_normal_velocity),
                ti.abs(roe_normal_velocity + roe_sound_speed),
                ti.abs(roe_normal_velocity - roe_sound_speed),
            ]
        )
        for wave in ti.static(range(3)):
            if eigenvalues[wave] < entropy_epsilon:
                eigenvalues[wave] = (
                    eigenvalues[wave] ** 2 + entropy_epsilon**2
                ) / (2.0 * entropy_epsilon)

        dissipation_speed = roe_sound_speed + ti.abs(roe_normal_velocity)
        flux_difference = 2.0 * dissipation_speed * (q_right - q_left)
        return 0.5 * (flux_left + flux_right - flux_difference)

    @ti.func
    def weno_z(self, q1, q2, q3, q4, q5, right_or_left):
        reconstructed = ti.Vector([0.0, 0.0, 0.0, 0.0])
        for component in ti.static(range(4)):
            epsilon = self.weno_epsilon
            beta0 = 13.0 / 12.0 * (q1[component] - 2.0 * q2[component] + q3[component]) ** 2 + 0.25 * (
                q1[component] - 4.0 * q2[component] + 3.0 * q3[component]
            ) ** 2
            beta1 = 13.0 / 12.0 * (q2[component] - 2.0 * q3[component] + q4[component]) ** 2 + 0.25 * (
                q2[component] - q4[component]
            ) ** 2
            beta2 = 13.0 / 12.0 * (q3[component] - 2.0 * q4[component] + q5[component]) ** 2 + 0.25 * (
                3.0 * q3[component] - 4.0 * q4[component] + q5[component]
            ) ** 2
            tau5 = ti.abs(beta2 - beta0)
            alpha0 = 0.1 * (1.0 + (tau5 / (beta0 + epsilon)) ** 2)
            alpha1 = 0.6 * (1.0 + (tau5 / (beta1 + epsilon)) ** 2)
            alpha2 = 0.3 * (1.0 + (tau5 / (beta2 + epsilon)) ** 2)
            alpha_sum = alpha0 + alpha1 + alpha2
            weight0 = alpha0 / alpha_sum
            weight1 = alpha1 / alpha_sum
            weight2 = alpha2 / alpha_sum

            # The legacy left/right branches use the same formula. The caller
            # reverses the right stencil, which supplies the mirrored state.
            if right_or_left == 0:
                reconstructed[component] = weight0 * (
                    q1[component] / 3.0
                    - 7.0 * q2[component] / 6.0
                    + 11.0 * q3[component] / 6.0
                ) + weight1 * (
                    -q2[component] / 6.0
                    + 5.0 * q3[component] / 6.0
                    + q4[component] / 3.0
                ) + weight2 * (
                    q3[component] / 3.0
                    + 5.0 * q4[component] / 6.0
                    - q5[component] / 6.0
                )
            else:
                reconstructed[component] = weight0 * (
                    q1[component] / 3.0
                    - 7.0 * q2[component] / 6.0
                    + 11.0 * q3[component] / 6.0
                ) + weight1 * (
                    -q2[component] / 6.0
                    + 5.0 * q3[component] / 6.0
                    + q4[component] / 3.0
                ) + weight2 * (
                    q3[component] / 3.0
                    + 5.0 * q4[component] / 6.0
                    - q5[component] / 6.0
                )
        return reconstructed

    @ti.kernel
    def compute_residual(self):
        for i, j in ti.ndrange((3, self.nx + 4), (3, self.ny + 3)):
            q_left = self.weno_z(
                self.q[i - 3, j],
                self.q[i - 2, j],
                self.q[i - 1, j],
                self.q[i, j],
                self.q[i + 1, j],
                0,
            )
            q_right = self.weno_z(
                self.q[i + 2, j],
                self.q[i + 1, j],
                self.q[i, j],
                self.q[i - 1, j],
                self.q[i - 2, j],
                1,
            )
            self.flux_x[i, j] = self.roe_like_flux(
                q_left, q_right, ti.Vector([1.0, 0.0])
            )

        for i, j in ti.ndrange((3, self.nx + 3), (3, self.ny + 4)):
            q_left = self.weno_z(
                self.q[i, j - 3],
                self.q[i, j - 2],
                self.q[i, j - 1],
                self.q[i, j],
                self.q[i, j + 1],
                0,
            )
            q_right = self.weno_z(
                self.q[i, j + 2],
                self.q[i, j + 1],
                self.q[i, j],
                self.q[i, j - 1],
                self.q[i, j - 2],
                1,
            )
            self.flux_y[i, j] = self.roe_like_flux(
                q_left, q_right, ti.Vector([0.0, 1.0])
            )

        for i, j in ti.ndrange((3, self.nx + 3), (3, self.ny + 3)):
            self.source[i, j] = ti.Vector(
                [0.0, 0.0, -self.q[i, j][0], -self.q[i, j][2]]
            )
            self.residual[i, j] = (
                (self.flux_x[i, j] - self.flux_x[i + 1, j]) / self.dx
                + (self.flux_y[i, j] - self.flux_y[i, j + 1]) / self.dy
                + self.source[i, j]
            )

    @ti.kernel
    def update_rk_stage(self, stage: ti.i32):
        for i, j in ti.ndrange((3, self.nx + 3), (3, self.ny + 3)):
            if stage == 0:
                self.q[i, j] = (
                    self.q_old[i, j] + self.dt[None] * self.residual[i, j]
                )
            elif stage == 1:
                self.q[i, j] = (
                    self.q[i, j]
                    + 3.0 * self.q_old[i, j]
                    + self.dt[None] * self.residual[i, j]
                ) / 4.0
            else:
                self.q[i, j] = (
                    2.0 * self.q[i, j]
                    + self.q_old[i, j]
                    + 2.0 * self.dt[None] * self.residual[i, j]
                ) / 3.0

    def advance_one_step(
        self,
        step: int,
        defer_dt_sync: bool = False,
        max_dt: float | None = None,
    ) -> float | None:
        self.scan_state()
        if int(self.invalid_state_count[None]) != 0:
            # This produces detailed host-side diagnostics only on failure.
            self.validate_state(step=step - 1, step_dt=None)
            raise SimulationValidationError(
                {
                    "valid": False,
                    "reason": "invalid_state_before_time_step",
                    "step": step - 1,
                }
            )

        self.compute_dt()
        if max_dt is not None:
            self.cap_dt(max_dt)
        step_dt = None
        if defer_dt_sync:
            self.accumulate_simulated_time()
        else:
            step_dt = float(self.dt[None])
            if (
                not np.isfinite(step_dt)
                or step_dt <= 0.0
                or step_dt >= 0.5e5
            ):
                raise SimulationValidationError(
                    {
                        "valid": False,
                        "reason": "invalid_time_step",
                        "dt": _finite_float(step_dt),
                    }
                )

        self.save_old_state()
        for stage in range(3):
            self.compute_residual()
            self.update_rk_stage(stage)
            self.apply_boundary()
        return step_dt

    def state_numpy(self, include_ghost: bool = False) -> np.ndarray:
        state = self.q.to_numpy()
        if include_ghost:
            return state
        return state[3 : self.nx + 3, 3 : self.ny + 3, :].copy()

    def validate_state(self, step: int, step_dt: float | None) -> dict[str, Any]:
        state = self.state_numpy(include_ghost=True)
        rho = state[..., 0]
        momentum_x = state[..., 1]
        momentum_y = state[..., 2]
        energy = state[..., 3]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            pressure = (self.gamma - 1.0) * (
                energy - 0.5 * (momentum_x**2 + momentum_y**2) / rho
            )

        state_finite = bool(np.isfinite(state).all())
        pressure_finite = bool(np.isfinite(pressure).all())
        rho_positive = bool((rho > 0.0).all())
        pressure_positive = bool((pressure > 0.0).all())
        dt_positive = (
            None
            if step_dt is None
            else bool(np.isfinite(step_dt)) and step_dt > 0.0
        )
        diagnostics = {
            "step": step,
            "valid": bool(
                state_finite
                and pressure_finite
                and rho_positive
                and pressure_positive
                and dt_positive is not False
            ),
            "state_finite": state_finite,
            "pressure_finite": pressure_finite,
            "rho_positive": rho_positive,
            "pressure_positive": pressure_positive,
            "dt_positive": dt_positive,
            "dt": _finite_float(step_dt),
            "rho_min": _finite_min(rho),
            "rho_max": _finite_max(rho),
            "pressure_min": _finite_min(pressure),
            "pressure_max": _finite_max(pressure),
        }
        if not diagnostics["valid"]:
            raise SimulationValidationError(diagnostics)
        return diagnostics


def _finite_float(value: float | None) -> float | None:
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def _finite_min(values: np.ndarray) -> float | None:
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return None
    return float(np.min(finite_values))


def _finite_max(values: np.ndarray) -> float | None:
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return None
    return float(np.max(finite_values))


def require_taichi_174() -> str:
    try:
        installed = version("taichi")
    except PackageNotFoundError as exc:
        raise RuntimeError("Taichi 1.7.4 is required but is not installed") from exc
    if installed != REQUIRED_TAICHI_VERSION:
        raise RuntimeError(
            f"Taichi {REQUIRED_TAICHI_VERSION} is required; found {installed}"
        )
    return installed


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def positive_float(value: str) -> float:
    parsed = float(value)
    if not np.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a finite, headless Rayleigh-Taylor baseline simulation."
    )
    parser.add_argument("--nx", type=positive_int, default=32)
    parser.add_argument("--ny", type=positive_int, default=96)
    parser.add_argument("--steps", type=positive_int, default=2)
    parser.add_argument(
        "--arch",
        choices=("cpu", "cuda"),
        default="cuda",
        help="Taichi backend. Use cuda on an NVIDIA host and cpu as fallback.",
    )
    parser.add_argument("--precision", choices=("f32", "f64"), default="f64")
    parser.add_argument(
        "--block-dim",
        type=int,
        choices=(64, 128, 256, 512),
        help="Override Taichi's default GPU block size for performance tuning.",
    )
    parser.add_argument(
        "--defer-dt-sync",
        action="store_true",
        help=(
            "Accumulate simulation time on device and read dt only at state "
            "checkpoints, avoiding one host synchronization per step."
        ),
    )
    parser.add_argument("--check-interval", type=positive_int, default=1)
    parser.add_argument("--cfl", type=float, default=0.5)
    parser.add_argument(
        "--target-time",
        type=positive_float,
        help="Stop exactly at this physical time by clipping only the final dt.",
    )
    parser.add_argument(
        "--max-dt",
        type=positive_float,
        help="Optional upper bound for dt; omitted by default.",
    )
    parser.add_argument(
        "--checkpoint-every-seconds",
        type=positive_float,
        help="Atomically replace the latest restart checkpoint at this interval.",
    )
    parser.add_argument("--checkpoint-path", type=Path)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument(
        "--wall-time-limit-seconds",
        type=positive_float,
        help="Checkpoint and stop cleanly after this wall time.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/rayleigh_taylor"),
    )
    return parser


def validate_arguments(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.nx < 4 or args.ny < 4:
        parser.error("--nx and --ny must both be at least 4")
    if not np.isfinite(args.cfl) or args.cfl <= 0.0:
        parser.error("--cfl must be finite and positive")
    if args.target_time is not None and args.defer_dt_sync:
        parser.error("--target-time requires per-step dt synchronization")
    if args.resume_from is not None and not args.resume_from.is_file():
        parser.error(f"--resume-from does not exist: {args.resume_from}")
    for option, path in (
        ("--checkpoint-path", args.checkpoint_path),
        ("--resume-from", args.resume_from),
    ):
        if path is not None and path.suffix != ".npz":
            parser.error(f"{option} must end in .npz")


def primitive_arrays(
    conserved: np.ndarray, gamma: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rho = conserved[..., 0]
    momentum_x = conserved[..., 1]
    momentum_y = conserved[..., 2]
    energy = conserved[..., 3]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        velocity_x = momentum_x / rho
        velocity_y = momentum_y / rho
        pressure = (gamma - 1.0) * (
            energy - 0.5 * (momentum_x**2 + momentum_y**2) / rho
        )
    return velocity_x, velocity_y, pressure


def write_outputs(
    solver: RayleighTaylorSolver,
    output_dir: Path,
    metadata: dict[str, Any],
) -> dict[str, str]:
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    conserved = solver.state_numpy()
    velocity_x, velocity_y, pressure = primitive_arrays(conserved, solver.gamma)
    x = (np.arange(solver.nx, dtype=np.float64) + 0.5) * solver.dx
    y = solver.y_min + (np.arange(solver.ny, dtype=np.float64) + 0.5) * solver.dy

    png_path = output_dir / "rayleigh_taylor_density.png"
    npz_path = output_dir / "rayleigh_taylor_final.npz"
    json_path = output_dir / "rayleigh_taylor_summary.json"

    np.savez_compressed(
        npz_path,
        x=x,
        y=y,
        conserved=conserved,
        density=conserved[..., 0],
        momentum_x=conserved[..., 1],
        momentum_y=conserved[..., 2],
        total_energy=conserved[..., 3],
        velocity_x=velocity_x,
        velocity_y=velocity_y,
        pressure=pressure,
        simulation_time=np.asarray(metadata["simulation_time"]),
        final_dt=np.asarray(metadata["diagnostics"]["dt"]),
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(5.2, 7.0), constrained_layout=True)
    image = axis.imshow(
        conserved[..., 0].T,
        origin="lower",
        extent=(0.0, solver.domain_width, solver.y_min, -solver.y_min),
        aspect="equal",
        cmap="viridis",
        vmin=1.0,
        vmax=2.0,
        interpolation="nearest",
    )
    axis.set_title(
        f"Rayleigh-Taylor density, step {metadata['completed_steps']}"
    )
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    figure.colorbar(image, ax=axis, label="density")
    figure.savefig(png_path, dpi=180)
    plt.close(figure)

    paths = {
        "png": str(png_path),
        "npz": str(npz_path),
        "json": str(json_path),
    }
    metadata["outputs"] = paths
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=True, indent=2, sort_keys=True)
        stream.write("\n")
    return paths


def write_failure_output(
    output_dir: Path,
    args: argparse.Namespace,
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # A failed rerun must not leave success artifacts from an older run in the
    # same directory, where they could be mistaken for current results.
    for stale_name in (
        "rayleigh_taylor_density.png",
        "rayleigh_taylor_final.npz",
    ):
        (output_dir / stale_name).unlink(missing_ok=True)

    json_path = output_dir / "rayleigh_taylor_summary.json"
    failure = {
        "event": SUMMARY_EVENT,
        "status": "failed_validation",
        "arch": args.arch,
        "precision": args.precision,
        "block_dim": args.block_dim,
        "defer_dt_sync": args.defer_dt_sync,
        "nx": args.nx,
        "ny": args.ny,
        "requested_steps": args.steps,
        "check_interval": args.check_interval,
        "cfl": args.cfl,
        "target_time": args.target_time,
        "max_dt": args.max_dt,
        "checkpoint_every_seconds": args.checkpoint_every_seconds,
        "checkpoint_path": (
            str(args.checkpoint_path) if args.checkpoint_path else None
        ),
        "resume_from": str(args.resume_from) if args.resume_from else None,
        "wall_time_limit_seconds": args.wall_time_limit_seconds,
        "diagnostics": diagnostics,
        "outputs": {"json": str(json_path)},
    }
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(failure, stream, ensure_ascii=True, indent=2, sort_keys=True)
        stream.write("\n")
    return failure


def run(args: argparse.Namespace) -> dict[str, Any]:
    taichi_version = require_taichi_174()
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

    solver = RayleighTaylorSolver(
        nx=args.nx,
        ny=args.ny,
        real=real,
        precision_name=args.precision,
        cfl=args.cfl,
    )
    started = time.perf_counter()
    checkpoint_config = {
        "solver": "legacy_weno_z_roe_like_ssp_rk3",
        "nx": args.nx,
        "ny": args.ny,
        "precision": args.precision,
        "defer_dt_sync": args.defer_dt_sync,
        "gamma": solver.gamma,
        "cfl": args.cfl,
        "target_time": args.target_time,
        "max_dt": args.max_dt,
    }
    checkpoint_path = (
        args.checkpoint_path.expanduser().resolve()
        if args.checkpoint_path is not None
        else args.resume_from.expanduser().resolve()
        if args.resume_from is not None
        else args.output_dir.expanduser().resolve()
        / "rayleigh_taylor_checkpoint.npz"
    )
    resume_evidence = None
    if args.resume_from is not None:
        state, simulation_time, completed_steps, resume_evidence = load_checkpoint(
            args.resume_from, checkpoint_config
        )
        expected_shape = (args.nx + 6, args.ny + 6, 4)
        if state.shape != expected_shape:
            raise ValueError(
                f"checkpoint state shape {state.shape} != {expected_shape}"
            )
        expected_dtype = np.dtype(np.float64 if args.precision == "f64" else np.float32)
        if state.dtype != expected_dtype:
            raise ValueError(
                f"checkpoint state dtype {state.dtype} != {expected_dtype}"
            )
        solver.q.from_numpy(state)
        solver.simulated_time[None] = simulation_time
        solver.apply_boundary()
    else:
        solver.initialize()
        solver.apply_boundary()
        simulation_time = 0.0
        completed_steps = 0
    diagnostics = solver.validate_state(step=completed_steps, step_dt=None)

    check_count = 1
    checkpoint_info = None
    last_checkpoint_at = time.perf_counter()
    wall_time_limit_reached = False

    def save_checkpoint() -> dict[str, Any]:
        solver.scan_state()
        invalid_count = int(solver.invalid_state_count[None])
        if invalid_count != 0:
            raise SimulationValidationError(
                {
                    "valid": False,
                    "reason": "invalid_state_before_checkpoint",
                    "step": completed_steps,
                    "invalid_state_count": invalid_count,
                }
            )
        info = atomic_save_checkpoint(
            checkpoint_path,
            solver.state_numpy(include_ghost=True),
            simulation_time,
            completed_steps,
            checkpoint_config,
        )
        print(
            json.dumps(
                {"event": "checkpoint_ready", **info},
                ensure_ascii=True,
                sort_keys=True,
            ),
            flush=True,
        )
        return info

    target_tolerance = (
        max(1.0e-12, abs(args.target_time) * 1.0e-12)
        if args.target_time is not None
        else 0.0
    )
    for step in range(completed_steps + 1, args.steps + 1):
        remaining_time = (
            args.target_time - simulation_time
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
        step_dt = solver.advance_one_step(
            step,
            defer_dt_sync=args.defer_dt_sync,
            max_dt=step_max_dt,
        )
        if step_dt is not None:
            simulation_time += step_dt
        completed_steps = step
        reached_target = bool(
            args.target_time is not None
            and simulation_time >= args.target_time - target_tolerance
        )
        if (
            step % args.check_interval == 0
            or step == args.steps
            or reached_target
        ):
            if step_dt is None:
                step_dt = float(solver.dt[None])
            diagnostics = solver.validate_state(step=step, step_dt=step_dt)
            check_count += 1
            if args.target_time is not None:
                print(
                    json.dumps(
                        {
                            "event": "fixed_time_progress",
                            "solver": "rayleigh_taylor",
                            "step": step,
                            "simulation_time": float(simulation_time),
                            "target_time": args.target_time,
                            "dt": float(step_dt),
                        },
                        ensure_ascii=True,
                        sort_keys=True,
                    ),
                    flush=True,
                )
        if reached_target:
            break
        now = time.perf_counter()
        if (
            args.wall_time_limit_seconds is not None
            and now - started >= args.wall_time_limit_seconds
        ):
            checkpoint_info = save_checkpoint()
            wall_time_limit_reached = True
            break
        if (
            args.checkpoint_every_seconds is not None
            and now - last_checkpoint_at >= args.checkpoint_every_seconds
        ):
            checkpoint_info = save_checkpoint()
            last_checkpoint_at = time.perf_counter()

    if args.defer_dt_sync:
        simulation_time = float(solver.simulated_time[None])

    target_time_reached = bool(
        args.target_time is None
        or abs(simulation_time - args.target_time) <= target_tolerance
    )
    if not target_time_reached and not wall_time_limit_reached:
        raise RuntimeError(
            f"target time {args.target_time} was not reached within {args.steps} steps; "
            f"stopped at {simulation_time}"
        )

    metadata: dict[str, Any] = {
        "event": SUMMARY_EVENT,
        "status": "checkpointed" if wall_time_limit_reached else "ok",
        "solver": "legacy_weno_z_roe_like_ssp_rk3",
        "taichi_version": taichi_version,
        "arch": args.arch,
        "requested_arch": args.arch,
        "resolved_arch": str(resolved_arch),
        "precision": args.precision,
        "block_dim": args.block_dim,
        "defer_dt_sync": args.defer_dt_sync,
        "nx": args.nx,
        "ny": args.ny,
        "requested_steps": args.steps,
        "completed_steps": completed_steps,
        "check_interval": args.check_interval,
        "check_count": check_count,
        "cfl": args.cfl,
        "target_time": args.target_time,
        "target_time_reached": target_time_reached,
        "max_dt": args.max_dt,
        "checkpoint_every_seconds": args.checkpoint_every_seconds,
        "checkpoint_path": str(checkpoint_path),
        "latest_checkpoint": checkpoint_info,
        "resume_from": str(args.resume_from) if args.resume_from else None,
        "resume_evidence": resume_evidence,
        "wall_time_limit_seconds": args.wall_time_limit_seconds,
        "wall_time_limit_reached": wall_time_limit_reached,
        "gamma": solver.gamma,
        "simulation_time": float(simulation_time),
        "diagnostics": diagnostics,
        "elapsed_seconds_before_output": float(time.perf_counter() - started),
    }
    if wall_time_limit_reached:
        output_dir = args.output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "rayleigh_taylor_summary.json"
        metadata["outputs"] = {
            "json": str(json_path),
            "checkpoint": str(checkpoint_path),
        }
        with json_path.open("w", encoding="utf-8") as stream:
            json.dump(metadata, stream, ensure_ascii=True, indent=2, sort_keys=True)
            stream.write("\n")
    else:
        write_outputs(solver, args.output_dir, metadata)
    metadata["elapsed_seconds_total"] = float(time.perf_counter() - started)

    # Rewrite after total timing is known so the file and stdout agree.
    json_path = Path(metadata["outputs"]["json"])
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=True, indent=2, sort_keys=True)
        stream.write("\n")
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_arguments(args, parser)
    try:
        summary = run(args)
    except SimulationValidationError as exc:
        failure = write_failure_output(args.output_dir, args, exc.diagnostics)
        print(json.dumps(failure, ensure_ascii=True, sort_keys=True), flush=True)
        return 2
    print(json.dumps(summary, ensure_ascii=True, sort_keys=True), flush=True)
    return 75 if summary.get("status") == "checkpointed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
