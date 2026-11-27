#!/usr/bin/env python3
"""Reference-free PINN for a regularized 2-D compressible Euler KH case.

The model is intentionally separate from the Taichi solvers.  It uses the
smooth, single-shear initial condition in ``pinn_kh_case.py`` and must not be
described as the legacy discontinuous Kelvin-Helmholtz initial condition.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import traceback
from typing import Any, Callable

import numpy as np

from pinn_kh_case import CASE_CONFIG, conserved_numpy, initial_primitive_numpy

try:
    import torch
    from torch import nn
except ImportError:  # Keep the case definition and CLI help usable without Torch.
    torch = None
    nn = None


SCHEMA_VERSION = 1
METHOD = "reference-free-physics-informed-neural-network"
CASE_RELATION = (
    "Smooth single shear layer with a periodic sine perturbation; this is a "
    "regularized PINN test case, not the legacy discontinuous/non-periodic case."
)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError:
        pass


def atomic_write_json(path: Path, value: Any) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(
                value,
                stream,
                indent=2,
                sort_keys=True,
                ensure_ascii=True,
                allow_nan=False,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_save_npz(path: Path, arrays: dict[str, Any]) -> None:
    path = path.expanduser().resolve()
    if path.suffix != ".npz":
        raise ValueError("prediction output must end in .npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(temporary, **arrays)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _require_torch() -> tuple[Any, Any]:
    if torch is None or nn is None:
        raise RuntimeError(
            "PyTorch is required for PINN training and inference; use the "
            "server /venv/main/bin/python environment"
        )
    return torch, nn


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


def _fraction(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("value must be in [0, 1]")
    return parsed


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    width: int = 256
    depth: int = 6
    fourier_modes: int = 4
    time_end: float = 0.5
    log_density_scale: float = 0.5
    velocity_x_scale: float = 1.0
    velocity_y_scale: float = 0.5
    log_pressure_scale: float = 0.5

    def validate(self) -> None:
        if self.width <= 0 or self.depth <= 0 or self.fourier_modes <= 0:
            raise ValueError("width, depth, and fourier_modes must be positive")
        for name in (
            "time_end",
            "log_density_scale",
            "velocity_x_scale",
            "velocity_y_scale",
            "log_pressure_scale",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")


@dataclasses.dataclass(frozen=True)
class TrainingConfig:
    iterations: int
    batch_size: int
    learning_rate: float
    dtype: str
    device: str
    seed: int
    interface_fraction: float
    interface_sigma: float
    gradient_clip: float
    log_every: int
    status_every_seconds: float
    checkpoint_every_seconds: float
    wall_time_limit_seconds: float
    validation_points: int


def case_config(time_end: float) -> dict[str, Any]:
    result = dict(CASE_CONFIG)
    result.update(
        {
            "x_min": 0.0,
            "x_max": float(CASE_CONFIG["lx"]),
            "y_min": 0.0,
            "y_max": float(CASE_CONFIG["ly"]),
            "time_min": 0.0,
            "time_max": float(time_end),
            "relation_to_original": CASE_RELATION,
        }
    )
    return result


def validate_case_config(config: dict[str, Any]) -> None:
    required = (
        "lx",
        "ly",
        "gamma",
        "shear_delta",
        "perturbation_width",
        "perturbation_amplitude",
        "mode",
        "pressure",
        "time_max",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError("case config is missing: " + ", ".join(missing))
    for key in required:
        value = float(config[key])
        if not math.isfinite(value):
            raise ValueError(f"case config {key} is not finite")
    if float(config["lx"]) <= 0.0 or float(config["ly"]) <= 0.0:
        raise ValueError("case domain lengths must be positive")
    if float(config["gamma"]) <= 1.0:
        raise ValueError("gamma must be greater than one")
    if float(config["time_max"]) <= 0.0:
        raise ValueError("time_max must be positive")


def validate_prediction_coordinates(
    x: np.ndarray,
    y: np.ndarray,
    simulation_time: float,
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.size < 2 or y.size < 2:
        raise ValueError("x and y must be one-dimensional arrays with at least 2 points")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("prediction coordinates contain non-finite values")
    if np.any(np.diff(x) <= 0.0) or np.any(np.diff(y) <= 0.0):
        raise ValueError("prediction coordinates must be strictly increasing")
    if not math.isfinite(simulation_time):
        raise ValueError("prediction time must be finite")
    tolerance = 1.0e-12
    bounds = (
        ("x", float(x[0]), float(x[-1]), 0.0, float(config["lx"])),
        ("y", float(y[0]), float(y[-1]), 0.0, float(config["ly"])),
    )
    for name, observed_min, observed_max, allowed_min, allowed_max in bounds:
        if observed_min < allowed_min - tolerance or observed_max > allowed_max + tolerance:
            raise ValueError(
                f"{name} coordinates [{observed_min}, {observed_max}] exceed "
                f"training domain [{allowed_min}, {allowed_max}]"
            )
    if simulation_time < -tolerance or simulation_time > float(config["time_max"]) + tolerance:
        raise ValueError(
            f"prediction time {simulation_time} exceeds training interval "
            f"[0, {config['time_max']}]"
        )
    return x, y


def initial_primitive_torch(
    x: Any, y: Any, config: dict[str, Any]
) -> dict[str, Any]:
    module, _ = _require_torch()
    eta = y / float(config["ly"])
    denominator = module.tanh(
        module.as_tensor(
            0.5 / float(config["shear_delta"]), dtype=x.dtype, device=x.device
        )
    )
    layer = 0.5 * (
        1.0
        - module.tanh((eta - 0.5) / float(config["shear_delta"]))
        / denominator
    )
    density = 1.0 + layer
    velocity_x = layer - 0.5
    velocity_y = (
        float(config["perturbation_amplitude"])
        * module.sin(
            2.0
            * math.pi
            * int(config["mode"])
            * x
            / float(config["lx"])
        )
        * module.exp(
            -((eta - 0.5) / float(config["perturbation_width"])) ** 2
        )
        * 4.0
        * eta
        * (1.0 - eta)
    )
    return {
        "density": density,
        "velocity_x": velocity_x,
        "velocity_y": velocity_y,
        "pressure": module.full_like(density, float(config["pressure"])),
    }


if nn is not None:

    class PeriodicEulerPINN(nn.Module):
        """MLP with hard initial, x-periodic, and fixed-y boundary constraints."""

        def __init__(self, model_config: ModelConfig, config: dict[str, Any]):
            super().__init__()
            model_config.validate()
            validate_case_config(config)
            self.model_config = model_config
            self.case_config = dict(config)
            input_width = 2 * model_config.fourier_modes + 2
            layers: list[Any] = []
            current_width = input_width
            for _ in range(model_config.depth):
                layers.append(nn.Linear(current_width, model_config.width))
                layers.append(nn.Tanh())
                current_width = model_config.width
            layers.append(nn.Linear(current_width, 4))
            self.network = nn.Sequential(*layers)
            self.reset_parameters()

        def reset_parameters(self) -> None:
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_normal_(module.weight, gain=1.0)
                    nn.init.zeros_(module.bias)

        def forward(self, coordinates: Any) -> dict[str, Any]:
            if coordinates.ndim != 2 or coordinates.shape[1] != 3:
                raise ValueError("coordinates must have shape (batch, 3) for x/y/t")
            x = coordinates[:, 0]
            y = coordinates[:, 1]
            t = coordinates[:, 2]
            lx = float(self.case_config["lx"])
            ly = float(self.case_config["ly"])
            theta = 2.0 * math.pi * x / lx
            features = []
            for mode in range(1, self.model_config.fourier_modes + 1):
                features.extend((torch.sin(mode * theta), torch.cos(mode * theta)))
            eta = y / ly
            tau = t / self.model_config.time_end
            features.extend((2.0 * eta - 1.0, 2.0 * tau - 1.0))
            raw = torch.tanh(self.network(torch.stack(features, dim=1)))

            initial = initial_primitive_torch(x, y, self.case_config)
            boundary_factor = 4.0 * eta * (1.0 - eta)
            hard_factor = tau * boundary_factor
            density = initial["density"] * torch.exp(
                self.model_config.log_density_scale * hard_factor * raw[:, 0]
            )
            velocity_x = initial["velocity_x"] + (
                self.model_config.velocity_x_scale * hard_factor * raw[:, 1]
            )
            velocity_y = initial["velocity_y"] + (
                self.model_config.velocity_y_scale * hard_factor * raw[:, 2]
            )
            pressure = initial["pressure"] * torch.exp(
                self.model_config.log_pressure_scale * hard_factor * raw[:, 3]
            )
            gamma = float(self.case_config["gamma"])
            energy = pressure / (gamma - 1.0) + 0.5 * density * (
                velocity_x.square() + velocity_y.square()
            )
            conserved = torch.stack(
                (
                    density,
                    density * velocity_x,
                    density * velocity_y,
                    energy,
                ),
                dim=1,
            )
            return {
                "density": density,
                "velocity_x": velocity_x,
                "velocity_y": velocity_y,
                "pressure": pressure,
                "energy": energy,
                "conserved": conserved,
            }

else:

    class PeriodicEulerPINN:  # pragma: no cover - exercised only without Torch.
        def __init__(self, *_: Any, **__: Any) -> None:
            _require_torch()


def _partial(
    values: Any, coordinates: Any, axis: int, *, create_graph: bool
) -> Any:
    if not values.requires_grad:
        return torch.zeros_like(coordinates[:, axis])
    gradient = torch.autograd.grad(
        values,
        coordinates,
        grad_outputs=torch.ones_like(values),
        create_graph=create_graph,
        retain_graph=True,
        allow_unused=True,
    )[0]
    if gradient is None:
        return torch.zeros_like(coordinates[:, axis])
    return gradient[:, axis]


def euler_residuals(
    model: Callable[[Any], dict[str, Any]],
    coordinates: Any,
    gamma: float,
    *,
    create_graph: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Return conservative 2-D Euler residuals using physical x/y/t inputs."""
    _require_torch()
    coordinates = coordinates.detach().clone().requires_grad_(True)
    fields = model(coordinates)
    conserved = fields["conserved"]
    density = fields["density"]
    velocity_x = fields["velocity_x"]
    velocity_y = fields["velocity_y"]
    pressure = fields["pressure"]
    energy = fields["energy"]
    flux_x = torch.stack(
        (
            density * velocity_x,
            density * velocity_x.square() + pressure,
            density * velocity_x * velocity_y,
            (energy + pressure) * velocity_x,
        ),
        dim=1,
    )
    flux_y = torch.stack(
        (
            density * velocity_y,
            density * velocity_x * velocity_y,
            density * velocity_y.square() + pressure,
            (energy + pressure) * velocity_y,
        ),
        dim=1,
    )
    components = []
    for index in range(4):
        components.append(
            _partial(conserved[:, index], coordinates, 2, create_graph=create_graph)
            + _partial(flux_x[:, index], coordinates, 0, create_graph=create_graph)
            + _partial(flux_y[:, index], coordinates, 1, create_graph=create_graph)
        )
    return torch.stack(components, dim=1), fields


def residual_scales(config: dict[str, Any], *, device: Any, dtype: Any) -> Any:
    gamma = float(config["gamma"])
    rho_scale = 2.0
    wave_speed = 0.5 + math.sqrt(gamma * float(config["pressure"]))
    time_scale = float(config["ly"]) / wave_speed
    momentum_scale = rho_scale * wave_speed
    energy_scale = float(config["pressure"]) / (gamma - 1.0) + (
        0.5 * rho_scale * wave_speed**2
    )
    return torch.as_tensor(
        (
            rho_scale / time_scale,
            momentum_scale / time_scale,
            momentum_scale / time_scale,
            energy_scale / time_scale,
        ),
        device=device,
        dtype=dtype,
    )


def physics_loss(
    model: Any, coordinates: Any, config: dict[str, Any]
) -> tuple[Any, dict[str, Any]]:
    residual, fields = euler_residuals(
        model, coordinates, float(config["gamma"]), create_graph=True
    )
    scales = residual_scales(config, device=residual.device, dtype=residual.dtype)
    normalized = residual / scales.reshape(1, 4)
    component_losses = normalized.square().mean(dim=0)
    total = component_losses.sum()
    details = {
        "continuity": component_losses[0],
        "momentum_x": component_losses[1],
        "momentum_y": component_losses[2],
        "energy": component_losses[3],
        "density_min": fields["density"].min(),
        "pressure_min": fields["pressure"].min(),
    }
    return total, details


def _configure_torch(
    seed: int, dtype_name: str, device_name: str
) -> tuple[Any, Any, Any]:
    module, _ = _require_torch()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device_name == "cuda":
        if not module.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but torch.cuda.is_available() is false; "
                "there is no CPU fallback"
            )
        device = module.device("cuda")
    else:
        device = module.device("cpu")
    dtype = {"float32": module.float32, "float64": module.float64}[dtype_name]
    np.random.seed(seed)
    module.manual_seed(seed)
    if device.type == "cuda":
        module.cuda.manual_seed_all(seed)
        module.set_float32_matmul_precision("high")
        module.backends.cuda.matmul.allow_tf32 = True
        module.backends.cudnn.allow_tf32 = True
        module.backends.cudnn.benchmark = True
    module.use_deterministic_algorithms(False)
    generator = module.Generator(device=device)
    generator.manual_seed(seed + 17)
    return device, dtype, generator


def sample_collocation(
    batch_size: int,
    config: dict[str, Any],
    *,
    device: Any,
    dtype: Any,
    generator: Any,
    interface_fraction: float,
    interface_sigma: float,
) -> Any:
    uniform = torch.rand((batch_size, 3), device=device, dtype=dtype, generator=generator)
    x = float(config["lx"]) * uniform[:, 0]
    y = float(config["ly"]) * uniform[:, 1]
    interface_count = int(round(batch_size * interface_fraction))
    if interface_count:
        focused = 0.5 + interface_sigma * torch.randn(
            interface_count, device=device, dtype=dtype, generator=generator
        )
        y[:interface_count] = focused.clamp_(0.0, 1.0) * float(config["ly"])
    t = float(config["time_max"]) * uniform[:, 2]
    return torch.stack((x, y, t), dim=1)


def _hardware_evidence(device: Any) -> dict[str, Any]:
    if device.type != "cuda":
        return {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
            "device": str(device),
        }
    properties = torch.cuda.get_device_properties(device)
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device": str(device),
        "device_name": properties.name,
        "device_total_memory_bytes": int(properties.total_memory),
        "device_capability": list(torch.cuda.get_device_capability(device)),
    }


def _checkpoint_payload(
    model: Any,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    config: dict[str, Any],
    step: int,
    loss: float,
    started_utc: str,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "method": METHOD,
        "created_utc": utc_now(),
        "started_utc": started_utc,
        "step": int(step),
        "loss": float(loss),
        "model_config": dataclasses.asdict(model_config),
        "training_config": dataclasses.asdict(training_config),
        "case_config": config,
        "model_state_dict": {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        },
        "reference_data_used_for_training": False,
        "validity_scope": {
            "x": [0.0, float(config["lx"])],
            "y": [0.0, float(config["ly"])],
            "t": [0.0, float(config["time_max"])],
        },
    }


def publish_checkpoint(
    checkpoint_dir: Path, payload: dict[str, Any]
) -> dict[str, Any]:
    _require_torch()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    step = int(payload["step"])
    checkpoint = checkpoint_dir / f"model-step-{step:08d}.pt"
    ready = checkpoint.with_suffix(checkpoint.suffix + ".ready.json")
    if checkpoint.exists() or ready.exists():
        raise FileExistsError(f"immutable checkpoint already exists: {checkpoint}")
    temporary = checkpoint_dir / f".{checkpoint.name}.{os.getpid()}.tmp"
    try:
        torch.save(payload, temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, checkpoint)
        _fsync_directory(checkpoint_dir)
    finally:
        temporary.unlink(missing_ok=True)
    evidence = {
        "schema_version": SCHEMA_VERSION,
        "status": "ready",
        "step": step,
        "loss": float(payload["loss"]),
        "path": str(checkpoint.resolve()),
        "size_bytes": checkpoint.stat().st_size,
        "sha256": sha256(checkpoint),
        "created_utc": utc_now(),
    }
    atomic_write_json(ready, evidence)
    return evidence


def load_checkpoint(path: Path, device: Any) -> dict[str, Any]:
    _require_torch()
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {path}")
    payload = torch.load(path, map_location=device, weights_only=True)
    if int(payload.get("schema_version", -1)) != SCHEMA_VERSION:
        raise ValueError("unsupported PINN checkpoint schema")
    if payload.get("method") != METHOD:
        raise ValueError("checkpoint was not produced by this PINN method")
    validate_case_config(dict(payload["case_config"]))
    return payload


def _memory_metrics(device: Any) -> dict[str, float]:
    if device.type != "cuda":
        return {
            "cuda_allocated_mib": 0.0,
            "cuda_reserved_mib": 0.0,
            "cuda_peak_allocated_mib": 0.0,
        }
    mib = 1024.0 * 1024.0
    return {
        "cuda_allocated_mib": float(torch.cuda.memory_allocated(device) / mib),
        "cuda_reserved_mib": float(torch.cuda.memory_reserved(device) / mib),
        "cuda_peak_allocated_mib": float(
            torch.cuda.max_memory_allocated(device) / mib
        ),
    }


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()


def _validation_metrics(
    model: Any,
    config: dict[str, Any],
    count: int,
    *,
    device: Any,
    dtype: Any,
    seed: int,
) -> dict[str, Any]:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed + 1_000_003)
    coordinates = sample_collocation(
        count,
        config,
        device=device,
        dtype=dtype,
        generator=generator,
        interface_fraction=0.5,
        interface_sigma=0.1,
    )
    residual, fields = euler_residuals(
        model, coordinates, float(config["gamma"]), create_graph=False
    )
    scales = residual_scales(config, device=device, dtype=dtype)
    normalized = residual / scales.reshape(1, 4)
    return {
        "points": count,
        "seed": seed + 1_000_003,
        "normalized_residual_rms": [
            float(value) for value in normalized.square().mean(dim=0).sqrt().detach().cpu()
        ],
        "normalized_residual_max_abs": [
            float(value) for value in normalized.abs().max(dim=0).values.detach().cpu()
        ],
        "density_min": float(fields["density"].min().detach().cpu()),
        "pressure_min": float(fields["pressure"].min().detach().cpu()),
        "reference_data_used": False,
    }


def train(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.expanduser().resolve()
    checkpoint_dir = output_dir / "checkpoints"
    status_path = output_dir / "training_status.json"
    summary_path = output_dir / "training_summary.json"
    loss_path = output_dir / "loss.jsonl"
    if args.resume_from is None and any(
        path.exists() for path in (status_path, summary_path, loss_path, checkpoint_dir)
    ):
        raise FileExistsError(
            f"training output already exists in {output_dir}; use a new directory "
            "or --resume-from"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    model_config = ModelConfig(
        width=args.width,
        depth=args.depth,
        fourier_modes=args.fourier_modes,
        time_end=args.time_end,
    )
    model_config.validate()
    config = case_config(args.time_end)
    validate_case_config(config)
    training_config = TrainingConfig(
        iterations=args.iterations,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        dtype=args.dtype,
        device=args.device,
        seed=args.seed,
        interface_fraction=args.interface_fraction,
        interface_sigma=args.interface_sigma,
        gradient_clip=args.gradient_clip,
        log_every=args.log_every,
        status_every_seconds=args.status_every_seconds,
        checkpoint_every_seconds=args.checkpoint_every_seconds,
        wall_time_limit_seconds=args.wall_time_limit_seconds,
        validation_points=args.validation_points,
    )
    device, dtype, generator = _configure_torch(args.seed, args.dtype, args.device)
    model = PeriodicEulerPINN(model_config, config).to(device=device, dtype=dtype)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        fused=device.type == "cuda",
    )
    start_step = 1
    last_loss = math.nan
    resume: dict[str, Any] | None = None
    if args.resume_from is not None:
        payload = load_checkpoint(args.resume_from, device)
        if payload["model_config"] != dataclasses.asdict(model_config):
            raise ValueError("resume checkpoint model_config does not match CLI")
        if payload["case_config"] != config:
            raise ValueError("resume checkpoint case_config does not match CLI")
        saved_training = payload["training_config"]
        for key in (
            "batch_size",
            "learning_rate",
            "dtype",
            "seed",
            "interface_fraction",
            "interface_sigma",
        ):
            if saved_training[key] != getattr(training_config, key):
                raise ValueError(f"resume training config mismatch for {key}")
        model.load_state_dict(payload["model_state_dict"])
        start_step = int(payload["step"]) + 1
        last_loss = float(payload["loss"])
        generator.manual_seed(args.seed + 17 + int(payload["step"]))
        resume = {
            "checkpoint": str(args.resume_from.expanduser().resolve()),
            "checkpoint_sha256": sha256(args.resume_from.expanduser().resolve()),
            "checkpoint_step": int(payload["step"]),
            "mode": "model_only_fresh_optimizer_and_collocation_stream",
        }
    if start_step > args.iterations:
        raise ValueError("resume checkpoint is already beyond requested iterations")

    started_utc = utc_now()
    started = time.perf_counter()
    last_status = started
    last_checkpoint = started
    latest_checkpoint: dict[str, Any] | None = None
    hardware = _hardware_evidence(device)
    base_status = {
        "schema_version": SCHEMA_VERSION,
        "status": "running",
        "method": METHOD,
        "started_utc": started_utc,
        "host_pid": os.getpid(),
        "case_config": config,
        "model_config": dataclasses.asdict(model_config),
        "training_config": dataclasses.asdict(training_config),
        "hardware": hardware,
        "reference_data_used_for_training": False,
        "source_sha256": sha256(Path(__file__).resolve()),
        "resume": resume,
    }

    def write_status(
        status: str,
        completed_step: int,
        wall_seconds: float,
        latest: dict[str, Any] | None,
        *,
        error_value: dict[str, Any] | None = None,
        stop_reason: str | None = None,
    ) -> None:
        value = {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "method": METHOD,
            "case_id": config["case_id"],
            "host_pid": os.getpid(),
            "step": int(completed_step),
            "iterations": args.iterations,
            "loss": last_loss if math.isfinite(last_loss) else None,
            "wall_seconds": float(wall_seconds),
            "latest_checkpoint": latest,
            "updated_utc": utc_now(),
            **_memory_metrics(device),
        }
        if stop_reason is not None:
            value["stop_reason"] = stop_reason
        if error_value is not None:
            value["error"] = {
                "error_type": error_value.get("error_type"),
                "error": error_value.get("error"),
            }
        atomic_write_json(status_path, value)

    write_status("running", start_step - 1, 0.0, None)
    exit_code = 0
    final_status = "completed"
    stop_reason = "iterations_complete"
    error: dict[str, Any] | None = None
    completed_step = start_step - 1
    try:
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for step in range(start_step, args.iterations + 1):
            wall_seconds = time.perf_counter() - started
            if wall_seconds >= args.wall_time_limit_seconds:
                final_status = "time_limit"
                stop_reason = "wall_time_limit"
                exit_code = 75
                break
            coordinates = sample_collocation(
                args.batch_size,
                config,
                device=device,
                dtype=dtype,
                generator=generator,
                interface_fraction=args.interface_fraction,
                interface_sigma=args.interface_sigma,
            )
            optimizer.zero_grad(set_to_none=True)
            loss, details = physics_loss(model, coordinates, config)
            if not bool(torch.isfinite(loss).detach().cpu()):
                raise FloatingPointError(f"non-finite loss at step {step}")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.gradient_clip, error_if_nonfinite=True
            )
            optimizer.step()
            completed_step = step
            last_loss = float(loss.detach().cpu())
            now = time.perf_counter()
            wall_seconds = now - started

            if completed_step == start_step or completed_step % args.log_every == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                event = {
                    "event": "pinn_training_progress",
                    "utc": utc_now(),
                    "step": completed_step,
                    "iterations": args.iterations,
                    "wall_seconds": time.perf_counter() - started,
                    "loss": last_loss,
                    "loss_components": {
                        key: float(value.detach().cpu())
                        for key, value in details.items()
                        if key in ("continuity", "momentum_x", "momentum_y", "energy")
                    },
                    "density_min": float(details["density_min"].detach().cpu()),
                    "pressure_min": float(details["pressure_min"].detach().cpu()),
                    "gradient_norm": float(gradient_norm.detach().cpu()),
                    **_memory_metrics(device),
                }
                print(json.dumps(event, sort_keys=True, allow_nan=False), flush=True)
                _append_jsonl(loss_path, event)

            if now - last_checkpoint >= args.checkpoint_every_seconds:
                latest_checkpoint = publish_checkpoint(
                    checkpoint_dir,
                    _checkpoint_payload(
                        model,
                        model_config,
                        training_config,
                        config,
                        completed_step,
                        last_loss,
                        started_utc,
                    ),
                )
                last_checkpoint = time.perf_counter()

            if now - last_status >= args.status_every_seconds:
                write_status(
                    "running",
                    completed_step,
                    wall_seconds,
                    latest_checkpoint,
                )
                last_status = time.perf_counter()
        if completed_step >= start_step and (
            latest_checkpoint is None
            or latest_checkpoint["step"] != completed_step
        ):
            latest_checkpoint = publish_checkpoint(
                checkpoint_dir,
                _checkpoint_payload(
                    model,
                    model_config,
                    training_config,
                    config,
                    completed_step,
                    last_loss,
                    started_utc,
                ),
            )
    except KeyboardInterrupt:
        final_status = "error"
        stop_reason = "interrupted"
        exit_code = 130
        error = {"error_type": "KeyboardInterrupt", "error": "training interrupted"}
    except Exception as exc:
        final_status = "error"
        stop_reason = "exception"
        exit_code = 2
        error = {
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }

    validation = None
    if completed_step >= start_step and math.isfinite(last_loss):
        try:
            model.eval()
            validation = _validation_metrics(
                model,
                config,
                args.validation_points,
                device=device,
                dtype=dtype,
                seed=args.seed,
            )
        except Exception as exc:
            if final_status in {"completed", "time_limit"}:
                final_status = "error"
                stop_reason = "validation_error"
                exit_code = 2
            error = {
                "error_type": type(exc).__name__,
                "error": f"validation failed: {exc}",
                "traceback": traceback.format_exc(),
            }

    summary = {
        **base_status,
        "status": final_status,
        "stop_reason": stop_reason,
        "finished_utc": utc_now(),
        "completed_steps": completed_step,
        "loss": last_loss if math.isfinite(last_loss) else None,
        "wall_seconds": time.perf_counter() - started,
        "latest_checkpoint": latest_checkpoint,
        "validation": validation,
        "error": error,
        **_memory_metrics(device),
    }
    atomic_write_json(summary_path, summary)
    write_status(
        final_status,
        completed_step,
        time.perf_counter() - started,
        latest_checkpoint,
        error_value=error,
        stop_reason=stop_reason,
    )
    print(json.dumps(summary, sort_keys=True, allow_nan=False), flush=True)
    return exit_code


def _torch_dtype(name: str) -> Any:
    return {"float32": torch.float32, "float64": torch.float64}[name]


def _prediction_axes(args: argparse.Namespace, config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if args.coordinates_npz is not None:
        if args.nx is not None or args.ny is not None:
            raise ValueError("--coordinates-npz cannot be combined with --nx/--ny")
        with np.load(args.coordinates_npz.expanduser().resolve(), allow_pickle=False) as data:
            if not {"x", "y"}.issubset(data.files):
                raise ValueError("coordinates NPZ must contain x and y")
            x = np.asarray(data["x"], dtype=np.float64)
            y = np.asarray(data["y"], dtype=np.float64)
    else:
        nx = 192 if args.nx is None else args.nx
        ny = 64 if args.ny is None else args.ny
        dx = float(config["lx"]) / nx
        dy = float(config["ly"]) / ny
        x = (np.arange(nx, dtype=np.float64) + 0.5) * dx
        y = (np.arange(ny, dtype=np.float64) + 0.5) * dy
    return validate_prediction_coordinates(x, y, args.time, config)


def _uniform_spacing(values: np.ndarray) -> float | None:
    differences = np.diff(values)
    if np.allclose(differences, differences[0], rtol=1.0e-10, atol=1.0e-12):
        return float(differences[0])
    return None


def predict(args: argparse.Namespace) -> int:
    _require_torch()
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; no CPU fallback")
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    checkpoint_path = args.checkpoint.expanduser().resolve()
    model_digest = sha256(checkpoint_path)
    payload = load_checkpoint(checkpoint_path, device)
    config = dict(payload["case_config"])
    model_config = ModelConfig(**payload["model_config"])
    dtype_name = str(payload["training_config"]["dtype"])
    dtype = _torch_dtype(dtype_name)
    model = PeriodicEulerPINN(model_config, config).to(device=device, dtype=dtype)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    x, y = _prediction_axes(args, config)
    mesh_x, mesh_y = np.meshgrid(x, y, indexing="ij")
    flat = np.column_stack(
        (
            mesh_x.reshape(-1),
            mesh_y.reshape(-1),
            np.full(mesh_x.size, args.time, dtype=np.float64),
        )
    )
    outputs: dict[str, list[np.ndarray]] = {
        "density": [],
        "velocity_x": [],
        "velocity_y": [],
        "pressure": [],
        "conserved": [],
    }
    started = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, flat.shape[0], args.batch_size):
            coordinates = torch.as_tensor(
                flat[offset : offset + args.batch_size], device=device, dtype=dtype
            )
            fields = model(coordinates)
            for name in outputs:
                outputs[name].append(fields[name].detach().cpu().numpy())
    shape = (x.size, y.size)
    arrays: dict[str, Any] = {
        "x": x,
        "y": y,
        "density": np.concatenate(outputs["density"]).reshape(shape),
        "velocity_x": np.concatenate(outputs["velocity_x"]).reshape(shape),
        "velocity_y": np.concatenate(outputs["velocity_y"]).reshape(shape),
        "pressure": np.concatenate(outputs["pressure"]).reshape(shape),
        "conserved": np.concatenate(outputs["conserved"]).reshape((*shape, 4)),
        "gamma": np.asarray(float(config["gamma"])),
        "simulation_time": np.asarray(float(args.time)),
        "case_kind": np.asarray("kelvin_helmholtz"),
        "case_id": np.asarray(str(config["case_id"])),
        "model_sha256": np.asarray(model_digest),
        "trained_time_max": np.asarray(float(config["time_max"])),
        "reference_data_used_for_training": np.asarray(False),
    }
    dx = _uniform_spacing(x)
    dy = _uniform_spacing(y)
    if dx is not None:
        arrays["dx"] = np.asarray(dx)
    if dy is not None:
        arrays["dy"] = np.asarray(dy)
    for name in ("density", "velocity_x", "velocity_y", "pressure", "conserved"):
        if not np.isfinite(arrays[name]).all():
            raise FloatingPointError(f"prediction {name} contains non-finite values")
    if np.any(arrays["density"] <= 0.0) or np.any(arrays["pressure"] <= 0.0):
        raise FloatingPointError("prediction contains non-positive density or pressure")

    output = args.output.expanduser().resolve()
    coordinates_path = (
        args.coordinates_npz.expanduser().resolve()
        if args.coordinates_npz is not None
        else None
    )
    if output == coordinates_path:
        raise ValueError("prediction output must not overwrite coordinates input")
    if output == checkpoint_path:
        raise ValueError("prediction output must not overwrite the model checkpoint")
    atomic_save_npz(output, arrays)
    summary_path = (
        args.summary.expanduser().resolve()
        if args.summary is not None
        else output.parent / "kelvin_helmholtz_summary.json"
    )
    if summary_path in {output, checkpoint_path, coordinates_path}:
        raise ValueError("prediction summary path must be distinct from all inputs and output")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "solver": "pinn_regularized_kelvin_helmholtz_euler",
        "method": METHOD,
        "case_config": config,
        "relation_to_original": CASE_RELATION,
        "reference_data_used_for_training": False,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": model_digest,
        "trained_time_max": float(config["time_max"]),
        "checkpoint_step": int(payload["step"]),
        "simulation_time": float(args.time),
        "simulated_time": float(args.time),
        "gamma": float(config["gamma"]),
        "nx": int(x.size),
        "ny": int(y.size),
        "dtype": dtype_name,
        "device": str(device),
        "inference_wall_seconds": time.perf_counter() - started,
        "training_domain_only": True,
        "outputs": {"npz": str(output), "npz_sha256": sha256(output)},
        "metrics": {
            "density_min": float(np.min(arrays["density"])),
            "density_max": float(np.max(arrays["density"])),
            "pressure_min": float(np.min(arrays["pressure"])),
            "pressure_max": float(np.max(arrays["pressure"])),
        },
        "openfoam_bridge": {
            "compatible": True,
            "recommended_case_kind": "kelvin_helmholtz",
        },
        "created_utc": utc_now(),
    }
    atomic_write_json(summary_path, summary)
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False), flush=True)
    return 0


def inspect_checkpoint(args: argparse.Namespace) -> int:
    _require_torch()
    payload = load_checkpoint(args.checkpoint, torch.device("cpu"))
    result = {
        key: payload[key]
        for key in (
            "schema_version",
            "method",
            "created_utc",
            "started_utc",
            "step",
            "loss",
            "model_config",
            "training_config",
            "case_config",
            "reference_data_used_for_training",
            "validity_scope",
        )
    }
    result["checkpoint"] = str(args.checkpoint.expanduser().resolve())
    result["checkpoint_sha256"] = sha256(args.checkpoint.expanduser().resolve())
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="train the reference-free Euler PINN")
    train_parser.add_argument("--output-dir", type=Path, required=True)
    train_parser.add_argument("--resume-from", type=Path)
    train_parser.add_argument("--width", type=_positive_int, default=256)
    train_parser.add_argument("--depth", type=_positive_int, default=6)
    train_parser.add_argument("--fourier-modes", type=_positive_int, default=4)
    train_parser.add_argument("--batch-size", type=_positive_int, default=16384)
    train_parser.add_argument("--iterations", type=_positive_int, default=10000)
    train_parser.add_argument("--learning-rate", type=_positive_float, default=1.0e-3)
    train_parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    train_parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    train_parser.add_argument("--seed", type=int, default=20261014)
    train_parser.add_argument("--time-end", type=_positive_float, default=0.5)
    train_parser.add_argument("--interface-fraction", type=_fraction, default=0.5)
    train_parser.add_argument("--interface-sigma", type=_positive_float, default=0.1)
    train_parser.add_argument("--gradient-clip", type=_positive_float, default=10.0)
    train_parser.add_argument("--log-every", type=_positive_int, default=100)
    train_parser.add_argument("--status-every-seconds", type=_positive_float, default=60.0)
    train_parser.add_argument("--checkpoint-every-seconds", type=_positive_float, default=60.0)
    train_parser.add_argument("--wall-time-limit-seconds", type=_positive_float, default=3600.0)
    train_parser.add_argument("--validation-points", type=_positive_int, default=4096)
    train_parser.set_defaults(handler=train)

    predict_parser = subparsers.add_parser("predict", help="export a trained field NPZ")
    predict_parser.add_argument("--checkpoint", type=Path, required=True)
    predict_parser.add_argument("--output", type=Path, required=True)
    predict_parser.add_argument("--summary", type=Path)
    predict_parser.add_argument("--time", type=float, required=True)
    predict_parser.add_argument("--coordinates-npz", type=Path)
    predict_parser.add_argument("--nx", type=_positive_int)
    predict_parser.add_argument("--ny", type=_positive_int)
    predict_parser.add_argument("--batch-size", type=_positive_int, default=65536)
    predict_parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    predict_parser.set_defaults(handler=predict)

    inspect_parser = subparsers.add_parser("inspect", help="print checkpoint metadata")
    inspect_parser.add_argument("--checkpoint", type=Path, required=True)
    inspect_parser.set_defaults(handler=inspect_checkpoint)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
                sort_keys=True,
            ),
            file=sys.stderr,
            flush=True,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
