#!/usr/bin/env python3
"""Causal time-curriculum PINN v2 for the regularized 2-D Euler KH case.

This module deliberately reuses the v1 network, hard constraints, Euler
residual, and I/O helpers from :mod:`pinn_kh`.  It changes only the training
contract: collocation advances through completed time stages, explicitly
includes t=0 and near-zero points, and balances the four normalized equations
using a recorded frozen-initial-field residual baseline.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Mapping, Sequence

import numpy as np

import pinn_kh as _base
from pinn_kh import (
    ModelConfig,
    PeriodicEulerPINN,
    _configure_torch,
    _hardware_evidence,
    _memory_metrics,
    _prediction_axes,
    _uniform_spacing,
    atomic_save_npz,
    atomic_write_json,
    case_config,
    euler_residuals,
    residual_scales,
    sha256,
)


torch = _base.torch
SCHEMA_VERSION = 2
METHOD = "causal-curriculum-reference-free-physics-informed-neural-network-v2"
CURRICULUM_STAGES = (0.025, 0.05, 0.10, 0.25, 0.50)
DEFAULT_STEPS_PER_STAGE = 1200
DEFAULT_BATCH_SIZE = 32768
NEAR_ZERO_TIME_CAP = 0.02
EQUATION_NAMES = ("continuity", "momentum_x", "momentum_y", "energy")
FROZEN_INITIAL_COMPONENT_MSE = (
    1.34236e-4,
    9.57266e-6,
    7.15194e-7,
    7.17547e-5,
)
SAMPLING_FRACTIONS = {
    "initial": 0.125,
    "near_zero": 0.25,
    "uniform": 0.625,
}
WEIGHT_FORMULA = "geometric_mean(frozen_component_mse) / frozen_component_mse_i"


def _require_torch() -> tuple[Any, Any]:
    return _base._require_torch()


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


def validate_curriculum_stages(
    stages: Sequence[float], *, expected_final: float = 0.5
) -> tuple[float, ...]:
    values = tuple(float(value) for value in stages)
    if not values:
        raise ValueError("curriculum must contain at least one time stage")
    if any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("curriculum stages must be finite and positive")
    if any(right <= left for left, right in zip(values, values[1:])):
        raise ValueError("curriculum stages must be strictly increasing")
    if not math.isclose(values[-1], expected_final, rel_tol=0.0, abs_tol=1.0e-12):
        raise ValueError(f"curriculum must end at planned time {expected_final}")
    return values


def sampling_batch_counts(
    batch_size: int, fractions: Mapping[str, float] | None = None
) -> dict[str, int]:
    """Allocate every point exactly using deterministic largest remainders."""
    if int(batch_size) != batch_size or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    selected = dict(SAMPLING_FRACTIONS if fractions is None else fractions)
    if set(selected) != set(SAMPLING_FRACTIONS):
        raise ValueError("sampling fractions must define initial, near_zero, uniform")
    values = [float(selected[name]) for name in SAMPLING_FRACTIONS]
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError("sampling fractions must be finite and non-negative")
    if not math.isclose(sum(values), 1.0, rel_tol=0.0, abs_tol=1.0e-12):
        raise ValueError("sampling fractions must sum to one")
    raw = [batch_size * value for value in values]
    counts = [math.floor(value) for value in raw]
    remainder = batch_size - sum(counts)
    order = sorted(
        range(len(raw)), key=lambda index: (raw[index] - counts[index], -index), reverse=True
    )
    for index in order[:remainder]:
        counts[index] += 1
    result = dict(zip(SAMPLING_FRACTIONS, counts))
    if sum(result.values()) != batch_size:
        raise AssertionError("internal batch allocation error")
    return result


allocate_sampling_counts = sampling_batch_counts
allocate_batch_counts = sampling_batch_counts


def sample_causal_times_numpy(
    batch_size: int,
    stage_time_max: float,
    *,
    seed: int = 0,
    near_zero_cap: float = NEAR_ZERO_TIME_CAP,
    fractions: Mapping[str, float] | None = None,
) -> np.ndarray:
    """NumPy reference for the time sampler, usable without PyTorch."""
    stage_time_max = float(stage_time_max)
    if not math.isfinite(stage_time_max) or stage_time_max <= 0.0:
        raise ValueError("stage_time_max must be finite and positive")
    if not math.isfinite(near_zero_cap) or near_zero_cap <= 0.0:
        raise ValueError("near_zero_cap must be finite and positive")
    counts = sampling_batch_counts(batch_size, fractions)
    rng = np.random.default_rng(seed)
    initial = np.zeros(counts["initial"], dtype=np.float64)
    near_zero = min(stage_time_max, near_zero_cap) * rng.random(
        counts["near_zero"]
    ) ** 2
    uniform = stage_time_max * rng.random(counts["uniform"])
    return np.concatenate((initial, near_zero, uniform))


sample_time_coordinates_numpy = sample_causal_times_numpy


def derive_equation_weights(
    component_mse: Sequence[float] = FROZEN_INITIAL_COMPONENT_MSE,
) -> tuple[float, ...]:
    values = tuple(float(value) for value in component_mse)
    if len(values) != len(EQUATION_NAMES):
        raise ValueError("one positive baseline MSE is required for each Euler equation")
    if any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("baseline component MSE values must be finite and positive")
    geometric_mean = math.exp(sum(math.log(value) for value in values) / len(values))
    return tuple(geometric_mean / value for value in values)


compute_equation_weights = derive_equation_weights
equation_weights_from_baseline = derive_equation_weights
EQUATION_WEIGHTS = derive_equation_weights()


def equation_weight_metadata() -> dict[str, Any]:
    geometric_mean = math.exp(
        sum(math.log(value) for value in FROZEN_INITIAL_COMPONENT_MSE)
        / len(FROZEN_INITIAL_COMPONENT_MSE)
    )
    return {
        "equation_order": list(EQUATION_NAMES),
        "frozen_initial_component_mse": list(FROZEN_INITIAL_COMPONENT_MSE),
        "frozen_initial_geometric_mean_mse": geometric_mean,
        "formula": WEIGHT_FORMULA,
        "weights": list(EQUATION_WEIGHTS),
        "purpose": (
            "Equalize the four frozen-initial-field baseline contributions; "
            "the values are fixed evidence-based weights, not learned weights."
        ),
    }


def stage_completion_metadata(
    completed_stage_index: int,
    stages: Sequence[float] = CURRICULUM_STAGES,
) -> dict[str, Any]:
    values = validate_curriculum_stages(stages)
    if completed_stage_index < -1 or completed_stage_index >= len(values):
        raise ValueError("completed_stage_index is outside the curriculum")
    trained = 0.0 if completed_stage_index == -1 else values[completed_stage_index]
    return {
        "planned_time_max": values[-1],
        "trained_time_max": trained,
        "completed_stage_index": int(completed_stage_index),
        "completed_stage_count": int(completed_stage_index + 1),
        "validity_scope": {"t": [0.0, trained]},
    }


checkpoint_stage_metadata = stage_completion_metadata


def validate_inference_time(simulation_time: float, trained_time_max: float) -> float:
    value = float(simulation_time)
    maximum = float(trained_time_max)
    if not math.isfinite(value):
        raise ValueError("prediction time must be finite")
    if not math.isfinite(maximum) or maximum <= 0.0:
        raise ValueError("checkpoint trained_time_max must be finite and positive")
    tolerance = 1.0e-12
    if value < -tolerance or value > maximum + tolerance:
        raise ValueError(
            f"prediction time {value} exceeds completed training interval [0, {maximum}]"
        )
    return value


validate_prediction_time = validate_inference_time


@dataclasses.dataclass(frozen=True)
class CausalTrainingConfig:
    steps_per_stage: int
    planned_iterations: int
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
    wall_time_limit_seconds: float
    validation_points: int
    near_zero_time_cap: float
    output_init_scale: float = 1.0


def scale_initial_output(model: Any, scale: float) -> None:
    """Reduce initial corrections while retaining gradients to hidden layers."""
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("output initialization scale must be finite and positive")
    with torch.no_grad():
        model.network[-1].weight.mul_(scale)
        model.network[-1].bias.mul_(scale)


def sampling_metadata() -> dict[str, Any]:
    return {
        "fractions": dict(SAMPLING_FRACTIONS),
        "time_rules": {
            "initial": "t = 0 exactly",
            "near_zero": "t = min(stage_time_max, 0.02) * U^2; U ~ Uniform[0,1)",
            "uniform": "t = stage_time_max * U; U ~ Uniform[0,1)",
        },
        "near_zero_time_cap": NEAR_ZERO_TIME_CAP,
        "spatial_sampling": {
            "x": "uniform over the complete periodic domain",
            "y": "uniform/interface-focused mixture",
        },
    }


def sample_causal_collocation(
    batch_size: int,
    stage_time_max: float,
    config: dict[str, Any],
    *,
    device: Any,
    dtype: Any,
    generator: Any,
    interface_fraction: float,
    interface_sigma: float,
) -> Any:
    """Create all time bands and make one combined residual batch."""
    _require_torch()
    counts = sampling_batch_counts(batch_size)
    spatial = torch.rand(
        (batch_size, 2), device=device, dtype=dtype, generator=generator
    )
    x = float(config["lx"]) * spatial[:, 0]
    y = float(config["ly"]) * spatial[:, 1]
    interface_count = int(round(batch_size * interface_fraction))
    if interface_count:
        focused = 0.5 + interface_sigma * torch.randn(
            interface_count, device=device, dtype=dtype, generator=generator
        )
        y[:interface_count] = focused.clamp_(0.0, 1.0) * float(config["ly"])
    initial = torch.zeros(counts["initial"], device=device, dtype=dtype)
    near_zero = min(float(stage_time_max), NEAR_ZERO_TIME_CAP) * torch.rand(
        counts["near_zero"], device=device, dtype=dtype, generator=generator
    ).square()
    uniform = float(stage_time_max) * torch.rand(
        counts["uniform"], device=device, dtype=dtype, generator=generator
    )
    t = torch.cat((initial, near_zero, uniform))
    # Keep time bands independent of the interface-focused spatial rows.
    t = t[torch.randperm(batch_size, device=device, generator=generator)]
    return torch.stack((x, y, t), dim=1)


def weighted_physics_loss(
    model: Any, coordinates: Any, config: dict[str, Any]
) -> tuple[Any, dict[str, Any]]:
    residual, fields = euler_residuals(
        model, coordinates, float(config["gamma"]), create_graph=True
    )
    scales = residual_scales(config, device=residual.device, dtype=residual.dtype)
    component_losses = (residual / scales.reshape(1, 4)).square().mean(dim=0)
    weights = torch.as_tensor(
        EQUATION_WEIGHTS, device=residual.device, dtype=residual.dtype
    )
    weighted_components = component_losses * weights
    details = {
        "component_losses": component_losses,
        "weighted_component_losses": weighted_components,
        "density_min": fields["density"].min(),
        "pressure_min": fields["pressure"].min(),
    }
    return weighted_components.sum(), details


physics_loss = weighted_physics_loss


def _source_provenance() -> dict[str, Any]:
    base_path = Path(_base.__file__).resolve()
    causal_path = Path(__file__).resolve()
    case_path = causal_path.with_name("pinn_kh_case.py")
    return {
        "base_model_and_physics": {
            "path": base_path.name,
            "sha256": sha256(base_path),
        },
        "causal_training_driver": {
            "path": causal_path.name,
            "sha256": sha256(causal_path),
        },
        "shared_case_definition": {
            "path": case_path.name,
            "sha256": sha256(case_path),
        },
        "reused_symbols": [
            "ModelConfig",
            "PeriodicEulerPINN",
            "case_config",
            "euler_residuals",
            "residual_scales",
            "_configure_torch",
            "_hardware_evidence",
            "_memory_metrics",
            "atomic_write_json",
            "atomic_save_npz",
            "sha256",
            "_prediction_axes",
            "_uniform_spacing",
        ],
    }


def _checkpoint_payload(
    model: Any,
    optimizer: Any,
    generator: Any,
    model_config: ModelConfig,
    training_config: CausalTrainingConfig,
    config: dict[str, Any],
    completed_stage_index: int,
    step: int,
    loss: float,
    started_utc: str,
    validation: dict[str, Any] | None,
) -> dict[str, Any]:
    if completed_stage_index < 0:
        raise ValueError("an inferable checkpoint requires one completed stage")
    stage = stage_completion_metadata(completed_stage_index)
    return {
        "schema_version": SCHEMA_VERSION,
        "method": METHOD,
        "created_utc": _base.utc_now(),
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
        "optimizer_state_dict": optimizer.state_dict(),
        "collocation_generator_state": generator.get_state().cpu(),
        "curriculum_stages": list(CURRICULUM_STAGES),
        "sampling": sampling_metadata(),
        "equation_weights": equation_weight_metadata(),
        "reference_data_used_for_training": False,
        "validation": validation,
        "provenance": _source_provenance(),
        **stage,
        "validity_scope": {
            "x": [0.0, float(config["lx"])],
            "y": [0.0, float(config["ly"])],
            "t": [0.0, float(stage["trained_time_max"])],
        },
    }


def publish_checkpoint(checkpoint_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
    _require_torch()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    stage_number = int(payload["completed_stage_index"]) + 1
    step = int(payload["step"])
    checkpoint = checkpoint_dir / f"model-stage-{stage_number:02d}-step-{step:08d}.pt"
    ready = checkpoint.with_suffix(checkpoint.suffix + ".ready.json")
    if checkpoint.exists() or ready.exists():
        raise FileExistsError(f"immutable checkpoint already exists: {checkpoint}")
    temporary = checkpoint_dir / f".{checkpoint.name}.{os.getpid()}.tmp"
    try:
        torch.save(payload, temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, checkpoint)
        _base._fsync_directory(checkpoint_dir)
    finally:
        temporary.unlink(missing_ok=True)
    evidence = {
        "schema_version": SCHEMA_VERSION,
        "status": "ready",
        "method": METHOD,
        "step": step,
        "loss": float(payload["loss"]),
        "completed_stage_index": int(payload["completed_stage_index"]),
        "trained_time_max": float(payload["trained_time_max"]),
        "path": str(checkpoint.resolve()),
        "size_bytes": checkpoint.stat().st_size,
        "sha256": sha256(checkpoint),
        "created_utc": _base.utc_now(),
    }
    atomic_write_json(ready, evidence)
    return evidence


def _validate_checkpoint_payload(payload: dict[str, Any]) -> None:
    if int(payload.get("schema_version", -1)) != SCHEMA_VERSION:
        raise ValueError("unsupported causal PINN checkpoint schema")
    if payload.get("method") != METHOD:
        raise ValueError("checkpoint was not produced by this causal PINN method")
    if payload.get("reference_data_used_for_training") is not False:
        raise ValueError("checkpoint reference-data provenance is invalid")
    stages = validate_curriculum_stages(payload.get("curriculum_stages", ()))
    index = int(payload.get("completed_stage_index", -2))
    expected = stage_completion_metadata(index, stages)
    trained = float(payload.get("trained_time_max", math.nan))
    if not math.isclose(trained, expected["trained_time_max"], rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("checkpoint trained_time_max does not match its completed stage")
    validity = payload.get("validity_scope", {}).get("t")
    if validity != [0.0, trained]:
        raise ValueError("checkpoint validity_scope does not match trained_time_max")
    _base.validate_case_config(dict(payload["case_config"]))


def load_checkpoint(path: Path, device: Any) -> dict[str, Any]:
    _require_torch()
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {resolved}")
    payload = torch.load(resolved, map_location=device, weights_only=True)
    _validate_checkpoint_payload(payload)
    return payload


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()


def _validation_metrics(
    model: Any,
    config: dict[str, Any],
    stage_time_max: float,
    count: int,
    *,
    device: Any,
    dtype: Any,
    seed: int,
    stage_index: int,
) -> dict[str, Any]:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed + 1_000_003 + stage_index)
    coordinates = sample_causal_collocation(
        count,
        stage_time_max,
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
    component_mse = (residual / scales.reshape(1, 4)).square().mean(dim=0)
    weights = torch.as_tensor(EQUATION_WEIGHTS, device=device, dtype=dtype)
    return {
        "points": count,
        "seed": seed + 1_000_003 + stage_index,
        "stage_time_max": float(stage_time_max),
        "normalized_component_mse": [
            float(value) for value in component_mse.detach().cpu()
        ],
        "weighted_loss": float((component_mse * weights).sum().detach().cpu()),
        "density_min": float(fields["density"].min().detach().cpu()),
        "pressure_min": float(fields["pressure"].min().detach().cpu()),
        "reference_data_used": False,
    }


def train(args: argparse.Namespace) -> int:
    _require_torch()
    stages = validate_curriculum_stages(CURRICULUM_STAGES)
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
        time_end=stages[-1],
        velocity_y_scale=args.velocity_y_scale,
    )
    model_config.validate()
    config = case_config(stages[-1])
    _base.validate_case_config(config)
    training_config = CausalTrainingConfig(
        steps_per_stage=args.steps_per_stage,
        planned_iterations=args.steps_per_stage * len(stages),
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
        wall_time_limit_seconds=args.wall_time_limit_seconds,
        validation_points=args.validation_points,
        near_zero_time_cap=NEAR_ZERO_TIME_CAP,
        output_init_scale=args.output_init_scale,
    )
    device, dtype, generator = _configure_torch(args.seed, args.dtype, args.device)
    model = PeriodicEulerPINN(model_config, config).to(device=device, dtype=dtype)
    scale_initial_output(model, args.output_init_scale)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, fused=device.type == "cuda"
    )

    completed_stage_index = -1
    completed_step = 0
    last_loss = math.nan
    latest_checkpoint: dict[str, Any] | None = None
    resume: dict[str, Any] | None = None
    if args.resume_from is not None:
        payload = load_checkpoint(args.resume_from, device)
        if payload["model_config"] != dataclasses.asdict(model_config):
            raise ValueError("resume checkpoint model_config does not match CLI")
        if payload["case_config"] != config:
            raise ValueError("resume checkpoint case_config does not match CLI")
        saved_training = payload["training_config"]
        if saved_training.get("output_init_scale", 1.0) != args.output_init_scale:
            raise ValueError("resume training config mismatch for output_init_scale")
        for key in (
            "steps_per_stage",
            "batch_size",
            "learning_rate",
            "dtype",
            "seed",
            "interface_fraction",
            "interface_sigma",
            "gradient_clip",
            "near_zero_time_cap",
        ):
            if saved_training[key] != getattr(training_config, key):
                raise ValueError(f"resume training config mismatch for {key}")
        model.load_state_dict(payload["model_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        generator.set_state(payload["collocation_generator_state"].cpu())
        completed_stage_index = int(payload["completed_stage_index"])
        completed_step = int(payload["step"])
        expected_step = (completed_stage_index + 1) * args.steps_per_stage
        if completed_step != expected_step:
            raise ValueError("resume checkpoint step is not a completed stage boundary")
        last_loss = float(payload["loss"])
        checkpoint_path = args.resume_from.expanduser().resolve()
        latest_checkpoint = {
            "schema_version": SCHEMA_VERSION,
            "status": "ready",
            "method": METHOD,
            "step": completed_step,
            "loss": last_loss,
            "completed_stage_index": completed_stage_index,
            "trained_time_max": float(payload["trained_time_max"]),
            "path": str(checkpoint_path),
            "size_bytes": checkpoint_path.stat().st_size,
            "sha256": sha256(checkpoint_path),
            "created_utc": payload["created_utc"],
        }
        resume = {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": latest_checkpoint["sha256"],
            "checkpoint_step": completed_step,
            "completed_stage_index": completed_stage_index,
            "mode": "full_model_optimizer_and_collocation_generator_state",
        }
    if completed_stage_index >= len(stages) - 1:
        raise ValueError("resume checkpoint already completed the full curriculum")

    started_utc = _base.utc_now()
    started = time.perf_counter()
    last_status = started
    hardware = _hardware_evidence(device)
    base_status = {
        "schema_version": SCHEMA_VERSION,
        "method": METHOD,
        "started_utc": started_utc,
        "host_pid": os.getpid(),
        "case_config": config,
        "model_config": dataclasses.asdict(model_config),
        "training_config": dataclasses.asdict(training_config),
        "curriculum_stages": list(stages),
        "sampling": sampling_metadata(),
        "equation_weights": equation_weight_metadata(),
        "hardware": hardware,
        "reference_data_used_for_training": False,
        "provenance": _source_provenance(),
        "resume": resume,
    }

    def write_status(
        status: str,
        current_stage_index: int | None,
        *,
        stop_reason: str | None = None,
        error_value: dict[str, Any] | None = None,
    ) -> None:
        completion = stage_completion_metadata(completed_stage_index)
        value = {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "method": METHOD,
            "case_id": config["case_id"],
            "host_pid": os.getpid(),
            "step": int(completed_step),
            "planned_iterations": training_config.planned_iterations,
            "loss": last_loss if math.isfinite(last_loss) else None,
            "wall_seconds": time.perf_counter() - started,
            "latest_checkpoint": latest_checkpoint,
            "current_stage_index": current_stage_index,
            "current_stage_target_time": (
                None if current_stage_index is None else stages[current_stage_index]
            ),
            "updated_utc": _base.utc_now(),
            **completion,
            "current_trained_time_max": completion["trained_time_max"],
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

    next_stage = completed_stage_index + 1
    write_status("running", next_stage)
    exit_code = 0
    final_status = "completed"
    stop_reason = "curriculum_complete"
    error: dict[str, Any] | None = None
    stage_validations: list[dict[str, Any]] = []
    try:
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        stop_training = False
        for stage_index in range(next_stage, len(stages)):
            stage_time_max = stages[stage_index]
            for stage_step in range(1, args.steps_per_stage + 1):
                if time.perf_counter() - started >= args.wall_time_limit_seconds:
                    final_status = "time_limit"
                    stop_reason = "wall_time_limit_before_stage_completion"
                    exit_code = 75
                    stop_training = True
                    break
                coordinates = sample_causal_collocation(
                    args.batch_size,
                    stage_time_max,
                    config,
                    device=device,
                    dtype=dtype,
                    generator=generator,
                    interface_fraction=args.interface_fraction,
                    interface_sigma=args.interface_sigma,
                )
                optimizer.zero_grad(set_to_none=True)
                loss, details = weighted_physics_loss(model, coordinates, config)
                if not bool(torch.isfinite(loss).detach().cpu()):
                    raise FloatingPointError(f"non-finite loss at step {completed_step + 1}")
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.gradient_clip, error_if_nonfinite=True
                )
                optimizer.step()
                completed_step += 1
                last_loss = float(loss.detach().cpu())
                now = time.perf_counter()
                if completed_step == 1 or completed_step % args.log_every == 0:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    raw = details["component_losses"].detach().cpu()
                    weighted = details["weighted_component_losses"].detach().cpu()
                    event = {
                        "event": "pinn_training_progress",
                        "method": METHOD,
                        "utc": _base.utc_now(),
                        "step": completed_step,
                        "planned_iterations": training_config.planned_iterations,
                        "stage_index": stage_index,
                        "stage": stage_index + 1,
                        "stage_step": stage_step,
                        "stage_time_max": stage_time_max,
                        "wall_seconds": time.perf_counter() - started,
                        "loss": last_loss,
                        "loss_components": dict(zip(EQUATION_NAMES, map(float, raw))),
                        "weighted_loss_components": dict(
                            zip(EQUATION_NAMES, map(float, weighted))
                        ),
                        "density_min": float(details["density_min"].detach().cpu()),
                        "pressure_min": float(details["pressure_min"].detach().cpu()),
                        "gradient_norm": float(gradient_norm.detach().cpu()),
                        **_memory_metrics(device),
                    }
                    print(json.dumps(event, sort_keys=True, allow_nan=False), flush=True)
                    _append_jsonl(loss_path, event)
                if now - last_status >= args.status_every_seconds:
                    write_status("running", stage_index)
                    last_status = time.perf_counter()
            if stop_training:
                break

            model.eval()
            validation = _validation_metrics(
                model,
                config,
                stage_time_max,
                args.validation_points,
                device=device,
                dtype=dtype,
                seed=args.seed,
                stage_index=stage_index,
            )
            stage_validations.append(validation)
            completed_stage_index = stage_index
            latest_checkpoint = publish_checkpoint(
                checkpoint_dir,
                _checkpoint_payload(
                    model,
                    optimizer,
                    generator,
                    model_config,
                    training_config,
                    config,
                    completed_stage_index,
                    completed_step,
                    last_loss,
                    started_utc,
                    validation,
                ),
            )
            write_status(
                "running" if stage_index < len(stages) - 1 else "completed",
                stage_index + 1 if stage_index < len(stages) - 1 else None,
            )
            model.train()
    except KeyboardInterrupt:
        final_status = "error"
        stop_reason = "interrupted_without_partial_stage_publication"
        exit_code = 130
        error = {"error_type": "KeyboardInterrupt", "error": "training interrupted"}
    except Exception as exc:
        final_status = "error"
        stop_reason = "exception_without_partial_stage_publication"
        exit_code = 2
        error = {
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }

    completion = stage_completion_metadata(completed_stage_index)
    summary = {
        **base_status,
        "status": final_status,
        "stop_reason": stop_reason,
        "finished_utc": _base.utc_now(),
        "completed_steps": completed_step,
        "loss": last_loss if math.isfinite(last_loss) else None,
        "wall_seconds": time.perf_counter() - started,
        "latest_checkpoint": latest_checkpoint,
        "stage_validations": stage_validations,
        "error": error,
        **completion,
        **_memory_metrics(device),
    }
    atomic_write_json(summary_path, summary)
    current_stage = (
        completed_stage_index + 1
        if completed_stage_index + 1 < len(stages) and final_status != "completed"
        else None
    )
    write_status(
        final_status,
        current_stage,
        stop_reason=stop_reason,
        error_value=error,
    )
    print(json.dumps(summary, sort_keys=True, allow_nan=False), flush=True)
    return exit_code


def _torch_dtype(name: str) -> Any:
    return {"float32": torch.float32, "float64": torch.float64}[name]


def predict(args: argparse.Namespace) -> int:
    _require_torch()
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; no CPU fallback")
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    checkpoint_path = args.checkpoint.expanduser().resolve()
    checkpoint_digest = sha256(checkpoint_path)
    payload = load_checkpoint(checkpoint_path, device)
    trained_time_max = float(payload["trained_time_max"])
    validate_inference_time(args.time, trained_time_max)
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
        name: []
        for name in ("density", "velocity_x", "velocity_y", "pressure", "conserved")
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
        "model_sha256": np.asarray(checkpoint_digest),
        "schema_version": np.asarray(SCHEMA_VERSION, dtype=np.int64),
        "method": np.asarray(METHOD),
        "planned_time_max": np.asarray(float(payload["planned_time_max"])),
        "trained_time_max": np.asarray(trained_time_max),
        "completed_stage_index": np.asarray(
            int(payload["completed_stage_index"]), dtype=np.int64
        ),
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
    if output in {checkpoint_path, coordinates_path}:
        raise ValueError("prediction output must not overwrite an input")
    atomic_save_npz(output, arrays)
    summary_path = (
        args.summary.expanduser().resolve()
        if args.summary is not None
        else output.parent / "kelvin_helmholtz_summary.json"
    )
    if summary_path in {output, checkpoint_path, coordinates_path}:
        raise ValueError("prediction summary path must be distinct from inputs and output")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "solver": "causal_pinn_regularized_kelvin_helmholtz_euler",
        "method": METHOD,
        "case_config": config,
        "reference_data_used_for_training": False,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_digest,
        "checkpoint_step": int(payload["step"]),
        "planned_time_max": float(payload["planned_time_max"]),
        "trained_time_max": trained_time_max,
        "completed_stage_index": int(payload["completed_stage_index"]),
        "validity_scope": payload["validity_scope"],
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
        "created_utc": _base.utc_now(),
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
            "curriculum_stages",
            "sampling",
            "equation_weights",
            "planned_time_max",
            "trained_time_max",
            "completed_stage_index",
            "completed_stage_count",
            "reference_data_used_for_training",
            "validity_scope",
            "validation",
            "provenance",
        )
    }
    checkpoint = args.checkpoint.expanduser().resolve()
    result["checkpoint"] = str(checkpoint)
    result["checkpoint_sha256"] = sha256(checkpoint)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="train the causal Euler PINN v2")
    train_parser.add_argument("--output-dir", type=Path, required=True)
    train_parser.add_argument("--resume-from", type=Path)
    train_parser.add_argument("--width", type=_positive_int, default=256)
    train_parser.add_argument("--depth", type=_positive_int, default=6)
    train_parser.add_argument("--fourier-modes", type=_positive_int, default=4)
    train_parser.add_argument("--velocity-y-scale", type=_positive_float, default=0.5)
    train_parser.add_argument("--output-init-scale", type=_positive_float, default=1.0)
    train_parser.add_argument("--batch-size", type=_positive_int, default=DEFAULT_BATCH_SIZE)
    train_parser.add_argument(
        "--steps-per-stage", type=_positive_int, default=DEFAULT_STEPS_PER_STAGE
    )
    train_parser.add_argument("--learning-rate", type=_positive_float, default=1.0e-3)
    train_parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    train_parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    train_parser.add_argument("--seed", type=int, default=20261014)
    train_parser.add_argument("--interface-fraction", type=_fraction, default=0.5)
    train_parser.add_argument("--interface-sigma", type=_positive_float, default=0.1)
    train_parser.add_argument("--gradient-clip", type=_positive_float, default=10.0)
    train_parser.add_argument("--log-every", type=_positive_int, default=100)
    train_parser.add_argument(
        "--status-every-seconds", type=_positive_float, default=30.0
    )
    train_parser.add_argument(
        "--wall-time-limit-seconds", type=_positive_float, default=900.0
    )
    train_parser.add_argument("--validation-points", type=_positive_int, default=4096)
    train_parser.set_defaults(handler=train)

    predict_parser = subparsers.add_parser("predict", help="export a causal PINN field NPZ")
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
                {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)},
                sort_keys=True,
            ),
            file=sys.stderr,
            flush=True,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
