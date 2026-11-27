"""Strict JSON case configuration and command construction."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any


SOLVERS = {"rayleigh-taylor", "kelvin-helmholtz-baseline"}
ROOT_FIELDS = {"schema_version", "solver", "grid", "time", "execution", "paths"}
GRID_FIELDS = {"nx", "ny"}
TIME_FIELDS = {"target", "max_steps", "cfl", "max_dt"}
EXECUTION_FIELDS = {
    "backend", "precision", "block_dim", "progress_every", "telemetry_ms",
    "checkpoint_every_seconds", "wall_time_limit_seconds",
}
PATH_FIELDS = {"output_dir", "checkpoint_path", "resume_from", "reference_npz"}


class ConfigError(ValueError):
    pass


def _object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{name} must be a JSON object")
    return value


def _fields(value: dict[str, Any], allowed: set[str], required: set[str], name: str) -> None:
    unknown = sorted(set(value) - allowed)
    missing = sorted(required - set(value))
    if unknown:
        raise ConfigError(f"{name} contains unknown fields: {', '.join(unknown)}")
    if missing:
        raise ConfigError(f"{name} is missing fields: {', '.join(missing)}")


def _integer(
    value: Any, name: str, *, minimum: int = 1, choices: set[int] | None = None
) -> int:
    if type(value) is not int or value < minimum:
        raise ConfigError(f"{name} must be an integer greater than or equal to {minimum}")
    if choices is not None and value not in choices:
        raise ConfigError(f"{name} must be one of {sorted(choices)}")
    return value


def _positive(value: Any, name: str, *, optional: bool = False) -> float | None:
    if value is None and optional:
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ConfigError(f"{name} must be finite and positive")
    return float(value)


def _choice(value: Any, name: str, choices: set[str]) -> str:
    if type(value) is not str or value not in choices:
        raise ConfigError(f"{name} must be one of {sorted(choices)}")
    return value


def _cfl(value: Any) -> float | None:
    parsed = _positive(value, "time.cfl", optional=True)
    if parsed is not None and parsed >= 1.0:
        raise ConfigError("time.cfl must be less than 1")
    return parsed


def _path(value: Any, name: str, base: Path, *, optional: bool = False) -> Path | None:
    if value is None and optional:
        return None
    if type(value) is not str or not value.strip() or "\0" in value:
        raise ConfigError(f"{name} must be a non-empty path string")
    candidate = Path(value).expanduser()
    return (base / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()


@dataclass(frozen=True)
class CaseConfig:
    source: Path
    raw: dict[str, Any]
    solver: str
    nx: int
    ny: int
    target: float
    max_steps: int
    cfl: float | None
    max_dt: float | None
    backend: str
    precision: str
    block_dim: int | None
    progress_every: int
    telemetry_ms: int
    checkpoint_every_seconds: float | None
    wall_time_limit_seconds: float | None
    output_dir: Path
    checkpoint_path: Path | None
    resume_from: Path | None
    reference_npz: Path | None

    def command(self, runtime_script: Path, python: str) -> list[str]:
        command = [
            python, str(runtime_script), "--solver", self.solver,
            "--nx", str(self.nx), "--ny", str(self.ny),
            "--target-time", str(self.target), "--max-steps", str(self.max_steps),
            "--arch", self.backend, "--precision", self.precision,
            "--progress-every", str(self.progress_every),
            "--telemetry-ms", str(self.telemetry_ms),
            "--output-dir", str(self.output_dir),
        ]
        checkpoint_path = self.checkpoint_path
        checkpoint_requested = any(value is not None for value in (
            self.checkpoint_every_seconds, self.wall_time_limit_seconds,
            self.resume_from, checkpoint_path,
        ))
        if checkpoint_requested and checkpoint_path is None:
            checkpoint_path = self.output_dir / "latest_checkpoint.npz"
        options = (
            ("--cfl", self.cfl), ("--max-dt", self.max_dt),
            ("--block-dim", self.block_dim),
            ("--checkpoint-every-seconds", self.checkpoint_every_seconds),
            ("--wall-time-limit-seconds", self.wall_time_limit_seconds),
            ("--checkpoint-path", checkpoint_path),
            ("--resume-from", self.resume_from),
            ("--reference-npz", self.reference_npz),
        )
        for flag, value in options:
            if value is not None:
                command.extend((flag, str(value)))
        return command


def load_config(path: Path) -> CaseConfig:
    source = path.expanduser().resolve()
    def strict_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ConfigError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value):
        raise ConfigError(f"non-finite JSON number is not allowed: {value}")

    try:
        raw = json.loads(
            source.read_text(encoding="utf-8"),
            object_pairs_hook=strict_object,
            parse_constant=reject_constant,
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read configuration {source}: {exc}") from exc
    root = _object(raw, "configuration")
    _fields(root, ROOT_FIELDS, ROOT_FIELDS, "configuration")
    if type(root["schema_version"]) is not int or root["schema_version"] != 1:
        raise ConfigError("schema_version must be integer 1")
    solver = _choice(root["solver"], "solver", SOLVERS)
    grid = _object(root["grid"], "grid")
    time = _object(root["time"], "time")
    execution = _object(root["execution"], "execution")
    paths = _object(root["paths"], "paths")
    _fields(grid, GRID_FIELDS, GRID_FIELDS, "grid")
    _fields(time, TIME_FIELDS, {"target", "max_steps", "cfl", "max_dt"}, "time")
    _fields(execution, EXECUTION_FIELDS, EXECUTION_FIELDS, "execution")
    _fields(paths, PATH_FIELDS, PATH_FIELDS, "paths")
    base = source.parent
    output_dir = _path(paths["output_dir"], "paths.output_dir", base)
    checkpoint_path = _path(paths["checkpoint_path"], "paths.checkpoint_path", base, optional=True)
    resume_from = _path(paths["resume_from"], "paths.resume_from", base, optional=True)
    reference_npz = _path(paths["reference_npz"], "paths.reference_npz", base, optional=True)
    for name, candidate in (("resume_from", resume_from), ("reference_npz", reference_npz)):
        if candidate is not None and not candidate.is_file():
            raise ConfigError(f"paths.{name} does not exist: {candidate}")
    for name, candidate in (("checkpoint_path", checkpoint_path), ("resume_from", resume_from)):
        if candidate is not None and candidate.suffix != ".npz":
            raise ConfigError(f"paths.{name} must end in .npz")
    if checkpoint_path is not None:
        if checkpoint_path == output_dir or output_dir not in checkpoint_path.parents:
            raise ConfigError("paths.checkpoint_path must be inside paths.output_dir")
        protected = {source, resume_from, reference_npz}
        if checkpoint_path in protected:
            raise ConfigError("paths.checkpoint_path must not overwrite an input file")
    return CaseConfig(
        source=source, raw=root, solver=solver,
        nx=_integer(grid["nx"], "grid.nx", minimum=4),
        ny=_integer(grid["ny"], "grid.ny", minimum=4),
        target=_positive(time["target"], "time.target"),
        max_steps=_integer(time["max_steps"], "time.max_steps"),
        cfl=_cfl(time["cfl"]),
        max_dt=_positive(time["max_dt"], "time.max_dt", optional=True),
        backend=_choice(execution["backend"], "execution.backend", {"cpu", "cuda"}),
        precision=_choice(execution["precision"], "execution.precision", {"f32", "f64"}),
        block_dim=(None if execution["block_dim"] is None else
                   _integer(execution["block_dim"], "execution.block_dim", choices={64, 128, 256, 512})),
        progress_every=_integer(execution["progress_every"], "execution.progress_every"),
        telemetry_ms=_integer(execution["telemetry_ms"], "execution.telemetry_ms"),
        checkpoint_every_seconds=_positive(execution["checkpoint_every_seconds"], "execution.checkpoint_every_seconds", optional=True),
        wall_time_limit_seconds=_positive(execution["wall_time_limit_seconds"], "execution.wall_time_limit_seconds", optional=True),
        output_dir=output_dir, checkpoint_path=checkpoint_path,
        resume_from=resume_from, reference_npz=reference_npz,
    )


def template(solver: str) -> dict[str, Any]:
    if solver not in SOLVERS:
        raise ConfigError(f"unsupported solver: {solver}")
    nx, ny = ((32, 96) if solver == "rayleigh-taylor" else (96, 32))
    return {
        "schema_version": 1, "solver": solver,
        "grid": {"nx": nx, "ny": ny},
        "time": {"target": 0.0002, "max_steps": 20, "cfl": 0.5, "max_dt": 0.0001},
        "execution": {
            "backend": "cpu", "precision": "f64", "block_dim": None,
            "progress_every": 1, "telemetry_ms": 1000,
            "checkpoint_every_seconds": None, "wall_time_limit_seconds": None,
        },
        "paths": {
            "output_dir": "./run", "checkpoint_path": None,
            "resume_from": None, "reference_npz": None,
        },
    }
