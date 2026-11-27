"""Atomic checkpoints shared by the fixed-time RT and KH runners."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


CHECKPOINT_FORMAT_VERSION = 1


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_save_checkpoint(
    path: Path,
    conserved: np.ndarray,
    simulation_time: float,
    completed_steps: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    path = path.expanduser().resolve()
    if path.suffix != ".npz":
        raise ValueError("checkpoint path must end in .npz")
    conserved_array = np.asarray(conserved)
    if conserved_array.ndim != 3 or conserved_array.shape[-1] != 4:
        raise ValueError(
            "checkpoint conserved state must have shape (nx, ny, 4); "
            f"got {conserved_array.shape}"
        )
    if not np.isfinite(conserved_array).all():
        raise ValueError("refusing to overwrite checkpoint with non-finite state")
    if not math.isfinite(simulation_time) or simulation_time < 0.0:
        raise ValueError(f"invalid checkpoint time {simulation_time}")
    if completed_steps < 0:
        raise ValueError(f"invalid checkpoint step {completed_steps}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    created_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    try:
        np.savez(
            temporary,
            checkpoint_format_version=np.asarray(
                CHECKPOINT_FORMAT_VERSION, dtype=np.int64
            ),
            conserved=conserved_array,
            simulation_time=np.asarray(simulation_time, dtype=np.float64),
            completed_steps=np.asarray(completed_steps, dtype=np.int64),
            config_json=np.asarray(
                json.dumps(config, sort_keys=True, ensure_ascii=True)
            ),
            created_utc=np.asarray(created_utc),
        )
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "path": str(path),
        "created_utc": created_utc,
        "completed_steps": int(completed_steps),
        "simulation_time": float(simulation_time),
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def load_checkpoint(
    path: Path, expected_config: dict[str, Any]
) -> tuple[np.ndarray, float, int, dict[str, Any]]:
    path = path.expanduser().resolve()
    with np.load(path, allow_pickle=False) as checkpoint:
        checkpoint_format_version = int(
            np.asarray(checkpoint["checkpoint_format_version"])
        )
        conserved = np.asarray(checkpoint["conserved"]).copy()
        simulation_time = float(np.asarray(checkpoint["simulation_time"]))
        completed_steps = int(np.asarray(checkpoint["completed_steps"]))
        saved_config = json.loads(str(np.asarray(checkpoint["config_json"])))
        created_utc = str(np.asarray(checkpoint["created_utc"]))
    if checkpoint_format_version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            "unsupported checkpoint format version "
            f"{checkpoint_format_version}; expected {CHECKPOINT_FORMAT_VERSION}"
        )
    if conserved.ndim != 3 or conserved.shape[-1] != 4:
        raise ValueError(
            "checkpoint conserved state must have shape (nx, ny, 4); "
            f"got {conserved.shape}"
        )
    if not np.isfinite(conserved).all():
        raise ValueError("checkpoint conserved state contains non-finite values")
    if not math.isfinite(simulation_time) or simulation_time < 0.0:
        raise ValueError(f"invalid checkpoint time {simulation_time}")
    if completed_steps < 0:
        raise ValueError(f"invalid checkpoint step {completed_steps}")
    for key, expected in expected_config.items():
        actual = saved_config.get(key)
        if isinstance(expected, float):
            if actual is None or not math.isclose(
                float(actual), expected, rel_tol=1.0e-13, abs_tol=1.0e-14
            ):
                raise ValueError(
                    f"checkpoint config mismatch for {key}: {actual!r} != {expected!r}"
                )
        elif actual != expected:
            raise ValueError(
                f"checkpoint config mismatch for {key}: {actual!r} != {expected!r}"
            )
    evidence = {
        "checkpoint_format_version": checkpoint_format_version,
        "path": str(path),
        "created_utc": created_utc,
        "completed_steps": completed_steps,
        "simulation_time": simulation_time,
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
        "config": saved_config,
    }
    return conserved, simulation_time, completed_steps, evidence
