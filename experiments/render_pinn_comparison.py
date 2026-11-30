#!/usr/bin/env python3
"""Render same-grid PINN/CFD comparisons for the shared smooth KH case."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

_matplotlib_cache = Path(tempfile.gettempdir()) / "pinn-comparison-matplotlib"
_matplotlib_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_matplotlib_cache))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate_pinn_reference import (
    _axis,
    _load_npz,
    _primitive_fields,
    evaluate,
)


FIELD_SPECS = (
    ("rho", "Density", "viridis", "rho_comparison.png"),
    ("v", "Transverse velocity", "RdBu_r", "velocity_y_comparison.png"),
    ("p", "Pressure", "viridis", "pressure_comparison.png"),
)
LOSS_COMPONENTS = ("continuity", "momentum_x", "momentum_y", "energy")


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _expanded_limits(minimum: float, maximum: float) -> tuple[float, float]:
    if minimum < maximum:
        return minimum, maximum
    scale = max(abs(minimum), 1.0)
    padding = 16.0 * np.finfo(np.float64).eps * scale
    return minimum - padding, maximum + padding


def _symmetric_limit(values: np.ndarray, scale_hint: float = 1.0) -> float:
    maximum = float(np.max(np.abs(np.asarray(values, dtype=np.float64))))
    if maximum > 0.0:
        return maximum
    return max(abs(scale_hint), 1.0) * 16.0 * np.finfo(np.float64).eps


def _atomic_save_figure(figure: Any, path: Path, dpi: int) -> None:
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    try:
        figure.savefig(
            temporary,
            dpi=dpi,
            format="png",
            facecolor="white",
            metadata={"Software": "render_pinn_comparison.py"},
        )
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _render_field(
    path: Path,
    field_name: str,
    display_name: str,
    cmap: str,
    prediction: np.ndarray,
    reference: np.ndarray,
    extent: tuple[float, float, float, float],
    comparison_time: float,
    error_norms: dict[str, float],
    dpi: int,
) -> None:
    difference = prediction - reference
    if field_name == "v":
        common_limit = _symmetric_limit(
            np.stack((prediction, reference), axis=0)
        )
        common_vmin, common_vmax = -common_limit, common_limit
    else:
        common_vmin, common_vmax = _expanded_limits(
            float(min(np.min(prediction), np.min(reference))),
            float(max(np.max(prediction), np.max(reference))),
        )
    error_limit = _symmetric_limit(
        difference,
        scale_hint=max(abs(common_vmin), abs(common_vmax)),
    )

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(12.8, 3.2),
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )
    panels = (
        (reference, "CFD reference", cmap, common_vmin, common_vmax),
        (prediction, "PINN prediction", cmap, common_vmin, common_vmax),
        (difference, "PINN - CFD", "RdBu_r", -error_limit, error_limit),
    )
    for axis, (values, title, panel_cmap, vmin, vmax) in zip(axes, panels):
        image = axis.imshow(
            values.T,
            origin="lower",
            extent=extent,
            interpolation="nearest",
            aspect="equal",
            cmap=panel_cmap,
            vmin=vmin,
            vmax=vmax,
        )
        axis.set_title(title, fontsize=9)
        axis.set_xlabel("x")
        axis.tick_params(labelsize=8)
        figure.colorbar(image, ax=axis, fraction=0.047, pad=0.025)
    axes[0].set_ylabel("y")
    figure.suptitle(
        f"{display_name} at t={comparison_time:.8g} | "
        f"L2={error_norms['l2']:.3e}, max={error_norms['max_abs']:.3e}",
        fontsize=10,
    )
    try:
        _atomic_save_figure(figure, path, dpi)
    finally:
        plt.close(figure)


def _load_loss(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    previous_step = -1
    with path.open("r", encoding="utf-8") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"loss JSONL line {line_number} is invalid JSON: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise ValueError(f"loss JSONL line {line_number} is not an object")
            if value.get("event") != "pinn_training_progress":
                raise ValueError(
                    f"loss JSONL line {line_number} has unexpected event "
                    f"{value.get('event')!r}"
                )
            step_raw = value.get("step")
            loss_raw = value.get("loss")
            if isinstance(step_raw, bool) or not isinstance(step_raw, int):
                raise ValueError(
                    f"loss JSONL line {line_number} has non-integer step"
                )
            step = int(step_raw)
            if step <= previous_step:
                raise ValueError("loss JSONL steps must be strictly increasing")
            try:
                loss = float(loss_raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"loss JSONL line {line_number} has invalid loss"
                ) from exc
            if not math.isfinite(loss) or loss < 0.0:
                raise ValueError(
                    f"loss JSONL line {line_number} has non-finite or negative loss"
                )
            components_raw = value.get("loss_components")
            if not isinstance(components_raw, dict):
                raise ValueError(
                    f"loss JSONL line {line_number} lacks loss_components"
                )
            components: dict[str, float] = {}
            for name in LOSS_COMPONENTS:
                try:
                    component = float(components_raw[name])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"loss JSONL line {line_number} has invalid {name} component"
                    ) from exc
                if not math.isfinite(component) or component < 0.0:
                    raise ValueError(
                        f"loss JSONL line {line_number} has invalid {name} component"
                    )
                components[name] = component
            records.append({"step": step, "loss": loss, **components})
            previous_step = step
    if not records:
        raise ValueError("loss JSONL contains no training progress records")
    return records


def _render_loss(path: Path, records: list[dict[str, Any]], dpi: int) -> None:
    steps = np.asarray([record["step"] for record in records], dtype=np.int64)
    series = {
        "total": np.asarray([record["loss"] for record in records]),
        **{
            name: np.asarray([record[name] for record in records])
            for name in LOSS_COMPONENTS
        },
    }
    figure, axis = plt.subplots(figsize=(7.2, 4.0), constrained_layout=True)
    for name, values in series.items():
        axis.plot(steps, values, linewidth=1.25, label=name)
    if all(np.all(values > 0.0) for values in series.values()):
        axis.set_yscale("log")
    axis.set_xlabel("Training step")
    axis.set_ylabel("Normalized residual loss")
    axis.set_title("PINN training history")
    axis.grid(True, which="both", linewidth=0.4, alpha=0.35)
    axis.legend(fontsize=8, ncol=2)
    try:
        _atomic_save_figure(figure, path, dpi)
    finally:
        plt.close(figure)


def render(
    pinn_path: Path,
    reference_path: Path,
    output_dir: Path,
    loss_path: Path | None,
    dpi: int,
) -> dict[str, Any]:
    pinn_path = pinn_path.expanduser().resolve()
    reference_path = reference_path.expanduser().resolve()
    if not pinn_path.is_file():
        raise FileNotFoundError(f"PINN NPZ does not exist: {pinn_path}")
    if not reference_path.is_file():
        raise FileNotFoundError(f"CFD reference NPZ does not exist: {reference_path}")
    if loss_path is not None:
        loss_path = loss_path.expanduser().resolve()
        if not loss_path.is_file():
            raise FileNotFoundError(f"loss JSONL does not exist: {loss_path}")

    evaluation = evaluate(pinn_path, reference_path)
    prediction_data = _load_npz(pinn_path)
    reference_data = _load_npz(reference_path)
    prediction_fields = _primitive_fields(prediction_data)
    reference_fields = _primitive_fields(reference_data)
    shape = reference_fields["rho"].shape
    x = _axis(reference_data, "x", shape)
    y = _axis(reference_data, "y", shape)
    dx = float(evaluation["grid"]["dx"])
    dy = float(evaluation["grid"]["dy"])
    extent = (
        float(x[0] - 0.5 * dx),
        float(x[-1] + 0.5 * dx),
        float(y[0] - 0.5 * dy),
        float(y[-1] + 0.5 * dy),
    )
    loss_records = _load_loss(loss_path) if loss_path is not None else None

    output_dir = output_dir.expanduser().resolve()
    destinations = [output_dir / spec[3] for spec in FIELD_SPECS]
    if loss_records is not None:
        destinations.append(output_dir / "loss_history.png")
    existing = [str(path) for path in destinations if path.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite existing render outputs: " + ", ".join(existing)
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    for field_name, display_name, cmap, filename in FIELD_SPECS:
        _render_field(
            output_dir / filename,
            field_name,
            display_name,
            cmap,
            prediction_fields[field_name],
            reference_fields[field_name],
            extent,
            float(evaluation["comparison_time"]),
            evaluation["field_error_norms"][field_name],
            dpi,
        )
    if loss_records is not None:
        _render_loss(output_dir / "loss_history.png", loss_records, dpi)

    return {
        "status": "ok",
        "case_id": evaluation["case_id"],
        "comparison_time": evaluation["comparison_time"],
        "grid": evaluation["grid"],
        "rendering": {
            "field_interpolation": "nearest (no interpolated field values)",
            "signed_error": "PINN minus CFD",
            "dpi": dpi,
            "image_count": len(destinations),
        },
        "inputs": {
            "pinn_npz": _artifact(pinn_path),
            "cfd_reference_npz": _artifact(reference_path),
            "loss_jsonl": _artifact(loss_path) if loss_path is not None else None,
        },
        "outputs": [_artifact(path) for path in destinations],
        "claim_limit": (
            "Plots show direct same-grid disagreement with a numerical CFD "
            "reference, not error against an analytic solution."
        ),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pinn-npz", type=Path, required=True)
    parser.add_argument("--reference-npz", type=Path, required=True)
    parser.add_argument("--loss-jsonl", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dpi", type=_positive_int, default=140)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        summary = render(
            args.pinn_npz,
            args.reference_npz,
            args.output_dir,
            args.loss_jsonl,
            args.dpi,
        )
    except Exception as exc:
        print(f"render failed: {type(exc).__name__}: {exc}")
        return 2
    print(json.dumps(summary, sort_keys=True, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
