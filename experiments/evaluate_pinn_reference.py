#!/usr/bin/env python3
"""Compare a PINN prediction with a same-grid smooth-KH CFD reference."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from pinn_kh_case import CASE_CONFIG, initial_primitive_numpy


REFERENCE_ROLE = "validation_reference_only_not_training_data"
FIELD_ALIASES = {
    "rho": ("density", "rho"),
    "u": ("velocity_x", "u"),
    "v": ("velocity_y", "v"),
    "p": ("pressure", "p"),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _case_config_sha256() -> str:
    encoded = json.dumps(
        CASE_CONFIG,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(
                payload,
                stream,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: np.asarray(archive[key]).copy() for key in archive.files}


def _scalar(data: dict[str, np.ndarray], key: str) -> Any:
    if key not in data:
        raise ValueError(f"missing required NPZ field {key!r}")
    value = np.asarray(data[key])
    if value.size != 1:
        raise ValueError(f"NPZ field {key!r} must be scalar; got {value.shape}")
    return value.reshape(()).item()


def _optional_scalar(
    data: dict[str, np.ndarray], keys: tuple[str, ...]
) -> Any | None:
    present = [key for key in keys if key in data]
    if not present:
        return None
    first = _scalar(data, present[0])
    for key in present[1:]:
        candidate = _scalar(data, key)
        if isinstance(first, (int, float, complex, np.number)) and isinstance(
            candidate, (int, float, complex, np.number)
        ):
            equivalent = bool(
                np.isclose(first, candidate, rtol=1.0e-13, atol=1.0e-14)
            )
        else:
            equivalent = first == candidate
        if not equivalent:
            values = {name: _scalar(data, name) for name in present}
            raise ValueError(f"conflicting scalar aliases {values}")
    return first


def _primitive_channel_names(data: dict[str, np.ndarray]) -> list[str]:
    if "primitive_names" not in data:
        raise ValueError(
            "primitive requires primitive_names; refusing to guess channel semantics"
        )
    raw = np.asarray(data["primitive_names"])
    if raw.size == 1:
        names = [item.strip() for item in str(raw.reshape(()).item()).split(",")]
    elif raw.ndim == 1:
        names = [str(item).strip() for item in raw.tolist()]
    else:
        raise ValueError(
            "primitive_names must be a comma-separated scalar or one-dimensional array"
        )
    if len(names) != 4 or any(not name for name in names):
        raise ValueError(
            f"primitive_names must declare exactly four channels; got {names}"
        )
    return names


def _canonical_primitive_name(name: str) -> str:
    matches = [
        canonical
        for canonical, aliases in FIELD_ALIASES.items()
        if name in aliases
    ]
    if len(matches) != 1:
        raise ValueError(f"unknown primitive channel name {name!r}")
    return matches[0]


def _primitive_fields(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    stacked = np.asarray(data["primitive"]) if "primitive" in data else None
    if stacked is not None and (stacked.ndim < 2 or stacked.shape[-1] != 4):
        raise ValueError(
            f"primitive must end with four components; got {stacked.shape}"
        )
    stacked_fields: dict[str, np.ndarray] = {}
    if stacked is not None:
        channel_names = _primitive_channel_names(data)
        canonical_names = [
            _canonical_primitive_name(name) for name in channel_names
        ]
        if len(set(canonical_names)) != 4:
            raise ValueError(
                "primitive_names must identify rho, u, v, and p exactly once; "
                f"got {channel_names}"
            )
        stacked_fields = {
            canonical: np.asarray(stacked[..., index], dtype=np.float64)
            for index, canonical in enumerate(canonical_names)
        }
    for canonical, aliases in FIELD_ALIASES.items():
        present = [name for name in aliases if name in data]
        if len(present) > 1:
            first = np.asarray(data[present[0]], dtype=np.float64)
            for name in present[1:]:
                if not np.array_equal(
                    first, np.asarray(data[name], dtype=np.float64)
                ):
                    raise ValueError(
                        f"conflicting aliases for {canonical}: {present}"
                    )
        if present:
            field = np.asarray(data[present[0]], dtype=np.float64)
            if stacked is not None and not np.array_equal(
                field, stacked_fields[canonical]
            ):
                raise ValueError(
                    f"named field {present[0]!r} disagrees with primitive "
                    f"channel for {canonical}"
                )
        elif stacked is not None:
            field = stacked_fields[canonical]
        else:
            raise ValueError(
                f"missing {canonical}; expected one of {aliases} or primitive"
            )
        result[canonical] = field
    shape = result["rho"].shape
    if len(shape) != 2:
        raise ValueError(f"primitive fields must be two-dimensional; got {shape}")
    for name, field in result.items():
        if field.shape != shape:
            raise ValueError(
                f"primitive field {name} has shape {field.shape}, expected {shape}"
            )
        if not np.isfinite(field).all():
            raise ValueError(f"primitive field {name} contains non-finite values")
    return result


def _axis(
    data: dict[str, np.ndarray], name: str, shape: tuple[int, int]
) -> np.ndarray:
    if name not in data:
        raise ValueError(f"missing coordinate array {name!r}")
    values = np.asarray(data[name], dtype=np.float64)
    expected_length = shape[0] if name == "x" else shape[1]
    if values.ndim == 1:
        axis = values
    elif values.shape == shape:
        if name == "x":
            axis = values[:, 0]
            reconstructed = axis[:, None]
        else:
            axis = values[0, :]
            reconstructed = axis[None, :]
        if not np.allclose(values, reconstructed, rtol=0.0, atol=1.0e-13):
            raise ValueError(f"{name} mesh is not separable on the declared grid")
    else:
        raise ValueError(
            f"coordinate {name} has shape {values.shape}; expected a 1-D axis "
            f"or field shape {shape}"
        )
    if axis.shape != (expected_length,):
        raise ValueError(
            f"coordinate {name} has length {axis.size}; expected {expected_length}"
        )
    if not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0.0):
        raise ValueError(f"coordinate {name} must be finite and strictly increasing")
    return axis


def _spacing(
    data: dict[str, np.ndarray], name: str, axis: np.ndarray
) -> float:
    stored = _optional_scalar(data, (name,))
    derived = float(np.mean(np.diff(axis)))
    if not np.allclose(np.diff(axis), derived, rtol=1.0e-12, atol=1.0e-14):
        raise ValueError(f"coordinate spacing for {name[1:]} is not uniform")
    if stored is not None and not math.isclose(
        float(stored), derived, rel_tol=1.0e-12, abs_tol=1.0e-14
    ):
        raise ValueError(
            f"stored {name}={stored} is inconsistent with coordinates ({derived})"
        )
    return float(stored) if stored is not None else derived


def _norms(candidate: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    difference = np.asarray(candidate, dtype=np.float64) - np.asarray(
        reference, dtype=np.float64
    )
    l1 = float(np.mean(np.abs(difference)))
    l2 = float(np.sqrt(np.mean(difference * difference)))
    reference_l2 = float(
        np.sqrt(np.mean(np.asarray(reference, dtype=np.float64) ** 2))
    )
    return {
        "l1": l1,
        "l2": l2,
        "relative_l2": l2 / max(reference_l2, np.finfo(np.float64).tiny),
        "max_abs": float(np.max(np.abs(difference))),
        "reference_l2": reference_l2,
    }


def _velocity_vector_norms(
    candidate_u: np.ndarray,
    candidate_v: np.ndarray,
    reference_u: np.ndarray,
    reference_v: np.ndarray,
) -> dict[str, float]:
    difference_magnitude = np.hypot(
        np.asarray(candidate_u, dtype=np.float64)
        - np.asarray(reference_u, dtype=np.float64),
        np.asarray(candidate_v, dtype=np.float64)
        - np.asarray(reference_v, dtype=np.float64),
    )
    reference_magnitude = np.hypot(
        np.asarray(reference_u, dtype=np.float64),
        np.asarray(reference_v, dtype=np.float64),
    )
    l2 = float(np.sqrt(np.mean(difference_magnitude**2)))
    reference_l2 = float(np.sqrt(np.mean(reference_magnitude**2)))
    return {
        "l1": float(np.mean(difference_magnitude)),
        "l2": l2,
        "relative_l2": l2 / max(reference_l2, np.finfo(np.float64).tiny),
        "max_abs": float(np.max(difference_magnitude)),
        "reference_l2": reference_l2,
    }


def _integrals(
    primitive: dict[str, np.ndarray], gamma: float, dx: float, dy: float
) -> dict[str, float]:
    rho = primitive["rho"]
    u = primitive["u"]
    v = primitive["v"]
    pressure = primitive["p"]
    total_energy_density = pressure / (gamma - 1.0) + 0.5 * rho * (
        u * u + v * v
    )
    cell_area = dx * dy
    return {
        "mass": float(np.sum(rho, dtype=np.float64) * cell_area),
        "total_energy": float(
            np.sum(total_energy_density, dtype=np.float64) * cell_area
        ),
        "transverse_perturbation_energy": float(
            0.5 * np.sum(rho * v * v, dtype=np.float64) * cell_area
        ),
    }


def _relative_change(final: float, initial: float) -> float:
    return (final - initial) / max(abs(initial), np.finfo(np.float64).tiny)


def evaluate(prediction_path: Path, reference_path: Path) -> dict[str, Any]:
    prediction_path = prediction_path.expanduser().resolve()
    reference_path = reference_path.expanduser().resolve()
    prediction = _load_npz(prediction_path)
    reference = _load_npz(reference_path)

    expected_case_id = str(CASE_CONFIG["case_id"])
    prediction_case = str(_scalar(prediction, "case_id"))
    reference_case = str(_scalar(reference, "case_id"))
    if prediction_case != expected_case_id or reference_case != expected_case_id:
        raise ValueError(
            "case_id mismatch: expected "
            f"{expected_case_id!r}, prediction={prediction_case!r}, "
            f"reference={reference_case!r}"
        )
    expected_config_hash = _case_config_sha256()
    reference_config_hash = str(_scalar(reference, "case_config_sha256"))
    if reference_config_hash != expected_config_hash:
        raise ValueError("CFD reference was produced from a different case config")
    prediction_config_hash = _optional_scalar(
        prediction, ("case_config_sha256",)
    )
    if (
        prediction_config_hash is not None
        and str(prediction_config_hash) != expected_config_hash
    ):
        raise ValueError("PINN prediction declares a different case config")

    role = str(_scalar(reference, "role"))
    if role != REFERENCE_ROLE:
        raise ValueError(f"unexpected CFD reference role {role!r}")
    if bool(_scalar(reference, "training_data")):
        raise ValueError("reference is marked as training data")
    if str(_scalar(reference, "status")) != "ok" or not bool(
        _scalar(reference, "target_time_reached")
    ):
        raise ValueError("CFD reference did not successfully reach target time")
    prediction_status = _optional_scalar(prediction, ("status",))
    if prediction_status is not None and str(prediction_status) not in {
        "ok",
        "complete",
        "completed",
    }:
        raise ValueError(f"PINN prediction status is {prediction_status!r}")

    prediction_fields = _primitive_fields(prediction)
    reference_fields = _primitive_fields(reference)
    shape = reference_fields["rho"].shape
    if prediction_fields["rho"].shape != shape:
        raise ValueError(
            f"grid shape mismatch: prediction={prediction_fields['rho'].shape}, "
            f"reference={shape}"
        )

    reference_x = _axis(reference, "x", shape)
    reference_y = _axis(reference, "y", shape)
    prediction_x = _axis(prediction, "x", shape)
    prediction_y = _axis(prediction, "y", shape)
    expected_x = (
        np.arange(shape[0], dtype=np.float64) + 0.5
    ) * float(CASE_CONFIG["lx"]) / shape[0]
    expected_y = (
        np.arange(shape[1], dtype=np.float64) + 0.5
    ) * float(CASE_CONFIG["ly"]) / shape[1]
    for name, actual, expected in (
        ("x", reference_x, expected_x),
        ("y", reference_y, expected_y),
    ):
        if not np.allclose(actual, expected, rtol=0.0, atol=1.0e-13):
            raise ValueError(
                f"CFD {name}-coordinates are not the shared case's "
                "cell-centred grid"
            )
    for name, candidate, expected in (
        ("x", prediction_x, reference_x),
        ("y", prediction_y, reference_y),
    ):
        if not np.allclose(candidate, expected, rtol=0.0, atol=1.0e-13):
            raise ValueError(f"{name}-coordinates differ between PINN and CFD")
    dx = _spacing(reference, "dx", reference_x)
    dy = _spacing(reference, "dy", reference_y)
    prediction_dx = _spacing(prediction, "dx", prediction_x)
    prediction_dy = _spacing(prediction, "dy", prediction_y)
    if not math.isclose(dx, prediction_dx, rel_tol=0.0, abs_tol=1.0e-14):
        raise ValueError("dx differs between PINN and CFD")
    if not math.isclose(dy, prediction_dy, rel_tol=0.0, abs_tol=1.0e-14):
        raise ValueError("dy differs between PINN and CFD")

    reference_time = float(_scalar(reference, "simulation_time"))
    reference_target_time = float(_scalar(reference, "target_time"))
    if not math.isfinite(reference_time) or reference_time < 0.0:
        raise ValueError("CFD reference simulation time must be finite and nonnegative")
    target_tolerance = max(1.0e-12, abs(reference_target_time) * 1.0e-12)
    if not math.isfinite(reference_target_time) or not math.isclose(
        reference_time,
        reference_target_time,
        rel_tol=0.0,
        abs_tol=target_tolerance,
    ):
        raise ValueError(
            "CFD reference simulation_time is inconsistent with target_time"
        )
    prediction_time_raw = _optional_scalar(
        prediction, ("simulation_time", "time", "t")
    )
    if prediction_time_raw is None:
        raise ValueError("PINN prediction has no simulation time")
    prediction_time = float(prediction_time_raw)
    if not math.isfinite(prediction_time) or prediction_time < 0.0:
        raise ValueError("PINN prediction time must be finite and nonnegative")
    time_tolerance = max(1.0e-12, abs(reference_time) * 1.0e-12)
    if not math.isclose(
        prediction_time,
        reference_time,
        rel_tol=0.0,
        abs_tol=time_tolerance,
    ):
        raise ValueError(
            f"time mismatch: PINN={prediction_time}, CFD={reference_time}"
        )

    gamma = float(_scalar(reference, "gamma"))
    prediction_gamma = _optional_scalar(prediction, ("gamma",))
    if prediction_gamma is not None and not math.isclose(
        float(prediction_gamma), gamma, rel_tol=1.0e-13, abs_tol=1.0e-14
    ):
        raise ValueError("gamma differs between PINN and CFD")
    if not math.isclose(
        gamma,
        float(CASE_CONFIG["gamma"]),
        rel_tol=1.0e-13,
        abs_tol=1.0e-14,
    ):
        raise ValueError("CFD reference gamma differs from the shared case")
    if np.any(reference_fields["rho"] <= 0.0):
        raise ValueError("CFD reference contains nonpositive density")
    if np.any(reference_fields["p"] <= 0.0):
        raise ValueError("CFD reference contains nonpositive pressure")

    xx, yy = np.meshgrid(reference_x, reference_y, indexing="ij")
    initial_raw = initial_primitive_numpy(xx, yy)
    initial = {
        "rho": initial_raw["density"],
        "u": initial_raw["velocity_x"],
        "v": initial_raw["velocity_y"],
        "p": initial_raw["pressure"],
    }
    initial_integrals = _integrals(initial, gamma, dx, dy)
    reference_integrals = _integrals(reference_fields, gamma, dx, dy)
    prediction_integrals = _integrals(prediction_fields, gamma, dx, dy)

    conservation: dict[str, Any] = {}
    for name in ("mass", "total_energy"):
        initial_value = initial_integrals[name]
        reference_value = reference_integrals[name]
        prediction_value = prediction_integrals[name]
        conservation[name] = {
            "initial": initial_value,
            "cfd_reference": reference_value,
            "pinn_prediction": prediction_value,
            "cfd_relative_change_from_initial": _relative_change(
                reference_value, initial_value
            ),
            "pinn_relative_change_from_initial": _relative_change(
                prediction_value, initial_value
            ),
            "pinn_minus_cfd": prediction_value - reference_value,
            "pinn_minus_cfd_relative_to_cfd": (
                prediction_value - reference_value
            )
            / max(abs(reference_value), np.finfo(np.float64).tiny),
        }

    initial_v_energy = initial_integrals["transverse_perturbation_energy"]
    reference_v_energy = reference_integrals["transverse_perturbation_energy"]
    prediction_v_energy = prediction_integrals["transverse_perturbation_energy"]
    result = {
        "status": "ok",
        "case_id": expected_case_id,
        "case_config_sha256": expected_config_hash,
        "comparison_time": reference_time,
        "grid": {
            "nx": shape[0],
            "ny": shape[1],
            "dx": dx,
            "dy": dy,
        },
        "gamma": gamma,
        "inputs": {
            "pinn_prediction": {
                "path": str(prediction_path),
                "sha256": _sha256(prediction_path),
                "size_bytes": prediction_path.stat().st_size,
            },
            "cfd_reference": {
                "path": str(reference_path),
                "sha256": _sha256(reference_path),
                "size_bytes": reference_path.stat().st_size,
            },
        },
        "field_error_norms": {
            **{
                name: _norms(prediction_fields[name], reference_fields[name])
                for name in ("rho", "u", "v", "p")
            },
            "velocity_vector": _velocity_vector_norms(
                prediction_fields["u"],
                prediction_fields["v"],
                reference_fields["u"],
                reference_fields["v"],
            ),
        },
        "transverse_perturbation_energy": {
            "definition": "0.5 * integral(rho * v^2) dx dy",
            "initial": initial_v_energy,
            "cfd_reference": reference_v_energy,
            "pinn_prediction": prediction_v_energy,
            "cfd_growth_factor": reference_v_energy / initial_v_energy,
            "pinn_growth_factor": prediction_v_energy / initial_v_energy,
            "pinn_minus_cfd": prediction_v_energy - reference_v_energy,
        },
        "integral_diagnostics": conservation,
        "physical_health": {
            "cfd_reference": {
                "density_min": float(np.min(reference_fields["rho"])),
                "pressure_min": float(np.min(reference_fields["p"])),
                "nonpositive_density_cells": int(
                    np.count_nonzero(reference_fields["rho"] <= 0.0)
                ),
                "nonpositive_pressure_cells": int(
                    np.count_nonzero(reference_fields["p"] <= 0.0)
                ),
            },
            "pinn_prediction": {
                "density_min": float(np.min(prediction_fields["rho"])),
                "pressure_min": float(np.min(prediction_fields["p"])),
                "nonpositive_density_cells": int(
                    np.count_nonzero(prediction_fields["rho"] <= 0.0)
                ),
                "nonpositive_pressure_cells": int(
                    np.count_nonzero(prediction_fields["p"] <= 0.0)
                ),
            },
        },
        "interpretation": {
            "exact_solution_available": False,
            "reference_type": "same-grid numerical CFD reference",
            "reference_is_training_data": False,
            "claim_limit": (
                "Errors quantify disagreement with this enhanced-Taichi "
                "numerical reference, not error against an analytic solution."
            ),
        },
        "source_sha256": {
            "evaluate_pinn_reference.py": _sha256(Path(__file__).resolve()),
            "pinn_kh_case.py": _sha256(
                Path(__file__).resolve().parent / "pinn_kh_case.py"
            ),
        },
    }
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pinn-npz", type=Path, required=True)
    parser.add_argument("--reference-npz", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if not args.pinn_npz.is_file():
        raise SystemExit(f"PINN NPZ does not exist: {args.pinn_npz}")
    if not args.reference_npz.is_file():
        raise SystemExit(f"reference NPZ does not exist: {args.reference_npz}")
    try:
        result = evaluate(args.pinn_npz, args.reference_npz)
        _atomic_write_json(args.output.expanduser().resolve(), result)
    except Exception as exc:
        print(f"evaluation failed: {type(exc).__name__}: {exc}")
        return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
