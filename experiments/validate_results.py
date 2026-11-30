#!/usr/bin/env python3
"""Validate RT/KH artifacts against the selected run profile."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent
CASE_FILES = {
    "rayleigh_taylor": {
        "directory": "rayleigh_taylor",
        "summary": "rayleigh_taylor_summary.json",
        "npz": "rayleigh_taylor_final.npz",
        "png": "rayleigh_taylor_density.png",
    },
    "kelvin_helmholtz": {
        "directory": "kelvin_helmholtz",
        "summary": "kelvin_helmholtz_summary.json",
        "npz": "kelvin_helmholtz_final.npz",
        "png": "kelvin_helmholtz_final.png",
    },
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--arch", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--precision", choices=("f32", "f64"), required=True)
    return parser


def validate_case(
    case_name: str,
    expected: dict[str, Any],
    run_dir: Path,
    requested_arch: str,
    precision: str,
) -> dict[str, Any]:
    names = CASE_FILES[case_name]
    case_dir = run_dir / "outputs" / names["directory"]
    summary_path = case_dir / names["summary"]
    npz_path = case_dir / names["npz"]
    png_path = case_dir / names["png"]
    errors: list[str] = []
    metrics: dict[str, Any] = {}

    if not summary_path.is_file():
        errors.append(f"missing summary: {summary_path.relative_to(run_dir)}")
        summary: dict[str, Any] = {}
    else:
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"invalid summary JSON: {exc}")
            summary = {}

    for key in ("nx", "ny", "steps"):
        summary_key = "completed_steps" if key == "steps" else key
        if summary.get(summary_key) != expected[key]:
            errors.append(
                f"{summary_key}={summary.get(summary_key)!r}; expected {expected[key]!r}"
            )
    if summary.get("status") != "ok":
        errors.append(f"summary status is {summary.get('status')!r}")
    if summary.get("precision") != precision:
        errors.append(
            f"precision={summary.get('precision')!r}; expected {precision!r}"
        )
    resolved_arch = str(summary.get("resolved_arch", ""))
    if requested_arch == "cuda" and "cuda" not in resolved_arch.lower():
        errors.append(f"resolved backend is not CUDA: {resolved_arch!r}")

    if not npz_path.is_file():
        errors.append(f"missing NPZ: {npz_path.relative_to(run_dir)}")
    else:
        try:
            with np.load(npz_path, allow_pickle=False) as data:
                conserved = np.asarray(data["conserved"])
            expected_shape = (expected["nx"], expected["ny"], 4)
            if conserved.shape != expected_shape:
                errors.append(
                    f"conserved shape={conserved.shape}; expected {expected_shape}"
                )
            elif not np.isfinite(conserved).all():
                errors.append("conserved array contains non-finite values")
            else:
                rho = conserved[..., 0]
                momentum_x = conserved[..., 1]
                momentum_y = conserved[..., 2]
                energy = conserved[..., 3]
                gamma = float(summary.get("gamma", 1.4 if case_name == "rayleigh_taylor" else 5.0 / 3.0))
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    pressure = (gamma - 1.0) * (
                        energy
                        - 0.5 * (momentum_x**2 + momentum_y**2) / rho
                    )
                metrics.update(
                    {
                        "density_min": float(np.min(rho)),
                        "density_max": float(np.max(rho)),
                        "pressure_min": float(np.min(pressure)),
                        "pressure_max": float(np.max(pressure)),
                    }
                )
                if not np.isfinite(pressure).all():
                    errors.append("derived pressure contains non-finite values")
                if np.min(rho) <= 0.0:
                    errors.append("density is not strictly positive")
                if np.min(pressure) <= 0.0:
                    errors.append("pressure is not strictly positive")
        except Exception as exc:
            errors.append(f"invalid NPZ: {exc}")

    if not png_path.is_file() or png_path.stat().st_size == 0:
        errors.append(f"missing or empty PNG: {png_path.relative_to(run_dir)}")

    return {
        "status": "ok" if not errors else "failed",
        "errors": errors,
        "metrics": metrics,
        "files": {
            "summary": str(summary_path.relative_to(run_dir)),
            "npz": str(npz_path.relative_to(run_dir)),
            "png": str(png_path.relative_to(run_dir)),
        },
    }


def main() -> int:
    args = build_parser().parse_args()
    profiles = json.loads((ROOT / "profiles.json").read_text(encoding="utf-8"))
    if args.profile not in profiles:
        raise SystemExit(f"unknown profile: {args.profile}")

    run_dir = args.run_dir.expanduser().resolve()
    profile = profiles[args.profile]
    cases = {
        case_name: validate_case(
            case_name,
            profile[case_name],
            run_dir,
            args.arch,
            args.precision,
        )
        for case_name in CASE_FILES
    }
    result = {
        "status": (
            "ok" if all(case["status"] == "ok" for case in cases.values()) else "failed"
        ),
        "profile": args.profile,
        "requested_arch": args.arch,
        "precision": args.precision,
        "cases": cases,
    }
    output_path = run_dir / "validation.json"
    output_path.write_text(
        json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=True, sort_keys=True), flush=True)
    return 0 if result["status"] == "ok" else 2


if __name__ == "__main__":
    sys.exit(main())
