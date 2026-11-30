#!/usr/bin/env python3
"""Recover fixed-time comparison metadata without rerunning a solver."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import run_fixed_time
from run_fixed_time import SOLVERS, compare_with_reference, sha256, utc_now, write_json


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def recover_output(output_dir: Path) -> dict[str, Any]:
    output_dir = output_dir.expanduser().resolve()
    manifest_path = output_dir / "fixed_time_manifest.json"
    manifest_before_sha256 = sha256(manifest_path)
    manifest = load_json(manifest_path)
    solver_name = str(manifest.get("solver", ""))
    if solver_name not in SOLVERS:
        raise ValueError(f"unsupported solver in manifest: {solver_name!r}")
    if int(manifest.get("solver_exit_code", -1)) != 0:
        raise ValueError("cannot recover a run whose solver did not exit successfully")

    config = SOLVERS[solver_name]
    summary_path = output_dir / str(config["summary"])
    candidate_path = output_dir / str(config["npz"])
    reference_value = manifest.get("reference_npz")
    if not reference_value:
        raise ValueError("manifest does not identify a reference NPZ")
    reference_path = Path(str(reference_value)).expanduser().resolve()
    for path in (summary_path, candidate_path, reference_path):
        if not path.is_file():
            raise ValueError(f"required recovery input does not exist: {path}")

    summary = load_json(summary_path)
    if summary.get("status") != "ok":
        raise ValueError(f"solver summary status is {summary.get('status')!r}")
    if int(summary["nx"]) != int(manifest["nx"]) or int(summary["ny"]) != int(
        manifest["ny"]
    ):
        raise ValueError("solver summary grid does not match the manifest")
    target_time = float(manifest["target_time"])
    actual_time = float(summary[str(config["time_key"])])
    time_tolerance = max(1.0e-12, abs(target_time) * 1.0e-12)
    if abs(actual_time - target_time) > time_tolerance:
        raise ValueError(
            f"solver summary time {actual_time} does not match target {target_time}"
        )
    gamma = float(summary["gamma"])
    if not math.isfinite(gamma) or gamma <= 1.0:
        raise ValueError(f"invalid solver gamma {gamma}")

    input_hashes_before = {
        "candidate_npz": sha256(candidate_path),
        "solver_summary": sha256(summary_path),
        "reference_npz": sha256(reference_path),
    }
    reference_evidence = manifest.get("reference_evidence")
    if isinstance(reference_evidence, dict):
        expected_reference_sha = reference_evidence.get("npz_sha256")
        if (
            expected_reference_sha
            and input_hashes_before["reference_npz"] != expected_reference_sha
        ):
            raise ValueError("reference NPZ SHA-256 no longer matches the manifest")
        expected_gamma = reference_evidence.get("gamma")
        if expected_gamma is not None and not math.isclose(
            gamma,
            float(expected_gamma),
            rel_tol=0.0,
            abs_tol=1.0e-14,
        ):
            raise ValueError("solver gamma does not match the reference evidence")

    started_utc = utc_now()
    comparison = compare_with_reference(candidate_path, reference_path, gamma)
    comparison_path = output_dir / "fixed_time_comparison.json"
    write_json(comparison_path, comparison)
    input_hashes_after = {
        "candidate_npz": sha256(candidate_path),
        "solver_summary": sha256(summary_path),
        "reference_npz": sha256(reference_path),
    }
    if input_hashes_after != input_hashes_before:
        raise RuntimeError("an immutable recovery input changed during postprocessing")

    recovery = {
        "status": "ok",
        "mode": "postprocess_only_no_solver_launch",
        "started_utc": started_utc,
        "completed_utc": utc_now(),
        "solver_summary_status": summary["status"],
        "target_time": target_time,
        "actual_time": actual_time,
        "completed_steps": int(summary["completed_steps"]),
        "manifest_before_sha256": manifest_before_sha256,
        "comparison_path": str(comparison_path),
        "comparison_sha256": sha256(comparison_path),
        "recovery_script": str(Path(__file__).resolve()),
        "recovery_script_sha256": sha256(Path(__file__).resolve()),
        "comparison_code": str(Path(run_fixed_time.__file__).resolve()),
        "comparison_code_sha256": sha256(
            Path(run_fixed_time.__file__).resolve()
        ),
        "input_sha256_before": input_hashes_before,
        "input_sha256_after": input_hashes_after,
        "recovered_manifest_state": {
            "status": manifest.get("status"),
            "error_type": manifest.get("error_type"),
            "error": manifest.get("error"),
        },
    }
    recovery_path = output_dir / "fixed_time_postprocessing_recovery.json"
    write_json(recovery_path, recovery)

    history = manifest.setdefault("postprocessing_recovery_history", [])
    if not isinstance(history, list):
        raise ValueError("manifest postprocessing recovery history is not a list")
    history.append(recovery)
    manifest.pop("error", None)
    manifest.pop("error_type", None)
    manifest["status"] = "ok"
    manifest["comparison_status"] = comparison["status"]
    manifest["comparison_recovered_without_solver_rerun"] = True
    manifest["postprocessing_recovery"] = str(recovery_path)
    write_json(manifest_path, manifest)
    return recovery


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        recovery = recover_output(args.output_dir)
    except Exception as exc:
        print(
            json.dumps(
                {
                    "event": "fixed_time_postprocessing_recovery",
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return 2
    print(
        json.dumps(
            {
                "event": "fixed_time_postprocessing_recovery",
                **recovery,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
