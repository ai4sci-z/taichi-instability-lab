#!/usr/bin/env python3
"""Verify a completed file-coupled OpenFOAM/Taichi run against saved data."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from openfoam_bridge import read_openfoam_case


def verify_run(root, *, input_case=None, output_case=None, npz_path=None):
    """Read archived evidence without changing its recorded server paths."""
    root = Path(root).resolve()
    summary = json.loads((root / "coupling_summary.json").read_text())
    if summary["status"] != "ok" or summary["completed_steps"] < 1:
        raise AssertionError("solver did not complete successfully")
    if summary.get("target_time_reached") is not True:
        raise AssertionError("solver did not report reaching controlDict endTime")
    if summary["completed_steps"] > summary["max_steps"]:
        raise AssertionError("solver exceeded the configured maxSteps safety limit")
    if summary["simulation_time"] != summary["end_time"]:
        raise AssertionError("solver summary does not end exactly at endTime")
    if summary["max_observed_dt"] > summary["max_dt"] * (1.0 + 1.0e-12):
        raise AssertionError("an observed time step exceeded controlDict deltaT")
    if summary.get("initial_state_max_abs_error") != 0.0:
        raise AssertionError("OpenFOAM state was not loaded into the solver exactly")
    source = Path(input_case or summary["input_case"])
    for relative, expected in summary["input_sha256"].items():
        with (source / relative).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise AssertionError(f"source case changed: {relative}")
    if not summary["simulation_time"] > summary["input_time"]:
        raise AssertionError("physical time did not advance")
    advanced_time = summary["simulation_time"] - summary["input_time"]
    if "advanced_time" in summary and not math.isclose(
        summary["advanced_time"], advanced_time, rel_tol=1e-12, abs_tol=1e-15
    ):
        raise AssertionError("advanced_time differs from end time minus input time")
    layers = summary.get("written_time_layers", [])
    if not layers or layers[0].get("step") != 0:
        raise AssertionError("initial OpenFOAM time layer was not recorded")
    if layers[-1].get("simulation_time") != summary["end_time"]:
        raise AssertionError("final OpenFOAM time layer is not endTime")
    write_interval = summary["write_interval"]
    for layer in layers[1:-1]:
        if layer.get("reason") != "writeInterval" or layer.get("step", 0) % write_interval:
            raise AssertionError("intermediate output does not follow writeInterval")
    output = read_openfoam_case(Path(output_case or summary["output_case"]), gamma=summary["gamma"])
    if not math.isclose(
        float(output.time_name),
        float(summary["simulation_time"]),
        rel_tol=1.0e-14,
        abs_tol=0.0,
    ):
        raise AssertionError("OpenFOAM output time differs from the solver summary")
    expected_arrays = {"density": output.density, "pressure": output.pressure,
                       "velocity_x": output.velocity[..., 0], "velocity_y": output.velocity[..., 1]}
    errors = {}
    numeric_arrays_checked = 0
    with np.load(npz_path or summary["outputs"]["npz"], allow_pickle=False) as data:
        for name in data.files:
            array = data[name]
            if np.issubdtype(array.dtype, np.number):
                if not np.isfinite(array).all():
                    raise AssertionError(f"non-finite numerical array: {name}")
                numeric_arrays_checked += 1
        if np.min(data["density"]) <= 0 or np.min(data["pressure"]) <= 0:
            raise AssertionError("non-positive density or pressure")
        for name, array in expected_arrays.items():
            errors[name] = float(np.max(np.abs(data[name] - array)))
            np.testing.assert_allclose(data[name], array, rtol=0, atol=0)
    for name, marker in (("checkMesh.log", "Mesh OK."), ("foamToVTK.log", "End:")):
        log = (root / name).read_text()
        if marker not in log or "FOAM FATAL" in log:
            raise AssertionError(f"native OpenFOAM validation incomplete: {name}")
    result = {"status": "ok", "source_fields_unchanged": True,
              "time_advanced": True, "completed_steps": summary["completed_steps"],
              "input_time": summary["input_time"], "end_time": summary["end_time"],
              "advanced_time": advanced_time,
              "numeric_arrays_checked": numeric_arrays_checked,
              "all_numeric_arrays_finite": True,
              "backend": summary["resolved_arch"], "field_roundtrip_max_abs_error": errors,
              "native_checkMesh": "Mesh OK.", "native_foamToVTK": "ok"}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--input-case", type=Path, help="Relocated archived input case")
    parser.add_argument("--output-case", type=Path, help="Relocated archived output case")
    parser.add_argument("--npz", type=Path, help="Relocated archived solver NPZ")
    parser.add_argument("--read-only", action="store_true", help="Print verification without overwriting evidence")
    args = parser.parse_args()
    result = verify_run(args.run_dir, input_case=args.input_case,
                        output_case=args.output_case, npz_path=args.npz)
    if not args.read_only:
        (args.run_dir / "coupling_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
