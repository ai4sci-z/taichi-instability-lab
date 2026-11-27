#!/usr/bin/env python3
"""Call a trained KH PINN from an OpenFOAM initial-value case."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from openfoam_bridge import export_taichi_npz, read_openfoam_case
from pinn_kh_case import CASE_CONFIG, initial_primitive_numpy
from run_openfoam_case import validate_input as validate_openfoam_solver_input


PINN_IMPLEMENTATIONS = {
    "v1": {
        "script": "pinn_kh.py",
        "method": "reference-free-physics-informed-neural-network",
        "schema_version": 1,
    },
    "causal-v2": {
        "script": "pinn_kh_causal.py",
        "method": "causal-curriculum-reference-free-physics-informed-neural-network-v2",
        "schema_version": 2,
    },
}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def resolve_case_gamma(case_dir, declared_gamma):
    """Resolve gamma from explicit input or trustworthy bridge provenance."""
    metadata_path = Path(case_dir) / "constant" / "taichiBridge.json"
    metadata_gamma = None
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read gamma provenance from {metadata_path}: {exc}") from exc
        if "gamma" in metadata:
            try:
                metadata_gamma = float(metadata["gamma"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{metadata_path}: gamma must be numeric") from exc
            if not math.isfinite(metadata_gamma) or metadata_gamma <= 1.0:
                raise ValueError(f"{metadata_path}: gamma must be finite and greater than one")

    if declared_gamma is not None:
        declared_gamma = float(declared_gamma)
        if not math.isfinite(declared_gamma) or declared_gamma <= 1.0:
            raise ValueError("--gamma must be finite and greater than one")
        if metadata_gamma is not None and not math.isclose(
            declared_gamma, metadata_gamma, rel_tol=1.0e-12, abs_tol=0.0
        ):
            raise ValueError("--gamma conflicts with constant/taichiBridge.json")
        gamma = declared_gamma
        source = "command_line+taichiBridge.json" if metadata_gamma is not None else "command_line"
    elif metadata_gamma is not None:
        gamma = metadata_gamma
        source = "taichiBridge.json"
    else:
        raise ValueError(
            "the OpenFOAM rho/U/p files do not declare gamma; pass --gamma "
            "or provide constant/taichiBridge.json provenance"
        )
    return gamma, source


def _cluster_levels(values, tolerance):
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    levels = []
    counts = []
    for value in ordered:
        if not levels or abs(value - levels[-1]) > tolerance:
            levels.append(float(value))
            counts.append(1)
        else:
            count = counts[-1] + 1
            levels[-1] += (float(value) - levels[-1]) / count
            counts[-1] = count
    return np.asarray(levels, dtype=np.float64)


def validate_mesh_geometry(case):
    """Require the exact uniform rectilinear domain used during training."""
    nx, ny = len(case.x), len(case.y)
    if min(nx, ny) < 4:
        raise ValueError("each grid dimension must have at least four cells")
    points = np.asarray(case.mesh.points, dtype=np.float64)
    scale = max(float(CASE_CONFIG["lx"]), float(CASE_CONFIG["ly"]), 1.0)
    tolerance = 1.0e-10 * scale
    observed_x = _cluster_levels(points[:, 0], tolerance)
    observed_y = _cluster_levels(points[:, 1], tolerance)
    observed_z = _cluster_levels(points[:, 2], tolerance)
    expected_x = np.linspace(0.0, float(CASE_CONFIG["lx"]), nx + 1)
    expected_y = np.linspace(0.0, float(CASE_CONFIG["ly"]), ny + 1)
    if observed_x.shape != expected_x.shape or not np.allclose(
        observed_x, expected_x, rtol=0.0, atol=tolerance
    ):
        raise ValueError("OpenFOAM mesh must be uniform and span the complete x domain [0, 3]")
    if observed_y.shape != expected_y.shape or not np.allclose(
        observed_y, expected_y, rtol=0.0, atol=tolerance
    ):
        raise ValueError("OpenFOAM mesh must be uniform and span the complete y domain [0, 1]")
    if observed_z.size != 2:
        raise ValueError("OpenFOAM mesh must have exactly one cell layer in z")


def validate_initial_case(case):
    if float(case.time_name) != 0.0:
        raise ValueError("this trained initial-value PINN requires the supported t=0 input case")
    validate_mesh_geometry(case)
    validate_openfoam_solver_input(case, "kh")
    x, y = np.meshgrid(case.x, case.y, indexing="ij")
    expected = initial_primitive_numpy(x, y)
    actual = {"density": case.density, "pressure": case.pressure,
              "velocity_x": case.velocity[..., 0], "velocity_y": case.velocity[..., 1]}
    errors = {}
    for name, field in actual.items():
        errors[name] = float(np.max(np.abs(field - expected[name])))
        if not np.allclose(field, expected[name], rtol=1e-10, atol=1e-12):
            raise ValueError(f"input {name} does not match the trained KH initial condition")
    if np.max(np.abs(case.velocity[..., 2])) > 1e-12:
        raise ValueError("the trained model is two-dimensional")
    return errors


def _trained_time_from_metadata(metadata):
    value = metadata.get("trained_time_max")
    if value is None:
        try:
            value = metadata["validity_scope"]["t"][1]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("checkpoint inspection omitted its trained time range") from exc
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("checkpoint trained_time_max must be finite and positive")
    return value


def resolve_pinn_implementation(model, requested="auto", python_executable=None):
    """Inspect a checkpoint and select only a known, schema-matched PINN CLI."""
    if requested != "auto" and requested not in PINN_IMPLEMENTATIONS:
        raise ValueError(f"unsupported PINN implementation selector: {requested}")
    executable = sys.executable if python_executable is None else str(python_executable)
    root = Path(__file__).resolve().parent
    candidates = PINN_IMPLEMENTATIONS if requested == "auto" else {
        requested: PINN_IMPLEMENTATIONS[requested]
    }
    failures = []
    matches = []
    for name, expected in candidates.items():
        script = root / expected["script"]
        if not script.is_file():
            failures.append(f"{name}: inference script is missing")
            continue
        result = subprocess.run(
            [executable, str(script), "inspect", "--checkpoint", str(Path(model).resolve())],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
            timeout=60,
        )
        if result.returncode != 0:
            detail = result.stderr.strip().splitlines()
            failures.append(f"{name}: {detail[-1] if detail else 'inspection failed'}")
            continue
        try:
            metadata = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            failures.append(f"{name}: inspection did not return one JSON object ({exc})")
            continue
        if not isinstance(metadata, dict):
            failures.append(f"{name}: inspection result is not a JSON object")
            continue
        if metadata.get("method") != expected["method"]:
            failures.append(f"{name}: checkpoint method does not match the selected CLI")
            continue
        try:
            schema_version = int(metadata.get("schema_version", -1))
            trained_time_max = _trained_time_from_metadata(metadata)
        except (TypeError, ValueError) as exc:
            failures.append(f"{name}: {exc}")
            continue
        if schema_version != expected["schema_version"]:
            failures.append(f"{name}: checkpoint schema does not match the selected CLI")
            continue
        matches.append(
            {
                "name": name,
                "script": script,
                "method": expected["method"],
                "schema_version": schema_version,
                "trained_time_max": trained_time_max,
                "metadata": metadata,
            }
        )
    if len(matches) != 1:
        detail = "; ".join(failures) if failures else "ambiguous checkpoint inspection"
        raise ValueError(f"checkpoint is not supported by the requested PINN interface: {detail}")
    return matches[0]


def build_prediction_command(implementation, model, grid, simulation_time, prediction, device):
    return [
        sys.executable,
        str(implementation["script"]),
        "predict",
        "--checkpoint",
        str(model),
        "--coordinates-npz",
        str(grid),
        "--time",
        repr(simulation_time),
        "--output",
        str(prediction),
        "--device",
        device,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-case", "--case", type=Path, required=True)
    parser.add_argument("-model", "--model", type=Path, required=True)
    parser.add_argument("-time", "--time", type=float, required=True)
    parser.add_argument("-output", "--output", type=Path, required=True)
    parser.add_argument(
        "-gamma",
        "--gamma",
        type=float,
        help="ratio of specific heats; required when taichiBridge.json has no gamma",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--pinn-method",
        choices=("auto", *PINN_IMPLEMENTATIONS),
        default="auto",
        help="checkpoint implementation; auto validates metadata against known schemas",
    )
    parser.add_argument("--native-validation", action="store_true")
    args = parser.parse_args()
    source, model, output = args.case.resolve(), args.model.resolve(), args.output.resolve()
    if not math.isfinite(args.time) or args.time <= 0:
        parser.error("time must be positive and finite")
    if not model.is_file():
        parser.error("model must be an existing immutable checkpoint")
    if output.exists() or output == source or source in output.parents or output in source.parents:
        parser.error("output must be a new directory outside the input case")
    gamma, gamma_source = resolve_case_gamma(source, args.gamma)
    case = read_openfoam_case(source, time_name="0", gamma=gamma)
    initial_errors = validate_initial_case(case)
    input_paths = [source / "0" / name for name in ("rho", "U", "p")]
    input_paths += sorted(path for path in (source / "constant" / "polyMesh").iterdir() if path.is_file())
    bridge_metadata = source / "constant" / "taichiBridge.json"
    if bridge_metadata.is_file():
        input_paths.append(bridge_metadata)
    input_hashes = {str(path.relative_to(source)): digest(path) for path in input_paths}
    model_hash = digest(model)
    implementation = resolve_pinn_implementation(model, args.pinn_method)
    if args.time > implementation["trained_time_max"]:
        parser.error(
            f"time {args.time} exceeds checkpoint trained range "
            f"[0, {implementation['trained_time_max']}]"
        )
    output.mkdir(parents=True)
    grid = output / "requested_grid.npz"
    prediction = output / "pinn_prediction.npz"
    np.savez(grid, x=case.x, y=case.y)
    command = build_prediction_command(
        implementation, model, grid, args.time, prediction, args.device
    )
    summary = {"status": "running", "interface": "OpenFOAM case to external trained PINN inference",
               "case_id": CASE_CONFIG["case_id"], "input_case": str(source),
               "model": str(model), "model_sha256": model_hash,
               "time": args.time, "device": args.device, "gamma": gamma,
               "gamma_source": gamma_source, "command": command,
               "inference_implementation": implementation["name"],
               "inference_script": str(implementation["script"]),
               "inference_method": implementation["method"],
               "checkpoint_schema_version": implementation["schema_version"],
               "trained_time_max": implementation["trained_time_max"],
               "initial_condition_max_abs_errors": initial_errors,
               "input_sha256": input_hashes}
    try:
        with (output / "inference.log").open("x") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        with np.load(prediction, allow_pickle=False) as data:
            if str(data["case_id"].item()) != CASE_CONFIG["case_id"]:
                raise ValueError("prediction identifies a different initial-value problem")
            if float(data["simulation_time"]) != args.time:
                raise ValueError("prediction time differs from the requested time")
            if args.time > float(data["trained_time_max"]):
                raise ValueError("prediction exceeds the model's trained time range")
            if not math.isclose(
                float(data["trained_time_max"]),
                implementation["trained_time_max"],
                rel_tol=0.0,
                abs_tol=1.0e-15,
            ):
                raise ValueError("prediction trained time range differs from checkpoint metadata")
            if implementation["name"] == "causal-v2":
                required = {"method", "schema_version", "completed_stage_index"}
                missing = required.difference(data.files)
                if missing:
                    raise ValueError(
                        "causal-v2 prediction omitted provenance: " + ", ".join(sorted(missing))
                    )
                if str(data["method"].item()) != implementation["method"]:
                    raise ValueError("prediction method differs from checkpoint metadata")
                if int(data["schema_version"].item()) != implementation["schema_version"]:
                    raise ValueError("prediction schema differs from checkpoint metadata")
                summary["completed_stage_index"] = int(data["completed_stage_index"].item())
            if str(data["model_sha256"].item()) != model_hash:
                raise ValueError("prediction used a different model checkpoint")
            np.testing.assert_array_equal(data["x"], case.x)
            np.testing.assert_array_equal(data["y"], case.y)
        target_case = output / "openfoam"
        manifest = export_taichi_npz(prediction, target_case,
                                    case_kind="kelvin_helmholtz", gamma=case.gamma,
                                    time_value=args.time)
        predicted_case = read_openfoam_case(target_case, gamma=case.gamma)
        with np.load(prediction, allow_pickle=False) as data:
            for name, actual in (("density", predicted_case.density),
                                 ("pressure", predicted_case.pressure),
                                 ("velocity_x", predicted_case.velocity[..., 0]),
                                 ("velocity_y", predicted_case.velocity[..., 1])):
                np.testing.assert_array_equal(data[name], actual)
        summary["field_roundtrip_max_abs_error"] = 0.0
        if args.native_validation:
            environment = os.environ.copy()
            if Path("/usr/share/openfoam/etc").is_dir():
                environment.setdefault("WM_PROJECT_DIR", "/usr/share/openfoam")
                environment.setdefault("FOAM_ETC", "/usr/share/openfoam/etc")
            for name, extra, marker in (("checkMesh", ["-allTopology", "-allGeometry"], "Mesh OK."),
                                         ("foamToVTK", ["-latestTime"], "End:")):
                executable = shutil.which(name)
                if executable is None:
                    raise RuntimeError(f"required OpenFOAM command not found: {name}")
                log_path = output / (name + ".log")
                with log_path.open("x") as log:
                    subprocess.run([executable, "-case", str(target_case), *extra],
                                   stdout=log, stderr=subprocess.STDOUT,
                                   env=environment, check=True)
                text = log_path.read_text()
                if marker not in text or "FOAM FATAL" in text:
                    raise RuntimeError(f"native {name} validation was incomplete")
                summary[name] = "ok"
        if input_hashes != {str(path.relative_to(source)): digest(path) for path in input_paths}:
            raise RuntimeError("input case changed during inference")
        if digest(model) != model_hash:
            raise RuntimeError("model checkpoint changed during inference")
        summary.update(status="ok", output_case=str(target_case),
                       output_time=manifest["time"], input_unchanged=True)
    except Exception as exc:
        summary.update(status="error", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        temporary = output / "pinnFoam_summary.json.tmp"
        temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        temporary.replace(output / "pinnFoam_summary.json")
        print(json.dumps(summary, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
