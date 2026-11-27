#!/usr/bin/env python3
"""Publish immutable fixed-time evidence and lossless field-array transfer data."""

import argparse
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from pack_field_state import file_sha256, pack
from run_fixed_time import SOLVERS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((root / "fixed_time_manifest.json").read_text())
    if manifest.get("status") != "ok" or manifest.get("solver_exit_code") != 0:
        raise ValueError("only a completed, successfully postprocessed run can be published")
    config = SOLVERS[manifest["solver"]]
    summary = json.loads((root / config["summary"]).read_text())
    if summary.get("status") != "ok" or summary.get("target_time_reached") is not True:
        raise ValueError("solver did not reach its target")
    actual_time = float(summary[config["time_key"]])
    if not math.isclose(actual_time, float(manifest["target_time"]), rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("incorrect final physical time")
    source = root / config["npz"]
    with np.load(source, allow_pickle=False) as data:
        if data["conserved"].shape != (summary["nx"], summary["ny"], 4):
            raise ValueError("grid shape differs from summary")
        density_min = float(np.min(data["density"]))
        pressure_min = float(np.min(data["pressure"]))
        if density_min <= 0 or pressure_min <= 0:
            raise ValueError("non-positive final density or pressure")
    output.mkdir(parents=True)
    field_bundle = pack(source, output / "final-fields.zip", float(summary["gamma"]))
    included = sorted(set(
        [p for p in root.glob("*.json") if p.is_file()] +
        [p for p in root.glob("*.png") if p.is_file()] +
        [root / "solver.log", root / "gpu_telemetry.csv"] +
        [p for p in (root / "source_snapshots").rglob("*") if p.is_file()]
    ))
    payloads = {str(p.relative_to(root)): p.read_bytes() for p in included if p.is_file()}
    health = {"status": "ok", "source_npz": str(source), "source_sha256": file_sha256(source),
              "nx": summary["nx"], "ny": summary["ny"], "physical_time": actual_time,
              "completed_steps": summary["completed_steps"], "precision": summary["precision"],
              "density_min": density_min, "pressure_min": pressure_min,
              "fields": field_bundle}
    payloads["publication-validation.json"] = (json.dumps(health, indent=2) + "\n").encode()
    for name in ("pack_field_state.py", "package_fixed_time_result.py"):
        payloads["restore_tools/" + name] = (Path(__file__).parent / name).read_bytes()
    import hashlib
    entries = [{"path": name, "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
               for name, data in sorted(payloads.items())]
    payloads["ARTIFACT_MANIFEST.json"] = (json.dumps({"files": entries}, indent=2) + "\n").encode()
    evidence_path = output / "run-evidence.zip"
    with zipfile.ZipFile(evidence_path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(payloads.items()):
            archive.writestr(name, data)
    with zipfile.ZipFile(evidence_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("evidence archive CRC failure")
        for entry in entries:
            if hashlib.sha256(archive.read(entry["path"])).hexdigest() != entry["sha256"]:
                raise ValueError("evidence manifest failure")
    # Detect any log, metadata or snapshot update before announcing immutable files.
    for path in included:
        if path.is_file() and path.read_bytes() != payloads[str(path.relative_to(root))]:
            raise RuntimeError(f"run is still changing: {path}")
    ready = {"status": "verified", "run_dir": str(root), "validation": health,
             "files": [{"remote": str(path), "local": path.name,
                        "size_bytes": path.stat().st_size, "sha256": file_sha256(path)}
                       for path in (evidence_path, output / "final-fields.zip")]}
    (output / "ready.json").write_text(json.dumps(ready, indent=2) + "\n")
    print(json.dumps(ready), flush=True)


if __name__ == "__main__":
    main()
