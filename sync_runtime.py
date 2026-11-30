#!/usr/bin/env python3
"""Copy the controlled runtime subset and lock every file by SHA-256."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil


FILES = (
    "Allrun", "requirements.txt", "run_fixed_time.py", "openfoam_bridge.py",
    "run_openfoam_case.py", "verify_openfoam_execution.py", "taichi_foam.py",
    "taichiFoam", "pinn_foam.py", "pinnFoam", "pinn_kh.py", "pinn_kh_case.py",
    "pinn_kh_causal.py", "pack_field_state.py", "package_fixed_time_result.py",
    "run_openfoam_gpu_acceptance.py", "run_pinn_openfoam_acceptance.py",
    "run_entropy_wave_validation.py",
    "runnable/rayleigh_taylor.py", "runnable/kelvin_helmholtz_baseline.py",
    "runnable/kelvin_helmholtz_enhanced.py", "runnable/checkpointing.py",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, help="copy files from an external runner before hashing")
    args = parser.parse_args()
    destination = Path(__file__).resolve().parent / "src" / "taichi_flow" / "_runtime"
    source = args.runner.expanduser().resolve() if args.runner else destination
    for name in FILES:
        if not (source / name).is_file():
            parser.error(f"required runtime source is missing: {source / name}")
    if source != destination:
        for name in FILES:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, target)
    rows = [
        {"path": name, "size_bytes": (destination / name).stat().st_size,
         "sha256": digest(destination / name)} for name in sorted(FILES)
    ]
    body = {"format_version": 1, "runtime_name": "taichi-flow-controlled-snapshot", "files": rows}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("ascii")
    body["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
    manifest = destination.parent / "SOURCE_MANIFEST.json"
    manifest.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "synced", "files": len(rows), "manifest": str(manifest)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
