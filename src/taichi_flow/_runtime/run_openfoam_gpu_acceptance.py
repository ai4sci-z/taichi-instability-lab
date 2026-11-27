#!/usr/bin/env python3
"""Build a self-contained, small RT/KH CUDA/OpenFOAM acceptance artifact."""

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from openfoam_bridge import export_taichi_npz
from verify_openfoam_execution import verify_run


ROOT = Path(__file__).resolve().parent


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root):
    return {str(p.relative_to(root)): sha256(p)
            for p in sorted(root.rglob("*")) if p.is_file()}


def run(command, log, environment):
    with log.open("x") as stream:
        stream.write(json.dumps({"command": command}) + "\n")
        stream.flush()
        result = subprocess.run(command, cwd=ROOT, env=environment,
                                stdout=stream, stderr=subprocess.STDOUT, timeout=240)
    if result.returncode:
        raise RuntimeError(f"exit {result.returncode}: {log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    archive_path = output.with_suffix(".zip")
    if output.exists() or archive_path.exists():
        raise FileExistsError("acceptance output and archive must be new")
    output.mkdir(parents=True)
    environment = os.environ.copy()
    environment.update(MPLBACKEND="Agg", OMP_NUM_THREADS="2", TI_NUM_THREADS="2")
    sources = ["Allrun", "taichiFoam", "taichi_foam.py", "run_openfoam_case.py",
               "openfoam_bridge.py", "verify_openfoam_execution.py",
               "run_openfoam_gpu_acceptance.py", "requirements.txt",
               "runnable/rayleigh_taylor.py", "runnable/kelvin_helmholtz_baseline.py",
               "runnable/checkpointing.py"]
    for name in sources:
        destination = output / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    source_before = {name: sha256(ROOT / name) for name in sources}
    run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,uuid",
         "--format=csv"], output / "gpu.log", environment)
    run([sys.executable, "-c", "import importlib.metadata as m, sys; print(sys.version); "
         "print('\\n'.join(sorted(d.metadata['Name'] + '==' + d.version for d in m.distributions())))"],
        output / "environment.txt", environment)
    result = {"status": "running", "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
              "purpose": "small GPU integration acceptance; not a spatial accuracy experiment",
              "source_sha256": source_before, "cases": {}}
    for name, module, nx, ny, gamma, time_key in (
        ("rt", "rayleigh_taylor", 32, 96, 1.4, "simulation_time"),
        ("kh", "kelvin_helmholtz_baseline", 96, 32, 5.0 / 3.0, "simulated_time"),
    ):
        seed = output / "seed" / name
        input_case = output / "inputs" / name
        run_dir = output / "outputs" / name
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        run([sys.executable, str(ROOT / "runnable" / f"{module}.py"),
             "--arch", "cpu", "--precision", "f64", "--nx", str(nx), "--ny", str(ny),
             "--steps", "2", "--max-dt", "0.0001", "--output-dir", str(seed)],
            output / f"{name}-seed.log", environment)
        stem = "rayleigh_taylor" if name == "rt" else "kelvin_helmholtz"
        summary = json.loads((seed / f"{stem}_summary.json").read_text())
        if summary["status"] != "ok" or summary["completed_steps"] != 2:
            raise AssertionError("seed solver did not complete")
        input_time = float(summary[time_key])
        if input_time <= 0:
            raise AssertionError("acceptance must start at a nonzero physical time")
        export_taichi_npz(seed / f"{stem}_final.npz", input_case,
                         case_kind=stem, gamma=gamma, time_value=input_time)
        max_dt = 0.0001
        end_time = input_time + 2 * max_dt
        (input_case / "system" / "controlDict").write_text(f"""FoamFile
{{ format ascii; class dictionary; object controlDict; }}
application taichiFoam;
startFrom latestTime;
startTime 0;
stopAt endTime;
endTime {end_time:.17g};
deltaT {max_dt:.17g};
writeControl timeStep;
writeInterval 1;
writeFormat ascii;
writePrecision 17;
writeCompression off;
timeFormat general;
timePrecision 17;
purgeWrite 0;
runTimeModifiable false;
""")
        (input_case / "system" / "taichiDict").write_text(f"""FoamFile
{{ format ascii; class dictionary; object taichiDict; }}
solver {name};
maxSteps 10;
cfl 0.5;
arch cuda;
precision f64;
checkEvery 1;
outputDir "{run_dir}";
nativeValidation true;
""")
        before = inventory(input_case)
        run([sys.executable, str(ROOT / "taichiFoam"), "-case", str(input_case)],
            output / f"{name}-cuda-entry.log", environment)
        after = inventory(input_case)
        if before != after:
            raise AssertionError(f"{name}: input case was modified")
        coupling = json.loads((run_dir / "coupling_summary.json").read_text())
        if coupling["resolved_arch"] != "Arch.cuda" or coupling["completed_steps"] != 2:
            raise AssertionError("acceptance must actually complete two CUDA steps")
        if not math.isclose(coupling["advanced_time"], 2 * max_dt, rel_tol=1e-12):
            raise AssertionError("incorrect incremental physical time")
        if coupling["input_time"] != input_time or len(coupling["written_time_layers"]) != 3:
            raise AssertionError("incorrect initial or intermediate time layers")
        result["cases"][name] = {
            "input_case": str(input_case.relative_to(output)),
            "run_dir": str(run_dir.relative_to(output)),
            "output_case": str((run_dir / "openfoam").relative_to(output)),
            "npz": str(Path(coupling["outputs"]["npz"]).relative_to(output)),
            "nx": nx, "ny": ny, "verification": verify_run(run_dir),
            "whole_input_case_sha256_before": before,
            "whole_input_case_sha256_after": after,
        }
        print(json.dumps({"event": "case_verified", "case": name,
                          "backend": coupling["resolved_arch"], "advanced_time": coupling["advanced_time"]}), flush=True)
    if source_before != {name: sha256(ROOT / name) for name in sources}:
        raise AssertionError("source changed during acceptance")
    result.update(status="ok", completed_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    (output / "acceptance-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    files = [{"path": name, "sha256": digest, "size_bytes": (output / name).stat().st_size}
             for name, digest in inventory(output).items()]
    (output / "ARTIFACT_MANIFEST.json").write_text(json.dumps({"format_version": 1, "files": files}, indent=2) + "\n")
    partial = archive_path.with_suffix(".zip.partial")
    with zipfile.ZipFile(partial, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                archive.write(path, str(path.relative_to(output)))
    with zipfile.ZipFile(partial) as archive:
        if archive.testzip() is not None:
            raise AssertionError("archive CRC failed")
        for item in files:
            data = archive.read(item["path"])
            if len(data) != item["size_bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise AssertionError("artifact manifest mismatch")
    partial.replace(archive_path)
    digest = sha256(archive_path)
    archive_path.with_suffix(".zip.sha256").write_text(f"{digest}  {archive_path.name}\n")
    print(json.dumps({"status": "verified", "archive": str(archive_path),
                      "size_bytes": archive_path.stat().st_size, "sha256": digest}), flush=True)


if __name__ == "__main__":
    main()
