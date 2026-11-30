#!/usr/bin/env python3
"""Validate completed causal runs on CPU without interrupting GPU training."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from pinn_kh import atomic_write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append")
    parser.add_argument("--status-name", default="causal-final-validation-queue.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    runtime = root.parent / "src" / "taichi_flow" / "_runtime"
    result_root = root / "results"
    pending = set(args.run or ("20261014-pinn-kh-causal-v2", "20261014-pinn-kh-causal-large-v2"))
    if any(Path(name).name != name for name in (*pending, args.status_name)):
        parser.error("run names and status name must be plain file names")
    outcomes = {}
    deadline = time.monotonic() + 2400
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    status_path = result_root / args.status_name
    while pending and time.monotonic() < deadline:
        for name in sorted(pending):
            summary_path = result_root / name / "training_summary.json"
            if not summary_path.is_file():
                continue
            summary = json.loads(summary_path.read_text())
            output = root / "validation" / (name + "-final")
            record = {"run": name, "training_status": summary["status"],
                      "trained_time_max": summary.get("trained_time_max", 0)}
            try:
                if record["trained_time_max"] < 0.5 or not summary.get("latest_checkpoint"):
                    record["status"] = "incomplete_time_domain"
                else:
                    checkpoint = summary["latest_checkpoint"]["path"]
                    commands = [
                        [sys.executable, str(root / "run_pinn_snapshot_validation.py"),
                         "--checkpoint", checkpoint, "--output-dir", str(output), "--pinn-method", "v2"],
                        [sys.executable, str(runtime / "run_pinn_openfoam_acceptance.py"),
                         "--checkpoint", checkpoint, "--output-dir", str(output / "foam_acceptance")],
                        [sys.executable, str(root / "package_pinn_results.py"),
                         "--input-dir", str(output), "--output",
                         str(result_root / (name + "-final-evidence.zip")), "--include-arrays"],
                    ]
                    with (result_root / (name + "-final-validation.log")).open("x") as log:
                        for command in commands:
                            subprocess.run(command, env=environment, stdout=log,
                                           stderr=subprocess.STDOUT, check=True, timeout=600)
                    record["status"] = "validated"
                    record["evidence_ready"] = str(result_root / (name + "-final-evidence.zip.ready.json"))
            except Exception as exc:
                record.update(status="error", error_type=type(exc).__name__, error=str(exc))
            outcomes[name] = record
            pending.remove(name)
            atomic_write_json(status_path, {"outcomes": outcomes, "pending": sorted(pending)})
        if pending:
            time.sleep(20)
    atomic_write_json(status_path, {"outcomes": outcomes, "pending": sorted(pending),
                                   "status": "complete" if not pending else "time_limit"})
    return int(bool(pending) or any(v["status"] != "validated" for v in outcomes.values()))


if __name__ == "__main__":
    raise SystemExit(main())
