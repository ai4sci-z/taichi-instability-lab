#!/usr/bin/env python3
"""Run two bounded, held-out CFD references independently of PINN training."""
import json
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    outputs = root / "results" / "smooth-kh-references-v1"
    outputs.mkdir(parents=True, exist_ok=True)
    outcomes = []
    for nx, ny in ((300, 100), (600, 200)):
        output = outputs / f"{nx}x{ny}"
        command = [sys.executable, "-u",
                   str(root / "run_smooth_kh_reference.py"),
                   "--nx", str(nx), "--ny", str(ny), "--target-time", "0.5",
                   "--arch", args.arch, "--cfl", "0.3", "--max-steps", "20000",
                   "--wall-seconds", "600", "--progress-every", "500",
                   "--output-dir", str(output)]
        with (outputs / f"{nx}x{ny}.log").open("x") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        outcomes.append({"grid": [nx, ny], "returncode": result.returncode,
                         "command": command})
        temporary = outputs / "queue_summary.json.tmp"
        temporary.write_text(json.dumps(outcomes, indent=2) + "\n")
        temporary.replace(outputs / "queue_summary.json")
    return int(any(row["returncode"] != 0 for row in outcomes))


if __name__ == "__main__":
    raise SystemExit(main())
