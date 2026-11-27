#!/usr/bin/env python3
"""Exercise a real immutable PINN checkpoint through the OpenFOAM interface."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from openfoam_bridge import export_taichi_npz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    model = args.checkpoint.resolve()
    model_sha = hashlib.sha256(model.read_bytes()).hexdigest()
    source = root / "results/smooth-kh-references-v1/300x100/smooth_kh_initial.npz"
    initial_case = output / "initial_case"
    export_taichi_npz(source, initial_case, case_kind="kelvin_helmholtz", time_value=0.0)
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    command = [sys.executable, str(root / "pinnFoam"), "-case", str(initial_case),
               "-model", str(model), "-time", "0.5", "-output", str(output / "inference"),
               "--device", "cpu", "--native-validation"]
    with (output / "acceptance.log").open("x") as log:
        subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=300)
    result = json.loads((output / "inference/pinnFoam_summary.json").read_text())
    if result["status"] != "ok" or result["model_sha256"] != model_sha:
        raise RuntimeError("OpenFOAM acceptance did not verify the requested model")
    inference_script = Path(result["inference_script"]).resolve()
    if inference_script not in {root / "pinn_kh.py", root / "pinn_kh_causal.py"}:
        raise RuntimeError("OpenFOAM acceptance selected an unknown inference implementation")
    rejection = [sys.executable, str(inference_script), "predict",
                 "--checkpoint", str(model), "--time", "0.6", "--nx", "12", "--ny", "4",
                 "--output", str(output / "forbidden_extrapolation.npz"), "--device", "cpu"]
    with (output / "domain_rejection.log").open("x") as log:
        attempt = subprocess.run(rejection, env=environment, stdout=log,
                                 stderr=subprocess.STDOUT, timeout=60)
    rejection_text = (output / "domain_rejection.log").read_text()
    if attempt.returncode == 0 or "training interval" not in rejection_text:
        raise RuntimeError("out-of-time-domain inference was not rejected correctly")
    if (output / "forbidden_extrapolation.npz").exists():
        raise RuntimeError("invalid extrapolation unexpectedly produced a field")
    result["out_of_time_domain_rejected"] = True
    result["domain_rejection_inference_script"] = str(inference_script)
    result["checkpoint_step"] = int(model.stem.split("-")[-1])
    (output / "acceptance_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
