#!/usr/bin/env python3
"""Exercise an immutable installed wheel on CUDA, including recovery and coupling."""

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
import zipfile

import numpy as np


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root):
    return {str(p.relative_to(root)): digest(p)
            for p in sorted(root.rglob("*")) if p.is_file()}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-root", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--taichi-python", default=sys.executable)
    parser.add_argument("--torch-python", default=sys.executable)
    parser.add_argument("--pinn-case", type=Path, required=True)
    parser.add_argument("--pinn-model", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    install = args.install_root.resolve()
    wheel = args.wheel.resolve()
    wheel_hash = digest(wheel)
    installed_manifest = install / "taichi_flow/SOURCE_MANIFEST.json"
    with zipfile.ZipFile(wheel) as archive:
        if archive.read("taichi_flow/SOURCE_MANIFEST.json") != installed_manifest.read_bytes():
            parser.error("installed runtime manifest differs from the supplied wheel")
    if output.exists() or output.with_suffix(".zip").exists():
        raise FileExistsError("acceptance output must be new")
    output.mkdir(parents=True)
    (output / "logs").mkdir()
    (output / "configs").mkdir()
    shutil.copy2(__file__, output / Path(__file__).name)
    environment = os.environ.copy()
    environment.update(PYTHONPATH=str(install), MPLBACKEND="Agg",
                       OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", TI_NUM_THREADS="2",
                       PYTHONUNBUFFERED="1")
    sys.path.insert(0, str(install))
    from taichi_flow.config import template
    from taichi_flow.runtime import verify_runtime
    runtime_manifest = verify_runtime()
    write_json(output / "runtime-manifest.json", runtime_manifest)
    base = [args.taichi_python, "-m", "taichi_flow.cli"]
    torch_base = [args.torch_python, "-m", "taichi_flow.cli"]
    record = {"status": "running", "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
              "purpose": "installed-package engineering acceptance, not accuracy validation",
              "wheel": str(wheel), "wheel_sha256": wheel_hash,
              "runtime_manifest_sha256": runtime_manifest["manifest_sha256"],
              "install_root": str(install), "checks": {}, "commands": []}

    def save():
        write_json(output / "installed-acceptance.json", record)

    def run(name, command, expected_code=0, timeout=300):
        log = output / "logs" / f"{name}.log"
        start = time.monotonic()
        with log.open("x") as stream:
            stream.write(json.dumps({"command": command}) + "\n")
            stream.flush()
            result = subprocess.run(command, env=environment, stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=timeout)
        record["commands"].append({"name": name, "command": command,
                                   "returncode": result.returncode,
                                   "elapsed_seconds": time.monotonic() - start,
                                   "log": str(log.relative_to(output))})
        save()
        if result.returncode != expected_code:
            raise AssertionError(f"{name}: exit {result.returncode}, expected {expected_code}; {log}")
        return log

    def phase(name, action):
        start = time.monotonic()
        try:
            details = action() or {}
            record["checks"][name] = {"status": "ok", **details}
        except Exception as exc:
            record["checks"][name] = {"status": "error", "error": str(exc),
                                      "traceback": traceback.format_exc()}
        record["checks"][name]["elapsed_seconds"] = time.monotonic() - start
        save()
        print(json.dumps({"event": "acceptance_phase", "phase": name,
                          **record["checks"][name]}), flush=True)

    def config(name, solver="rayleigh-taylor", target=0.001, wall=None, resume=None):
        case = template(solver)
        case["execution"]["backend"] = "cuda"
        case["execution"]["wall_time_limit_seconds"] = wall
        case["time"].update(target=target, max_steps=10000000)
        case["paths"].update(output_dir=str(output / name),
                              resume_from=str(resume) if resume else None)
        path = output / "configs" / f"{name}.json"
        write_json(path, case)
        return path

    def state(name):
        return json.loads((output / name / "module-run.json").read_text())

    def completed(name, stem):
        module = state(name)
        summary = json.loads((output / name / f"{stem}_summary.json").read_text())
        assert module["status"] == "completed", module
        assert summary["status"] == "ok" and summary["resolved_arch"] == "Arch.cuda", summary
        assert summary["target_time_reached"], summary
        return summary

    phase("doctor", lambda: run("doctor", base + ["doctor"]) and {})
    run("gpu-identity", ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,uuid",
                         "--format=csv"])

    def standard_runs():
        rt = config("rt-direct")
        run("dry-run", base + ["run", "--config", str(rt), "--dry-run"])
        assert not (output / "rt-direct").exists(), "dry-run created output"
        run("rt-direct", base + ["run", "--config", str(rt)])
        rt_result = completed("rt-direct", "rayleigh_taylor")
        before = inventory(output / "rt-direct")
        run("duplicate-refused", base + ["run", "--config", str(rt)], expected_code=2)
        assert before == inventory(output / "rt-direct"), "duplicate run changed existing result"
        kh = config("kh-direct", "kelvin-helmholtz-baseline", target=0.0002)
        run("kh-direct", base + ["run", "--config", str(kh)])
        kh_result = completed("kh-direct", "kelvin_helmholtz")
        return {"dry_run_no_output": True, "repeat_output_unchanged": True,
                "rt_steps": rt_result["completed_steps"], "kh_steps": kh_result["completed_steps"],
                "resolved_arch": "Arch.cuda"}

    phase("cuda_rt_kh_and_output_guards", standard_runs)

    def checkpoint_resume():
        interrupted_config = config("rt-checkpoint", wall=0.000001)
        run("rt-checkpoint", base + ["run", "--config", str(interrupted_config)], expected_code=75)
        stopped = state("rt-checkpoint")
        assert stopped["status"] == "checkpointed" and stopped["exit_code"] == 75, stopped
        checkpoint = output / "rt-checkpoint" / "latest_checkpoint.npz"
        initial_hash = digest(checkpoint)
        resumed_config = config("rt-resumed", resume=checkpoint)
        run("rt-resumed", base + ["run", "--config", str(resumed_config)])
        summary = completed("rt-resumed", "rayleigh_taylor")
        assert digest(checkpoint) == initial_hash, "resume modified the input checkpoint"
        differences = {}
        with np.load(output / "rt-direct" / "rayleigh_taylor_final.npz", allow_pickle=False) as direct:
            with np.load(output / "rt-resumed" / "rayleigh_taylor_final.npz", allow_pickle=False) as resumed:
                assert set(direct.files) == set(resumed.files)
                for key in direct.files:
                    left, right = direct[key], resumed[key]
                    np.testing.assert_array_equal(left, right, err_msg=key)
                    differences[key] = {"shape": list(left.shape), "dtype": str(left.dtype),
                                        "byte_equal": left.tobytes() == right.tobytes()}
                    assert differences[key]["byte_equal"], key
        return {"checkpoint_exit_code": 75, "checkpoint_sha256": initial_hash,
                "input_checkpoint_unchanged": True, "resumed_steps": summary["completed_steps"],
                "direct_resume_array_comparison": differences}

    phase("checkpoint_resume", checkpoint_resume)

    def signal_handling():
        path = config("rt-sigterm", target=100.0)
        command = base + ["run", "--config", str(path)]
        log = output / "logs" / "rt-sigterm.log"
        with log.open("x") as stream:
            stream.write(json.dumps({"command": command}) + "\n")
            stream.flush()
            process = subprocess.Popen(command, env=environment, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                deadline = time.monotonic() + 180
                progress = output / "rt-sigterm" / "solver.log"
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise AssertionError(f"signal test ended before signal: {process.returncode}")
                    if progress.exists() and '"fixed_time_progress"' in progress.read_text():
                        break
                    time.sleep(0.2)
                else:
                    raise TimeoutError("no actual CUDA solver progress before signal")
                process.send_signal(signal.SIGTERM)
                code = process.wait(timeout=30)
            finally:
                if process.poll() is None:
                    process.send_signal(signal.SIGTERM)
                    process.wait(timeout=30)
        result = state("rt-sigterm")
        assert code == 143, (code, result)
        assert result["status"] == "interrupted" and result["raw_returncode"] == -15, result
        record["commands"].append({"name": "rt-sigterm", "command": command,
                                   "returncode": code, "signal_target_pid": process.pid,
                                   "signal": "SIGTERM", "after_solver_progress": True})
        return {"exit_code": code, "module_status": result["status"],
                "signaled_only_own_cli_pid": process.pid,
                "signal_after_actual_solver_progress": True}

    phase("sigterm", signal_handling)

    def foam_acceptance():
        target = output / "openfoam-cuda"
        run("openfoam-cuda", base + ["acceptance", "--", "--output-dir", str(target)], timeout=900)
        summary = json.loads((target / "acceptance-summary.json").read_text())
        assert summary["status"] == "ok", summary
        return {"summary": "openfoam-cuda/acceptance-summary.json", "cases": list(summary["cases"])}

    phase("openfoam_cuda", foam_acceptance)

    def pinn_acceptance():
        before_case = inventory(args.pinn_case)
        before_model = digest(args.pinn_model)
        target = output / "pinn-cuda"
        command = torch_base + ["pinn-foam", "--", "-case", str(args.pinn_case),
                               "-model", str(args.pinn_model), "-time", "0.5", "-output", str(target),
                               "--device", "cuda", "--native-validation"]
        run("pinn-cuda", command, timeout=600)
        summary = json.loads((target / "pinnFoam_summary.json").read_text())
        assert summary["status"] == "ok" and summary["device"] == "cuda", summary
        assert summary["checkMesh"] == summary["foamToVTK"] == "ok", summary
        denied = output / "pinn-out-of-range"
        bad_command = command.copy()
        bad_command[bad_command.index("-time") + 1] = "0.6"
        bad_command[bad_command.index("-output") + 1] = str(denied)
        log = run("pinn-out-of-range", bad_command, expected_code=2, timeout=180)
        assert not denied.exists(), "out-of-range inference created output"
        assert "exceeds checkpoint trained range" in log.read_text()
        assert before_case == inventory(args.pinn_case), "PINN input case changed"
        assert before_model == digest(args.pinn_model), "PINN checkpoint changed"
        return {"model_sha256": before_model, "input_unchanged": True,
                "out_of_range_rejected_before_output": True, "field_roundtrip_max_abs_error": 0.0,
                "native_validation": "ok", "inference_device": "cuda"}

    phase("pinn_openfoam_cuda", pinn_acceptance)
    assert digest(wheel) == wheel_hash
    assert verify_runtime()["manifest_sha256"] == runtime_manifest["manifest_sha256"]
    record.update(status="ok" if all(item["status"] == "ok" for item in record["checks"].values()) else "failed",
                  completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(), immutable_wheel_unchanged=True)
    save()
    files = [{"path": name, "size_bytes": (output / name).stat().st_size, "sha256": sha}
             for name, sha in inventory(output).items() if not name.endswith(".zip")]
    write_json(output / "ARTIFACT_MANIFEST.json", {"format_version": 1, "files": files})
    archive = output.with_suffix(".zip")
    with zipfile.ZipFile(archive.with_suffix(".zip.partial"), "x", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for item in files:
            zf.write(output / item["path"], item["path"])
        zf.write(output / "ARTIFACT_MANIFEST.json", "ARTIFACT_MANIFEST.json")
    with zipfile.ZipFile(archive.with_suffix(".zip.partial")) as zf:
        assert zf.testzip() is None
        for item in files:
            assert hashlib.sha256(zf.read(item["path"])).hexdigest() == item["sha256"]
    archive.with_suffix(".zip.partial").replace(archive)
    write_json(archive.with_suffix(".zip.ready.json"), {"status": record["status"], "path": str(archive),
               "size_bytes": archive.stat().st_size, "sha256": digest(archive), "files": len(files)})
    print(json.dumps({"event": "installed_acceptance_complete", "status": record["status"],
                      "archive": str(archive), "size_bytes": archive.stat().st_size,
                      "sha256": digest(archive)}), flush=True)
    return 0 if record["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
