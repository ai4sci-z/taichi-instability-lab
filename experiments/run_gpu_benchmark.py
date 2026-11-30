#!/usr/bin/env python3
"""Benchmark serial/parallel RT+KH execution and emit transfer-ready artifacts.

The benchmark invokes the shipped solver entry points rather than a synthetic
kernel, so it measures the same numerical path that produces return artifacts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import hashlib
import json
import math
import os
import platform
import shlex
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
RUNTIME = PROJECT / "src" / "taichi_flow" / "_runtime"
PROFILES_PATH = ROOT / "profiles.json"
CASE_ORDER = ("rayleigh_taylor", "kelvin_helmholtz")
CASE_CONFIG = {
    "rayleigh_taylor": {
        "script": RUNTIME / "runnable" / "rayleigh_taylor.py",
        "check_option": "--check-interval",
        "profile_check_key": "check_interval",
        "summary": "rayleigh_taylor_summary.json",
        "npz": "rayleigh_taylor_final.npz",
        "png": "rayleigh_taylor_density.png",
        "rk_stages": 3,
    },
    "kelvin_helmholtz": {
        "script": RUNTIME / "runnable" / "kelvin_helmholtz_baseline.py",
        "check_option": "--check-every",
        "profile_check_key": "check_every",
        "summary": "kelvin_helmholtz_summary.json",
        "npz": "kelvin_helmholtz_final.npz",
        "png": "kelvin_helmholtz_final.png",
        "rk_stages": 4,
    },
}
SOURCE_EXCLUDED_DIRECTORIES = {
    ".git",
    ".venv",
    "__pycache__",
    "benchmark_results",
    "results",
}
SOURCE_SUFFIXES = {".bat", ".json", ".md", ".py", ".sh", ".txt"}
TELEMETRY_FIELDS = (
    "timestamp",
    "index",
    "name",
    "utilization.gpu",
    "utilization.memory",
    "memory.used",
    "power.draw",
    "power.limit",
    "temperature.gpu",
    "clocks.sm",
    "clocks.mem",
)
PRINT_LOCK = threading.Lock()


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def format_command(command: list[str]) -> str:
    if sys.platform == "win32":
        return subprocess.list2cmdline(command)
    return shlex.join(command)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def percentile(values: list[float], percentage: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentage * len(ordered)) - 1)
    return ordered[index]


def numeric_column(rows: list[list[str]], index: int) -> list[float]:
    values: list[float] = []
    for row in rows:
        if len(row) <= index:
            continue
        try:
            values.append(float(row[index].strip()))
        except ValueError:
            continue
    return values


def summarize_telemetry(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"available": False, "samples": 0}
    with path.open("r", encoding="utf-8", errors="replace", newline="") as stream:
        rows = list(csv.reader(stream))
    if rows and tuple(value.strip() for value in rows[0]) == TELEMETRY_FIELDS:
        rows = rows[1:]
    gpu_utilization = numeric_column(rows, 3)
    memory_utilization = numeric_column(rows, 4)
    memory_used = numeric_column(rows, 5)
    power = numeric_column(rows, 6)
    power_limit = numeric_column(rows, 7)
    return {
        "available": bool(rows),
        "samples": len(rows),
        "gpu_utilization_percent_mean": (
            sum(gpu_utilization) / len(gpu_utilization)
            if gpu_utilization
            else None
        ),
        "gpu_utilization_percent_p95": percentile(gpu_utilization, 0.95),
        "gpu_utilization_percent_max": max(gpu_utilization, default=None),
        "memory_utilization_percent_mean": (
            sum(memory_utilization) / len(memory_utilization)
            if memory_utilization
            else None
        ),
        "memory_used_mib_max": max(memory_used, default=None),
        "power_watts_mean": sum(power) / len(power) if power else None,
        "power_watts_max": max(power, default=None),
        "power_limit_watts_mean": (
            sum(power_limit) / len(power_limit) if power_limit else None
        ),
        "power_limit_fraction_mean": (
            (sum(power) / len(power)) / (sum(power_limit) / len(power_limit))
            if power and power_limit and sum(power_limit) > 0.0
            else None
        ),
    }


class NvidiaSmiMonitor:
    def __init__(self, output_path: Path, sample_ms: int) -> None:
        self.output_path = output_path
        self.sample_ms = sample_ms
        self.process: subprocess.Popen[str] | None = None
        self.stream: Any = None

    def start(self) -> None:
        executable = shutil.which("nvidia-smi")
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.output_path.open("w", encoding="utf-8", newline="")
        self.stream.write(",".join(TELEMETRY_FIELDS) + "\n")
        self.stream.flush()
        if executable is None:
            return
        command = [
            executable,
            "--query-gpu=" + ",".join(TELEMETRY_FIELDS),
            "--format=csv,noheader,nounits",
            f"--loop-ms={self.sample_ms}",
        ]
        self.process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=self.stream,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        if self.stream is not None:
            self.stream.close()


def run_logged_command(
    label: str,
    command: list[str],
    log_path: Path,
    child_environment: dict[str, str],
) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with PRINT_LOCK:
        print(f"[{label}] {format_command(command)}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"$ {format_command(command)}\n\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=child_environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            with PRINT_LOCK:
                print(f"[{label}] {line}", end="", flush=True)
            log.write(line)
        return_code = process.wait()
    elapsed = time.perf_counter() - started
    with PRINT_LOCK:
        print(f"[{label}] exit={return_code}, wall={elapsed:.3f}s", flush=True)
    return {
        "label": label,
        "command": command,
        "exit_code": return_code,
        "wall_seconds": elapsed,
        "log": str(log_path),
    }


def create_atomic_zip(
    archive_path: Path,
    base_directory: Path,
    paths: list[Path],
    ready_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = archive_path.with_suffix(archive_path.suffix + ".partial")
    with zipfile.ZipFile(
        partial_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=1,
    ) as archive:
        for path in sorted(paths):
            if not path.is_file():
                continue
            try:
                archive_name = path.relative_to(base_directory).as_posix()
            except ValueError:
                archive_name = f"_metadata/{path.name}"
            archive.write(path, arcname=archive_name)
    partial_path.replace(archive_path)
    digest = sha256(archive_path)
    checksum_path = archive_path.with_suffix(archive_path.suffix + ".sha256")
    checksum_temporary = checksum_path.with_suffix(checksum_path.suffix + ".tmp")
    checksum_temporary.write_text(
        f"{digest}  {archive_path.name}\n", encoding="utf-8"
    )
    checksum_temporary.replace(checksum_path)
    ready_path = archive_path.with_suffix(archive_path.suffix + ".ready")
    ready_payload = {
        "archive": archive_path.name,
        "sha256": digest,
        "size_bytes": archive_path.stat().st_size,
    }
    if ready_metadata is not None:
        ready_payload["metadata"] = ready_metadata
    write_json(ready_path, ready_payload)
    with PRINT_LOCK:
        print(f"TRANSFER_READY {archive_path} sha256={digest}", flush=True)
    result = {
        "archive": str(archive_path),
        "sha256": digest,
        "size_bytes": archive_path.stat().st_size,
        "ready_marker": str(ready_path),
    }
    if ready_metadata is not None:
        result["metadata"] = ready_metadata
    return result


def create_source_snapshot(run_root: Path) -> dict[str, Any]:
    manifest_path = run_root / "source_snapshot_manifest.json"
    files = sorted(
        path
        for path in (*ROOT.rglob("*"), *RUNTIME.rglob("*"))
        if path.is_file()
        and path.suffix.lower() in SOURCE_SUFFIXES
        and not any(
            part in SOURCE_EXCLUDED_DIRECTORIES
            for part in path.relative_to(PROJECT).parts
        )
    )
    manifest = {
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python_version": platform.python_version(),
        "files": {
            path.relative_to(PROJECT).as_posix(): sha256(path) for path in files
        },
    }
    write_json(manifest_path, manifest)
    return create_atomic_zip(
        run_root / "ready" / "00-source-code.zip",
        PROJECT,
        files + [manifest_path],
    )


def build_case_command(
    python_executable: str,
    case_name: str,
    case_profile: dict[str, Any],
    steps: int,
    check_interval: int,
    precision: str,
    block_dim: int | None,
    defer_dt_sync: bool,
    output_dir: Path,
) -> list[str]:
    config = CASE_CONFIG[case_name]
    command = [
        python_executable,
        str(config["script"]),
        "--arch",
        "cuda",
        "--precision",
        precision,
        "--nx",
        str(case_profile["nx"]),
        "--ny",
        str(case_profile["ny"]),
        "--steps",
        str(steps),
        str(config["check_option"]),
        str(check_interval),
        "--output-dir",
        str(output_dir),
    ]
    if block_dim is not None:
        command.extend(("--block-dim", str(block_dim)))
    if defer_dt_sync:
        command.append("--defer-dt-sync")
    return command


def read_case_result(
    case_name: str,
    case_profile: dict[str, Any],
    steps: int,
    output_dir: Path,
    process_result: dict[str, Any],
) -> dict[str, Any]:
    config = CASE_CONFIG[case_name]
    summary_path = output_dir / str(config["summary"])
    errors: list[str] = []
    summary: dict[str, Any] = {}
    if process_result["exit_code"] != 0:
        errors.append(f"process exit code {process_result['exit_code']}")
    if not summary_path.is_file():
        errors.append("summary JSON is missing")
    else:
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"summary JSON is invalid: {exc}")
    if summary.get("status") != "ok":
        errors.append(f"solver status is {summary.get('status')!r}")
    if summary.get("completed_steps") != steps:
        errors.append(
            f"completed_steps={summary.get('completed_steps')!r}, expected {steps}"
        )
    for key in ("npz", "png"):
        path = output_dir / str(config[key])
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"{path.name} is missing or empty")

    cell_steps = int(case_profile["nx"]) * int(case_profile["ny"]) * steps
    solver_seconds = summary.get(
        "elapsed_seconds_before_output",
        summary.get("elapsed_seconds"),
    )
    return {
        **process_result,
        "case": case_name,
        "status": "ok" if not errors else "failed",
        "errors": errors,
        "nx": case_profile["nx"],
        "ny": case_profile["ny"],
        "steps": steps,
        "rk_stages": config["rk_stages"],
        "cell_steps": cell_steps,
        "rk_stage_cell_updates": cell_steps * int(config["rk_stages"]),
        "solver_seconds_before_output": solver_seconds,
        "solver_cell_steps_per_second": (
            cell_steps / float(solver_seconds)
            if isinstance(solver_seconds, (int, float)) and solver_seconds > 0
            else None
        ),
        "summary": str(summary_path),
    }


def package_case(
    run_root: Path,
    trial_dir: Path,
    precision: str,
    mode: str,
    block_label: str,
    case_name: str,
    case_result_path: Path,
    child_environment: dict[str, str],
) -> dict[str, Any]:
    output_dir = trial_dir / "outputs" / case_name
    log_path = trial_dir / "logs" / f"{case_name}.log"
    export_log_path = trial_dir / "logs" / f"{case_name}-openfoam-export.log"
    export_result_path = trial_dir / f"{case_name}_openfoam_export.json"
    case_result = json.loads(case_result_path.read_text(encoding="utf-8"))
    if case_result.get("status") == "ok":
        config = CASE_CONFIG[case_name]
        export_command = [
            sys.executable,
            str(RUNTIME / "openfoam_bridge.py"),
            "export",
            "--npz",
            str(output_dir / str(config["npz"])),
            "--case-dir",
            str(output_dir / "openfoam_case"),
            "--case-kind",
            case_name,
        ]
        export_result = run_logged_command(
            f"openfoam/{precision}/{mode}/{case_name}",
            export_command,
            export_log_path,
            child_environment,
        )
        export_result["status"] = (
            "ok" if export_result["exit_code"] == 0 else "failed"
        )
    else:
        export_result = {
            "status": "skipped",
            "reason": "solver case did not complete successfully",
            "exit_code": None,
        }
    write_json(export_result_path, export_result)
    case_result["openfoam_export"] = export_result
    write_json(case_result_path, case_result)

    files = [path for path in output_dir.rglob("*") if path.is_file()]
    files.extend(
        (log_path, export_log_path, case_result_path, export_result_path)
    )
    artifact = create_atomic_zip(
        run_root
        / "ready"
        / f"{precision}-{mode}-block-{block_label}-{case_name}.zip",
        run_root,
        files,
        ready_metadata={
            "case": case_name,
            "solver_status": case_result.get("status"),
            "openfoam_export_status": export_result["status"],
            "openfoam_export_exit_code": export_result.get("exit_code"),
        },
    )
    artifact["case"] = case_name
    artifact["openfoam_export"] = export_result
    return artifact


def run_trial(
    run_root: Path,
    profile: dict[str, Any],
    precision: str,
    mode: str,
    block_dim: int | None,
    defer_dt_sync: bool,
    steps_override: int | None,
    sample_ms: int,
    child_environment: dict[str, str],
) -> dict[str, Any]:
    block_label = "auto" if block_dim is None else str(block_dim)
    trial_dir = run_root / "trials" / f"{precision}-{mode}-block-{block_label}"
    logs_dir = trial_dir / "logs"
    outputs_dir = trial_dir / "outputs"
    logs_dir.mkdir(parents=True, exist_ok=False)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    commands = {
        case_name: build_case_command(
            sys.executable,
            case_name,
            profile[case_name],
            (
                int(profile[case_name]["steps"])
                if steps_override is None
                else steps_override
            ),
            (
                int(
                    profile[case_name][
                        str(CASE_CONFIG[case_name]["profile_check_key"])
                    ]
                )
                if steps_override is None
                else steps_override
            ),
            precision,
            block_dim,
            defer_dt_sync,
            outputs_dir / case_name,
        )
        for case_name in CASE_ORDER
    }
    monitor = NvidiaSmiMonitor(trial_dir / "gpu_telemetry.csv", sample_ms)
    packaging_futures: list[concurrent.futures.Future[dict[str, Any]]] = []
    case_results: dict[str, dict[str, Any]] = {}
    trial_started = time.perf_counter()
    monitor.start()
    try:
        # One CPU worker overlaps export/compression with GPU work without
        # launching two 40+ MiB OpenFOAM ASCII writers against the same disk.
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as package_pool:
            if mode == "serial":
                for case_name in CASE_ORDER:
                    process_result = run_logged_command(
                        f"{precision}/{mode}/{case_name}",
                        commands[case_name],
                        logs_dir / f"{case_name}.log",
                        child_environment,
                    )
                    case_result = read_case_result(
                        case_name,
                        profile[case_name],
                        (
                            int(profile[case_name]["steps"])
                            if steps_override is None
                            else steps_override
                        ),
                        outputs_dir / case_name,
                        process_result,
                    )
                    case_results[case_name] = case_result
                    result_path = trial_dir / f"{case_name}_result.json"
                    write_json(result_path, case_result)
                    packaging_futures.append(
                        package_pool.submit(
                            package_case,
                            run_root,
                            trial_dir,
                            precision,
                            mode,
                            block_label,
                            case_name,
                            result_path,
                            child_environment,
                        )
                    )
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as run_pool:
                    future_to_case = {
                        run_pool.submit(
                            run_logged_command,
                            f"{precision}/{mode}/{case_name}",
                            commands[case_name],
                            logs_dir / f"{case_name}.log",
                            child_environment,
                        ): case_name
                        for case_name in CASE_ORDER
                    }
                    for future in concurrent.futures.as_completed(future_to_case):
                        case_name = future_to_case[future]
                        case_result = read_case_result(
                            case_name,
                            profile[case_name],
                            (
                                int(profile[case_name]["steps"])
                                if steps_override is None
                                else steps_override
                            ),
                            outputs_dir / case_name,
                            future.result(),
                        )
                        case_results[case_name] = case_result
                        result_path = trial_dir / f"{case_name}_result.json"
                        write_json(result_path, case_result)
                        packaging_futures.append(
                            package_pool.submit(
                                package_case,
                                run_root,
                                trial_dir,
                                precision,
                                mode,
                                block_label,
                                case_name,
                                result_path,
                                child_environment,
                            )
                        )
            compute_wall_seconds = time.perf_counter() - trial_started
            monitor.stop()
            artifacts = [future.result() for future in packaging_futures]
            pipeline_wall_seconds = time.perf_counter() - trial_started
    finally:
        monitor.stop()

    total_cell_steps = sum(result["cell_steps"] for result in case_results.values())
    total_stage_updates = sum(
        result["rk_stage_cell_updates"] for result in case_results.values()
    )
    artifacts_by_case = {artifact["case"]: artifact for artifact in artifacts}
    for case_name, case_result in case_results.items():
        case_result["openfoam_export"] = artifacts_by_case[case_name][
            "openfoam_export"
        ]
    openfoam_ok = all(
        artifact["openfoam_export"]["status"] == "ok" for artifact in artifacts
    )
    trial_result = {
        "status": (
            "ok"
            if len(case_results) == len(CASE_ORDER)
            and all(result["status"] == "ok" for result in case_results.values())
            and openfoam_ok
            else "failed"
        ),
        "precision": precision,
        "mode": mode,
        "block_dim": block_dim,
        "defer_dt_sync": defer_dt_sync,
        "steps_per_case": {
            case_name: (
                int(profile[case_name]["steps"])
                if steps_override is None
                else steps_override
            )
            for case_name in CASE_ORDER
        },
        "compute_wall_seconds": compute_wall_seconds,
        "pipeline_wall_seconds": pipeline_wall_seconds,
        "total_cell_steps": total_cell_steps,
        "total_rk_stage_cell_updates": total_stage_updates,
        "aggregate_cell_steps_per_second": total_cell_steps / compute_wall_seconds,
        "aggregate_rk_stage_cell_updates_per_second": (
            total_stage_updates / compute_wall_seconds
        ),
        "telemetry": summarize_telemetry(trial_dir / "gpu_telemetry.csv"),
        "cases": {case_name: case_results[case_name] for case_name in CASE_ORDER},
        "transfer_artifacts": artifacts,
    }
    write_json(trial_dir / "trial_summary.json", trial_result)
    return trial_result


def run_backend_probe(
    run_root: Path,
    precision: str,
    child_environment: dict[str, str],
) -> dict[str, Any]:
    probe_path = run_root / "backend" / f"cuda-{precision}.json"
    log_path = run_root / "backend" / f"cuda-{precision}.log"
    command = [
        sys.executable,
        str(ROOT / "check_backend.py"),
        "--arch",
        "cuda",
        "--precision",
        precision,
        "--output",
        str(probe_path),
    ]
    result = run_logged_command(
        f"probe/{precision}", command, log_path, child_environment
    )
    result["probe"] = str(probe_path)
    return result


def build_parser(profile_names: list[str]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=profile_names, default="full")
    parser.add_argument(
        "--precisions",
        nargs="+",
        choices=("f32", "f64"),
        default=("f32", "f64"),
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("serial", "parallel"),
        default=("serial", "parallel"),
    )
    parser.add_argument(
        "--block-dims",
        nargs="+",
        choices=("auto", "64", "128", "256", "512"),
        default=("auto",),
        help="Benchmark Taichi's default or explicit GPU block sizes.",
    )
    parser.add_argument(
        "--steps",
        type=positive_int,
        default=500,
        help=(
            "Steps per case for throughput only; use --use-profile-steps for "
            "long-time stability acceptance."
        ),
    )
    parser.add_argument(
        "--use-profile-steps",
        action="store_true",
        help="Run each case for the exact step count in profiles.json.",
    )
    parser.add_argument(
        "--immediate-dt-sync",
        action="store_true",
        help=(
            "Read dt on the host every step. By default the benchmark uses "
            "device-side time accumulation to remove that synchronization."
        ),
    )
    parser.add_argument("--sample-ms", type=positive_int, default=250)
    parser.add_argument(
        "--mps-active-thread-percentage",
        type=positive_int,
        help="Set CUDA_MPS_ACTIVE_THREAD_PERCENTAGE for children (requires MPS).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "benchmark_results",
    )
    return parser


def main() -> int:
    profiles = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
    args = build_parser(sorted(profiles)).parse_args()
    if (
        args.mps_active_thread_percentage is not None
        and args.mps_active_thread_percentage > 100
    ):
        raise SystemExit("--mps-active-thread-percentage must be at most 100")

    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_root = args.results_dir.expanduser().resolve() / f"{timestamp}-{args.profile}"
    run_root.mkdir(parents=True, exist_ok=False)
    child_environment = os.environ.copy()
    if args.mps_active_thread_percentage is not None:
        child_environment["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(
            args.mps_active_thread_percentage
        )

    configuration = {
        "created_utc": timestamp,
        "profile": args.profile,
        "profile_config": profiles[args.profile],
        "precisions": list(dict.fromkeys(args.precisions)),
        "modes": list(dict.fromkeys(args.modes)),
        "block_dims": list(dict.fromkeys(args.block_dims)),
        "steps_per_case": (
            {
                case_name: int(profiles[args.profile][case_name]["steps"])
                for case_name in CASE_ORDER
            }
            if args.use_profile_steps
            else {case_name: args.steps for case_name in CASE_ORDER}
        ),
        "sample_ms": args.sample_ms,
        "mps_active_thread_percentage": args.mps_active_thread_percentage,
        "defer_dt_sync": not args.immediate_dt_sync,
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    write_json(run_root / "benchmark_config.json", configuration)
    source_artifact = create_source_snapshot(run_root)

    probes: dict[str, Any] = {}
    trials: list[dict[str, Any]] = []
    for precision in configuration["precisions"]:
        probe = run_backend_probe(run_root, precision, child_environment)
        probes[precision] = probe
        if probe["exit_code"] != 0:
            continue
        for block_label in configuration["block_dims"]:
            block_dim = None if block_label == "auto" else int(block_label)
            for mode in configuration["modes"]:
                trials.append(
                    run_trial(
                        run_root,
                        profiles[args.profile],
                        precision,
                        mode,
                        block_dim,
                        not args.immediate_dt_sync,
                        None if args.use_profile_steps else args.steps,
                        args.sample_ms,
                        child_environment,
                    )
                )

    speedups: dict[str, float] = {}
    for precision in configuration["precisions"]:
        for block_label in configuration["block_dims"]:
            block_dim = None if block_label == "auto" else int(block_label)
            by_mode = {
                trial["mode"]: trial
                for trial in trials
                if trial["precision"] == precision
                and trial["block_dim"] == block_dim
            }
            if "serial" in by_mode and "parallel" in by_mode:
                speedups[f"{precision}/block-{block_label}"] = (
                    by_mode["serial"]["compute_wall_seconds"]
                    / by_mode["parallel"]["compute_wall_seconds"]
                )

    status_ok = (
        len(probes) == len(configuration["precisions"])
        and all(probe["exit_code"] == 0 for probe in probes.values())
        and len(trials)
        == len(configuration["precisions"])
        * len(configuration["modes"])
        * len(configuration["block_dims"])
        and all(trial["status"] == "ok" for trial in trials)
    )
    summary = {
        "status": "ok" if status_ok else "failed",
        "configuration": configuration,
        "backend_probes": probes,
        "parallel_speedup_over_serial": speedups,
        "trials": trials,
        "source_artifact": source_artifact,
    }
    summary_path = run_root / "benchmark_summary.json"
    write_json(summary_path, summary)
    final_files = [path for path in run_root.rglob("*") if path.is_file()]
    final_files = [
        path
        for path in final_files
        if "ready" not in path.relative_to(run_root).parts
    ]
    source_archive_path = Path(source_artifact["archive"])
    final_files.extend(
        (
            source_archive_path,
            source_archive_path.with_suffix(source_archive_path.suffix + ".sha256"),
            Path(source_artifact["ready_marker"]),
        )
    )
    final_artifact = create_atomic_zip(
        run_root / "ready" / "99-benchmark-complete.zip",
        run_root,
        final_files,
        ready_metadata={
            "status": summary["status"],
            "trial_count": len(trials),
            "successful_trial_count": sum(
                trial["status"] == "ok" for trial in trials
            ),
        },
    )
    summary["final_artifact"] = final_artifact
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=True, sort_keys=True), flush=True)
    return 0 if status_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
