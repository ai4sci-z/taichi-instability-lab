#!/usr/bin/env python3
"""Run the RT/KH suite and create one result archive to return."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import platform
import shlex
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
RUNTIME = PROJECT / "src" / "taichi_flow" / "_runtime"
PROFILES_PATH = ROOT / "profiles.json"
SOURCE_PATHS = (
    ROOT / "run_suite.py",
    RUNTIME / "runnable" / "rayleigh_taylor.py",
    RUNTIME / "runnable" / "kelvin_helmholtz_baseline.py",
    RUNTIME / "runnable" / "checkpointing.py",
    ROOT / "check_backend.py",
    ROOT / "validate_results.py",
    ROOT / "profiles.json",
    RUNTIME / "requirements.txt",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in ("taichi", "numpy", "matplotlib", "pillow"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def format_command(command: list[str]) -> str:
    if sys.platform == "win32":
        return subprocess.list2cmdline(command)
    return shlex.join(command)


def run_command(label: str, command: list[str], log_path: Path) -> tuple[int, float]:
    print(f"\n[{label}] {format_command(command)}", flush=True)
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"$ {format_command(command)}\n\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return_code = process.wait()
    elapsed = time.perf_counter() - started
    print(f"[{label}] exit={return_code}, elapsed={elapsed:.3f}s", flush=True)
    return return_code, elapsed


def create_result_zip(run_dir: Path) -> Path:
    archive_path = run_dir.parent / f"{run_dir.name}.zip"
    with zipfile.ZipFile(
        archive_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as archive:
        for path in sorted(run_dir.rglob("*")):
            if path.is_file():
                archive.write(path, arcname=f"{run_dir.name}/{path.relative_to(run_dir)}")
    return archive_path


def capture_nvidia_smi(output_path: Path) -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        output_path.write_text("nvidia-smi was not found on PATH.\n", encoding="utf-8")
        return {"available": False, "exit_code": None}

    command = [
        executable,
        "--query-gpu=name,driver_version,memory.total,compute_cap",
        "--format=csv,noheader",
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
    except Exception as exc:
        output_path.write_text(
            f"$ {format_command(command)}\n\n{type(exc).__name__}: {exc}\n",
            encoding="utf-8",
        )
        return {
            "available": True,
            "exit_code": None,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    output_path.write_text(
        f"$ {format_command(command)}\n\n{completed.stdout}{completed.stderr}",
        encoding="utf-8",
    )
    return {
        "available": True,
        "exit_code": completed.returncode,
        "command": command,
    }


def write_checksums(run_dir: Path) -> None:
    checksum_path = run_dir / "checksums.sha256"
    lines = []
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path != checksum_path:
            lines.append(f"{sha256(path)}  {path.relative_to(run_dir)}")
    checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser(profile_names: list[str]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=profile_names, default="smoke")
    parser.add_argument("--arch", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--precision", choices=("f32", "f64"), default="f64")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    return parser


def main() -> int:
    profiles = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
    args = build_parser(sorted(profiles)).parse_args()
    profile = profiles[args.profile]

    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}-{args.profile}-{args.arch}-{args.precision}"
    results_dir = args.results_dir.expanduser().resolve()
    run_dir = results_dir / run_id
    logs_dir = run_dir / "logs"
    outputs_dir = run_dir / "outputs"
    logs_dir.mkdir(parents=True, exist_ok=False)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    for source_path in SOURCE_PATHS:
        snapshot_path = run_dir / "source_snapshot" / source_path.relative_to(PROJECT)
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, snapshot_path)

    manifest: dict[str, Any] = {
        "status": "running",
        "run_id": run_id,
        "started_utc": timestamp,
        "profile": args.profile,
        "profile_config": profile,
        "requested_arch": args.arch,
        "precision": args.precision,
        "environment": {
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "packages": package_versions(),
        },
        "source_sha256": {
            str(path.relative_to(PROJECT)): sha256(path) for path in SOURCE_PATHS
        },
        "commands": [],
    }
    manifest_path = run_dir / "run_manifest.json"
    manifest["nvidia_smi"] = capture_nvidia_smi(run_dir / "nvidia-smi.txt")
    write_json(manifest_path, manifest)

    probe_path = run_dir / "backend_probe.json"
    probe_command = [
        sys.executable,
        str(ROOT / "check_backend.py"),
        "--arch",
        args.arch,
        "--precision",
        args.precision,
        "--output",
        str(probe_path),
    ]
    probe_code, probe_elapsed = run_command(
        "backend-probe", probe_command, logs_dir / "backend-probe.log"
    )
    manifest["commands"].append(
        {
            "label": "backend-probe",
            "command": probe_command,
            "exit_code": probe_code,
            "elapsed_seconds": probe_elapsed,
        }
    )

    if probe_code == 0:
        rt = profile["rayleigh_taylor"]
        kh = profile["kelvin_helmholtz"]
        commands = (
            (
                "rayleigh-taylor",
                [
                    sys.executable,
                    str(RUNTIME / "runnable" / "rayleigh_taylor.py"),
                    "--arch",
                    args.arch,
                    "--precision",
                    args.precision,
                    "--nx",
                    str(rt["nx"]),
                    "--ny",
                    str(rt["ny"]),
                    "--steps",
                    str(rt["steps"]),
                    "--check-interval",
                    str(rt["check_interval"]),
                    "--output-dir",
                    str(outputs_dir / "rayleigh_taylor"),
                ],
            ),
            (
                "kelvin-helmholtz",
                [
                    sys.executable,
                    str(RUNTIME / "runnable" / "kelvin_helmholtz_baseline.py"),
                    "--arch",
                    args.arch,
                    "--precision",
                    args.precision,
                    "--nx",
                    str(kh["nx"]),
                    "--ny",
                    str(kh["ny"]),
                    "--steps",
                    str(kh["steps"]),
                    "--check-every",
                    str(kh["check_every"]),
                    "--output-dir",
                    str(outputs_dir / "kelvin_helmholtz"),
                ],
            ),
        )
        for label, command in commands:
            code, elapsed = run_command(label, command, logs_dir / f"{label}.log")
            manifest["commands"].append(
                {
                    "label": label,
                    "command": command,
                    "exit_code": code,
                    "elapsed_seconds": elapsed,
                }
            )

        validation_command = [
            sys.executable,
            str(ROOT / "validate_results.py"),
            "--run-dir",
            str(run_dir),
            "--profile",
            args.profile,
            "--arch",
            args.arch,
            "--precision",
            args.precision,
        ]
        validation_code, validation_elapsed = run_command(
            "validation", validation_command, logs_dir / "validation.log"
        )
        manifest["commands"].append(
            {
                "label": "validation",
                "command": validation_command,
                "exit_code": validation_code,
                "elapsed_seconds": validation_elapsed,
            }
        )
    else:
        print("Backend probe failed; solver runs were skipped.", flush=True)

    exit_codes = [entry["exit_code"] for entry in manifest["commands"]]
    manifest["status"] = "ok" if all(code == 0 for code in exit_codes) else "failed"
    manifest["finished_utc"] = dt.datetime.now(dt.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    write_json(manifest_path, manifest)
    write_checksums(run_dir)
    archive_path = create_result_zip(run_dir)
    archive_hash = sha256(archive_path)
    print(f"\nResult archive: {archive_path}", flush=True)
    print(f"SHA-256: {archive_hash}", flush=True)
    return 0 if manifest["status"] == "ok" else 2


if __name__ == "__main__":
    sys.exit(main())
