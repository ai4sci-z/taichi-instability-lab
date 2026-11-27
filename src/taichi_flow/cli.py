"""Unified command-line interface for the packaged engineering module."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from typing import Any

from . import __version__
from .config import ConfigError, load_config, template, SOLVERS
from .runtime import normalize_returncode, python_command, run_child, script, verify_runtime


FORWARDS = {
    "bridge": ("openfoam_bridge.py", None),
    "foam": ("taichiFoam", None),
    "pinn-foam": ("pinnFoam", None),
    "pinn": ("pinn_kh_causal.py", None),
    "pack": ("pack_field_state.py", "pack"),
    "restore": ("pack_field_state.py", "restore"),
    "acceptance": ("run_openfoam_gpu_acceptance.py", None),
    "validate-entropy": ("run_entropy_wave_validation.py", None),
}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def command_init(args: argparse.Namespace) -> int:
    destination = args.directory.expanduser().resolve()
    if destination.exists():
        raise ConfigError(f"init destination already exists: {destination}")
    destination.mkdir(parents=True)
    path = destination / "case.json"
    path.write_text(json.dumps(template(args.solver), indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "created", "config": str(path)}))
    return 0


def command_run(args: argparse.Namespace) -> int:
    manifest = verify_runtime()
    config = load_config(args.config)
    command = config.command(script("run_fixed_time.py"), sys.executable)
    plan = {
        "module": "taichi-flow-module", "module_version": __version__,
        "config_path": str(config.source), "config": config.raw,
        "runtime_manifest_sha256": manifest["manifest_sha256"],
        "command": command, "output_dir": str(config.output_dir),
    }
    if config.output_dir.exists():
        raise ConfigError(f"output directory already exists: {config.output_dir}")
    if args.dry_run:
        print(json.dumps({"status": "dry-run", **plan}, indent=2))
        return 0
    config.output_dir.mkdir(parents=True)
    state_path = config.output_dir / "module-run.json"
    state = {"schema_version": 1, "status": "running", "started_utc": utc_now(), **plan}
    write_json(state_path, state)
    try:
        returncode = run_child(command)
    except BaseException as exc:
        state.update(status="wrapper_error", completed_utc=utc_now(),
                     error_type=type(exc).__name__, error=str(exc))
        write_json(state_path, state)
        raise
    exit_code = normalize_returncode(returncode)
    status = ("completed" if returncode == 0 else "checkpointed" if returncode == 75
              else "interrupted" if returncode < 0 else "failed")
    state.update(status=status, completed_utc=utc_now(),
                 raw_returncode=returncode, exit_code=exit_code)
    write_json(state_path, state)
    return exit_code


def command_inspect(args: argparse.Namespace) -> int:
    target = args.path.expanduser().resolve()
    if target.is_file():
        print(target.read_text(encoding="utf-8"), end="")
        return 0
    if not target.is_dir():
        raise ConfigError(f"inspect target does not exist: {target}")
    names = ("module-run.json", "fixed_time_manifest.json", "rayleigh_taylor_summary.json", "kelvin_helmholtz_summary.json")
    records = {}
    for name in names:
        path = target / name
        if path.is_file():
            records[name] = json.loads(path.read_text(encoding="utf-8"))
    if not records:
        raise ConfigError(f"no recognized run metadata in {target}")
    print(json.dumps({"path": str(target), "records": records}, indent=2))
    return 0


def command_doctor(_args: argparse.Namespace) -> int:
    runtime_status = "ok"
    runtime_error = None
    try:
        manifest = verify_runtime()
    except Exception as exc:
        manifest = None
        runtime_status, runtime_error = "error", str(exc)
    expected = {"numpy": "1.26.4", "taichi": "1.7.4", "matplotlib": "3.9.4", "Pillow": "12.3.0"}
    packages = {}
    for name in ("numpy", "taichi", "matplotlib", "Pillow", "torch"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    native = {name: shutil.which(name) for name in ("checkMesh", "foamToVTK", "nvidia-smi")}
    core_errors = [
        f"{name}: expected {version}, found {packages[name]}"
        for name, version in expected.items() if packages[name] != version
    ]
    if not ((3, 11) <= sys.version_info[:2] < (3, 13)):
        core_errors.append(f"python: unsupported {sys.version_info.major}.{sys.version_info.minor}")
    if runtime_status != "ok":
        core_errors.append(f"runtime snapshot: {runtime_error}")
    result = {
        "status": "ok" if not core_errors else "degraded",
        "module_version": __version__, "python": sys.version,
        "platform": platform.platform(), "packages": packages,
        "native_tools": native, "runtime_snapshot": runtime_status,
        "runtime_error": runtime_error,
        "core_dependency_errors": core_errors,
        "runtime_file_count": len(manifest["files"]) if manifest else None,
        "cuda_probe_performed": False,
        "cuda_note": "nvidia-smi presence alone does not prove Taichi or PyTorch CUDA execution",
    }
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "ok" else 2


def command_forward(args: argparse.Namespace) -> int:
    verify_runtime()
    name, injected = FORWARDS[args.command]
    forwarded = list(args.arguments)
    if forwarded[:1] == ["--"]:
        forwarded.pop(0)
    if injected is not None:
        forwarded.insert(0, injected)
    return normalize_returncode(run_child(python_command(name, forwarded)))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="taichi-flow")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="create a new editable case configuration")
    init.add_argument("directory", type=Path)
    init.add_argument("--solver", choices=sorted(SOLVERS), default="rayleigh-taylor")
    init.set_defaults(handler=command_init)
    run = sub.add_parser("run", help="run one validated solver from strict JSON")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--dry-run", action="store_true")
    run.set_defaults(handler=command_run)
    inspect = sub.add_parser("inspect", help="read run metadata without mutation")
    inspect.add_argument("path", type=Path)
    inspect.set_defaults(handler=command_inspect)
    doctor = sub.add_parser("doctor", help="report exact environment capabilities")
    doctor.set_defaults(handler=command_doctor)
    for name in FORWARDS:
        forward = sub.add_parser(name, help=f"forward to packaged {name} runtime")
        forward.add_argument("arguments", nargs=argparse.REMAINDER)
        forward.set_defaults(handler=command_forward)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except ConfigError as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
