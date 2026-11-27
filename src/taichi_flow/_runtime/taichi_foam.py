#!/usr/bin/env python3
"""OpenFOAM-style entry point for the file-coupled Taichi solvers."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


ROOT = Path(__file__).resolve().parent
TOKEN_PATTERN = re.compile(r'"(?:\\.|[^"\\])*"|[{};]|[^\s{};]+')


class ConfigurationError(ValueError):
    """Raised when an OpenFOAM entry dictionary is invalid."""


@dataclass(frozen=True)
class RunConfiguration:
    case_dir: Path
    control_dict: Path
    taichi_dict: Path
    solver: str
    max_steps: int
    cfl: float
    end_time: float
    max_dt: float
    write_interval: int
    arch: str
    precision: str
    check_every: int
    input_time: str
    output_dir: Path
    native_validation: bool
    control_dict_sha256: str
    taichi_dict_sha256: str


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", text)


def _split_header(text: str, path: Path) -> tuple[str, str]:
    match = re.search(r"\bFoamFile\s*\{", text)
    if match is None:
        raise ConfigurationError(f"{path}: missing FoamFile header")
    depth = 1
    position = match.end()
    while position < len(text) and depth:
        if text[position] == "{":
            depth += 1
        elif text[position] == "}":
            depth -= 1
        position += 1
    if depth:
        raise ConfigurationError(f"{path}: unterminated FoamFile header")
    return text[match.end() : position - 1], text[position:]


def _validate_header(path: Path, expected_object: str) -> None:
    try:
        text = _strip_comments(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigurationError(f"cannot read {path}: {exc}") from exc
    header, _ = _split_header(text, path)
    entries = dict(re.findall(r"\b(\w+)\s+([^;{}]+);", header))
    expected = {
        "format": "ascii",
        "class": "dictionary",
        "object": expected_object,
    }
    for key, value in expected.items():
        if entries.get(key, "").strip() != value:
            raise ConfigurationError(
                f"{path}: FoamFile {key} must be {value}"
            )


def read_dictionary(path: Path) -> dict[str, str]:
    """Read scalar top-level entries from an ASCII OpenFOAM dictionary."""

    try:
        text = _strip_comments(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigurationError(f"cannot read {path}: {exc}") from exc
    if re.search(r"(?m)^\s*#", text):
        raise ConfigurationError(f"{path}: preprocessor directives are not supported")
    _, body = _split_header(text, path)
    tokens = TOKEN_PATTERN.findall(body)
    entries: dict[str, str] = {}
    position = 0
    while position < len(tokens):
        key = tokens[position]
        position += 1
        if key in ("{", "}", ";"):
            raise ConfigurationError(f"{path}: unexpected token {key!r}")
        if position < len(tokens) and tokens[position] == "{":
            depth = 0
            while position < len(tokens):
                token = tokens[position]
                position += 1
                if token == "{":
                    depth += 1
                elif token == "}":
                    depth -= 1
                    if depth == 0:
                        break
            if depth:
                raise ConfigurationError(f"{path}: unterminated block {key}")
            continue
        values: list[str] = []
        while position < len(tokens) and tokens[position] != ";":
            if tokens[position] in ("{", "}"):
                raise ConfigurationError(f"{path}: malformed entry {key}")
            values.append(tokens[position])
            position += 1
        if position >= len(tokens):
            raise ConfigurationError(f"{path}: entry {key} has no semicolon")
        position += 1
        if not values:
            raise ConfigurationError(f"{path}: entry {key} has no value")
        if key in entries:
            raise ConfigurationError(f"{path}: duplicate entry {key}")
        entries[key] = " ".join(values)
    return entries


def _scalar(entries: dict[str, str], key: str, path: Path) -> str:
    if key not in entries:
        raise ConfigurationError(f"{path}: missing required entry {key}")
    try:
        values = shlex.split(entries[key], posix=True)
    except ValueError as exc:
        raise ConfigurationError(f"{path}: invalid value for {key}") from exc
    if len(values) != 1:
        raise ConfigurationError(f"{path}: {key} must have one scalar value")
    return values[0]


def _finite_float(entries: dict[str, str], key: str, path: Path) -> float:
    raw = _scalar(entries, key, path)
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{path}: {key} must be numeric") from exc
    if not math.isfinite(value):
        raise ConfigurationError(f"{path}: {key} must be finite")
    return value


def _positive_int(entries: dict[str, str], key: str, path: Path) -> int:
    raw = _scalar(entries, key, path)
    if not re.fullmatch(r"[1-9][0-9]*", raw):
        raise ConfigurationError(f"{path}: {key} must be a positive integer")
    return int(raw)


def _boolean(entries: dict[str, str], key: str, path: Path) -> bool:
    raw = _scalar(entries, key, path).lower()
    if raw not in ("true", "false"):
        raise ConfigurationError(f"{path}: {key} must be true or false")
    return raw == "true"


def _validate_control_dict(path: Path) -> tuple[str, float, float, int]:
    _validate_header(path, "controlDict")
    entries = read_dictionary(path)
    if _scalar(entries, "application", path) != "taichiFoam":
        raise ConfigurationError(f"{path}: application must be taichiFoam")
    start_from = _scalar(entries, "startFrom", path)
    if start_from not in ("startTime", "latestTime"):
        raise ConfigurationError(
            f"{path}: startFrom must be startTime or latestTime"
        )
    if _scalar(entries, "stopAt", path) != "endTime":
        raise ConfigurationError(f"{path}: stopAt must be endTime")
    end_time = _finite_float(entries, "endTime", path)
    if end_time < 0.0:
        raise ConfigurationError(f"{path}: endTime must be non-negative")
    delta_t = _finite_float(entries, "deltaT", path)
    if delta_t <= 0.0:
        raise ConfigurationError(f"{path}: deltaT must be positive")
    if _scalar(entries, "writeControl", path) != "timeStep":
        raise ConfigurationError(f"{path}: writeControl must be timeStep")
    write_interval = _positive_int(entries, "writeInterval", path)
    supported_values = {
        "writeFormat": "ascii",
        "writePrecision": "17",
        "writeCompression": "off",
        "timeFormat": "general",
        "timePrecision": "17",
        "purgeWrite": "0",
    }
    for key, expected in supported_values.items():
        if key in entries and _scalar(entries, key, path).lower() != expected:
            raise ConfigurationError(f"{path}: {key} must be {expected}")
    unsupported_time_controls = sorted(
        key for key in ("adjustTimeStep", "maxCo", "maxDeltaT") if key in entries
    )
    if unsupported_time_controls:
        raise ConfigurationError(
            f"{path}: unsupported time controls: "
            + ", ".join(unsupported_time_controls)
        )
    if _boolean(entries, "runTimeModifiable", path):
        raise ConfigurationError(
            f"{path}: runTimeModifiable must be false; live dictionary reload "
            "is not supported"
        )
    if start_from == "latestTime":
        return "latest", end_time, delta_t, write_interval
    raw_start = _scalar(entries, "startTime", path)
    start_time = _finite_float(entries, "startTime", path)
    if start_time < 0.0 or end_time <= start_time:
        raise ConfigurationError(
            f"{path}: require 0 <= startTime < endTime"
        )
    return raw_start, end_time, delta_t, write_interval


def load_configuration(
    case_dir: Path, dictionary_path: Path | None = None
) -> RunConfiguration:
    case_dir = case_dir.expanduser().resolve()
    if not case_dir.is_dir():
        raise ConfigurationError(f"case directory does not exist: {case_dir}")
    control_dict = case_dir / "system" / "controlDict"
    input_time, end_time, max_dt, write_interval = _validate_control_dict(
        control_dict
    )
    if dictionary_path is None:
        taichi_dict = case_dir / "system" / "taichiDict"
    else:
        taichi_dict = dictionary_path.expanduser()
        if not taichi_dict.is_absolute():
            taichi_dict = case_dir / taichi_dict
        taichi_dict = taichi_dict.resolve()
    _validate_header(taichi_dict, "taichiDict")
    entries = read_dictionary(taichi_dict)
    allowed = {
        "solver",
        "maxSteps",
        "cfl",
        "arch",
        "precision",
        "checkEvery",
        "outputDir",
        "nativeValidation",
    }
    unknown = sorted(set(entries) - allowed)
    if unknown:
        raise ConfigurationError(
            f"{taichi_dict}: unsupported entries: {', '.join(unknown)}"
        )
    solver = _scalar(entries, "solver", taichi_dict)
    if solver not in ("rt", "kh"):
        raise ConfigurationError(f"{taichi_dict}: solver must be rt or kh")
    max_steps = _positive_int(entries, "maxSteps", taichi_dict)
    cfl = _finite_float(entries, "cfl", taichi_dict)
    if not 0.0 < cfl < 1.0:
        raise ConfigurationError(f"{taichi_dict}: require 0 < cfl < 1")
    arch = _scalar(entries, "arch", taichi_dict)
    if arch not in ("cuda", "cpu"):
        raise ConfigurationError(f"{taichi_dict}: arch must be cuda or cpu")
    precision = _scalar(entries, "precision", taichi_dict)
    if precision != "f64":
        raise ConfigurationError(
            f"{taichi_dict}: the OpenFOAM coupling currently requires f64"
        )
    check_every = _positive_int(entries, "checkEvery", taichi_dict)
    native_validation = _boolean(entries, "nativeValidation", taichi_dict)
    output_value = _scalar(entries, "outputDir", taichi_dict)
    if "\x00" in output_value:
        raise ConfigurationError(f"{taichi_dict}: outputDir contains a NUL byte")
    output_dir = Path(output_value).expanduser()
    if not output_dir.is_absolute():
        output_dir = case_dir / output_dir
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise ConfigurationError(f"outputDir must be new: {output_dir}")
    if output_dir == case_dir or case_dir in output_dir.parents:
        raise ConfigurationError(
            f"{taichi_dict}: outputDir must be outside the input case"
        )
    return RunConfiguration(
        case_dir=case_dir,
        control_dict=control_dict,
        taichi_dict=taichi_dict,
        solver=solver,
        max_steps=max_steps,
        cfl=cfl,
        end_time=end_time,
        max_dt=max_dt,
        write_interval=write_interval,
        arch=arch,
        precision=precision,
        check_every=check_every,
        input_time=input_time,
        output_dir=output_dir,
        native_validation=native_validation,
        control_dict_sha256=_sha256(control_dict),
        taichi_dict_sha256=_sha256(taichi_dict),
    )


def build_solver_command(config: RunConfiguration) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "run_openfoam_case.py"),
        "--case",
        str(config.case_dir),
        "--time",
        config.input_time,
        "--solver",
        config.solver,
        "--max-steps",
        str(config.max_steps),
        "--end-time",
        repr(config.end_time),
        "--max-dt",
        repr(config.max_dt),
        "--write-interval",
        str(config.write_interval),
        "--cfl",
        str(config.cfl),
        "--arch",
        config.arch,
        "--output-dir",
        str(config.output_dir),
        "--check-every",
        str(config.check_every),
    ]


def _stream_command(command: Sequence[str], log_path: Path, cwd: Path, *, environment=None) -> int:
    with log_path.open("x", encoding="utf-8") as log:
        rendered = shlex.join(command)
        log.write(f"$ {rendered}\n\n")
        log.flush()
        print(f"$ {rendered}", flush=True)
        process = subprocess.Popen(
            list(command),
            cwd=cwd,
            env=environment,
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
        return process.wait()


def _run_native(config: RunConfiguration, name: str, arguments: list[str]) -> None:
    executable = shutil.which(name)
    if executable is None:
        raise RuntimeError(f"required OpenFOAM utility was not found: {name}")
    command = [executable, *arguments]
    environment = os.environ.copy()
    # Debian's packaged utilities need the shared etc directory even when
    # invoked outside an interactive shell that has sourced OpenFOAM/bashrc.
    if Path("/usr/share/openfoam/etc/controlDict").is_file():
        environment.setdefault("WM_PROJECT_DIR", "/usr/share/openfoam")
        environment.setdefault("FOAM_ETC", "/usr/share/openfoam/etc")
    return_code = _stream_command(
        command, config.output_dir / f"{name}.log", config.output_dir,
        environment=environment,
    )
    if return_code != 0:
        raise RuntimeError(f"{name} failed with exit code {return_code}")


def execute(config: RunConfiguration) -> int:
    command = build_solver_command(config)
    temporary_log = config.output_dir.with_name(
        config.output_dir.name + ".taichiFoam.log"
    )
    if temporary_log.exists():
        raise FileExistsError(f"refusing to overwrite log: {temporary_log}")
    return_code = _stream_command(command, temporary_log, ROOT)
    if config.output_dir.is_dir():
        final_log = config.output_dir / "taichiFoam.log"
        if not final_log.exists():
            temporary_log.replace(final_log)
    if return_code != 0:
        return return_code

    entry_summary: dict[str, object] = {
        "status": "running_native_validation",
        "entrypoint": "taichiFoam",
        "input_case": str(config.case_dir),
        "control_dict": str(config.control_dict),
        "control_dict_sha256": config.control_dict_sha256,
        "taichi_dict": str(config.taichi_dict),
        "taichi_dict_sha256": config.taichi_dict_sha256,
        "end_time": config.end_time,
        "max_dt": config.max_dt,
        "write_interval": config.write_interval,
        "max_steps": config.max_steps,
        "output_dir": str(config.output_dir),
        "solver_command": command,
        "native_validation_requested": config.native_validation,
    }
    summary_path = config.output_dir / "taichiFoam_summary.json"
    try:
        if _sha256(config.control_dict) != config.control_dict_sha256:
            raise RuntimeError("controlDict changed during solver execution")
        if _sha256(config.taichi_dict) != config.taichi_dict_sha256:
            raise RuntimeError("taichiDict changed during solver execution")
        if config.native_validation:
            output_case = config.output_dir / "openfoam"
            _run_native(
                config,
                "checkMesh",
                ["-case", str(output_case), "-allTopology", "-allGeometry"],
            )
            _run_native(
                config,
                "foamToVTK",
                ["-case", str(output_case), "-latestTime"],
            )
            verifier = [
                sys.executable,
                str(ROOT / "verify_openfoam_execution.py"),
                "--run-dir",
                str(config.output_dir),
            ]
            verify_code = _stream_command(
                verifier, config.output_dir / "verification.log", ROOT
            )
            if verify_code != 0:
                raise RuntimeError(
                    f"coupling verifier failed with exit code {verify_code}"
                )
            entry_summary["native_checkMesh"] = "ok"
            entry_summary["native_foamToVTK"] = "ok"
            entry_summary["coupling_verifier"] = "ok"
        entry_summary["status"] = "ok"
        summary_path.write_text(
            json.dumps(entry_summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return 0
    except Exception as exc:
        entry_summary.update(
            {
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )
        summary_path.write_text(
            json.dumps(entry_summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        raise


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-case", "--case", type=Path, default=Path.cwd())
    parser.add_argument("-dict", "--dict", dest="dictionary", type=Path)
    parser.add_argument(
        "-dry-run",
        "--dry-run",
        action="store_true",
        help="Validate both dictionaries and print the exact solver command.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        config = load_configuration(args.case, args.dictionary)
        command = build_solver_command(config)
        plan = {
            "status": "validated",
            "case": str(config.case_dir),
            "control_dict_sha256": config.control_dict_sha256,
            "taichi_dict_sha256": config.taichi_dict_sha256,
            "input_time": config.input_time,
            "end_time": config.end_time,
            "max_dt": config.max_dt,
            "write_interval": config.write_interval,
            "max_steps": config.max_steps,
            "output_dir": str(config.output_dir),
            "command": command,
        }
        print(json.dumps(plan, sort_keys=True), flush=True)
        if args.dry_run:
            return 0
        return execute(config)
    except (ConfigurationError, FileExistsError, RuntimeError) as exc:
        print(f"taichiFoam: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
