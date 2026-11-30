#!/usr/bin/env python3
"""Probe a Taichi backend in a separate process before a long run."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--precision", choices=("f32", "f64"), default="f64")
    parser.add_argument("--output", type=Path)
    return parser


def write_result(result: dict[str, Any], output: Path | None) -> None:
    payload = json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
    print(payload, flush=True)


def main() -> int:
    args = build_parser().parse_args()
    result: dict[str, Any] = {
        "status": "error",
        "requested_arch": args.arch,
        "precision": args.precision,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    cache_dir = Path(tempfile.mkdtemp(prefix="taichi-backend-probe-"))

    try:
        import taichi as ti

        arch = {"cpu": ti.cpu, "cuda": ti.cuda}[args.arch]
        real = ti.f64 if args.precision == "f64" else ti.f32
        ti.init(
            arch=arch,
            default_fp=real,
            default_ip=ti.i32,
            offline_cache=False,
            offline_cache_file_path=str(cache_dir),
            enable_fallback=False,
        )
        resolved_arch = ti.lang.impl.current_cfg().arch
        if args.arch == "cuda" and resolved_arch != ti.cuda:
            raise RuntimeError(
                f"CUDA was requested but Taichi resolved {resolved_arch}"
            )

        values = ti.field(dtype=real, shape=32)
        observed_min = ti.field(dtype=real, shape=())

        @ti.kernel
        def fill_probe():
            observed_min[None] = 1.0e6
            for i in values:
                values[i] = (i + 1) * 0.25
                ti.atomic_min(observed_min[None], values[i])

        fill_probe()
        ti.sync()
        host_values = values.to_numpy()
        expected = sum((i + 1) * 0.25 for i in range(32))
        observed = float(host_values.sum())
        tolerance = 1.0e-9 if args.precision == "f64" else 1.0e-4
        if abs(observed - expected) > tolerance or abs(observed_min[None] - 0.25) > tolerance:
            raise RuntimeError(
                f"backend probe checksum mismatch: {observed} != {expected}"
            )

        result.update(
            {
                "status": "ok",
                "taichi_version": (
                    ".".join(str(part) for part in ti.__version__)
                    if isinstance(ti.__version__, (tuple, list))
                    else str(ti.__version__)
                ),
                "resolved_arch": str(resolved_arch),
                "probe_checksum": observed,
                "probe_minimum": float(observed_min[None]),
            }
        )
        ti.reset()
        shutil.rmtree(cache_dir, ignore_errors=True)
    except Exception as exc:
        result.update(
            {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
        shutil.rmtree(cache_dir, ignore_errors=True)
        write_result(result, args.output)
        return 2

    write_result(result, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
