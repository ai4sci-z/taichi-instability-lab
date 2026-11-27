"""OpenFOAM-compatible executable entry points."""

from __future__ import annotations

import sys

from .runtime import normalize_returncode, python_command, run_child, verify_runtime


def _entry(script_name: str) -> int:
    verify_runtime()
    return normalize_returncode(run_child(python_command(script_name, sys.argv[1:])))


def taichi_foam() -> int:
    return _entry("taichiFoam")


def pinn_foam() -> int:
    return _entry("pinnFoam")
