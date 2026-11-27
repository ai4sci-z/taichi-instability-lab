"""Runtime snapshot integrity and child-process supervision."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from typing import Sequence


PACKAGE_ROOT = Path(__file__).resolve().parent
RUNTIME_ROOT = PACKAGE_ROOT / "_runtime"
MANIFEST_PATH = PACKAGE_ROOT / "SOURCE_MANIFEST.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_runtime() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    declared_manifest_hash = manifest.get("manifest_sha256")
    signed_body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    canonical = json.dumps(signed_body, sort_keys=True, separators=(",", ":")).encode("ascii")
    if hashlib.sha256(canonical).hexdigest() != declared_manifest_hash:
        raise RuntimeError("SOURCE_MANIFEST.json self-hash is invalid")
    expected = {row["path"]: row for row in manifest["files"]}
    actual_names = {
        str(path.relative_to(RUNTIME_ROOT))
        for path in RUNTIME_ROOT.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }
    if actual_names != set(expected):
        raise RuntimeError("runtime snapshot file set differs from SOURCE_MANIFEST.json")
    for name, row in expected.items():
        path = RUNTIME_ROOT / name
        if path.stat().st_size != row["size_bytes"] or sha256(path) != row["sha256"]:
            raise RuntimeError(f"runtime snapshot integrity failure: {name}")
    return manifest


def script(name: str) -> Path:
    path = (RUNTIME_ROOT / name).resolve()
    if RUNTIME_ROOT.resolve() not in path.parents or not path.is_file():
        raise RuntimeError(f"runtime script is unavailable: {name}")
    return path


def run_child(command: Sequence[str]) -> int:
    kwargs = {}
    if os.name == "posix":
        kwargs["start_new_session"] = True
    elif os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    child = subprocess.Popen(list(command), **kwargs)
    previous = {}

    def forward(signum, _frame):
        if child.poll() is not None:
            return
        if os.name == "posix":
            os.killpg(child.pid, signum)
        elif signum == signal.SIGINT:
            child.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            child.terminate()

    for name in ("SIGINT", "SIGTERM"):
        signum = getattr(signal, name, None)
        if signum is not None:
            previous[signum] = signal.signal(signum, forward)
    try:
        return child.wait()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def normalize_returncode(returncode: int) -> int:
    return 128 + abs(returncode) if returncode < 0 else returncode


def python_command(name: str, arguments: Sequence[str]) -> list[str]:
    return [sys.executable, str(script(name)), *arguments]
