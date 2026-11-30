#!/usr/bin/env python3
"""Build an immutable delivery ZIP from source, wheel and verified artifacts.

Large field archives may be supplied separately as --artifact arguments. A
partial download is never accepted as an input. Every archived file receives
a SHA-256 entry; the completed archive is read back before atomic publication.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import zipfile


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--artifact", action="append", default=[],
                        help="NAME=PATH; include a completed evidence or model file")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = args.output.resolve()
    temporary = output.with_name(output.name + ".partial")
    if output.exists() or temporary.exists():
        parser.error("delivery destination must be new")
    entries: dict[str, Path] = {}
    for folder in ("src/taichi_flow", "tests", "examples", "validation", "experiments", "docs", "legacy"):
        for path in sorted((root / folder).rglob("*")):
            if (not path.is_file() or path.is_symlink()
                    or "__pycache__" in path.parts or path.name == ".DS_Store"
                    or path.suffix == ".pyc"
                    or {"run", "results", "benchmark_results"}.intersection(path.relative_to(root).parts)
                    or path.relative_to(root).parts[:2] == ("experiments", "validation")):
                continue
            entries["source/" + path.relative_to(root).as_posix()] = path
    for name in ("README.md", "pyproject.toml", "requirements-pinn-cu128.txt",
                 "sync_runtime.py", "build_delivery.py"):
        entries["source/" + name] = root / name
    wheel = args.wheel.resolve()
    expected_wheel = digest(wheel)
    source_manifest = root / "src/taichi_flow/SOURCE_MANIFEST.json"
    with zipfile.ZipFile(wheel) as archive:
        if archive.read("taichi_flow/SOURCE_MANIFEST.json") != source_manifest.read_bytes():
            parser.error("the wheel runtime manifest differs from this checkout")
    entries["install/" + wheel.name] = wheel
    for spec in args.artifact:
        name, separator, raw_path = spec.partition("=")
        if (not separator or not name or Path(name).is_absolute()
                or ".." in Path(name).parts):
            parser.error("artifact must be a safe NAME=PATH mapping")
        source = Path(raw_path).resolve()
        if (not source.is_file() or source.name.endswith(".partial")
                or source.is_symlink()):
            parser.error(f"not a completed artifact: {source}")
        key = "artifacts/" + name
        if key in entries:
            parser.error(f"duplicate archive name: {key}")
        entries[key] = source
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6, allowZip64=True) as archive:
        for name, path in sorted(entries.items()):
            checksum = digest(path)
            records.append({"path": name, "size_bytes": path.stat().st_size,
                            "sha256": checksum})
            archive.write(path, name,
                          compress_type=(zipfile.ZIP_STORED if path.suffix in
                                         {".zip", ".whl", ".npz", ".pt"}
                                         else zipfile.ZIP_DEFLATED))
        manifest = {"schema_version": 1, "module_version": "0.1.0",
                    "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "wheel_sha256": expected_wheel, "files": records,
                    "large_field_policy": "Only explicitly supplied fields are included.",
                    "scope": "Research engineering module; external OpenFOAM file coupling."}
        archive.writestr("DELIVERY_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError("delivery ZIP failed CRC verification")
        for row in records:
            value = hashlib.sha256()
            with archive.open(row["path"]) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    value.update(chunk)
            if value.hexdigest() != row["sha256"]:
                raise ValueError(f"archive member hash mismatch: {row['path']}")
    checksum = digest(temporary)
    temporary.replace(output)
    receipt = {"status": "verified", "path": str(output),
               "size_bytes": output.stat().st_size, "sha256": checksum,
               "file_count": len(records), "crc": "passed",
               "all_member_sha256": "passed"}
    output.with_suffix(output.suffix + ".verified.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
