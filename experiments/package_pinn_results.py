#!/usr/bin/env python3
"""Publish immutable PINN validation evidence with file and archive hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-arrays", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    partial = output.with_name(output.name + ".partial")
    if output.exists() or partial.exists():
        parser.error("output must be new")
    roots = [path.resolve() for path in args.input_dir]
    if len({path.name for path in roots}) != len(roots):
        parser.error("input directories must have distinct names")
    suffixes = {".json", ".jsonl", ".png", ".log"}
    if args.include_arrays:
        suffixes.add(".npz")
    items = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(partial, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for root in roots:
            if not root.is_dir():
                raise FileNotFoundError(root)
            for path in sorted(root.rglob("*")):
                if not path.is_file() or path.is_symlink() or path.suffix not in suffixes:
                    continue
                relative = root.name + "/" + path.relative_to(root).as_posix()
                data = path.read_bytes()
                items.append({"path": relative, "size_bytes": len(data),
                              "sha256": hashlib.sha256(data).hexdigest()})
                archive.writestr(relative, data)
        archive.writestr("MANIFEST.json", json.dumps({"files": items}, indent=2) + "\n")
    with zipfile.ZipFile(partial) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("archive CRC verification failed")
        for item in items:
            if hashlib.sha256(archive.read(item["path"])).hexdigest() != item["sha256"]:
                raise RuntimeError("archive content verification failed")
    digest = hashlib.sha256(partial.read_bytes()).hexdigest()
    partial.replace(output)
    manifest = {"path": str(output), "size_bytes": output.stat().st_size,
                "sha256": digest, "file_count": len(items), "status": "verified"}
    output.with_name(output.name + ".ready.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
