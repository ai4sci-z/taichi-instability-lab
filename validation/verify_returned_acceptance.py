#!/usr/bin/env python3
"""Verify returned artifact bytes and finite arrays before publishing local evidence."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    archive = args.archive.resolve()
    ready = json.loads(archive.with_suffix(".zip.ready.json").read_text())
    assert archive.stat().st_size == ready["size_bytes"]
    assert sha(archive) == ready["sha256"]
    destination = archive.parent / (archive.stem + "-extracted")
    assert not destination.exists(), "extraction destination must be new"
    with zipfile.ZipFile(archive) as zf:
        assert zf.testzip() is None
        manifest = json.loads(zf.read("ARTIFACT_MANIFEST.json"))
        for name in zf.namelist():
            target = (destination / name).resolve()
            assert destination in target.parents, "unsafe archive path"
        for item in manifest["files"]:
            data = zf.read(item["path"])
            assert len(data) == item["size_bytes"]
            assert hashlib.sha256(data).hexdigest() == item["sha256"]
        zf.extractall(destination)
    array_details = []
    for path in sorted(destination.rglob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            numeric = 0
            for key in data.files:
                value = data[key]
                if np.issubdtype(value.dtype, np.number):
                    assert np.isfinite(value).all(), (str(path), key)
                    numeric += 1
            array_details.append({"path": str(path.relative_to(destination)),
                                  "numeric_arrays_finite": numeric})
    sys.path.insert(0, str(args.runtime.resolve()))
    from verify_openfoam_execution import verify_run
    native_verification = {}
    for kind in ("rt", "kh"):
        root = destination / "openfoam-cuda" / "outputs" / kind
        stem = "rayleigh_taylor" if kind == "rt" else "kelvin_helmholtz"
        if root.exists():
            native_verification[kind] = verify_run(
                root, input_case=destination / "openfoam-cuda" / "inputs" / kind,
                output_case=root / "openfoam", npz_path=root / "taichi" / f"{stem}_final.npz")
    summary = json.loads((destination / "installed-acceptance.json").read_text())
    assert summary["status"] == "ok"
    result = {"status": "ok", "verified_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
              "archive": str(archive), "archive_sha256": ready["sha256"],
              "zip_crc": "ok", "manifest_files_verified": len(manifest["files"]),
              "npz": array_details, "native_field_reread": native_verification,
              "installed_acceptance_checks": summary["checks"]}
    path = archive.parent / "local_verification.json"
    with path.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"status": "ok", "manifest_files_verified": len(manifest["files"]),
                      "npz_files_verified": len(array_details), "local_verification": str(path)}))


if __name__ == "__main__":
    main()
