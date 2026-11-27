#!/usr/bin/env python3
"""Transfer numerical NPZ arrays without redundant, exactly derivable fields.

Original archives are preserved. Restored arrays retain their dtype, shape and
byte values; ZIP container bytes and timestamps are not promised to be identical.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_metadata(array):
    if array.dtype.hasobject:
        raise ValueError("object arrays are not supported")
    if np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all():
        raise ValueError("non-finite numerical array")
    return {"dtype": array.dtype.str, "shape": list(array.shape),
            "c_order_sha256": hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()}


def derive(name, state, gamma):
    if name == "density":
        return state[..., 0]
    if name == "momentum_x":
        return state[..., 1]
    if name == "momentum_y":
        return state[..., 2]
    if name == "total_energy":
        return state[..., 3]
    if name == "velocity_x":
        return state[..., 1] / state[..., 0]
    if name == "velocity_y":
        return state[..., 2] / state[..., 0]
    if name == "pressure":
        return (gamma - 1.0) * (state[..., 3] - 0.5 *
                (state[..., 1] ** 2 + state[..., 2] ** 2) / state[..., 0])
    raise ValueError(f"unsupported reconstruction recipe: {name}")


DERIVED = {"density", "momentum_x", "momentum_y", "total_energy", "velocity_x", "velocity_y", "pressure"}


def pack(source, output, gamma):
    if output.exists() or output.with_suffix(output.suffix + ".partial").exists():
        raise FileExistsError(output)
    if not np.isfinite(gamma) or gamma <= 1:
        raise ValueError("gamma must be finite and greater than one")
    source_sha = file_sha256(source)
    manifest = {"format_version": 1, "source_name": source.name, "source_sha256": source_sha,
                "source_size_bytes": source.stat().st_size, "gamma": gamma,
                "reconstruction_code_sha256": file_sha256(Path(__file__)),
                "numpy_version": np.__version__,
                "identity": "dtype, shape and C-order bytes of every array; not ZIP container bytes",
                "arrays": {}}
    stored = []
    with np.load(source, allow_pickle=False) as data:
        state = data["conserved"]
        if state.ndim != 3 or state.shape[-1] != 4 or np.any(state[..., 0] <= 0):
            raise ValueError("invalid conserved state")
        for name in data.files:
            if not name or "/" in name or "\\" in name:
                raise ValueError("unsafe array name")
            original = data[name]
            description = array_metadata(original)
            recipe = None
            if name in DERIVED and array_metadata(derive(name, state, gamma)) == description:
                recipe = name
            if recipe is None:
                stored.append(name)
            description["recipe"] = recipe
            manifest["arrays"][name] = description
    if file_sha256(source) != source_sha:
        raise RuntimeError("source changed during numerical validation")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial")
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(partial, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        if original.testzip() is not None:
            raise ValueError("source archive CRC failure")
        for name in stored:
            archive.writestr(name + ".npy", original.read(name + ".npy"))
        archive.writestr("NPZ_RECONSTRUCTION.json", json.dumps(manifest, indent=2) + "\n")
    verify_bundle(partial)
    if file_sha256(source) != source_sha:
        raise RuntimeError("source changed while packaging")
    partial.replace(output)
    result = {"status": "verified", "path": str(output), "sha256": file_sha256(output),
              "size_bytes": output.stat().st_size, "original_size_bytes": source.stat().st_size,
              "stored_arrays": stored, "exactly_reconstructed_arrays": sorted(set(manifest["arrays"]) - set(stored))}
    print(json.dumps(result), flush=True)
    return result


def load_bundle(path):
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("bundle CRC failure")
        manifest = json.loads(archive.read("NPZ_RECONSTRUCTION.json"))
        if manifest["format_version"] != 1:
            raise ValueError("unsupported bundle format")
        state = np.load(io.BytesIO(archive.read("conserved.npy")), allow_pickle=False)
        arrays = {}
        for name, description in manifest["arrays"].items():
            recipe = description["recipe"]
            array = derive(recipe, state, manifest["gamma"]) if recipe else np.load(
                io.BytesIO(archive.read(name + ".npy")), allow_pickle=False)
            if array_metadata(array) != {k: description[k] for k in ("dtype", "shape", "c_order_sha256")}:
                raise ValueError(f"array reconstruction mismatch: {name}")
            arrays[name] = array
        return manifest, arrays


def verify_bundle(path):
    manifest, arrays = load_bundle(path)
    return {"status": "ok", "array_count": len(arrays), "all_array_hashes_match": True,
            "source_sha256": manifest["source_sha256"]}


def restore(bundle, output):
    if output.exists() or output.with_suffix(output.suffix + ".partial").exists():
        raise FileExistsError(output)
    manifest, arrays = load_bundle(bundle)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial")
    with partial.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(partial, allow_pickle=False) as data:
        for name, description in manifest["arrays"].items():
            if array_metadata(data[name]) != {k: description[k] for k in ("dtype", "shape", "c_order_sha256")}:
                raise ValueError(f"restored array mismatch: {name}")
    with zipfile.ZipFile(partial) as archive:
        if archive.testzip() is not None:
            raise ValueError("restored archive CRC failure")
    partial.replace(output)
    print(json.dumps({"status": "verified", "restored_npz": str(output),
                      "sha256": file_sha256(output), "array_count": len(arrays),
                      "all_array_hashes_match": True, "original_archive_sha256": manifest["source_sha256"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack_parser = commands.add_parser("pack")
    pack_parser.add_argument("--source", type=Path, required=True)
    pack_parser.add_argument("--output", type=Path, required=True)
    pack_parser.add_argument("--gamma", type=float, required=True)
    restore_parser = commands.add_parser("restore")
    restore_parser.add_argument("--source", type=Path, required=True)
    restore_parser.add_argument("--output", type=Path, required=True)
    verify_parser = commands.add_parser("verify")
    verify_parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.source, args.output, args.gamma)
    elif args.command == "restore":
        restore(args.source, args.output)
    else:
        print(json.dumps(verify_bundle(args.source)))


if __name__ == "__main__":
    main()
