"""Safetensors inspection and fixed-size, auditable edits. Also runs on the GPU worker."""

import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open

DTYPES = {"F16": "<f2", "BF16": ml_dtypes.bfloat16, "F32": "<f4", "F64": "<f8"}
BLOCK = 262144
MAX_SLICE = 4096


def parts(experiment):
    """Keep the original single-intervention wire format and saved records readable."""
    items = experiment.get("combine", [experiment])
    if (
        not isinstance(items, list)
        or not (2 if "combine" in experiment else 1) <= len(items) <= 32
        or any(not isinstance(i, dict) or set(i) not in ({"edit"}, {"ablate"}) for i in items)
    ):
        raise ValueError("Invalid intervention group")
    return items


def overlaps(a, b):
    return (
        a["tensor"] == b["tensor"]
        and a["start"] < b["start"] + b["count"]
        and b["start"] < a["start"] + a["count"]
    )


def header(path):
    # The Rust reader validates offsets, shapes, overlaps and buffer lengths first.
    with safe_open(path, framework="np") as tensors:
        names = set(tensors.keys())
    with Path(path).open("rb") as src:
        (size,) = struct.unpack("<Q", src.read(8))
        meta = json.loads(src.read(size))
    return 8 + size, {k: v for k, v in meta.items() if k in names}


def inspect(files):
    catalog = {}
    for name, path in files.items():
        if not name.endswith(".safetensors"):
            continue
        offset, meta = header(path)
        with path.open("rb") as src:
            for key, desc in sorted(meta.items()):
                if key in catalog:
                    raise ValueError(f"Duplicate tensor {key}")
                dtype = desc["dtype"]
                if dtype not in DTYPES or not math.prod(desc["shape"]):
                    continue
                src.seek(offset + desc["data_offsets"][0])
                data = src.read(min(4, math.prod(desc["shape"])) * np.dtype(DTYPES[dtype]).itemsize)
                sample = np.frombuffer(data, dtype=DTYPES[dtype]).astype(float)
                catalog[key] = dict(
                    file=name,
                    shape=desc["shape"],
                    dtype=dtype,
                    first_values=[float(x) if np.isfinite(x) else None for x in sample],
                )
    if not catalog:
        raise ValueError("This patient has no editable floating-point tensors")
    return catalog


def validate(edit, catalog):
    if (
        not isinstance(edit, dict)
        or not isinstance(edit.get("tensor"), str)
        or edit["tensor"] not in catalog
    ):
        raise ValueError("Choose a tensor from the patient inventory")
    start, count = edit.get("start"), edit.get("count")
    if type(start) is not int or type(count) is not int or start < 0 or count < 1:
        raise ValueError("The flat slice requires a nonnegative start and positive count")
    if start + count > math.prod(catalog[edit["tensor"]]["shape"]):
        raise ValueError("Weight slice exceeds tensor shape")
    value = edit.get("value")
    if type(value) not in (int, float) or not -sys.float_info.max <= value <= sys.float_info.max:
        raise ValueError("Weight operation requires a finite value")
    if (
        edit.get("op") not in ("scale", "add", "set")
        or not isinstance(edit.get("reason"), str)
        or not edit["reason"].strip()
    ):
        raise ValueError("Specify add, scale or set and explain the intervention")


def sample_slice(path, tensor, start, count):
    offset, meta = header(path)
    query = dict(tensor=tensor, start=start, count=count, op="add", value=0, reason="inspect")
    validate(query, meta)
    if count > 128:
        raise ValueError("Inspect up to 128 elements at a time")
    desc = meta[tensor]
    dtype = np.dtype(DTYPES[desc["dtype"]])
    with path.open("rb") as stream:
        stream.seek(offset + desc["data_offsets"][0] + start * dtype.itemsize)
        sample = np.frombuffer(stream.read(count * dtype.itemsize), dtype=dtype).astype(float)
    return [float(x) if np.isfinite(x) else None for x in sample]


def file_hash(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def transform(values, edit):
    if edit["op"] == "scale":
        return values * edit["value"]
    if edit["op"] == "add":
        return values + edit["value"]
    if edit["op"] == "set":
        return values * 0 + edit["value"]
    raise ValueError("Unknown weight operation")


def preview(files, catalog, edits):
    """Show the first four values per edit, including overlapping earlier operations."""
    for i, edit in enumerate(edits):
        validate(edit, catalog)
        tensor, start = edit["tensor"], edit["start"]
        entry = catalog[tensor]
        count = min(4, edit["count"])
        values = np.array(sample_slice(files[entry["file"]], tensor, start, count), dtype=np.float64)
        positions = np.arange(start, start + count)
        for previous in edits[: i + 1]:
            if previous["tensor"] != tensor:
                continue
            lo = previous["start"]
            mask = (positions >= lo) & (positions < lo + previous["count"])
            before = values.tolist()
            with np.errstate(over="ignore", invalid="ignore"):
                values[mask] = transform(values[mask], previous).astype(DTYPES[entry["dtype"]])
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite value in proposed edit preview")
        yield before, values.tolist()


def apply(path, edit, device="cpu"):
    offset, meta = header(path)
    validate(edit, meta)
    entry = meta[edit["tensor"]]
    dtype = np.dtype(DTYPES[entry["dtype"]])
    offset += entry["data_offsets"][0] + edit["start"] * dtype.itemsize
    values = np.memmap(path, mode="r+", dtype=dtype, offset=offset, shape=(edit["count"],))
    prior = hashlib.sha256()
    post = hashlib.sha256()
    before = values[:4].astype(float).tolist()
    changed = 0
    delta2 = peak = 0.0
    for i in range(0, len(values), BLOCK):
        target = values[i : i + BLOCK]
        original = target.astype(np.float64)
        if not np.isfinite(original).all():
            raise ValueError("Nonfinite input weights")
        prior.update(target.tobytes())
        x = original
        if device == "cuda":
            import torch

            x = torch.from_numpy(original).to("cuda")
        result = transform(x, edit)
        if device == "cuda":
            result = result.cpu().numpy()
        with np.errstate(over="ignore", invalid="ignore"):
            rounded = result.astype(dtype)
        delta = rounded.astype(float) - original
        if not np.isfinite(delta).all():
            raise ValueError("Edit overflows the checkpoint dtype")
        target[:] = rounded
        post.update(target.tobytes())
        changed += int(np.count_nonzero(delta))
        peak = max(peak, float(np.max(np.abs(delta))))
        delta2 += float(np.dot(delta, delta))
    values.flush()
    return dict(
        changed=changed,
        max_abs_delta=peak,
        l2_delta=math.sqrt(delta2),
        before=before,
        after=values[:4].astype(float).tolist(),
        before_sha256=prior.hexdigest(),
        after_sha256=post.hexdigest(),
        file_sha256=file_hash(path),
    )


if __name__ == "__main__":
    task = json.load(sys.stdin)
    print(json.dumps(apply(Path(task["file"]), task["edit"], "cuda"), allow_nan=False))
