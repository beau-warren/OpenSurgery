# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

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
PROJECTION_HELP = (
    ' A 2D matrix also supports {"tensor":"...", "op":"project_out", "columns":[2,7], '
    '"basis":[2,7,9], "value":0.5, "reason":"..."}. Omit start and count. '
    "For each selected column w, subtract value * u * (u.T @ w), where u is the normalized "
    "mean of the original basis columns. Use a gain in [0,6]. Above 1 reverses the component, "
    "so first test smaller gains and unrelated controls. Use 1–128 unique zero-based "
    "indices in each list and only one operation on this matrix per combined intervention."
)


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
    if "project_out" in (a["op"], b["op"]):
        return a["tensor"] == b["tensor"]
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


def notebook_inventory(catalog, files, mounts=None):
    """Validate shards on the host. Send workers only the selected tensor ranges."""
    # Even opening a safetensors header with safe_open can map the whole shard,
    # which commonly exceeds the address-space limit of either CPU interpreter.
    headers = {}
    inventory = {}
    for name, desc in catalog.items():
        file = desc.get("file")
        if file not in files or not file.endswith(".safetensors"):
            continue
        if file not in headers:
            path = Path(files[file]).resolve(strict=True)
            headers[file] = (mounts[file] if mounts is not None else str(path), *header(path))
        source, base, entries = headers[file]
        entry = entries.get(name)
        if (not entry or entry["dtype"] not in DTYPES or entry["dtype"] != desc["dtype"]
                or entry["shape"] != desc["shape"]):
            raise ValueError("Notebook tensor differs from the inspected checkpoint")
        inventory[name] = (source, base + entry["data_offsets"][0], entry["dtype"], entry["shape"])
    return inventory


def read_tensor(spec, start=0, stop=None, *, keep_double=False):
    """Copy original rows into a private array, converting a bounded block at a time."""
    path, offset, kind, shape = spec
    rows = shape[0] if shape else 1
    stop = rows if stop is None else stop
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= rows:
        raise ValueError(f"Choose row bounds 0 <= start < stop <= {rows}")
    dtype = np.dtype(DTYPES[kind])
    width = math.prod(shape[1:])
    count = (stop - start) * width
    result = np.empty(count, dtype=np.float64 if keep_double and kind == "F64" else np.float32)
    with open(path, "rb") as source:
        source.seek(offset + start * width * dtype.itemsize)
        for pos in range(0, count, BLOCK):
            size = min(BLOCK, count - pos)
            block = np.fromfile(source, dtype=dtype, count=size)
            if block.size != size:
                raise ValueError("Checkpoint changed or truncated while reading tensor")
            result[pos : pos + size] = block
    return result.reshape((stop - start, *shape[1:]) if shape else ())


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
    if edit.get("op") == "project_out":
        shape = catalog[edit["tensor"]]["shape"]
        if len(shape) != 2 or not 0 <= value <= 6:
            raise ValueError("Projection requires a 2D tensor and a gain between 0 and 6")
        if "direction" in edit:
            vector = edit["direction"]
            if ("basis" in edit or not isinstance(vector, list) or not 0 < len(vector) == shape[0] <= 16384
                    or any(type(x) not in (float, int) or not -1e30 <= x <= 1e30 for x in vector)
                    or max(map(abs, vector)) < 1e-30):
                raise ValueError("Use a single finite nonzero direction matching the matrix rows")
        for key in (("columns",) if "direction" in edit else ("columns", "basis")):
            indices = edit.get(key)
            if (not isinstance(indices, list) or not 1 <= len(indices) <= 128
                    or any(type(i) is not int or not 0 <= i < shape[1] for i in indices)
                    or len(set(indices)) != len(indices) or shape[0] * len(indices) > 1048576):
                raise ValueError(f"Invalid {key}. Select 1–128 distinct columns up to 1,048,576 values")
        if start != 0 or count != shape[0] * len(edit["columns"]):
            raise ValueError("Projection shape does not match the selected columns")
    if (
        edit.get("op") not in ("scale", "add", "set", "project_out")
        or not isinstance(edit.get("reason"), str)
        or not edit["reason"].strip()
    ):
        raise ValueError("Specify add, scale, set or project_out and explain the intervention")


def prepare(edit, catalog):
    keys = ["tensor", "start", "count", "op", "value", "reason"]
    if isinstance(edit, dict) and edit.get("op") == "project_out":
        name = edit.get("tensor")
        if not isinstance(name, str) or name not in catalog or not isinstance(edit.get("columns"), list):
            raise ValueError("Choose a matrix and list of columns")
        shape = catalog[name]["shape"]
        if len(shape) != 2:
            raise ValueError("Choose a 2D matrix")
        edit = dict(edit, start=0, count=shape[0] * len(edit["columns"]))
        keys.extend(["columns", "direction" if "direction" in edit else "basis"])
    validate(edit, catalog)
    return {k: edit[k] for k in keys}


def location(edit):
    if edit["op"] == "project_out":
        if "direction" in edit:
            return f"columns {edit['columns']} · notebook direction {direction_id(edit)[:16]}"
        return f"columns {edit['columns']} · basis {edit['basis']}"
    return f"[{edit['start']}:{edit['start'] + edit['count']}]"


def direction_id(edit):
    return hashlib.sha256(np.asarray(edit["direction"], dtype="<f8").tobytes()).hexdigest()


def direction(edit):
    return np.asarray(edit["direction"], dtype=np.float64)[:, None]


def project(selected, basis, gain):
    """Same ordered FP64 reduction on the worker for rehearsal and checkpoint writing."""
    # Advanced indexing on a memory map can give Fortran strides, while a
    # gathered parameter is row-major. Keep NumPy's reduction order identical.
    x = np.ascontiguousarray(selected, dtype=np.float64)
    u = np.ascontiguousarray(basis, dtype=np.float64).mean(axis=1, keepdims=True)
    length = math.sqrt(float((u * u).sum()))
    if not np.isfinite(length) or length == 0:
        raise ValueError("Projection basis has no finite nonzero mean direction")
    u /= length
    result = x - gain * u * (u * x).sum(axis=0, keepdims=True)
    if not np.isfinite(result).all():
        raise ValueError("Projection produced nonfinite values")
    return result


def projection_hash(before, after):
    digest = hashlib.sha256(before.tobytes())
    digest.update(after.tobytes())
    return digest.hexdigest()


def projected(path, edit, mode):
    offset, meta = header(path)
    validate(edit, meta)
    entry = meta[edit["tensor"]]
    matrix = np.memmap(path, mode=mode, dtype=DTYPES[entry["dtype"]],
                       offset=offset + entry["data_offsets"][0], shape=tuple(entry["shape"]))
    selected = matrix[:, edit["columns"]]
    source = direction(edit) if "direction" in edit else matrix[:, edit["basis"]]
    result = project(selected, source, edit["value"]).astype(matrix.dtype)
    if not np.isfinite(result.astype(float)).all():
        raise ValueError("Projection overflows the checkpoint dtype")
    if "expected_projection" in edit and projection_hash(selected, result) != edit["expected_projection"]:
        raise ValueError("Projected values differ from the validated trial. Check the checkpoint and model dtype.")
    return matrix, selected, result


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
        if edit["op"] == "project_out":
            _, old, new = projected(files[entry["file"]], edit, "r")
            yield old.ravel()[:4].astype(float).tolist(), new.ravel()[:4].astype(float).tolist()
            continue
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
    if edit["op"] == "project_out":
        matrix, old, new = projected(path, edit, "r+")
        delta = new.astype(float) - old.astype(float)
        matrix[:, edit["columns"]] = new
        matrix.flush()
        return dict(changed=int(np.count_nonzero(delta)), max_abs_delta=float(np.abs(delta).max()),
                    l2_delta=float(np.linalg.norm(delta)), before=old.ravel()[:4].astype(float).tolist(),
                    after=new.ravel()[:4].astype(float).tolist(),
                    before_sha256=hashlib.sha256(old.tobytes()).hexdigest(),
                    after_sha256=hashlib.sha256(new.tobytes()).hexdigest(), file_sha256=file_hash(path))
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
