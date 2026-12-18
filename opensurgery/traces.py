# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

"""Bounded multi-layer summaries shared by the controller, worker and CPU notebook."""

import base64
import re
from contextlib import ExitStack, contextmanager

import numpy as np


def options(raw):
    if not isinstance(raw, dict) or set(raw) - {"layers", "mlp", "start", "stop"}:
        raise ValueError("Use activations with layers, mlp, start and stop")
    layers = raw.get("layers")
    if (
        not isinstance(layers, list)
        or not 1 <= len(layers) <= 16
        or any(type(n) is not int or not 0 <= n < 2048 for n in layers)
        or len(set(layers)) != len(layers)
    ):
        raise ValueError("Select 1–16 distinct zero-based transformer blocks")
    mlp = raw.get("mlp", True)
    start, stop = raw.get("start", 0), raw.get("stop", 8192)
    if (
        type(mlp) is not bool
        or type(start) is not int
        or type(stop) is not int
        or not 0 <= start < stop <= 32768
    ):
        raise ValueError("Use a boolean mlp and 0 <= start < stop <= 32768")
    return dict(layers=layers, mlp=mlp, start=start, stop=stop)


def pack(vector):
    """Keep pass JSON compact even when the checkpoint has very wide MLPs."""
    return base64.b64encode(
        vector.cpu().numpy().astype("<f4", copy=False).tobytes()
    ).decode("ascii")


def check_size(catalog, spec):
    """Estimate the dense vectors before spending any GPU time."""
    config = spec["activations"]
    layers = set(config["layers"])
    sizes = {}
    for name, entry in catalog.items():
        match = re.search(
            r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.mlp\.(down_proj|c_proj)\.weight$",
            name,
        )
        if match and int(match[1]) in layers and len(entry["shape"]) == 2:
            a, b = entry["shape"]
            sizes[int(match[1])] = (
                a + b if config["mlp"] else (a if match[2] == "down_proj" else b)
            )
    if config["mlp"] and sizes.keys() != layers:
        raise ValueError(
            "Choose blocks with dense MLP output matrices or set mlp to false"
        )
    per_input = 2 * sum(sizes.values()) * 4 * 4 // 3
    if spec["model"] == "both":
        per_input *= 2
    if per_input * len(spec["inputs"]) > 48 << 20:
        raise ValueError(
            "Vectors alone exceed 48 MiB. Use fewer layers or examples, or set mlp to false."
        )


def vectors(row, config, generated, decode=False):
    """Check the worker response. Decode in place only for read_pass in the notebook."""
    data = row.get("activations")
    if not isinstance(data, dict) or set(data) != {str(n) for n in config["layers"]}:
        raise ValueError("Incomplete activation data. Rebuild the patient worker.")
    # Cached decoding consumes the prompt and all generated tokens except the last.
    length = row["generated_tokens"] - 1 if generated else len(row["token_ids"])
    count = max(0, min(length, config["stop"]) - config["start"])
    for stats in data.values():
        if not isinstance(stats, dict) or stats.get("count") != count:
            raise ValueError("Inconsistent activation window")
        for prefix in ("", "mlp_") if config["mlp"] else ("",):
            size = None
            for key in ("last", "mean") if count else ("last",):
                name = prefix + key
                raw = stats.get(name)
                if not isinstance(raw, str) or len(raw) > 350000:
                    raise ValueError("Missing or oversized activation vector")
                v = np.frombuffer(base64.b64decode(raw, validate=True), dtype="<f4")
                if (
                    not 0 < v.size <= 65536
                    or not np.isfinite(v).all()
                    or size not in (None, v.size)
                ):
                    raise ValueError("Invalid activation vector")
                size = v.size
                if decode:
                    stats[name] = v


def unpack(result):
    if "activations" in result:
        for side in ("original", "edited"):
            for row in result.get(side, []):
                vectors(
                    row,
                    result["activations"],
                    result["type"] == "generate",
                    decode=True,
                )
    return result


class Window:
    """Accumulate on device. Never retain a sequence of hidden states."""

    def __init__(self, config, generated):
        self.start, self.stop = config["start"], config["stop"]
        self.generated = generated
        self.last = self.total = None
        self.seen = self.count = 0

    def add(self, hidden):
        import torch

        if hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[-1] > 65536:
            raise ValueError("Unsupported activation shape. Use one dense sequence.")
        if not self.generated and self.last is not None:
            # Ignore a second forward used only to extract attention maps.
            return
        if self.last is None:
            self.last = hidden[0, -1].detach().to(dtype=torch.float32, copy=True)
            if self.generated:
                return
        length = hidden.shape[1]
        a, b = max(0, self.start - self.seen), min(length, self.stop - self.seen)
        self.seen += length
        if b > a:
            chunk = hidden[0, a:b].sum(0, dtype=torch.float32)
            if self.total is None:
                self.total = chunk
            else:
                self.total.add_(chunk)
            self.count += b - a

    def output(self, prefix):
        if self.last is None:
            raise ValueError("This block emitted no activations")
        result = {prefix + "last": pack(self.last), "count": self.count}
        if self.count:
            result[prefix + "mean"] = pack(self.total / self.count)
        return result


@contextmanager
def capture(model, config, generated):
    """Read block outputs before final normalization and inputs to dense MLP output projections."""
    blocks = {}
    for name, module in model.named_modules():
        match = re.search(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)$", name)
        if match and int(match[1]) in config["layers"]:
            index = int(match[1])
            if index in blocks:
                raise ValueError("Ambiguous transformer block numbering")
            blocks[index] = module
    result = {}
    bins = {}
    with ExitStack() as hooks:
        for n in config["layers"]:
            block = blocks.get(n)
            if block is None:
                raise ValueError(f"Missing transformer block {n}")
            residual = Window(config, generated)
            bins[n] = {"": residual}

            def after(module, inputs, output, window=residual):
                window.add(output[0] if isinstance(output, tuple) else output)

            hooks.callback(block.register_forward_hook(after).remove)
            if config["mlp"]:
                mlp = getattr(block, "mlp", None)
                down = getattr(mlp, "down_proj", None)
                if down is None:
                    down = getattr(mlp, "c_proj", None)
                if down is None:
                    raise ValueError(f"No dense MLP in block {n}. Set mlp to false.")
                bins[n]["mlp_"] = units = Window(config, generated)

                def before(module, inputs, window=units):
                    window.add(inputs[0])

                hooks.callback(down.register_forward_pre_hook(before).remove)
        yield result
    for n, windows in bins.items():
        result[str(n)] = {}
        for prefix, window in windows.items():
            result[str(n)].update(window.output(prefix))


def rank_writers(data, layer, failing, successful, weight, k=64, field="mean"):
    """Estimate a failure direction and rank columns by their contribution to the contrast."""
    indices = list(failing) + list(successful)
    if (
        field not in ("last", "mean")
        or len(failing) != len(successful)
        or len(failing) < 2
        or any(type(i) is not int or not 0 <= i < len(data) for i in indices)
        or len(set(indices)) != len(indices)
    ):
        raise ValueError(
            "Use two or more disjoint, matched failure/success pairs and field last or mean"
        )
    try:
        rows = [data[i]["activations"][str(layer)] for i in indices]

        def contrast(key):
            points = np.stack([r[key] for r in rows]).astype(np.float64)
            return (points[: len(failing)] - points[len(failing) :]).mean(axis=0)

        direction = contrast(field)
        units = contrast("mlp_" + field)
    except KeyError as exc:
        raise ValueError(
            "Missing MLP trace or empty window. Try field='last'."
        ) from exc
    norm = np.linalg.norm(direction)
    if (
        not np.isfinite(norm)
        or norm == 0
        or weight.shape != (direction.size, units.size)
    ):
        raise ValueError(
            "Need a nonzero contrast and a [hidden, neurons] output matrix"
        )
    if type(k) is not int or not 1 <= k <= min(128, units.size):
        raise ValueError("Choose 1–128 available MLP columns")
    direction /= norm
    # Keep the full checkpoint matrix at its original precision on small hosts.
    scores = units * (direction.astype(np.float32) @ weight)
    columns = np.argsort(-scores, kind="stable")[:k]
    return direction, columns, scores[columns]


def matched_control(weight, columns, direction, gain, seed=42):
    """Random orthogonal direction with equal pre-rounding update norm on the same columns."""
    u = np.asarray(direction, dtype=np.float64)
    cols = np.asarray(columns)
    if (
        u.shape != (weight.shape[0],)
        or u.size < 2
        or not np.isfinite(u).all()
        or not np.linalg.norm(u)
        or not 0 < gain <= 6
        or cols.ndim != 1
        or cols.dtype.kind not in "ui"
        or not 1 <= cols.size <= 128
        or np.unique(cols).size != cols.size
        or cols.min() < 0
        or cols.max() >= weight.shape[1]
    ):
        raise ValueError(
            "Choose a nonzero direction, valid columns and a positive gain"
        )
    u = u / np.linalg.norm(u)
    selected = weight[:, cols].astype(np.float64)
    magnitude = gain * np.linalg.norm(u @ selected)
    rng = np.random.default_rng(seed)
    for _ in range(32):
        v = rng.standard_normal(u.size)
        v -= u * (u @ v)
        if np.linalg.norm(v) < 1e-10:
            continue
        v /= np.linalg.norm(v)
        projected = np.linalg.norm(v @ selected)
        if projected > 0 and 0 < magnitude / projected <= 6:
            return v, float(magnitude / projected)
    raise ValueError(
        "No norm match within the gain limit. Report the mismatch or test a lower dose."
    )
