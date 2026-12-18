# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

"""Offline planted-direction benchmark. Uses a synthetic linear layer and no accounts."""

import json
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from . import lab, weights


def run():
    seed = 2026
    rng = np.random.default_rng(seed)
    name = "block.mlp.down_proj.weight"
    # Eight columns contain a common nuisance direction. The clean component
    # has zero mean on this group. Other columns include the classification signal.
    basis, _ = np.linalg.qr(rng.normal(size=(32, 32)))
    readout = basis[:, 0]
    clean = rng.normal(scale=0.08, size=(32, 64))
    planted = rng.choice(63, size=8, replace=False)
    clean[:, planted] -= clean[:, planted].mean(axis=1, keepdims=True)
    clean[:, planted] -= np.outer(readout, readout @ clean[:, planted])
    clean[:, -1] = readout
    noisy = clean.copy()
    noisy[:, planted] += 2 * readout[:, None]

    with tempfile.TemporaryDirectory(prefix="os-direction-") as tmp:
        path = Path(tmp) / "layer.safetensors"
        save_file({name: noisy}, path)
        files = {path.name: path}
        catalog = weights.inspect(files)
        query = dict(
            python=f"W = tensor('{name}')\ntopk(norm(W, axis=0), 8)",
            purpose="Locate eight unusual output columns without seeing test inputs",
        )
        result = lab.cell(query, [], catalog, files)
        if "error" in result:
            raise RuntimeError(result["error"])
        indices = result["result"]
        edit = weights.prepare(
            dict(
                tensor=name,
                op="project_out",
                columns=indices,
                basis=indices,
                value=1.0,
                reason="Remove the shared direction",
            ),
            catalog,
        )
        before, after = next(weights.preview(files, catalog, [edit]))
        audit = weights.apply(path, edit)
        if (before, after) != (audit["before"], audit["after"]):
            raise RuntimeError("Preview and saved weights differ")
        edited = load_file(path)[name]

    # Generate the evaluation set after freezing the operation. Match each
    # target with the same input with the nuisance features turned off.
    labels = np.tile([-1.0, 1.0], 64)
    controls = np.zeros((64, len(labels)))
    controls[-1] = labels
    targets = controls.copy()
    targets[planted] = rng.uniform(0.5, 1.5, size=(len(planted), len(labels)))

    def correct(matrix, batch):
        return int(np.sum(np.sign(readout @ matrix @ batch) == labels))

    report = dict(
        seed=seed,
        pairs=len(labels),
        recovered=len(set(indices) & set(planted)),
        changed=audit["changed"],
        target_correct=[correct(w, targets) for w in (noisy, edited)],
        control_correct=[correct(w, controls) for w in (noisy, edited)],
        max_error=float(np.abs(edited - clean).max()),
    )
    if (
        report["recovered"] != 8
        or report["max_error"] > 1e-10
        or report["target_correct"] != [64, 128]
        or report["control_correct"] != [128, 128]
    ):
        raise RuntimeError(f"Planted-direction benchmark failed: {report}")
    return report


if __name__ == "__main__":
    print("Synthetic linear layer · correct counts before and after projection")
    print(json.dumps(run(), indent=2))
