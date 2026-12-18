# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

"""Local reproducible weight edits; optional forward-pass validation on a real miniature GPT-2."""

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from . import hub, weights, workflow
from .storage import HOME, read, save


class LocalWorker:
    def __init__(self, files):
        self.files = dict(files)

    def edit(self, shard, edit, destination):
        shutil.copyfile(self.files[shard], destination)
        audit = weights.apply(destination, edit)
        return audit


def run():
    directory = HOME / "demos"
    directory.mkdir(parents=True, exist_ok=True)
    session = Path(tempfile.mkdtemp(prefix="local-", dir=directory))
    shard = "model.safetensors"
    tensor = "example.layers.0.bias"
    path = session / shard
    save_file({tensor: np.zeros(4, dtype=np.float32)}, path)
    files = {shard: path}
    save(session / "inventory.json", weights.inspect(files))
    edits = [
        dict(tensor=tensor, start=i, count=1, op="add", value=0.25, reason="Probe this coordinate")
        for i in (1, 3)
    ]
    state = dict(
        name="Local checkpoint demonstration",
        patient="synthetic four-element tensor",
        revision=weights.file_hash(path),
        output="local only",
        goal="Exercise edit, pause and resume",
        surgeon={"provider": "offline", "model": "deterministic fixture"},
        files={shard: str(path)},
        steps=[],
        plan=dict(
            hypothesis="Only the two selected elements should change.",
            evidence="Constructed test input.",
            edits=edits,
        ),
    )
    workflow.apply_steps(session, state, LocalWorker(files), lambda: len(state["steps"]) == 1)
    state = read(session / "session.json")
    workflow.apply_steps(session, state, LocalWorker(hub.current_files(state)), lambda: False)
    workflow.audit_report(session, state)
    from safetensors.numpy import load_file

    actual = load_file(hub.current_files(state)[shard])[tensor]
    np.testing.assert_array_equal(actual, [0, 0.25, 0, 0.25])
    return f"Verified two edits across pause/resume. Final weights {actual.tolist()}\nReport {session / 'report.md'}"


def smoke():
    import torch

    from .patient import generate, load

    torch.set_num_threads(2)
    ident = "hf-internal-testing/tiny-random-gpt2"
    revision = "71034c5d8bde858ff824298bdedc65515b97d2b9"
    root = HOME / "validation"
    root.mkdir(parents=True, exist_ok=True)
    manifest = read(root / "patient.json")
    if (
        not manifest
        or manifest["revision"] != revision
        or not all(Path(p).is_file() for p in manifest["files"].values())
    ):
        _, files = hub.snapshot(ident, None, revision)
        manifest = dict(patient=ident, revision=revision, files=files)
        save(root / "patient.json", manifest)
    with tempfile.TemporaryDirectory(dir=root) as directory:
        patient = Path(directory)
        for name, src in manifest["files"].items():
            shutil.copyfile(src, patient / name)
        cat = weights.inspect({n: patient / n for n in manifest["files"]})
        tok, model = load(patient, "cpu")
        prompt = "The workshop opens"
        sample = tok(prompt, return_tensors="pt")
        with torch.inference_mode():
            before = model(**sample).logits[0, -1].clone()
        original = generate(tok, model, prompt, tokens=8, trace=True)
        tensor = "transformer.ln_f.bias"
        edit = dict(
            tensor=tensor, start=0, count=1, op="add", value=4, reason="Check last-layer response"
        )
        audit = weights.apply(patient / cat[tensor]["file"], edit)
        tok, model = load(patient, "cpu")
        with torch.inference_mode():
            after = model(**sample).logits[0, -1]
        edited = generate(tok, model, prompt, tokens=8, trace=True)
        diff = float((after - before).abs().max())
        if audit["changed"] != 1 or not diff > 0:
            raise AssertionError("Expected a measured weight and logit change")
        result = dict(
            patient=ident,
            revision=revision,
            editable_tensors=len(cat),
            edit=edit,
            audit=audit,
            original=original,
            edited=edited,
            max_abs_logit_change=diff,
        )
        save(root / "smoke.json", result)
        return json.dumps(result, indent=2)


if __name__ == "__main__":
    print(smoke())
