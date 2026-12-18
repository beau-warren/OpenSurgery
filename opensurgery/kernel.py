# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

"""CPU NumPy kernel entry point. Only the isolated notebook runner starts this file."""

import ast
import contextlib
import io
import json
import resource
import sys
from pathlib import Path


def serve():
    import numpy as np
    import traces
    import weights

    config = json.loads(sys.stdin.readline())
    inventory = config["inventory"]
    positions = {name: i for i, name in enumerate(sorted(inventory))}
    edits = {}

    def load_original(name, start=0, stop=None):
        if len(reads) < report_limit and name not in reads:
            # Only the inventory index crosses the progress channel.
            print(json.dumps({"reading": positions[name]}), file=sys.__stdout__, flush=True)
            reads.add(name)
        return weights.read_tensor(inventory[name], start, stop)

    def load(name):
        result = load_original(name)
        for edit in edits.get(name, []):
            if edit["op"] == "project_out":
                source = (
                    weights.direction(edit)
                    if "direction" in edit
                    else result[:, edit["basis"]]
                )
                cols = edit["columns"]
                result[:, cols] = weights.project(
                    result[:, cols], source, edit["value"]
                )
            else:
                segment = result.ravel()[edit["start"] : edit["start"] + edit["count"]]
                segment[:] = weights.transform(segment.astype(float), edit)
        return result

    def save_edit(edit):
        item = dict(edit)
        name = item["tensor"]
        if name not in inventory:
            raise ValueError("Choose an inventory tensor")
        for key in ("columns", "basis", "direction"):
            if key in item:
                item[key] = np.asarray(item[key]).tolist()
        edits[name] = [item]

    def read_pass(number):
        if type(number) is not int or number < 1:
            raise ValueError("Use a positive pass number")
        return traces.unpack(json.loads(Path(f"/results/{number}.json").read_text()))

    def edited():
        return list(edits)

    def drop_edit(name):
        edits.pop(name, None)

    def set_inputs(inputs, labels=None):
        batch.clear()
        batch["inputs"] = list(inputs)
        if labels is not None:
            batch["labels"] = list(labels)

    batch = {}
    scope = dict(
        np=np,
        NAMES=sorted(inventory),
        load=load,
        tensor=load,
        load_original=load_original,
        save_edit=save_edit,
        drop_edit=drop_edit,
        edited=edited,
        read_pass=read_pass,
        rank_writers=traces.rank_writers,
        matched_control=traces.matched_control,
        set_inputs=set_inputs,
        practice=config["practice"],
        topk=lambda x, k: np.argsort(-np.asarray(x), kind="stable")[:k],
        norm=np.linalg.norm,
        cosine=lambda x, y: np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)),
        svd=lambda x: np.linalg.svd(x, full_matrices=False),
    )
    print('{"ready":true}', flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        report_limit = req.get("report_reads", 0)
        reads = set()
        edits.clear()
        batch.clear()
        for e in req["draft"]:
            edits.setdefault(e["tensor"], []).append(e)
        output = io.StringIO()
        try:
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                tree = ast.parse(req["source"], filename="<notebook>")
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    last = tree.body.pop()
                    exec(compile(tree, "<notebook>", "exec"), scope)
                    value = eval(
                        compile(ast.Expression(last.value), "<notebook>", "eval"), scope
                    )
                    if value is not None:
                        print(repr(value))
                    # Do not keep an unassigned output array alive across later cells.
                    del value
                else:
                    exec(compile(tree, "<notebook>", "exec"), scope)
            response = dict(
                output=output.getvalue()[:6000],
                draft=[e for group in edits.values() for e in group],
            )
            if batch:
                response["batch"] = batch
            result = json.dumps(response, allow_nan=False)
        except MemoryError:
            result = json.dumps(dict(error=(
                "Notebook memory limit reached. Delete unused arrays with del and read fewer "
                "rows using load_original(name, start, stop). The saved checkpoint is unchanged."
            )))
        except Exception as error:
            result = json.dumps(
                dict(error=(type(error).__name__ + " · " + str(error))[:600])
            )
        print(result, flush=True)


if __name__ == "__main__":
    if sys.argv != ["/tools/kernel.py"] or not Path("/tools/weights.py").is_file():
        raise SystemExit("Only available inside the OpenSurgery notebook sandbox")
    for kind, value in [
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_AS, 1536 << 20),
        (resource.RLIMIT_FSIZE, 8 << 20),
        (resource.RLIMIT_NOFILE, 96),
        (resource.RLIMIT_NPROC, 1),
        (resource.RLIMIT_CPU, 3600),
    ]:
        resource.setrlimit(kind, (value, value))
    sys.path[:0] = ["/tools", "/packages"]
    serve()
