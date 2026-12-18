# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

"""Read-only paired measurements in the patient container."""

import json
import re
import sys
from contextlib import ExitStack, contextmanager

import torch
import transformers

if __package__:
    from . import patient, traces, weights
else:
    import patient
    import traces
    import weights


def projections(model):
    """Inputs to output projections are concatenated heads or post-activation MLP units."""
    heads = getattr(model.config, "num_attention_heads", None)
    for name, module in model.named_modules():
        if name.endswith((".self_attn.o_proj", ".attn.c_proj")) and heads:
            yield name, module, "head"
        elif name.endswith((".mlp.down_proj", ".mlp.c_proj")):
            yield name, module, "neuron"


def attention_map(tokenizer, model, batch, projection, index):
    """Supplementary final-query attention. Keep the patch experiment on the original backend."""
    match = re.search(r"\.(?:layers|h)\.(\d+)\.", projection)
    if not match or batch.input_ids.shape[1] > 256:
        return []
    config = model.config
    previous = getattr(config, "_attn_implementation", None)
    try:
        config._attn_implementation = "eager"
        output = model(**batch, use_cache=False, output_attentions=True)
        if not output.attentions:
            return []
        layer = output.attentions[int(match[1])]
        if layer is None:
            return []
        scores = layer[0, index, -1].float()
        return [dict(position=i, token=tokenizer.decode(batch.input_ids[0, i:i+1])[:80],
                     mass=float(scores[i])) for i in scores.topk(min(8, scores.numel())).indices.tolist()]
    except (IndexError, AttributeError, NotImplementedError, TypeError, ValueError):
        return []
    finally:
        config._attn_implementation = previous


@torch.inference_mode()
def patch_pair(tokenizer, model, prompts, spec):
    """Swap one final-position activation in each direction and measure a signed token margin."""
    name, index = spec["projection"], spec["index"]
    selected = next(((m, k) for n, m, k in projections(model) if n == name), None)
    if selected is None or type(index) is not int or index < 0:
        raise ValueError("Unknown projection or component index")
    module, kind = selected
    batches = [patient.prepare_input(tokenizer, model, p, 2048)[0] for p in prompts]
    labels = spec.get("tokens", [])
    ids = [tokenizer.encode(t, add_special_tokens=False) for t in labels]
    if ids and (len(ids) != 2 or any(len(t) != 1 for t in ids) or ids[0] == ids[1]):
        raise ValueError("Patch labels must be two distinct single tokens. Omit tokens for auto selection")
    activations = []

    def snapshot(_, inputs):
        activations.append(inputs[0][0, -1].clone())

    def logits(batch):
        return model(**batch, use_cache=False).logits[0, -1].float().clone()

    with module.register_forward_pre_hook(snapshot):
        original = [logits(batch) for batch in batches]
    if len(activations) != 2:
        raise ValueError("Expected exactly one projection call per prompt")
    num = activations[0].numel()
    heads = model.config.num_attention_heads if kind == "head" else num
    width, remainder = divmod(num, heads)
    if remainder or index >= heads or not width:
        raise ValueError("Component index outside projection width")
    span = slice(index * width, (index + 1) * width)
    if ids:
        a, b = (t[0] for t in ids)
    else:
        a = int(original[0].argmax())
        b = next(i for i in original[1].topk(2).indices.tolist() if i != a)
    if max(a, b) >= len(original[0]):
        raise ValueError("Label exceeds the output vocabulary")

    def margin(scores):
        return float(scores[a] - scores[b])

    def replace(_, inputs):
        values = inputs[0].clone()
        values[0, -1, span] = donor[span]
        return (values, *inputs[1:])

    rows = []
    for i, batch in enumerate(batches):
        donor = activations[1 - i]
        with module.register_forward_pre_hook(replace):
            patched = logits(batch)
        clean = margin(original[i])
        if not torch.equal(logits(batch), original[i]):
            raise RuntimeError("Patch restoration failed to reproduce the original logits")
        attention = attention_map(tokenizer, model, batch, name, index) if kind == "head" else []
        rows.append(dict(before=clean, after=margin(patched), delta=margin(patched)-clean,
                         attention=attention))
    return dict(projection=name, index=index, kind=kind, width=width, token_ids=[a, b],
                labels=[tokenizer.decode([t])[:80] for t in (a, b)], automatic_labels=not ids,
                directions=rows, restored=True)


def trace_prompt(model, batch):
    activations = {}

    def capture(name):
        def record(module, inputs):
            activations[name] = inputs[0][0, -1].detach().clone().float()

        return record

    with ExitStack() as stack:
        for name, module, _ in projections(model):
            stack.callback(module.register_forward_pre_hook(capture(name)).remove)
        out = model(**batch, output_hidden_states=True, use_cache=False)
    rms = torch.stack([h[0, -1].float().square().mean().sqrt() for h in out.hidden_states])
    return activations, rms.tolist(), out.logits[0, -1].float().clone()


def contrasts(model, left, right, region=None):
    # Compare components at the final prompt token, before any answer was generated.
    ranked = {"head": [], "neuron": []}
    for name, module, kind in projections(model):
        if region is not None and name not in region:
            continue
        if name not in left or name not in right:
            continue
        width = 1
        if kind == "head":
            width, remainder = divmod(left[name].numel(), model.config.num_attention_heads)
            if remainder or not width:
                continue
        diff = (left[name] - right[name]).reshape(-1, width)
        scores = diff.square().mean(dim=1).sqrt()
        if region is not None:
            skip = region[name]
            if any(type(i) is not int or not 0 <= i < scores.numel() for i in skip):
                raise ValueError("Invalid regional exclusion")
            if skip:
                scores[skip] = -1
        score, index = scores.max(dim=0)
        if score.item() < 0:
            continue
        ranked[kind].append(
            {
                "kind": kind,
                "projection": name,
                "index": index.item(),
                "width": width,
                "weight_input_axis": 1 if isinstance(module, torch.nn.Linear) else 0,
                "rms_difference": score.item(),
            }
        )
    # Keep distinct layers represented without another forward pass.
    return [
        c for group in ranked.values() for c in sorted(group, key=lambda c: -c["rms_difference"])[:4]
    ]


@contextmanager
def ablate(model, candidate, *others):
    name = candidate["projection"]
    module = dict(model.named_modules())[name]
    ranges = []
    for item in (candidate, *others):
        width = item["width"]
        start = item["index"] * width
        if start < 0 or width < 1 or (start, start + width) in ranges:
            raise ValueError("Invalid or duplicate activation range")
        ranges.append((start, start + width))

    def mask(module, inputs):
        values = inputs[0].clone()
        for start, end in ranges:
            if end > values.shape[-1]:
                raise ValueError("Activation range exceeds projection width")
            values[..., start:end] = 0
        return (values, *inputs[1:])

    hook = module.register_forward_pre_hook(mask)
    try:
        yield
    finally:
        hook.remove()


@contextmanager
def trial_weight(model, edit, projection_hashes=None):
    # Only the loaded parameter changes. The checkpoint is mounted read-only.
    name = edit["tensor"]
    parameter = dict(model.named_parameters(remove_duplicate=False)).get(name)
    if parameter is None or not parameter.is_contiguous():
        raise ValueError(f"No contiguous parameter for {name}")
    weights.validate(edit, {name: {"shape": parameter.shape}})
    if edit["op"] == "project_out":
        target = parameter.detach()
        columns = edit["columns"]
        original = target[:, columns].clone()
        source = (weights.direction(edit) if "direction" in edit
                  else target[:, edit["basis"]].double().cpu().numpy())
        result = weights.project(original.double().cpu().numpy(), source, edit["value"])
        dtype = {torch.float64: "F64", torch.float32: "F32", torch.float16: "F16",
                 torch.bfloat16: "BF16"}.get(original.dtype)
        if not dtype:
            raise ValueError("Unsupported projection precision")
        rounded = result.astype(weights.DTYPES[dtype])
        changed = torch.from_numpy(rounded.astype(float)).to(original)
        if not torch.isfinite(changed).all():
            raise ValueError("Projection overflows the patient dtype")
        try:
            target[:, columns] = changed
            if projection_hashes is not None:
                def raw(values):
                    return values.contiguous().view(torch.uint8).cpu().numpy()
                projection_hashes[name] = weights.projection_hash(raw(original), raw(target[:, columns]))
            yield int((changed != original).sum().item())
        finally:
            target[:, columns] = original
            if not torch.equal(target[:, columns], original):
                raise RuntimeError("Failed to restore projected columns")
        return
    if edit["count"] > weights.MAX_SLICE:
        raise ValueError("Temporary slice exceeds the trial limit")
    target = parameter.detach().view(-1).narrow(0, edit["start"], edit["count"])
    original = target.clone()
    changed = weights.transform(original.double(), edit).to(target.dtype)
    if not torch.isfinite(changed).all():
        raise ValueError("Experimental edit overflows the patient dtype")
    try:
        target.copy_(changed)
        yield int((target != original).sum().item())
    finally:
        target.copy_(original)
        if not torch.equal(target, original):
            raise RuntimeError("Failed to restore the experimental parameter")


@torch.inference_mode()
def measure(tokenizer, model, prompts, experiment, *, serial=False, logits_only=False):
    batches = [patient.prepare_input(tokenizer, model, prompt, 2048)[0] for prompt in prompts]
    result = {"runtime": dict(torch=str(torch.__version__), transformers=transformers.__version__,
                              dtype=str(model.dtype), device=str(model.device),
                              attention=getattr(model.config, "_attn_implementation", None))}
    with ExitStack() as stack:
        if experiment and not experiment.get("screen"):
            before = [model(**batch, use_cache=False).logits[0, -1].float().clone() for batch in batches]
            groups = {}
            edits = []
            for part in weights.parts(experiment):
                if "ablate" in part:
                    c = part["ablate"]
                    groups.setdefault(c["projection"], []).append(c)
                else:
                    edit = part["edit"]
                    if any(weights.overlaps(edit, other) for other in edits):
                        raise ValueError("Temporary weight slices must be disjoint")
                    edits.append(edit)
            for group in groups.values():
                stack.enter_context(ablate(model, *group))
            if edits:
                hashes = {}
                result["changed_weights"] = sum(
                    stack.enter_context(trial_weight(model, edit, hashes)) for edit in edits
                )
                if hashes:
                    result["projection_hashes"] = hashes
            result["max_abs_logit_delta"] = [
                (model(**batch, use_cache=False).logits[0, -1].float() - prior).abs().max().item()
                for batch, prior in zip(batches, before, strict=True)
            ]
            if logits_only:
                return result
        else:
            traces = [trace_prompt(model, batch) for batch in batches]
            result["layer_rms"] = [trace[1] for trace in traces]
            region = (experiment or {}).get("region")
            shortlist = contrasts(model, traces[0][0], traces[1][0], region)
            if experiment and experiment.get("screen"):
                # Each hook lives for two prompt passes only. No autoregressive
                # decoding or model reload is needed for this first pass.
                for candidate in shortlist:
                    with ablate(model, candidate):
                        candidate["screen_delta"] = [
                            (model(**batch, use_cache=False).logits[0, -1].float() - trace[2])
                            .abs()
                            .max()
                            .item()
                            for batch, trace in zip(batches, traces, strict=True)
                        ]
                shortlist.sort(key=lambda c: -max(c["screen_delta"]))
            result["shortlist"] = shortlist
            if region is not None or logits_only:
                # Use the lead's baseline answers. Only the regional screen is new.
                return result
            best = {}
            for c in shortlist:
                best.setdefault(c["kind"], c)
            result["candidates"] = list(best.values())
        if serial:
            result["answers"] = [patient.generate(tokenizer, model, prompt) for prompt in prompts]
        else:
            result["answers"] = patient.interview_batch(tokenizer, model, prompts)
            for prompt in prompts[len(result["answers"]) :]:
                result["answers"].append(patient.generate(tokenizer, model, prompt))
    return result


@contextmanager
def row_masks(model, experiments):
    """One independent activation mask per sequence, including cached decoding steps."""
    modules = dict(model.named_modules())
    groups = {}
    for row, experiment in enumerate(experiments):
        if not experiment or experiment.get("screen"):
            continue
        for part in weights.parts(experiment):
            c = part["ablate"]
            start = c["index"] * c["width"]
            groups.setdefault(c["projection"], []).append((row, start, start + c["width"]))

    def hook(ranges):
        def mask(module, inputs):
            x = inputs[0]
            if x.ndim != 3 or x.shape[0] != len(experiments):
                raise ValueError("Projection does not preserve the expected batch dimension")
            values = x.clone()
            for row, start, end in ranges:
                if not 0 <= start < end <= values.shape[-1]:
                    raise ValueError("Invalid regional mask range")
                values[row, :, start:end] = 0
            return (values, *inputs[1:])

        return mask

    with ExitStack() as stack:
        for name, ranges in groups.items():
            stack.callback(modules[name].register_forward_pre_hook(hook(ranges)).remove)
        yield


@torch.inference_mode()
def parallel_masks(tokenizer, model, tasks):
    """Run one adaptive batch. Return complete pairs before starting more work."""
    if not tasks:
        raise ValueError("Expected paired comparisons")
    for task in tasks:
        test = task["experiment"]
        if len(task["prompts"]) != 2 or (
            test and test != {"screen": True} and any("edit" in p for p in weights.parts(test))
        ):
            raise ValueError("Parallel comparisons require baseline or mask-only pairs")
    prompts = [prompt for t in tasks for prompt in t["prompts"]]
    masks = [t["experiment"] for t in tasks for _ in range(2)]
    replies = patient.interview_batch(
        tokenizer, model, prompts, scope=lambda size: row_masks(model, masks[:size])
    )
    sizes = [len(replies)]
    if len(replies) % 2:
        with row_masks(model, [masks[len(replies)]]):
            replies.append(patient.generate(tokenizer, model, prompts[len(replies)]))
        sizes.append(1)
    rows = []
    for index, task in enumerate(tasks[: len(replies) // 2]):
        # Retain unpadded, per-prompt logit measurements for comparable deltas.
        row = measure(tokenizer, model, task["prompts"], task["experiment"], logits_only=True)
        row["answers"] = replies[2 * index : 2 * index + 2]
        rows.append(row)
    return {"results": rows, "sizes": sizes}


def read_sequence(tokenizer, model, text, request):
    """Score supplied tokens without decoding. Copy only the requested final activations."""
    batch = tokenizer(text, return_tensors="pt", truncation=False).to(model.device)
    ids = batch.input_ids[0]
    limit = min(getattr(model.config, "max_position_embeddings", None) or 2048, 2048)
    if not 2 <= len(ids) <= limit:
        raise ValueError(f"Each diagnostic text must tokenize to 2–{limit} tokens")
    record = {}
    module_name = request.get("projection")
    layer = request.get("layer")

    def capture(_, inputs):
        values = inputs[0][0, -1].float()
        if values.numel() > 65536:
            raise ValueError("Requested activation is too wide")
        record["activation"] = values.tolist()

    with ExitStack() as hooks:
        if module_name:
            module = next((m for name, m, _ in projections(model) if name == module_name), None)
            if module is None:
                raise ValueError("Select a supported attention or MLP output projection")
            hooks.callback(module.register_forward_pre_hook(capture).remove)
        out = model(**batch, use_cache=False, output_hidden_states=layer is not None)
    if layer is not None:
        if not out.hidden_states or not 0 <= layer < len(out.hidden_states):
            raise ValueError("Hidden state index out of range")
        record["hidden"] = out.hidden_states[layer][0, -1].float().tolist()
    # Work in blocks to avoid materializing the entire vocabulary in float32.
    scores = []
    for start in range(0, len(ids)-1, 64):
        stop = min(len(ids)-1, start + 64)
        block = out.logits[0, start:stop].float().log_softmax(-1)
        scores.extend(block.gather(1, ids[start+1:stop+1, None]).flatten().tolist())
    last = out.logits[0, -1].float().log_softmax(-1)
    logp, tokens = last.topk(min(request["top_k"], last.numel()))
    record.update(token_ids=ids.tolist(), token_logprobs=scores,
                  mean_logprob=sum(scores)/len(scores), top_ids=tokens.tolist(),
                  top_logprobs=logp.tolist())
    if "head" in request:
        del out
        record["attention"] = attention_map(tokenizer, model, batch, module_name, request["head"])
    return record


@torch.inference_mode()
def forward_batch(tokenizer, model, request):
    """One bounded part of an exploratory pass. Every exit restores the patient."""
    prompts = request["inputs"]
    edits = request.get("edits", [])
    paired = request["model"] == "both"
    if not 1 <= len(prompts) <= 32 or len(edits) > 32:
        raise ValueError("Invalid diagnostic batch")
    if request["model"] not in ("both", "original", "edited") or (
        request["model"] != "original" and not edits
    ):
        raise ValueError("Save a draft before requesting edited measurements")

    if request["type"] not in ("generate", "teacher_forced"):
        raise ValueError("Unknown forward pass")
    generated = request["type"] == "generate"
    config = traces.options(request["activations"]) if "activations" in request else None

    def one(i, text):
        if not generated:
            return read_sequence(tokenizer, model, text, request)
        if request.get("sampling") == "paper":
            return patient.sample(tokenizer, model, text, request["max_tokens"], request["seed"] + i)
        return patient.generate(tokenizer, model, text, request["max_tokens"])

    def run():
        if config:
            captured = []
            for i, text in enumerate(prompts):
                with traces.capture(model, config, generated) as stats:
                    row = one(i, text)
                captured.append(dict(row, activations=stats))
            return captured
        if not generated or paired or request.get("sampling") == "paper":
            return [one(i, text) for i, text in enumerate(prompts)]
        result = []
        while len(result) < len(prompts):
            result.extend(patient.interview_batch(tokenizer, model, prompts[len(result):], request["max_tokens"]))
        return result

    reply = {}
    if request["model"] != "edited":
        reply["original"] = run()
    if request["model"] != "original":
        with ExitStack() as stack:
            changes = 0
            for i, edit in enumerate(edits):
                if any(weights.overlaps(edit, prev) for prev in edits[:i]):
                    raise ValueError("Use disjoint draft edits")
                changes += stack.enter_context(trial_weight(model, edit))
            reply["edited"] = run()
            reply["changed_weights"] = changes
        if paired and not changes and reply["original"] != reply["edited"]:
            raise RuntimeError("A zero-change pass failed to reproduce the baseline")
    return reply


if __name__ == "__main__":
    tok, net = patient.load("/patient", "cuda")
    for line in sys.stdin:
        task = json.loads(line)
        try:
            if "forward" in task:
                try:
                    response = forward_batch(tok, net, task["forward"])
                    json.dumps(response, allow_nan=False)
                except (ValueError, IndexError, TypeError) as error:
                    response = {"unavailable": str(error)[:300]}
            elif "patch" in task:
                try:
                    response = patch_pair(tok, net, task["prompts"], task["patch"])
                except ValueError as exc:
                    response = {"unavailable": str(exc)[:300]}
            elif "parallel_masks" in task:
                response = parallel_masks(tok, net, task["parallel_masks"])
            else:
                response = measure(
                    tok, net, task["prompts"], task["experiment"], serial=task.get("serial", False)
                )
        except (ValueError, RuntimeError) as error:
            print(json.dumps({"error": str(error)[:500]}), flush=True)
            break
        print(json.dumps(response, allow_nan=False), flush=True)
