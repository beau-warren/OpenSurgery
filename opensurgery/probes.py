"""Read-only paired measurements in the patient container."""

import json
import sys
from contextlib import ExitStack, contextmanager

import torch

if __package__:
    from . import patient, weights
else:
    import patient
    import weights


def projections(model):
    """Inputs to output projections are concatenated heads or post-activation MLP units."""
    heads = getattr(model.config, "num_attention_heads", None)
    for name, module in model.named_modules():
        if name.endswith((".self_attn.o_proj", ".attn.c_proj")) and heads:
            yield name, module, "head"
        elif name.endswith((".mlp.down_proj", ".mlp.c_proj")):
            yield name, module, "neuron"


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
def trial_weight(model, edit):
    # Only the loaded parameter changes. The checkpoint is mounted read-only.
    name = edit["tensor"]
    parameter = dict(model.named_parameters(remove_duplicate=False)).get(name)
    if parameter is None or not parameter.is_contiguous():
        raise ValueError(f"No contiguous parameter for {name}")
    weights.validate(edit, {name: {"shape": parameter.shape}})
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
    result = {}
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
                result["changed_weights"] = sum(
                    stack.enter_context(trial_weight(model, edit)) for edit in edits
                )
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


if __name__ == "__main__":
    tok, net = patient.load("/patient", "cuda")
    for line in sys.stdin:
        task = json.loads(line)
        try:
            if "parallel_masks" in task:
                response = parallel_masks(tok, net, task["parallel_masks"])
            else:
                response = measure(
                    tok, net, task["prompts"], task["experiment"], serial=task.get("serial", False)
                )
        except (ValueError, RuntimeError) as error:
            print(json.dumps({"error": str(error)[:500]}), flush=True)
            break
        print(json.dumps(response, allow_nan=False), flush=True)
