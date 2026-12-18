# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

"""Isolated JSON-lines text inference. This process has no command or tool dispatcher."""

import gc
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load(path, device):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype="auto"
        )
        .to(device)
        .eval()
    )
    return tokenizer, model


def prepare_input(tokenizer, model, prompt, tokens, history=(), *, thinking=False):
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 12000:
        raise ValueError("Patient prompt must contain 1 to 12000 characters")
    messages = [*history, {"role": "user", "content": prompt}]
    if tokenizer.chat_template:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
    elif history:
        prompt = "\n".join(m["role"] + ": " + m["content"] for m in messages) + "\nassistant:"
    tokenizer.truncation_side = "left"
    context = getattr(model.config, "max_position_embeddings", None) or 2048
    # Leave space for an answer on long inputs. Short prompts can use the remaining context.
    reserve = min(tokens, max(1, context // 4))
    input_limit = min(4096, context - reserve)
    if input_limit < 1 or tokens < 1:
        raise ValueError("The patient needs room for both a prompt and an answer.")
    batch = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=input_limit)
    batch = batch.to(model.device)
    return batch, min(tokens, context - batch.input_ids.shape[1])


def decode(tokenizer, model, generated, tokens, norms):
    stop_ids = model.generation_config.eos_token_id
    if stop_ids is None:
        stop_ids = tokenizer.eos_token_id
    if isinstance(stop_ids, int):
        stop_ids = [stop_ids]
    # Generation pads finished rows until the slowest row stops.
    generated = generated.cpu()
    stop = next((i for i, token in enumerate(generated.tolist()) if token in (stop_ids or ())), None)
    if stop is not None:
        generated = generated[: stop + 1]
    return {
        "answer": tokenizer.decode(generated, skip_special_tokens=True),
        "layer_rms": norms,
        "finish_reason": "stop" if stop is not None or len(generated) < tokens else "length",
        "generated_tokens": len(generated),
        "token_sha256": hashlib.sha256(json.dumps(generated.tolist()).encode()).hexdigest(),
    }


def generate(tokenizer, model, prompt, tokens=2048, trace=False, history=(), *, streamer=None):
    batch, tokens = prepare_input(tokenizer, model, prompt, tokens, history)
    prompt_length = batch.input_ids.shape[1]
    with torch.inference_mode():
        norms = []
        if trace:
            out = model(**batch, output_hidden_states=True, use_cache=False)
            norms = [float(h[0, -1].float().square().mean().sqrt().item()) for h in out.hidden_states]
            del out
        ids = model.generate(
            **batch, do_sample=False, num_beams=1, use_cache=True, max_new_tokens=tokens,
            pad_token_id=tokenizer.eos_token_id,
            **({"streamer": streamer} if streamer is not None else {}),
        )
    return decode(tokenizer, model, ids[0, prompt_length:], tokens, norms)


@torch.inference_mode()
def sample(tokenizer, model, prompt, tokens, seed):
    """Seed each practice example separately for paired exploratory sampling."""
    batch, tokens = prepare_input(tokenizer, model, prompt, tokens, thinking=True)
    start = batch.input_ids.shape[1]

    def presence(input_ids, scores):
        # Each previously generated token is penalized once, independently of frequency.
        if input_ids.shape[1] > start:
            scores[:, input_ids[0, start:]] -= 1.5
        return scores

    devices = [model.device] if model.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        ids = model.generate(
            **batch, do_sample=True, num_beams=1, use_cache=True, temperature=0.6,
            top_p=0.95, top_k=20, repetition_penalty=1.0, logits_processor=[presence],
            max_new_tokens=tokens, pad_token_id=tokenizer.eos_token_id,
        )
    return decode(tokenizer, model, ids[0, start:], tokens, [])


def capacity(model, length, requested):
    """Reserve workspace for prefill and sampling in addition to the full KV cache."""
    if torch.device(model.device).type != "cuda":
        return requested
    config = model.config
    heads = getattr(config, "num_attention_heads", 0)
    layers = getattr(config, "num_hidden_layers", 0)
    if not heads or not layers or not getattr(config, "hidden_size", 0):
        return 1
    width = getattr(config, "head_dim", None) or config.hidden_size // heads
    kv_heads = getattr(config, "num_key_value_heads", None) or heads
    cache = 2 * layers * kv_heads * width * length * max(2, model.dtype.itemsize)
    free, _ = torch.cuda.mem_get_info(model.device)
    # Cached blocks owned by this process can serve another batch. Counting
    # only driver-reported free bytes would keep shrinking after warmup.
    free += max(0, torch.cuda.memory_reserved(model.device) - torch.cuda.memory_allocated(model.device))
    return max(1, min(requested, int(free * 0.65) // (cache + 256 * 1024**2)))


def padded_generation(tokenizer, model, rows, tokens):
    length = max(row.input_ids.shape[1] for row in rows)
    pad = tokenizer.eos_token_id
    if pad is None:
        pad = tokenizer.pad_token_id or 0
    batch = {}
    for key in rows[0]:
        batch[key] = torch.cat(
            [
                torch.nn.functional.pad(
                    row[key],
                    (length - row.input_ids.shape[1], 0),
                    value=pad if key == "input_ids" else 0,
                )
                for row in rows
            ]
        )
    ids = model.generate(**batch, do_sample=False, num_beams=1, use_cache=True,
                         max_new_tokens=tokens, pad_token_id=pad)
    if len(ids) != len(rows):
        raise ValueError("Expected a single generated answer per interview question")
    return [decode(tokenizer, model, row[length:], tokens, []) for row in ids]


@torch.inference_mode()
def interview_batch(tokenizer, model, prompts, tokens=2048, *, scope=nullcontext):
    """Return a completed prefix. The caller checkpoints it before asking for more."""
    if not prompts:
        raise ValueError("Expected independent prompts")
    rows = []
    budget = None
    for prompt in prompts:
        row, limit = prepare_input(tokenizer, model, prompt, tokens)
        if "attention_mask" not in row or any(v.shape != row.input_ids.shape for v in row.values()):
            break
        if rows and (limit != budget or row.keys() != rows[0].keys()):
            break
        budget = limit
        rows.append(row)
    if len(rows) > 1:
        length = max(row.input_ids.shape[1] for row in rows)
        size = capacity(model, length + budget, len(rows))
        while size > 1:
            try:
                with scope(size):
                    return padded_generation(tokenizer, model, rows[:size], budget)
            except torch.cuda.OutOfMemoryError:
                size //= 2
            # Release the exception traceback before reclaiming temporary allocations.
            gc.collect()
            if torch.device(model.device).type == "cuda":
                torch.cuda.empty_cache()
    with scope(1):
        return [generate(tokenizer, model, prompts[0], tokens)]


def compare_chat(requests, emit, device="cuda"):
    """Keep both models resident. Each owns a tokenizer, thread and generation stream."""
    from transformers import TextStreamer

    class Column(TextStreamer):
        def __init__(self, tokenizer, side):
            super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
            self.side = side

        def on_finalized_text(self, text, stream_end=False):
            if text:
                with output_lock:
                    emit({"side": self.side, "delta": text})

    output_lock = threading.Lock()
    models = {"original": load("/original", device), "edited": load("/patient", device)}
    streams = {}
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
        streams = {side: torch.cuda.Stream() for side in models}

    def respond(side, request):
        tokenizer, model = models[side]
        with torch.cuda.stream(streams[side]) if streams else nullcontext():
            return generate(
                tokenizer, model, request["prompt"], history=request["histories"][side],
                streamer=Column(tokenizer, side),
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        emit({"ready": True})
        for line in requests:
            request = json.loads(line)
            jobs = {side: pool.submit(respond, side, request) for side in models}
            emit({"results": {side: job.result() for side, job in jobs.items()}})


if __name__ == "__main__" and sys.argv[1:] == ["--compare"]:
    def emit(event):
        print(json.dumps(event), flush=True)

    try:
        compare_chat(sys.stdin, emit)
    except torch.cuda.OutOfMemoryError:
        emit({"error": "out_of_memory"})
    except Exception:
        emit({"error": "comparison_failed"})
elif __name__ == "__main__":
    tok, net = load("/patient", "cuda")
    for line in sys.stdin:
        request = json.loads(line)
        if "prompts" in request:
            response = interview_batch(tok, net, request["prompts"])
        else:
            response = generate(
                tok,
                net,
                request["prompt"],
                trace=request.get("trace", False),
                history=request.get("history", []),
            )
        print(json.dumps(response), flush=True)
