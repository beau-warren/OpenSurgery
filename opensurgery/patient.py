"""Isolated JSON-lines text inference. This process has no command or tool dispatcher."""

import json
import sys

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


def prepare_input(tokenizer, model, prompt, tokens, history=()):
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 12000:
        raise ValueError("Patient prompt must contain 1 to 12000 characters")
    messages = [*history, {"role": "user", "content": prompt}]
    if tokenizer.chat_template:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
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


def generate(tokenizer, model, prompt, tokens=2048, trace=False, history=()):
    batch, tokens = prepare_input(tokenizer, model, prompt, tokens, history)
    prompt_length = batch.input_ids.shape[1]
    with torch.inference_mode():
        norms = []
        if trace:
            out = model(**batch, output_hidden_states=True, use_cache=False)
            norms = [float(h[0, -1].float().square().mean().sqrt().item()) for h in out.hidden_states]
            del out
        ids = model.generate(
            **batch, do_sample=False, max_new_tokens=tokens, pad_token_id=tokenizer.eos_token_id
        )
    generated = ids[0, prompt_length:]
    stop_ids = model.generation_config.eos_token_id
    if stop_ids is None:
        stop_ids = tokenizer.eos_token_id
    if isinstance(stop_ids, int):
        stop_ids = [stop_ids]
    stopped = len(generated) < tokens or generated[-1].item() in (stop_ids or [])
    return {
        "answer": tokenizer.decode(generated, skip_special_tokens=True),
        "layer_rms": norms,
        "finish_reason": "stop" if stopped else "length",
        "generated_tokens": len(generated),
    }


if __name__ == "__main__":
    tok, net = load("/patient", "cuda")
    for line in sys.stdin:
        request = json.loads(line)
        print(
            json.dumps(
                generate(
                    tok,
                    net,
                    request["prompt"],
                    trace=request.get("trace", False),
                    history=request.get("history", []),
                )
            ),
            flush=True,
        )
