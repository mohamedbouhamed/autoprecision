"""Matched-storage precision selection on SmolLM2. Run from the project root."""

import json
import math
import random
from hashlib import sha256
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from autoprecision import Option, PackedLinear, allocate

CACHE = Path(".cache")
DIGEST = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
N_HIGH = 22
METRICS = ("absolute", "relative", "gradient")


def windows(tokenizer):
    raw = (CACHE / "input.txt").read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected Tiny Shakespeare checksum")
    text = raw.decode()

    # Disjoint passages, spaced throughout the second half for evaluation.
    def encode(start):
        ids = tokenizer.encode(text[start : start + 4096], add_special_tokens=False)
        return torch.tensor(ids[:256])

    return torch.stack([encode(i) for i in (0, 100000, 200000)]), torch.stack(
        [encode(len(text) // 2 + i * 30000) for i in range(16)]
    )


def profile(model, calibration, layers):
    """Use one backward pass to capture gradients on unquantized outputs."""
    captured = {}

    def capture(module, args, output):
        output.retain_grad()
        captured[module] = (args[0].detach(), output)

    handles = [layer.register_forward_hook(capture) for layer in layers]
    try:
        model(
            input_ids=calibration, labels=calibration, use_cache=False
        ).loss.backward()
    finally:
        for handle in handles:
            handle.remove()
    model.zero_grad(set_to_none=True)
    candidates = []
    with torch.no_grad():
        for layer in layers:
            x, y = captured.pop(layer)
            choices = {}
            for bits in (4, 8):
                packed = PackedLinear(layer.weight, bits, 64)
                delta = packed(x) - y
                mse = delta.square().mean()
                scores = {
                    "absolute": mse.item(),
                    "relative": (mse / y.square().mean().clamp_min(1e-12)).item(),
                    "gradient": (delta * y.grad).square().sum().item(),
                }
                choices[bits] = packed, scores
            candidates.append(choices)
    return candidates


def plans(candidates):
    n = len(candidates)
    costs = {b: candidates[0][b][0].nbytes for b in (4, 8)}
    if not all(c[b][0].nbytes == costs[b] for c in candidates for b in costs):
        raise ValueError("matched experiment requires equal matrix sizes")
    budget = (n - N_HIGH) * costs[4] + N_HIGH * costs[8]
    yield "int4", [4] * n
    yield "int8", [8] * n
    for seed in range(5):
        bits = [8] * N_HIGH + [4] * (n - N_HIGH)
        random.Random(seed).shuffle(bits)
        yield f"random-{seed}", bits
    for metric in METRICS:
        options = [
            [Option(str(b), costs[b], c[b][1][metric]) for b in costs]
            for c in candidates
        ]
        plan = allocate(options, budget)
        if sum(o.nbytes for o in plan) != budget:
            raise ValueError("incomparable storage")
        yield metric, [int(o.name) for o in plan]


@torch.inference_mode()
def evaluate(model, test):
    losses = []
    for batch in test.split(2):
        logits = model(input_ids=batch, use_cache=False).logits
        nll = F.cross_entropy(
            logits[:, :-1].flatten(0, 1), batch[:, 1:].flatten(), reduction="none"
        )
        losses.extend(nll.view(len(batch), -1).mean(1).tolist())
    return {"ppl": math.exp(sum(losses) / len(losses)), "nll": losses}


def main():
    torch.set_num_threads(4)
    path = CACHE / "model"
    calibration, test = windows(AutoTokenizer.from_pretrained(path))
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    layers = {
        name: layer
        for name, layer in model.named_modules()
        if ".mlp." in name and isinstance(layer, torch.nn.Linear)
    }
    assert len(layers) == 90 and all(m.bias is None for m in layers.values())
    candidates = profile(model, calibration[:1], list(layers.values()))
    assignments = dict(plans(candidates))
    for index, passage in enumerate(calibration[1:], start=2):
        alternate = profile(model, passage[None], list(layers.values()))
        assignments[f"gradient-cal-{index}"] = dict(plans(alternate))["gradient"]
        del alternate
    # Exploratory positional baseline after inspecting the first allocation.
    half = N_HIGH // 2
    assignments["edges"] = (
        [8] * half + [4] * (len(layers) - N_HIGH) + [8] * (N_HIGH - half)
    )
    print("Calibrated", len(layers), "projections", flush=True)
    results = {"original": evaluate(model, test)}
    print("original", results["original"]["ppl"], flush=True)
    with torch.no_grad():
        for name, bits in assignments.items():
            size = 0
            high = []
            for (key, layer), choices, b in zip(
                layers.items(), candidates, bits, strict=True
            ):
                packed = choices[b][0]
                size += packed.nbytes
                if b == 8:
                    high.append(key)
                # Decode once to isolate quality from inference backend speed.
                layer.weight.copy_(packed.unpack())
            results[name] = dict(**evaluate(model, test), nbytes=size, int8=high)
            print(name, size, results[name]["ppl"], flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/smollm.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
