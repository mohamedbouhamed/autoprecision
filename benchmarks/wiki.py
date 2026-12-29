"""Matched budgets, quantizer ablations and cached single-token CPU timing."""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import duckdb
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from autoprecision import calibrate, gptq
from benchmarks.smollm import evaluate, profile


def data(tokenizer):
    def split(name):
        rows = duckdb.sql(
            f"SELECT text FROM read_parquet('.cache/{name}.parquet', "
            "file_row_number=true) ORDER BY file_row_number"
        ).fetchall()
        return "\n\n".join(r[0] for r in rows)

    def window(text, start, length):
        ids = tokenizer.encode(text[start : start + 4096], add_special_tokens=False)
        return torch.tensor(ids[:length])

    test = split("test")
    return window(split("train"), 0, 256)[None], torch.stack(
        [window(test, i * len(test) // 16, 128) for i in range(16)]
    )


def policies(candidates):
    n = len(candidates)
    if any(len({c[b][0].nbytes for c in candidates}) != 1 for b in (4, 8)):
        raise ValueError("unequal promotion costs")

    def ranking(metric):
        return sorted(
            range(n),
            key=lambda i: candidates[i][4][1][metric] - candidates[i][8][1][metric],
            reverse=True,
        )

    grad = ranking("gradient")
    for k in (0, n // 4, n // 2, 3 * n // 4, n):
        yield f"grad-{k}", grad[:k]
    for metric in ("absolute", "relative"):
        yield metric, ranking(metric)[: n // 4]
    for seed in range(5):
        yield f"random-{seed}", random.Random(seed).sample(range(n), n // 4)


@torch.inference_mode()
def speed(model, tokens):
    # Warm up once, feed identical tokens independent of each model's predictions.
    times = []
    for _ in range(4):
        cache = model(input_ids=tokens[:, :32], use_cache=True).past_key_values
        start = time.perf_counter()
        for i in range(32, 38):
            cache = model(
                input_ids=tokens[:, i : i + 1], past_key_values=cache, use_cache=True
            ).past_key_values
        times.append((time.perf_counter() - start) / 6)
    return {
        "ms": [1000 * t for t in times[1:]],
        "tokens_s": 1 / statistics.median(times[1:]),
    }


def main(which):
    torch.set_num_threads(4)
    path = Path(".cache") / ("model" if which == "smollm" else "qwen")
    x, test = data(AutoTokenizer.from_pretrained(path))
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    layers = {
        k: m
        for k, m in model.named_modules()
        if ".mlp." in k and isinstance(m, torch.nn.Linear)
    }
    assert len(layers) == (90 if which == "smollm" else 72)
    assert all(m.bias is None for m in layers.values())
    model.requires_grad_(False)
    model.enable_input_require_grads()
    candidates = profile(model, x, list(layers.values()))
    model.disable_input_require_grads()
    results = {}

    def record(key, row):
        results[key] = row
        print(which, key, row.get("ppl", row.get("tokens_s")), flush=True)
        Path("results").mkdir(exist_ok=True)
        Path(f"results/wiki-{which}.json").write_text(
            json.dumps(results, indent=2) + "\n"
        )

    with torch.no_grad():
        record("original", evaluate(model, test))
        record("dense-speed", speed(model, test[:1]))
        inputs = {}

        def save(layer, args):
            inputs[layer] = args[0].detach()

        hooks = [m.register_forward_pre_hook(save) for m in layers.values()]
        model.model(input_ids=x, use_cache=False)
        for h in hooks:
            h.remove()
        for method in ("awq", "gptq"):
            size = 0
            for m in layers.values():
                w = m.weight
                if method == "awq":
                    packed = calibrate(w, inputs[m], 4, 64, 4)[0]
                else:
                    packed = gptq(w, inputs[m])
                size += packed.nbytes
                decoded = packed.unpack()
                if hasattr(packed, "channel_scale"):
                    decoded /= packed.channel_scale
                m.weight = torch.nn.Parameter(decoded, requires_grad=False)
                # Preserve the original weights for the second method.
                if method == "awq":
                    m.original = w
            record(method, {**evaluate(model, test), "nbytes": size})
            if method == "awq":
                for m in layers.values():
                    m.weight = m.original
                    del m.original
        inputs.clear()
        for key, high in policies(candidates):
            size = 0
            for i, m in enumerate(layers.values()):
                packed = candidates[i][8 if i in high else 4][0]
                size += packed.nbytes
                m.weight.copy_(packed.unpack())
            record(
                key,
                {
                    **evaluate(model, test),
                    "nbytes": size,
                    "int8": [list(layers)[i] for i in high],
                },
            )
            if key == f"grad-{len(layers) // 4}":
                record("decoded-speed", speed(model, test[:1]))
                for i, name in enumerate(layers):
                    model.set_submodule(name, candidates[i][8 if i in high else 4][0])
                record("packed-speed", speed(model, test[:1]))
                for name, m in layers.items():
                    model.set_submodule(name, m)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["smollm", "qwen"])
    main(parser.parse_args().model)
