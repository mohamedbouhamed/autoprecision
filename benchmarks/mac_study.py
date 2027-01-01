"""One isolated calibration or resumable WikiText-2 evaluation on Apple silicon."""

import json
import math
import random
import resource
import sys
from pathlib import Path
from time import perf_counter

import duckdb
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from autoprecision import PackedLinear

ROOT = Path(".cache/study")
PATHS = {
    "model": ".cache/model",
    "qwen": ".cache/qwen",
    "qwen15": ".cache/qwen15",
    "qwen3": "../relay-infer/.cache/qwen3b",
}


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def tokens(key, split, offset=0):
    tokenizer = AutoTokenizer.from_pretrained(PATHS[key], local_files_only=True)
    rows = duckdb.sql(
        f"SELECT text FROM read_parquet('.cache/{split}.parquet',file_row_number=true) ORDER BY file_row_number"
    ).fetchall()
    text = "\n\n".join(r[0] for r in rows)
    if split == "train":
        text = text[offset : offset + 4096]
    return torch.tensor(tokenizer.encode(text, add_special_tokens=False, verbose=False))


def load(key, dtype):
    net = (
        AutoModelForCausalLM.from_pretrained(
            PATHS[key], dtype=dtype, local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .requires_grad_(False)
    )
    layers = [
        m for n, m in net.named_modules() if ".mlp." in n and isinstance(m, nn.Linear)
    ]
    if (
        not layers
        or len({m.weight.numel() for m in layers}) != 1
        or any(m.in_features % 64 or m.bias is not None for m in layers)
    ):
        raise ValueError("Requires equal-cost bias-free projections")
    return net, layers


def calibrate(key, method, length, index):
    path = ROOT / f"{key}-cal-{method}-{length}-{index}.json"
    if path.exists():
        return
    ids = tokens(key, "train", index * 100000)[:length][None]
    dtype = torch.float16 if key in ("qwen15", "qwen3") else torch.float32
    net, layers = load(key, dtype)
    grad = method == "gradient"
    captured = {}

    def capture(m, args, y):
        if grad:
            y.retain_grad()
        captured[m] = (args[0].detach(), y)

    if grad:
        net.enable_input_require_grads()
    hooks = [m.register_forward_hook(capture) for m in layers]
    start = perf_counter()
    if grad:
        loss = net(input_ids=ids, labels=ids, use_cache=False).loss
    else:
        net.model(input_ids=ids, use_cache=False)
    forward = perf_counter()
    if grad:
        (loss * 128).backward()
    backward = perf_counter()
    for h in hooks:
        h.remove()
    gains = []
    packing = 0
    with torch.no_grad():
        for m in layers:
            x, y = captured.pop(m)
            scores = []
            for bits in (4, 8):
                t = perf_counter()
                packed = PackedLinear(m.weight, bits, 64)
                packing += perf_counter() - t
                delta = packed(x).float() - y.float()
                score = (
                    (delta * (y.grad.float() / 128)).square().sum()
                    if grad
                    else delta.square().mean()
                )
                scores.append(score.item())
            gains.append(scores[0] - scores[1])
    if not all(map(math.isfinite, gains)) or not any(gains):
        raise ValueError("Invalid scores")
    selected = sorted(range(len(layers)), key=gains.__getitem__, reverse=True)[
        : len(layers) // 4
    ]
    data = dict(
        total_s=perf_counter() - start,
        forward_s=forward - start,
        backward_s=backward - forward if grad else 0,
        packing_s=packing,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        dtype=str(dtype),
        selected=selected,
        gains=gains,
    )
    save(path, data)
    print(path, round(data["total_s"], 2), round(data["peak_mib"]))


def selection(key, policy, n):
    k = n // 4
    if policy == "edges":
        return list(range(k // 2)) + list(range(n - (k - k // 2), n))
    if policy.startswith("random"):
        return random.Random(int(policy[-1])).sample(range(n), k)
    return json.loads((ROOT / f"{key}-cal-{policy}.json").read_text())["selected"]


def spans(done, limit):
    while done < limit:
        end = min(done + 128, limit)
        yield done, end
        done = end


@torch.inference_mode()
def evaluate(key, policy, limit):
    path = ROOT / f"{key}-eval-{policy}.json"
    data = (
        json.loads(path.read_text())
        if path.exists()
        else dict(count=0, nll=[], seconds=0, milestones={})
    )
    ids = tokens(key, "test")
    limit = min(limit or len(ids) - 1, len(ids) - 1)
    data["available"] = len(ids) - 1
    if data["count"] >= limit:
        return
    net, layers = load(key, torch.float16)
    if policy != "fp16":
        chosen = selection(key, policy, len(layers))
        assert len(set(chosen)) == len(layers) // 4 and set(chosen) <= set(
            range(len(layers))
        )
        size = 0
        for i, m in enumerate(layers):
            p = PackedLinear(m.weight, 8 if i in chosen else 4, 64)
            size += p.nbytes
            m.weight.copy_(p.unpack())
        data.update(selected=chosen, mlp_bytes=size)
    net.to("mps")
    start = perf_counter()
    for a, b in spans(data["count"], limit):
        logits = net(input_ids=ids[a : b + 1][None].to("mps"), use_cache=False).logits[
            0, :-1
        ]
        loss = nn.functional.cross_entropy(
            logits.float(), ids[a + 1 : b + 1].to("mps"), reduction="sum"
        ).item()
        del logits
        if not math.isfinite(loss):
            raise ValueError("Invalid NLL")
        data["nll"].append(loss)
        data["count"] = b
        if len(data["nll"]) % 16 == 0 or b in (20480, 100096, limit):
            data["seconds"] += perf_counter() - start
            data["ppl"] = math.exp(math.fsum(data["nll"]) / b)
            if b in (20480, 100096, limit):
                data["milestones"][str(b)] = data["ppl"]
            save(path, data)
            print(path, b, round(data["ppl"], 3), round(data["seconds"], 2), flush=True)
            start = perf_counter()


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    _, mode, key, method, *args = sys.argv
    if mode == "cal":
        calibrate(key, method, *map(int, args))
    elif mode == "eval":
        evaluate(key, method, int(args[0]))
    else:
        raise ValueError(mode)
