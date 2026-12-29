"""Run locally after download.sh and wiki.sh."""

import gc
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from autoprecision import AdaptiveQuantizer, benchmark_decode
from benchmarks.wiki import data


def memory():
    gc.collect()
    torch.mps.synchronize()
    torch.mps.empty_cache()
    return torch.mps.current_allocated_memory()


@torch.no_grad()
def run(name, budget):
    path = Path(".cache") / name
    calibration, test = data(AutoTokenizer.from_pretrained(path))
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.float16, attn_implementation="eager"
        )
        .eval()
        .to("mps")
    )
    ids = test[:1, :32].to("mps")

    def measure():
        allocated = memory()
        stats = benchmark_decode(model, ids, steps=16, repeats=5)
        losses = []
        for tokens in test:
            x = tokens[None].to("mps")
            logits = model(input_ids=x, use_cache=False).logits.float().cpu()
            losses.append(
                torch.nn.functional.cross_entropy(logits[0, :-1], tokens[1:]).item()
            )
        return {
            **stats,
            "mps_live_bytes": allocated,
            "ppl": torch.tensor(losses).mean().exp().item(),
            "nll": losses,
        }

    dense = measure()
    print(name, "dense", dense["tokens_per_second"], dense["ppl"], flush=True)
    q = AdaptiveQuantizer(budget)
    q.quantize(model, calibration)
    packed = measure()
    print(name, "packed", packed["tokens_per_second"], packed["ppl"], flush=True)
    return {"dense": dense, "packed": packed, "budget": budget, "plan": q.plan}


if __name__ == "__main__":
    for name, budget in [("model", "166MB"), ("qwen", "580MB")]:
        row = run(name, budget)
        Path(f"results/m4-{name}.json").write_text(json.dumps(row, indent=2) + "\n")
