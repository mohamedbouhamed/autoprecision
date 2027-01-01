"""Local MPS projection timings, including dispatch and amortized synchronization."""

import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM

from autoprecision.adaptive import NativeLinear, tensor_bytes


@torch.no_grad()
def main():
    torch.manual_seed(42)
    for key in ("model", "qwen"):
        path = Path(f".cache/study/{key}-kernels.json")
        if path.exists():
            continue
        net = AutoModelForCausalLM.from_pretrained(
            ".cache/" + key, local_files_only=True, dtype=torch.float16
        ).eval()
        results = []
        for name in ("gate_proj", "down_proj"):
            dense = getattr(net.model.layers[0].mlp, name).to("mps")
            ops = {b: NativeLinear(dense.weight, b).to("mps") for b in (4, 8)}
            ops[16] = dense.to("mps")
            for rows in (1, 2, 4, 8, 16, 32, 128, 256):
                x = torch.randn(
                    rows, dense.in_features, dtype=torch.float16, device="mps"
                )
                timings = {b: [] for b in ops}
                for step in range(10):
                    order = list(ops)
                    shift = step % 3
                    for b in order[shift:] + order[:shift]:
                        op = ops[b]
                        torch.mps.synchronize()
                        start = perf_counter()
                        for _ in range(40):
                            op(x)
                        torch.mps.synchronize()
                        if step:
                            timings[b].append((perf_counter() - start) * 1e6 / 40)
                for b, values in timings.items():
                    results.append(
                        dict(
                            layer=name,
                            shape=list(dense.weight.shape),
                            rows=rows,
                            bits=b,
                            us=values,
                            median_us=median(values),
                            weight_bytes=tensor_bytes(ops[b]),
                        )
                    )
                print(
                    key,
                    name,
                    rows,
                    {b: round(median(t), 2) for b, t in timings.items()},
                    flush=True,
                )
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(results))
        tmp.replace(path)


if __name__ == "__main__":
    main()
