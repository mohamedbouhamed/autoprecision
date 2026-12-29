"""Audit the raw benchmark and retain only non-dominated configurations."""

import json
import math
from pathlib import Path
from statistics import mean

from benchmarks.report import compare


def frontier(rows):
    best = math.inf
    keep = []
    for size, ppl, key in sorted(
        (r["nbytes"], r["ppl"], k) for k, r in rows.items() if "nbytes" in r
    ):
        if ppl < best:
            keep.append(key)
            best = ppl
    return keep


def audit(rows, n):
    controls = [rows[f"random-{i}"] for i in range(5)]
    target = rows[f"grad-{n // 4}"]
    for key, r in rows.items():
        if "ppl" in r:
            if len(r["nll"]) != 16 or not math.isclose(
                math.exp(mean(r["nll"])), r["ppl"]
            ):
                raise ValueError(key)
        if "int8" in r:
            k = int(key.split("-")[1]) if key.startswith("grad-") else n // 4
            if len(set(r["int8"])) != k or len(r["int8"]) != k:
                raise ValueError(key)
            expected = (
                rows["grad-0"]["nbytes"]
                + (rows[f"grad-{n}"]["nbytes"] - rows["grad-0"]["nbytes"]) * k / n
            )
            if r["nbytes"] != expected:
                raise ValueError(key)
    baseline = [mean(t) for t in zip(*(r["nll"] for r in controls), strict=True)]
    return {
        "random_ppl": math.exp(mean(baseline)),
        "gradient_vs_random_pct": compare(target["nll"], baseline),
        "gradient_vs_absolute_pct": compare(target["nll"], rows["absolute"]["nll"]),
        "wins_vs_random": sum(
            a < b for a, b in zip(target["nll"], baseline, strict=True)
        ),
        "frontier": frontier(rows),
    }


def main():
    report = {}
    for model, n in [("smollm", 90), ("qwen", 72)]:
        rows = json.loads(Path(f"results/wiki-{model}.json").read_text())
        report[model] = audit(rows, n)
        print(model, report[model])
        for k, v in rows.items():
            if "nbytes" in v:
                print(k, round(v["nbytes"] / 1e6, 3), round(v["ppl"], 3))
    Path("results/frontier.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
