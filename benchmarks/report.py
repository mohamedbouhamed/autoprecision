"""Compare paired passage losses against the five fixed random allocations."""

import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean


def compare(losses, baseline):
    """Percent change in PPL and paired passage bootstrap interval."""
    diffs = [x - y for x, y in zip(losses, baseline, strict=True)]
    rng = random.Random(42)
    samples = sorted(
        sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(10000)
    )
    return tuple(
        100 * math.expm1(x) for x in (mean(diffs), samples[249], samples[9749])
    )


def main():
    rows = json.loads(Path("results/smollm.json").read_text())
    controls = [rows[f"random-{i}"] for i in range(5)]
    baseline = [mean(t) for t in zip(*(r["nll"] for r in controls), strict=True)]
    print("Geometric mean random PPL", math.exp(mean(baseline)))
    for name, row in rows.items():
        if not math.isclose(math.exp(mean(row["nll"])), row["ppl"]):
            raise ValueError("inconsistent perplexity")
        if name in ("original", "int4", "int8"):
            continue
        if row["nbytes"] != controls[0]["nbytes"] or len(set(row["int8"])) != 22:
            raise ValueError("inconsistent budget")
        change, low, high = compare(row["nll"], baseline)
        counts = Counter(key.split(".")[-1] for key in row["int8"])
        wins = sum(x < y for x, y in zip(row["nll"], baseline, strict=True))
        print(
            f"{name}: {change:+.2f}% [{low:+.2f}, {high:+.2f}] {wins} wins",
            dict(counts),
        )


if __name__ == "__main__":
    main()
