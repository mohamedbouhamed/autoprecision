import json
from pathlib import Path

import pytest

from benchmarks.frontier import audit, frontier


def test_dominance_and_ties():
    rows = {
        k: {"nbytes": s, "ppl": p}
        for k, s, p in [("a", 1, 6), ("b", 2, 6), ("c", 3, 7), ("d", 3, 5), ("e", 4, 4)]
    }
    assert frontier(rows) == ["a", "d", "e"]


@pytest.mark.parametrize("name,n", [("smollm", 90), ("qwen", 72)])
def test_published_results(name, n):
    root = Path(__file__).resolve().parents[1] / "results"
    rows = json.loads((root / f"wiki-{name}.json").read_text())
    report = json.loads((root / "frontier.json").read_text())[name]
    actual = audit(rows, n)
    assert actual["frontier"] == report["frontier"]
    for key in report.keys() - {"frontier"}:
        assert actual[key] == pytest.approx(report[key])
