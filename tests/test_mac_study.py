import pytest

from benchmarks.mac_queue import MAIN, SMALL, schedule

pytest.importorskip("duckdb")
pytest.importorskip("transformers")
from benchmarks.mac_study import selection, spans  # noqa: E402


def test_resume_preserves_every_target():
    full = list(spans(0, 304977))
    assert full == list(spans(0, 20480)) + list(spans(20480, 100096)) + list(
        spans(100096, 304977)
    )
    assert [n for a, b in full for n in range(a + 1, b + 1)] == list(range(1, 304978))


@pytest.mark.parametrize("n", [72, 90, 84, 108])
def test_controls_have_equal_cost(n):
    for method in ["edges", "random0", "random1", "random2"]:
        chosen = selection("model", method, n)
        assert len(set(chosen)) == len(chosen) == n // 4
        assert min(chosen) >= 0 and max(chosen) < n
    assert {0, n - 1} <= set(selection("model", "edges", n))


def test_queue_calibrates_before_evaluation():
    ready = set()
    jobs = list(schedule())
    for mode, key, method, *args in jobs:
        if mode == "cal":
            ready.add((key, f"{method}-{args[0]}-{args[1]}"))
        elif method.startswith(("mse", "gradient")):
            assert (key, method) in ready
    for key in SMALL:
        for policy in MAIN:
            assert [task[-1] for task in jobs if task[:3] == ("eval", key, policy)] == [
                20480,
                100096,
                0,
            ]
