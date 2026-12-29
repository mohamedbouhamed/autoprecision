from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Option:
    name: str
    nbytes: int
    error: float


def allocate(layers: list[list[Option]], budget: int) -> list[Option]:
    """Minimize summed layer error under a byte budget via Pareto pruning."""
    if budget < 0:
        raise ValueError("negative budget")
    frontier: dict[int, tuple[float, list[Option]]] = {0: (0.0, [])}
    for options in layers:
        candidates = {}
        for option in options:
            if option.nbytes < 0 or not isfinite(option.error) or option.error < 0:
                raise ValueError("invalid option")
            for used, (loss, path) in frontier.items():
                size = used + option.nbytes
                total = loss + option.error
                if size <= budget and (
                    size not in candidates or total < candidates[size][0]
                ):
                    candidates[size] = total, path + [option]
        frontier = {}
        lowest = float("inf")
        for size, (loss, path) in sorted(candidates.items()):
            if loss < lowest:
                frontier[size] = loss, path
                lowest = loss
        if not frontier:
            raise ValueError("no feasible allocation")
    return frontier[max(frontier)][1]
