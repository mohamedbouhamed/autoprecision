"""Generate the two Pareto plots for the paper from benchmark records."""

import json
from pathlib import Path


def chart(name, title):
    rows = json.loads(Path(f"results/wiki-{name}.json").read_text())
    report = json.loads(Path("results/frontier.json").read_text())[name]
    points = [(rows[k]["nbytes"] / 1e6, rows[k]["ppl"]) for k in report["frontier"]]
    lo, hi = points[0][0], points[-1][0]
    base = rows["original"]["ppl"]
    ymax = max(max(y for _, y in points), report["random_ppl"])

    def coords(x, y):
        return f"({(x - lo) * 5.55 / (hi - lo):.3f},{(y - base) * 3.0 / (ymax - base):.3f})"

    lines = [
        r"\begin{tikzpicture}[font=\sffamily\footnotesize]",
        r"\node[anchor=west,font=\sffamily\bfseries] at (-.75,3.65) {" + title + "};",
    ]
    for i in range(4):
        level = base + (ymax - base) * i / 3
        lines.append(r"\draw[black!18] (0," + str(i) + r") -- (5.55," + str(i) + ");")
        lines.append(r"\node[left] at (0," + str(i) + f") {{{level:.1f}}};")
    for i in (0, 1, 2, 3, 4):
        x = lo + (hi - lo) * i / 4
        lines.append(r"\node[below] at " + coords(x, base) + f" {{{x:.0f}}};")
    lines.append(
        r"\draw[teal,line width=1.3pt] "
        + " -- ".join(coords(x, y) for x, y in points)
        + ";"
    )
    for x, y in points:
        lines.append(r"\fill[teal] " + coords(x, y) + " circle (2pt);")
    quarter = rows["grad-22" if name == "smollm" else "grad-18"]
    lines.append(
        r"\fill[orange] "
        + coords(quarter["nbytes"] / 1e6, report["random_ppl"])
        + " circle (2.5pt);"
    )
    lines.append(r"\node at (2.775,-.74) {Stockage des MLP (Mo)};")
    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines)


if __name__ == "__main__":
    Path("paper/plots.tex").write_text(
        chart("smollm", "SmolLM2-135M")
        + "\n\\hfill\n"
        + chart("qwen", "Qwen2.5-0.5B")
        + "\n"
    )
