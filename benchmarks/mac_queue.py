"""One local job at a time. Restart the queue to resume a partial study."""

import fcntl
import json
import subprocess
import sys
from pathlib import Path
from time import sleep

ROOT = Path(".cache/study")
SMALL = ("model", "qwen")
NAMES = dict(
    model="SmolLM2 135M", qwen="Qwen 0,5B", qwen15="Qwen 1,5B", qwen3="Qwen 3B"
)
MAIN = ("fp16", "mse-256-0", "gradient-256-0", "edges")


def schedule():
    for key in SMALL:
        for method in ("mse", "gradient"):
            yield "cal", key, method, 256, 0
        for policy in MAIN + ("random0", "random1", "random2"):
            yield "eval", key, policy, 20480
    for key in SMALL:
        for length in (32, 128, 256):
            for sample in range(3):
                methods = (
                    ("mse", "gradient") if sample % 2 == 0 else ("gradient", "mse")
                )
                for method in methods:
                    if (length, sample) != (256, 0):
                        yield "cal", key, method, length, sample
                        yield "eval", key, f"{method}-{length}-{sample}", 4096
    for limit in (100096, 0):
        for key in SMALL:
            for policy in MAIN:
                yield "eval", key, policy, limit
    for key in ("qwen15", "qwen3"):
        for method in ("mse", "gradient"):
            yield "cal", key, method, 128, 0
        for policy in ("fp16", "mse-128-0", "gradient-128-0", "edges"):
            yield "eval", key, policy, 20480


def report(status, errors):
    lines = [
        "# AutoPrecision sur Mac",
        status,
        "",
        "Perplexité cumulée sur WikiText-2. Comparer à modèle et nombre de prédictions identiques.",
        "",
        "Modèle | Allocation | Prédictions | PPL | 20 480 | 100 096",
        "---|---|---:|---:|---:|---:",
    ]
    for p in sorted(ROOT.glob("*-eval-*.json")):
        key, policy = p.stem.split("-eval-")
        d = json.loads(p.read_text())
        marks = [
            str(round(d["milestones"].get(n, 0), 3)) if n in d["milestones"] else "—"
            for n in ("20480", "100096")
        ]
        lines.append(
            f"{NAMES[key]} | {policy} | {d['count']} | {d['ppl']:.3f} | "
            + " | ".join(marks)
        )
    lines += [
        "",
        "## Calibration CPU",
        "",
        "Modèle | Méthode-longueur-extrait | Total (s) | Backward (s) | Pic processus (Mio) | Sélections communes avec 256-0",
        "---|---|---:|---:|---:|---:",
    ]
    for p in sorted(ROOT.glob("*-cal-*.json")):
        key, policy = p.stem.split("-cal-")
        d = json.loads(p.read_text())
        ref = ROOT / f"{key}-cal-{policy.split('-')[0]}-256-0.json"
        shared = "—"
        if ref.exists():
            shared = f"{len(set(d['selected']).intersection(json.loads(ref.read_text())['selected']))}/{len(d['selected'])}"
        lines.append(
            f"{NAMES[key]} | {policy} | {d['total_s']:.3f} | {d['backward_s']:.3f} | {d['peak_mib']:.0f} | {shared}"
        )
    if errors:
        lines += ["", "## À reprendre", *errors]
    temp = ROOT / "status.tmp"
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(ROOT / "STATUS.md")


def run():
    ROOT.mkdir(exist_ok=True)
    lock = (ROOT / "lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    errors = []
    jobs = list(schedule())
    for i, task in enumerate(jobs, 1):
        args = list(map(str, task))
        status = f"{i}/{len(jobs)} · " + " ".join(args)
        print(status, flush=True)
        report(status, errors)
        if task[1] == "qwen15" and task[2] == "mse":
            for _ in range(120):
                if Path(".cache/qwen15/model.safetensors").exists():
                    break
                sleep(15)
        for _ in range(2):
            with (ROOT / "run.log").open("a") as log:
                code = subprocess.call(
                    [sys.executable, "-u", "-m", "benchmarks.mac_study", *args],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if code == 0:
                break
        else:
            errors.append(status)
    report(f"File terminée · {len(errors)} échec(s)", errors)
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    run()
