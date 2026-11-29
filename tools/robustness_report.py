"""One table of how models hold up on noise they have never heard, from scored runs.

    python tools/robustness_report.py --model B=runs/<B>/best.pt --model D=runs/<D>/best.pt \
        [--ref B] [--out results/robustness.md]

Reads the per-file results evaluate.py left in results/runs/*/<split>/ for each model's weights
(matched by the weights' sha, the newest run per split) and prints, per model:
  - mean PESQ on validation, newnoise (ESC-50 fold 5), tau (TAU urban scenes, never trained on),
    taulow (the same at -5 / 0 dB) and hard (with its four subsets);
  - drop = validation - tau: how much a model loses from known to truly unseen noise (smaller = sturdier);
  - worse = share of tau and taulow files the model made WORSE than the noisy input (collapse);
  - the weakest TAU scene;
  - against --ref, per split: the paired mean difference over the same files, its 95 % bootstrap
    interval and how many files improved / got worse.
Run evaluate.py --split <s> --no-board for every split first; a missing split shows as "-".
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
SPLITS = ("validation", "newnoise", "tau", "taulow", "hard")
HARD_SUBSETS = ("lowsnr", "newlow", "babble", "reverb")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def newest_runs(weights_sha: str) -> dict[str, Path]:
    """split -> per_file.csv of the newest run of these weights."""
    found = {}
    for cfg in sorted(RUNS.glob("*/*/run_config.json")):            # run ids start with the time
        info = json.loads(cfg.read_text(encoding="utf-8"))
        if info.get("weights_sha") == weights_sha and info.get("split") in SPLITS \
                and info.get("subset", "all") == "all":
            found[info["split"]] = cfg.parent / "per_file.csv"
    return found


def read_scores(path: Path) -> tuple[dict, dict, dict]:
    """(model pesq by file, input pesq by file, group by file) from one per_file.csv."""
    model, noisy, group = {}, {}, {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if not r["pesq"]:
                continue
            target = noisy if r["method"] == "noisy_input" else model
            target[r["segment_id"]] = float(r["pesq"])
            group[r["segment_id"]] = r["noise_difficulty"]
    return model, noisy, group


def paired(a: dict, b: dict, rng: np.random.Generator) -> tuple[float, float, float, int, int]:
    ids = sorted(set(a) & set(b))
    d = np.array([a[i] - b[i] for i in ids])
    boot = [rng.choice(d, d.size).mean() for _ in range(2000)]
    return float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), \
        int((d > 0).sum()), int((d < 0).sum())


def fmt(x) -> str:
    return "-" if x is None else f"{x:.3f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, metavar="LABEL=WEIGHTS")
    ap.add_argument("--ref", help="label to compare every other model with")
    ap.add_argument("--out", type=Path, help="also write the tables to this markdown file")
    args = ap.parse_args(argv)
    models = {}
    for m in args.model:
        label, _, path = m.partition("=")
        p = Path(path) if Path(path).is_absolute() else ROOT / path
        if not p.is_file():
            sys.exit(f"no weights file {p}")
        runs = newest_runs(sha(p))
        models[label] = {s: read_scores(f) for s, f in runs.items()}
    lines = ["| model | validation | newnoise | tau | taulow | hard | lowsnr / newlow / babble / reverb "
             "| drop (val - tau) | worse than input (tau / taulow) | weakest TAU scene |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for label, res in models.items():
        mean = {s: float(np.mean(list(res[s][0].values()))) if s in res else None for s in SPLITS}
        subsets = "-"
        if "hard" in res:
            m, _, g = res["hard"]
            subsets = " / ".join(fmt(np.mean([v for k, v in m.items() if g[k] == s]))
                                 for s in HARD_SUBSETS)
        worse = []
        for s in ("tau", "taulow"):
            if s in res:
                m, n, _ = res[s]
                worse.append(f"{100 * np.mean([m[k] < n[k] for k in m if k in n]):.1f}%")
            else:
                worse.append("-")
        weakest = "-"
        if "tau" in res:
            m, _, g = res["tau"]
            by = {sc: np.mean([v for k, v in m.items() if g[k] == sc]) for sc in set(g.values())}
            sc = min(by, key=by.get)
            weakest = f"{sc} {by[sc]:.2f}"
        drop = mean["validation"] - mean["tau"] if mean["validation"] and mean["tau"] else None
        lines.append(f"| {label} | " + " | ".join(fmt(mean[s]) for s in SPLITS)
                     + f" | {subsets} | {fmt(drop)} | {' / '.join(worse)} | {weakest} |")
    if args.ref:
        if args.ref not in models:
            sys.exit(f"--ref {args.ref} is not one of {list(models)}")
        rng = np.random.default_rng(0)
        lines += ["", f"Paired difference against {args.ref} (same files; mean, 95 % bootstrap interval, "
                  "files better / worse):", "",
                  "| model | " + " | ".join(SPLITS) + " |", "|---|" + "---|" * len(SPLITS)]
        ref = models[args.ref]
        for label, res in models.items():
            if label == args.ref:
                continue
            cells = []
            for s in SPLITS:
                if s in res and s in ref:
                    d, lo, hi, up, down = paired(res[s][0], ref[s][0], rng)
                    cells.append(f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}] {up}/{down}")
                else:
                    cells.append("-")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
