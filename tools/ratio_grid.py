"""Search the mixing weights of the submission path: STFT magnitude mean + one member's phase + PCS.

    python tools/mix_study.py dump --members L=... F=... R=... --splits validation newnoise hard lowband tau taulow
    python tools/ratio_grid.py --members L F R --gain L:proj:1.484:1.35:1.65 --pcs 0.5
    python tools/ratio_grid.py --report --ref L0.5+F0.2+R0.3
    python tools/ratio_grid.py --oracle --members L F R --gain L:proj:1.484:1.35:1.65 --pcs 0.5   # per-bin softmax ceiling

Works on the member outputs kept by tools/mix_study.py (runs/mix_study/<split>/<member>.npy) and
scores the 16-bit file denoise.py would write, as evaluate.py does. `mix_study.py mix --grid` does
the same search without PCS and over every member in the cache; this one takes the members by
name and applies PCS the way the ensemble does (on the averaged magnitude, peak-normalised,
coefficient strength), so its numbers are those of a weights file built by make_ensemble.py.

Weights are chosen on validation + newnoise (as in the mix study); the other splits only confirm.
Scores per file go to runs/mix_study/scores_ratio/<split>.json (git-ignored: students' recordings).
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import mix_study as ms  # noqa: E402

STORE = ms.CACHE / "scores_ratio"
SELECT_ON = ("validation", "newnoise")


def weight_grid(names: list[str], anchor: str, min_anchor: int) -> list[dict[str, float]]:
    """Every split of 10 tenths over the members with the anchor at min_anchor tenths or more."""
    others = [n for n in names if n != anchor]

    def rest(left: int, k: int):
        if k == 1:
            yield (left,)
            return
        for v in range(left + 1):
            for tail in rest(left - v, k - 1):
                yield (v, *tail)

    out = []
    for a in range(min_anchor, 11):
        if not others:
            out.append({anchor: 1.0})
            break
        for w in rest(10 - a, len(others)):
            combo = {anchor: a / 10, **{n: v / 10 for n, v in zip(others, w) if v}}
            out.append(combo)
    return out


def mixed(outs: dict, weights: dict[str, float], phase: str, pcs: float):
    import torch
    win = torch.hann_window(400, dtype=torch.float64)
    total = sum(weights.values())
    spec = {m: torch.stft(outs[m], 400, 100, window=win, return_complex=True) for m in {*weights, phase}}
    mag = sum(spec[m].abs() * (w / total) for m, w in weights.items())
    ph = torch.angle(spec[phase])
    y0 = torch.istft(torch.polar(mag, ph), 400, 100, window=win, length=outs[phase].shape[-1])
    if pcs > 0:
        y0 = ms.pcs_apply(mag, ph, y0, pcs, "coef", "peak", win)
    return y0.numpy()


def run(args) -> None:
    import torch
    STORE.mkdir(parents=True, exist_ok=True)
    combos = ([ms.parse_combo(c) for c in args.combos] if args.combos
              else weight_grid(args.members, args.anchor, args.min_anchor))
    tag = f"mag|{args.gain or 'nogain'}|phase={args.anchor}|pcs={args.pcs}"
    print(f"{len(combos)} combinations, {tag}", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for split in args.splits:
            noisy, clean = ms.load_split(split)
            outs = {m: torch.from_numpy(ms.apply_gain(args.gain, m, noisy, ms.member(split, m)))
                    for m in args.members}
            path = STORE / f"{split}.json"
            data = json.loads(path.read_text()) if path.exists() else {}
            for w in combos:
                key = f"{ms.label_of(w)}|{tag}"
                if key in data and not args.force:
                    continue
                sc = ms.score_all(pool, clean, mixed(outs, w, args.anchor, args.pcs))
                data[key] = {"pesq": sc[:, 0].round(4).tolist(), "snr": sc[:, 1].round(3).tolist()}
                path.write_text(json.dumps(data))
                print(f"[{split}] {key}: PESQ {np.nanmean(sc[:, 0]):.4f} SNR {sc[:, 1].mean():.2f}", flush=True)


def oracle(args) -> None:
    """Ceiling of a per-bin (time-frequency) softmax over the members, with the clean reference.

    A softmax gives every bin a convex mix of the members' magnitudes, so the best it can do is the
    clean magnitude clipped to [min, max] of the members in that bin ("soft"). "hard" picks the one
    member closest to the clean magnitude in each bin (softmax at temperature 0). "clean_mag" is the
    clean magnitude itself with the anchor's phase: the ceiling of any magnitude-only method.
    """
    import torch
    store = ms.CACHE / "scores_oracle"
    store.mkdir(parents=True, exist_ok=True)
    win = torch.hann_window(400, dtype=torch.float64)
    weights = ms.parse_combo(args.ref)

    def stft(x):
        return torch.stft(x, 400, 100, window=win, return_complex=True)

    with ProcessPoolExecutor(args.workers) as pool:
        for split in args.splits:
            noisy, clean = ms.load_split(split)
            spec = {m: stft(torch.from_numpy(ms.apply_gain(args.gain, m, noisy, ms.member(split, m))))
                    for m in args.members}
            mags = torch.stack([spec[m].abs() for m in args.members])          # [M, N, F, T]
            ph = torch.angle(spec[args.anchor])
            del spec
            cm = stft(torch.from_numpy(clean)).abs()
            lo, hi = mags.amin(0), mags.amax(0)
            pick = (mags - cm).abs().argmin(0, keepdim=True)
            total = sum(weights.values())
            variants = {
                "fixed": sum(mags[args.members.index(m)] * (w / total) for m, w in weights.items()),
                "soft": torch.minimum(torch.maximum(cm, lo), hi),
                "hard": mags.gather(0, pick)[0],
                "clean_mag": cm,
            }
            inside = float(((cm >= lo) & (cm <= hi)).double().mean())
            del mags, lo, hi, pick
            path = store / f"{split}.json"
            data = json.loads(path.read_text()) if path.exists() else {}
            for name, mag in variants.items():
                y0 = torch.istft(torch.polar(mag, ph), 400, 100, window=win, length=clean.shape[-1])
                for pcs in (0.0, args.pcs):
                    key = f"{name}|pcs={pcs}"
                    if key in data and not args.force:
                        continue
                    y = ms.pcs_apply(mag, ph, y0, pcs, "coef", "peak", win) if pcs > 0 else y0
                    sc = ms.score_all(pool, clean, y.numpy())
                    data[key] = {"pesq": sc[:, 0].round(4).tolist(), "snr": sc[:, 1].round(3).tolist()}
                    path.write_text(json.dumps(data))
                    print(f"[{split}] {key}: PESQ {np.nanmean(sc[:, 0]):.4f} SNR {sc[:, 1].mean():.2f}", flush=True)
            print(f"[{split}] bins with the clean magnitude inside the members' range: {inside * 100:.1f} %", flush=True)
            if split == "hard":
                ids = [r["segment_id"] for r in ms.read_manifest(split)]
                for b in ("lowsnr", "newlow", "babble", "reverb"):
                    idx = [i for i, sid in enumerate(ids) if sid.endswith(b)]
                    print(f"[hard:{b}] " + "  ".join(
                        f"{k} {np.nanmean(np.array(v['pesq'])[idx]):.3f}" for k, v in data.items()), flush=True)


def report(args) -> None:
    splits = [s for s in args.splits if (STORE / f"{s}.json").exists()]
    data = {s: json.loads((STORE / f"{s}.json").read_text()) for s in splits}
    keys = [k for k in data[splits[0]] if all(k in data[s] for s in splits)]
    mean = {k: {s: float(np.nanmean(data[s][k]["pesq"])) for s in splits} for k in keys}
    snr = {k: {s: float(np.mean(data[s][k]["snr"])) for s in splits} for k in keys}
    sel = {k: float(np.mean([mean[k][s] for s in SELECT_ON if s in splits])) for k in keys}
    ref = next((k for k in keys if k.split("|")[0] == args.ref), None)
    print("| weights | " + " | ".join(splits) + " | chosen-on mean |")
    print("|---|" + "---|" * (len(splits) + 1))
    order = sorted(keys, key=sel.get, reverse=True)
    for k in order[:args.top] + ([ref] if ref and ref not in order[:args.top] else []):
        mark = " (ref)" if k == ref else ""
        print(f"| {k.split('|')[0]}{mark} | " + " | ".join(f"{mean[k][s]:.3f} / {snr[k][s]:.2f}" for s in splits)
              + f" | {sel[k]:.4f} |")
    if ref:
        print(f"\nPer-file PESQ difference against {args.ref}, 95 % bootstrap interval [better / worse files]:\n")
        print("| weights | " + " | ".join(splits) + " |")
        print("|---|" + "---|" * len(splits))
        for k in [k for k in order[:args.top] if k != ref]:
            cells = []
            for s in splits:
                d = np.array(data[s][k]["pesq"]) - np.array(data[s][ref]["pesq"])
                d = d[np.isfinite(d)]
                lo, hi = ms.boot_ci(d)
                cells.append(f"{d.mean():+.3f} ({lo:+.3f}, {hi:+.3f}) [{int((d > 0).sum())}/{int((d < 0).sum())}]")
            print(f"| {k.split('|')[0]} | " + " | ".join(cells) + " |")
    # what a per-file choice of the weights could reach at most (needs the clean reference: a ceiling only)
    print("\nCeiling of choosing the weights per file (best combination of each file, with the reference):\n")
    for s in splits:
        allp = np.array([data[s][k]["pesq"] for k in keys])
        best_fixed = max(keys, key=lambda k: mean[k][s])
        print(f"  {s}: best fixed {mean[best_fixed][s]:.3f} ({best_fixed.split('|')[0]}), "
              f"per-file best {np.nanmean(np.nanmax(allp, 0)):.3f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--members", nargs="+", default=["L", "F", "R"])
    ap.add_argument("--anchor", default="L", help="member whose phase is used; its weight is at least --min-anchor tenths")
    ap.add_argument("--min-anchor", type=int, default=3)
    ap.add_argument("--combos", nargs="*", default=[], help="only these, e.g. L0.5+F0.2+R0.3")
    ap.add_argument("--gain", default="")
    ap.add_argument("--pcs", type=float, default=0.5)
    ap.add_argument("--splits", nargs="+", default=["validation", "newnoise", "hard", "lowband", "tau", "taulow"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--oracle", action="store_true", help="ceiling of a per-bin softmax over the members")
    ap.add_argument("--ref", default="L0.5+F0.2+R0.3")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args(argv)
    (report if args.report else oracle if args.oracle else run)(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
