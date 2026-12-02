"""Stage 6: is a fine-tuned TF-Locoformer better in the ensemble's L slot? (works on member outputs)

    python tools/mix_study.py dump --members L=... A=... E=... X=... Y=... Z=... F=... R=... \
        --splits validation newnoise hard lowband tau taulow
    python tools/stage6_score.py --old L --new A E X Y Z [--post-pkg DIR]
    python tools/stage6_score.py --report --old L --new A E X Y Z --out results/stage6/l_slot.md

Members are the outputs kept by tools/mix_study.py (runs/mix_study/<split>/<name>.npy): --old is
the published TF-Locoformer, --new the candidates for its place, F and R the two other members
of the submission (MossFormerGAN, the fine-tuned MP-SENet). Every TF-Locoformer gets the
ensemble's level correction (level="proj": 1.484, limits 1.35-1.65). Three groups of scores, all
of the 16-bit file denoise.py would write:

  alone     each candidate by itself (STFT 400/100 and back, no PCS)
  phase     magnitude of one, phase of the other, for --old and the first --new: is the new
            phase itself better or only the magnitude? Also the ensemble with the new
            magnitude and the OLD model's phase
  ensemble  X 0.5 + F 0.2 + R 0.3, magnitude mean, phase of X, PCS 0.5 (the submission path)
  post      with --post-pkg: the same ensemble WITHOUT our PCS, then the teammate's fixed post
            filter (PCS 0.418 + 22-band EQ, <DIR>/se/post.py with <DIR>/configs/inference.json).
            A compatibility check only: the EQ is not tuned here and not in the submission path.

Scores per file go to runs/mix_study/scores_stage6/<split>.json (git-ignored: students'
recordings); --report prints means, subsets and paired differences with 95 % intervals.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import mix_study as ms  # noqa: E402
import ratio_grid as rg  # noqa: E402
from se.data import read_manifest  # noqa: E402

STORE = ms.CACHE / "scores_stage6"
SPLITS = ("validation", "newnoise", "hard", "lowband", "tau", "taulow")
LEVEL = "proj:1.484:1.35:1.65"
RATIO = {"F": 0.2, "R": 0.3}
SUBSETS = {"validation": ("noise_category", ("broadband_noise", "hf_channel")),
           "hard": ("noise_difficulty", ("lowsnr", "newlow", "babble", "reverb")),
           "lowband": ("noise_difficulty", ("esc_low", "synth_low", "esc_low_snr"))}


def plan(old: str, new: list[str], post: bool) -> list[tuple[str, dict, str, float, bool]]:
    """(key, weights, phase member, PCS strength, teammate post filter) of every score."""
    out = [(f"alone {m}", {m: 1.0}, m, 0.0, False) for m in (old, *new)]
    first = new[0]
    out += [(f"phase mag {first} + phase {old}", {first: 1.0}, old, 0.0, False),
            (f"phase mag {old} + phase {first}", {old: 1.0}, first, 0.0, False),
            (f"phase ensemble {first} + phase {old}", {first: 0.5, **RATIO}, old, 0.5, False)]
    out += [(f"ensemble {m}", {m: 0.5, **RATIO}, m, 0.5, False) for m in (old, *new)]
    if post:
        out += [(f"post {m}", {m: 0.5, **RATIO}, m, 0.0, True) for m in (old, *new)]
    return out


def load_post(pkg: Path):
    spec = importlib.util.spec_from_file_location("teammate_post", pkg / "se" / "post.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    profile = json.loads((pkg / "configs" / "inference.json").read_text(encoding="utf-8"))["postprocess"]
    return lambda y: np.stack([mod.apply_post(w, ms.SAMPLE_RATE, profile) for w in y])


def run(args) -> None:
    import torch
    STORE.mkdir(parents=True, exist_ok=True)
    loco = (args.old, *args.new)
    gain = ",".join(f"{m}:{LEVEL}" for m in loco)
    post = load_post(args.post_pkg) if args.post_pkg else None
    todo = plan(args.old, args.new, post is not None)
    with ProcessPoolExecutor(args.workers) as pool:
        for split in args.splits:
            noisy, clean = ms.load_split(split)
            outs = {m: torch.from_numpy(ms.apply_gain(gain, m, noisy, ms.member(split, m)))
                    for m in (*loco, *RATIO)}
            path = STORE / f"{split}.json"
            data = json.loads(path.read_text()) if path.exists() else {}
            for key, weights, phase, pcs, use_post in todo:
                if key in data and not args.force:
                    continue
                y = rg.mixed(outs, weights, phase, pcs)
                if use_post:
                    y = post(y)
                sc = ms.score_all(pool, clean, y)
                data[key] = {"pesq": sc[:, 0].round(4).tolist(), "snr": sc[:, 1].round(3).tolist()}
                path.write_text(json.dumps(data))
                print(f"[{split}] {key}: PESQ {np.nanmean(sc[:, 0]):.4f} SNR {sc[:, 1].mean():.2f}",
                      flush=True)


def paired(a: np.ndarray, b: np.ndarray) -> str:
    d = a - b
    lo, hi = ms.boot_ci(d)
    return f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] {int((d > 0).sum())}/{int((d < 0).sum())}"


def report(args) -> None:
    data = {s: json.loads((STORE / f"{s}.json").read_text()) for s in args.splits
            if (STORE / f"{s}.json").exists()}
    splits = list(data)
    pesq = lambda s, k: np.array(data[s][k]["pesq"], dtype=float)          # noqa: E731
    keys = [k for k, *_ in plan(args.old, args.new, True) if all(k in data[s] for s in splits)]
    lines = ["# 6단계: 이어 학습한 TF-Locoformer를 앙상블 L 자리에 넣은 점수", "",
             f"멤버: {args.old} = 공개 TF-Locoformer, 후보 = {', '.join(args.new)}, F = MossFormerGAN, "
             "R = 이어 학습한 MP-SENet(실험 8 EMA). TF-Locoformer 계열은 모두 음량 보정(proj 1.484, "
             "1.35~1.65). 점수는 16비트 출력의 PESQ-WB 평균.", "",
             "alone = 단독(PCS 없음), phase = 크기와 위상을 서로 바꾼 진단, ensemble = X 0.5 + F 0.2 + "
             "R 0.3 크기 평균 + X 위상 + PCS 0.5(제출 경로), post = 같은 앙상블에 우리 PCS 대신 팀원 "
             "후처리(PCS 0.418 + 22대역 EQ)를 얹은 호환 점검.", "",
             "## 평균", "", "| 항목 | " + " | ".join(splits) + " |", "|---|" + "---|" * len(splits)]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(f"{np.nanmean(pesq(s, k)):.3f}" for s in splits) + " |")
    lines += ["", "## SNR (dB)", "", "| 항목 | " + " | ".join(splits) + " |", "|---|" + "---|" * len(splits)]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(f"{np.mean(data[s][k]['snr']):.2f}" for s in splits) + " |")
    lines += ["", "## 묶음별", ""]
    for s, (column, names) in SUBSETS.items():
        if s not in data:
            continue
        rows = read_manifest(s)
        masks = {n: np.array([r[column] == n for r in rows]) for n in names}
        lines += [f"### {s}", "", "| 항목 | " + " | ".join(f"{n} ({int(m.sum())})" for n, m in masks.items()) + " |",
                  "|---|" + "---|" * len(masks)]
        for k in keys:
            lines.append(f"| {k} | " + " | ".join(f"{np.nanmean(pesq(s, k)[m]):.3f}" for m in masks.values()) + " |")
        lines.append("")
    lines += ["## 짝지은 차이 (후보 − 기준, 평균 [95 % 구간] 개선/악화 파일 수)", ""]
    for group in ("alone", "ensemble", "post"):
        ref = f"{group} {args.old}"
        if ref not in keys:
            continue
        lines += [f"### {group}: 기준 = {ref}", "", "| 후보 | " + " | ".join(splits) + " |",
                  "|---|" + "---|" * len(splits)]
        for m in args.new:
            k = f"{group} {m}"
            if k in keys:
                lines.append(f"| {k} | " + " | ".join(paired(pesq(s, k), pesq(s, ref)) for s in splits) + " |")
        lines.append("")
    first = args.new[0]
    pairs = [(f"phase mag {first} + phase {args.old}", f"alone {first}", "새 크기에서 옛 위상 − 새 위상"),
             (f"phase mag {args.old} + phase {first}", f"alone {args.old}", "옛 크기에서 새 위상 − 옛 위상"),
             (f"phase ensemble {first} + phase {args.old}", f"ensemble {first}", "새 앙상블에서 옛 위상 − 새 위상")]
    lines += ["### 위상 진단", "", "| 비교 | " + " | ".join(splits) + " |", "|---|" + "---|" * len(splits)]
    for a, b, text in pairs:
        if a in keys and b in keys:
            lines.append(f"| {text} | " + " | ".join(paired(pesq(s, a), pesq(s, b)) for s in splits) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", default="L")
    ap.add_argument("--new", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    ap.add_argument("--post-pkg", type=Path, help="folder with se/post.py and configs/inference.json")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    (report if args.report else run)(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
