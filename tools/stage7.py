"""Stage 7: settle the ensemble's M slot, search the mixing weights (global, then three bands)
with out-of-fold validation, and check the scoring path against the submission path.

    python tools/mix_study.py dump --members Z=... F=... R=... B=... C=... W=... --splits ...
    python tools/stage7.py mslot  --base R --cands B C W          # -> results/stage7/mslot.md
    python tools/stage7.py ratio                                   # -> results/stage7/ratio.md
    python tools/stage7.py parity --paths Z=... F=... M=... --out weights/candidates/X.pt

Everything works on the member outputs kept by tools/mix_study.py (runs/mix_study/<split>/
<name>.npy) and scores the 16-bit file denoise.py would write. The ensemble is always
L 0.5 + F 0.2 + M 0.3 unless searched: STFT 400/100 magnitude mean, L's phase, PCS 0.5, no EQ;
L (--l, default Z = the 0.85 interpolation of the fine-tuned TF-Locoformer) gets the level
correction proj 1.484 [1.35, 1.65].

mslot   Each candidate in the M slot against --base, paired differences with 95 % intervals on
        six sets. A candidate replaces the base only if it loses nowhere on GUARD (validation,
        tau, taulow, the hard set's reverb subset: interval not entirely below 0) and its gain
        on the hard set's babble subset is real (interval above 0); of several, the largest
        babble gain. Otherwise the base stays. The verdict goes to runs/mix_study/stage7.json.

ratio   Weights for the settled M. The objective is the mean of the mean PESQ of validation,
        tau and taulow only: newnoise and the hard set's newlow are ESC-50 like part of the
        training noise, so they and the other sets are scored for the chosen settings and
        reported, never optimised. Two steps, each judged out of fold (leave one validation
        speaker out; every set is built on the same 164 validation utterances, so the folds
        are by speaker and the same in every set):
          1. global: every split of tenths with L at 0.3 or more. The weights picked on four
             speakers are scored on the fifth; adopted only if that out-of-fold score beats
             0.5 / 0.2 / 0.3 with an interval above 0.
          2. three bands (se/bands.py): in each band the centre weights or the centre tilted by
             0.2 towards one member (4 x 4 x 4 settings). Adopted only if the out-of-fold score
             of picking among them beats the centre with an interval above 0.

parity  Builds the ensemble file of the decision (tools/make_ensemble.py), runs it through
        se.inference.enhance (what denoise.py calls) on --n validation files and compares the
        16-bit result and its PESQ with the scoring path above. Fails beyond --max-steps
        16-bit steps or --max-pesq PESQ.

Scores per file: runs/mix_study/scores_stage7/<split>.json (git-ignored: students' recordings).
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import mix_study as ms  # noqa: E402
import ratio_grid as rg  # noqa: E402
from se.bands import BANDS, bin_weights  # noqa: E402
from se.data import read_manifest  # noqa: E402

STORE = ms.CACHE / "scores_stage7"
DECISION = ms.CACHE / "stage7.json"
SPLITS = ("validation", "newnoise", "hard", "lowband", "tau", "taulow")
OBJECTIVE = ("validation", "tau", "taulow")
MONITOR = ("newnoise", "hard", "lowband")
LEVEL = "proj:1.484:1.35:1.65"
BASE_RATIO = (0.5, 0.2, 0.3)                       # L, F, M
PCS = 0.5
GUARD = ("validation", "tau", "taulow", "hard:reverb")
GAIN = "hard:babble"
HARD_SUBSETS = ("lowsnr", "newlow", "babble", "reverb")
TILT = 0.2


# ---------------------------------------------------------------- mixing (the scoring path)
def mix(outs: dict, weights: dict | None, phase: str, pcs: float, bands: dict | None = None):
    """Magnitude mean of the members (one weight each, or per band), phase of `phase`, PCS.

    outs: name -> float64 tensor [N, T]. weights: name -> weight. bands: band -> {name: weight}
    (se/bands.py), replaces weights. Returns float64 numpy [N, T].
    """
    import torch
    names = sorted(set(weights or {}) | {m for b in (bands or {}).values() for m in b})
    win = torch.hann_window(400, dtype=torch.float64)
    spec = {m: torch.stft(outs[m], 400, 100, window=win, return_complex=True) for m in {*names, phase}}
    if bands is None:
        total = sum(weights.values())
        mag = sum(spec[m].abs() * (weights[m] / total) for m in names)
    else:
        per_bin = bin_weights([[bands[b].get(m, 0.0) for m in names] for b in BANDS])
        mag = sum(spec[m].abs() * per_bin[i][:, None] for i, m in enumerate(names))
    ph = torch.angle(spec[phase])
    y = torch.istft(torch.polar(mag, ph), 400, 100, window=win, length=outs[phase].shape[-1])
    if pcs > 0:
        y = ms.pcs_apply(mag, ph, y, pcs, "coef", "peak", win)
    return y.numpy()


def key_of(weights: dict | None, bands: dict | None = None) -> str:
    """One name per setting; band weights that are the same in every band are a global setting."""
    clean = lambda w: {m: round(float(v), 4) for m, v in sorted(w.items()) if v > 0}   # noqa: E731
    if bands is not None:
        rows = [clean(bands[b]) for b in BANDS]
        if rows[0] != rows[1] or rows[1] != rows[2]:
            return "bands " + " | ".join(f"{b} {ms.label_of(r)}" for b, r in zip(BANDS, rows))
        weights = rows[0]
    return "global " + ms.label_of(clean(weights))


def load_outs(split: str, names, l_name: str):
    import torch
    noisy, clean = ms.load_split(split)
    outs = {m: torch.from_numpy(ms.apply_gain(f"{l_name}:{LEVEL}", m, noisy, ms.member(split, m)))
            for m in names}
    return clean, outs


def score_settings(pool, splits, settings: dict, names, l_name: str, force: bool = False) -> None:
    """settings: key -> (weights, bands). Scores the missing ones on the splits."""
    STORE.mkdir(parents=True, exist_ok=True)
    for split in splits:
        path = STORE / f"{split}.json"
        data = json.loads(path.read_text()) if path.exists() else {}
        todo = {k: v for k, v in settings.items() if force or k not in data}
        if not todo:
            continue
        clean, outs = load_outs(split, names, l_name)
        for k, (weights, bands) in todo.items():
            sc = ms.score_all(pool, clean, mix(outs, weights, l_name, PCS, bands))
            data[k] = {"pesq": sc[:, 0].round(4).tolist(), "snr": sc[:, 1].round(3).tolist()}
            path.write_text(json.dumps(data))
            print(f"[{split}] {k}: PESQ {np.nanmean(sc[:, 0]):.4f} SNR {sc[:, 1].mean():.2f}", flush=True)


def stored(split: str, key: str, what: str = "pesq") -> np.ndarray:
    return np.array(json.loads((STORE / f"{split}.json").read_text())[key][what], dtype=float)


def subset_mask(name: str) -> tuple[str, np.ndarray | None]:
    """'hard:reverb' -> ('hard', mask of its files); 'tau' -> ('tau', None)."""
    split, _, sub = name.partition(":")
    if not sub:
        return split, None
    return split, np.array([r["noise_difficulty"] == sub for r in read_manifest(split)])


def paired(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, int, int]:
    d = (a - b)[np.isfinite(a - b)]
    lo, hi = ms.boot_ci(d)
    return float(d.mean()), lo, hi, int((d > 0).sum()), int((d < 0).sum())


def show(p) -> str:
    return f"{p[0]:+.3f} [{p[1]:+.3f}, {p[2]:+.3f}] {p[3]}/{p[4]}"


# ---------------------------------------------------------------- M slot
def m_verdict(diffs: dict, base: str) -> tuple[str, dict]:
    """diffs: candidate -> {set: (mean, lo, hi, ...)} against the base. -> (the M to use, why)."""
    why, passed = {}, {}
    for cand, d in diffs.items():
        lost = [s for s in GUARD if d[s][2] < 0]                 # interval entirely below 0
        gain = d[GAIN][1] > 0                                     # interval entirely above 0
        if lost:
            why[cand] = "rejected: loses on " + ", ".join(lost)
        elif not gain:
            why[cand] = f"rejected: no real gain on {GAIN} ({d[GAIN][0]:+.3f}, interval reaches 0)"
        else:
            why[cand] = f"passes: {GAIN} {d[GAIN][0]:+.3f}, no loss on {', '.join(GUARD)}"
            passed[cand] = d[GAIN][0]
    if not passed:
        return base, why
    winner = max(passed, key=passed.get)
    return winner, why


def cmd_mslot(args) -> None:
    cands = [args.base, *args.cands]
    ratio = dict(zip((args.l, "F"), BASE_RATIO[:2]))
    settings = {f"mslot {m}": ({**ratio, m: BASE_RATIO[2]}, None) for m in cands}
    with ProcessPoolExecutor(args.workers) as pool:
        for m in cands:                                     # one candidate's outputs at a time
            score_settings(pool, SPLITS, {f"mslot {m}": settings[f"mslot {m}"]}, (args.l, "F", m),
                           args.l, args.force)
    columns = [*SPLITS, *(f"hard:{s}" for s in HARD_SUBSETS)]
    mean, diffs = {}, {m: {} for m in args.cands}
    for col in columns:
        split, mask = subset_mask(col)
        pick = (lambda x: x[mask]) if mask is not None else (lambda x: x)       # noqa: E731
        ref = pick(stored(split, f"mslot {args.base}"))
        mean[col] = {m: float(np.nanmean(pick(stored(split, f"mslot {m}")))) for m in cands}
        for m in args.cands:
            diffs[m][col] = paired(pick(stored(split, f"mslot {m}")), ref)
    winner, why = m_verdict(diffs, args.base)
    lines = ["# 7단계 A: 앙상블 M 자리 후보 비교", "",
             f"앙상블 = {args.l} 0.5 + F 0.2 + M 0.3, 크기 평균 + {args.l} 위상 + PCS {PCS}, EQ 없음. "
             f"{args.l} = TF-Locoformer 보간 0.85(음량 보정 proj), F = MossFormerGAN. 기준 M = {args.base}. "
             "점수는 16비트 출력의 PESQ-WB 평균.", "",
             "## 평균", "", "| M | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    lines += [f"| {m} | " + " | ".join(f"{mean[c][m]:.3f}" for c in columns) + " |" for m in cands]
    lines += ["", f"## 짝지은 차이 (후보 − {args.base}, 평균 [95 % 구간] 개선/악화 파일 수)", "",
              "| M | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    lines += [f"| {m} | " + " | ".join(show(diffs[m][c]) for c in columns) + " |" for m in args.cands]
    lines += ["", "## 판정", "",
              f"기준: {', '.join(GUARD)}에서 손해가 없고(95 % 구간 전체가 0 아래가 아님) {GAIN}의 이득이 "
              "실제일 때(구간 전체가 0 위)만 교체한다. 여럿이면 babble 이득이 가장 큰 후보.", ""]
    lines += [f"- {m}: {why[m]}" for m in args.cands]
    lines += ["", f"**M = {winner}**" + (" (기준 그대로)" if winner == args.base else " (교체)")]
    write_report(args.out or ROOT / "results" / "stage7" / "mslot.md", lines)
    save_decision({"l": args.l, "m": winner, "m_base": args.base, "m_why": why})


# ---------------------------------------------------------------- weights
def speakers_of(split: str) -> np.ndarray:
    """The validation speaker of every file of a split (all sets reuse the validation speech)."""
    found = [re.search(r"speaker\d+", r["segment_id"]) for r in read_manifest(split)]
    if not all(found):
        raise ValueError(f"{split}: a segment_id without a speaker")
    return np.array([f.group(0) for f in found])


def objective(scores: dict, key: str, masks: dict | None = None) -> float:
    """Mean over the objective sets of the mean PESQ of the setting (on the masked files)."""
    return float(np.mean([np.nanmean(scores[key][s][masks[s]] if masks else scores[key][s])
                          for s in scores[key]]))


def out_of_fold(scores: dict, groups: dict, keys: list[str]) -> tuple[dict, dict]:
    """Leave one speaker out: the best of `keys` on the others, scored on that speaker.

    scores: key -> {set: per-file PESQ}; groups: set -> speaker of every file.
    -> ({set: per-file PESQ of the setting picked without that file's speaker}, {speaker: key}).
    """
    sets = list(groups)
    held = {s: np.full(len(groups[s]), np.nan) for s in sets}
    picked = {}
    for speaker in sorted(set(np.concatenate([groups[s] for s in sets]))):
        train = {s: groups[s] != speaker for s in sets}
        best = max(keys, key=lambda k: objective({k: {s: scores[k][s] for s in sets}}, k, train))
        picked[speaker] = best
        for s in sets:
            held[s][~train[s]] = scores[best][s][~train[s]]
    return held, picked


def against(held: dict, scores: dict, ref: str):
    """Paired difference of the out-of-fold scores against one fixed setting, all sets together."""
    sets = list(held)
    return paired(np.concatenate([held[s] for s in sets]),
                  np.concatenate([scores[ref][s] for s in sets]))


def tilted(centre: dict, towards: str, amount: float = TILT) -> dict:
    """The centre weights with `amount` moved to one member from the others in equal parts."""
    others = [m for m in centre if m != towards]
    w = {m: max(0.0, centre[m] - amount / len(others)) for m in others}
    w[towards] = centre[towards] + amount
    total = sum(w.values())
    return {m: round(v / total, 4) for m, v in w.items()}


def band_settings(centre: dict) -> dict:
    """key -> (None, bands): centre or one tilt in each band (the all-centre one is global)."""
    options = [centre, *(tilted(centre, m) for m in centre)]
    out = {}
    for rows in itertools.product(options, repeat=len(BANDS)):
        bands = dict(zip(BANDS, rows))
        out[key_of(None, bands)] = (None, bands)
    return out


def gather(keys, sets) -> dict:
    return {k: {s: stored(s, k) for s in sets} for k in keys}


def cmd_ratio(args) -> None:
    decision = json.loads(DECISION.read_text()) if DECISION.exists() else {}
    l_name = args.l or decision.get("l", "Z")
    m_name = args.m or decision.get("m")
    if not m_name:
        raise SystemExit("no M: run mslot first or pass --m")
    names = (l_name, "F", m_name)
    base = dict(zip(names, BASE_RATIO))
    base_key = key_of(base)
    groups = {s: speakers_of(s) for s in OBJECTIVE}
    with ProcessPoolExecutor(args.workers) as pool:
        # 1. global weights
        grid = {key_of(w): (w, None) for w in rg.weight_grid(list(names), l_name, 3)}
        grid.setdefault(base_key, (base, None))
        score_settings(pool, OBJECTIVE, grid, names, l_name, args.force)
        g_scores = gather(grid, OBJECTIVE)
        g_best = max(grid, key=lambda k: objective(g_scores, k))
        g_held, g_picked = out_of_fold(g_scores, groups, list(grid))
        g_diff = against(g_held, g_scores, base_key)
        g_adopt = g_diff[1] > 0 and g_best != base_key
        centre_key = g_best if g_adopt else base_key
        centre = {m: grid[centre_key][0].get(m, 0.0) for m in names}
        # 2. three bands around the centre
        banded = band_settings(centre)
        banded[centre_key] = grid[centre_key]
        score_settings(pool, OBJECTIVE, banded, names, l_name, args.force)
        b_scores = gather(banded, OBJECTIVE)
        b_best = max(banded, key=lambda k: objective(b_scores, k))
        b_held, b_picked = out_of_fold(b_scores, groups, list(banded))
        b_diff = against(b_held, b_scores, centre_key)
        b_adopt = b_diff[1] > 0 and b_best != centre_key
        final_key = b_best if b_adopt else centre_key
        shown = {k: {**grid, **banded}[k] for k in dict.fromkeys((base_key, g_best, b_best, final_key))}
        score_settings(pool, SPLITS, shown, names, l_name, args.force)
    final = {**grid, **banded}[final_key]
    lines = ["# 7단계 B: 전역 비율과 3대역 비율 (OOF 교차검증)", "",
             f"멤버: {l_name} = TF-Locoformer 보간 0.85, F = MossFormerGAN, {m_name} = MP-SENet. 크기 평균 + "
             f"{l_name} 위상 + PCS {PCS}. 목적함수 = {', '.join(OBJECTIVE)}의 평균 PESQ의 평균. "
             f"{', '.join(MONITOR)}는 최적화에 쓰지 않고 고른 설정의 점수만 본다(새 잡음·newlow는 학습 잡음과 "
             "같은 ESC-50). OOF = validation 화자 5명 중 한 명을 빼고 고른 설정을 그 화자의 파일로 채점.", "",
             "## 1. 전역 비율 (0.1 단위, L 0.3 이상, " + f"{len(grid)}개)", "",
             "| 설정 | " + " | ".join(OBJECTIVE) + " | 목적함수 |", "|---|---|---|---|---|"]
    order = sorted(grid, key=lambda k: -objective(g_scores, k))
    for k in dict.fromkeys([*order[:8], base_key]):
        lines.append(f"| {k}{' (기준)' if k == base_key else ''} | "
                     + " | ".join(f"{np.nanmean(g_scores[k][s]):.4f}" for s in OBJECTIVE)
                     + f" | {objective(g_scores, k):.4f} |")
    lines += ["", f"- 전체 데이터 최고: `{g_best}` (기준 대비 목적함수 "
              f"{objective(g_scores, g_best) - objective(g_scores, base_key):+.4f})",
              "- 화자별로 고른 설정: " + ", ".join(f"{sp} → `{k}`" for sp, k in g_picked.items()),
              f"- OOF − 기준(0.5/0.2/0.3): {show(g_diff)}",
              f"- **판정: {'채택 `' + g_best + '`' if g_adopt else '기준 비율 유지'}** "
              "(OOF 차이의 95 % 구간이 0 위일 때만 채택)", "",
              f"## 2. 3대역 비율 (중심 `{centre_key}`, 대역마다 중심 또는 한 멤버 쪽으로 {TILT} 기울임, "
              f"{len(banded)}개)", "",
              "대역: 0~300 / 300~3400 / 3400~8000 Hz, 경계는 raised cosine(200~400 Hz, 3200~3600 Hz).", "",
              "| 설정 | " + " | ".join(OBJECTIVE) + " | 목적함수 |", "|---|---|---|---|---|"]
    order = sorted(banded, key=lambda k: -objective(b_scores, k))
    for k in dict.fromkeys([*order[:8], centre_key]):
        lines.append(f"| {k}{' (중심)' if k == centre_key else ''} | "
                     + " | ".join(f"{np.nanmean(b_scores[k][s]):.4f}" for s in OBJECTIVE)
                     + f" | {objective(b_scores, k):.4f} |")
    lines += ["", f"- 전체 데이터 최고: `{b_best}` (중심 대비 목적함수 "
              f"{objective(b_scores, b_best) - objective(b_scores, centre_key):+.4f})",
              "- 화자별로 고른 설정: " + ", ".join(f"{sp} → `{k}`" for sp, k in b_picked.items()),
              f"- OOF − 중심: {show(b_diff)}",
              f"- **판정: {'채택 `' + b_best + '`' if b_adopt else '대역별 비율 쓰지 않음'}**", "",
              "## 3. 고른 설정의 전체 점수 (모니터링 포함)", "",
              "| 설정 | " + " | ".join([*SPLITS, *(f'hard:{s}' for s in HARD_SUBSETS)]) + " |",
              "|---|" + "---|" * (len(SPLITS) + len(HARD_SUBSETS))]
    columns = [*SPLITS, *(f"hard:{s}" for s in HARD_SUBSETS)]

    def cell(k, col):
        split, mask = subset_mask(col)
        x = stored(split, k)
        return x[mask] if mask is not None else x

    for k in shown:
        tags = [t for t, kk in (("기준", base_key), ("전역 최고", g_best), ("대역 최고", b_best),
                                ("최종", final_key)) if kk == k]
        lines.append(f"| {k} ({', '.join(tags)}) | "
                     + " | ".join(f"{np.nanmean(cell(k, c)):.3f}" for c in columns) + " |")
    lines += ["", "| 차이 (− 기준) | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    for k in shown:
        if k != base_key:
            lines.append(f"| {k} | " + " | ".join(show(paired(cell(k, c), cell(base_key, c)))
                                                  for c in columns) + " |")
    worse = [c for c in columns if final_key != base_key
             and paired(cell(final_key, c), cell(base_key, c))[2] < 0]
    lines += ["", f"**최종 설정: `{final_key}`**"
              + (f" — 주의: 모니터링 묶음 {', '.join(worse)}에서 기준보다 낮다(구간 전체가 0 아래)" if worse else "")]
    write_report(args.out or ROOT / "results" / "stage7" / "ratio.md", lines)
    save_decision({"l": l_name, "m": m_name, "final_key": final_key,
                   "weights": final[0] and {m: final[0].get(m, 0.0) for m in names},
                   "bands": final[1], "global_adopted": bool(g_adopt), "bands_adopted": bool(b_adopt),
                   "global_oof": g_diff[:3], "bands_oof": b_diff[:3]})


# ---------------------------------------------------------------- parity with the submission path
def compare_paths(submitted: np.ndarray, scored: np.ndarray, clean: np.ndarray) -> dict:
    """Both as float waveforms before writing -> largest 16-bit step difference and both PESQ."""
    from se.inference import as_written
    a = as_written(np.clip(submitted, -1.0, ms.FULL_SCALE), ms.SAMPLE_RATE)
    b = as_written(np.clip(scored, -1.0, ms.FULL_SCALE), ms.SAMPLE_RATE)
    steps = np.abs(a - b) * 32768
    return {"max_steps": float(steps.max()), "mean_steps": float(steps.mean()),
            "pesq_submitted": ms._score((clean, submitted))[0], "pesq_scored": ms._score((clean, scored))[0]}


def cmd_parity(args) -> int:
    import torch
    from se.checkpoint import load_model, save_checkpoint
    from se.inference import enhance, pick_device
    from tools.make_ensemble import combine
    decision = json.loads(DECISION.read_text())
    l_name, m_name = decision["l"], decision["m"]
    names = (l_name, "F", m_name)
    paths = dict(item.split("=", 1) for item in args.paths)
    weights = decision.get("weights") or dict(zip(names, BASE_RATIO))
    bands = decision.get("bands")
    rows = [[bands[b].get(m, 0.0) for m in names] for b in BANDS] if bands else None
    model, model_args, meta = combine([ROOT / paths[m] for m in names], [weights[m] or 1e-9 for m in names]
                                      if bands else [weights[m] for m in names],
                                      [{"level": "proj"}, {}, {}], "mag", 0, PCS, rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(args.out, model, "ensemble", model_args, meta)
    mb = args.out.stat().st_size / 2 ** 20
    print(f"{args.out}: {meta['source']} ({mb:.2f} MB)", flush=True)
    device = pick_device(args.device)
    model, _ = load_model(args.out, device)                 # as denoise.py reads it
    noisy, clean = ms.load_split("validation")
    index = np.linspace(0, len(noisy) - 1, args.n).round().astype(int)
    outs = {m: torch.from_numpy(ms.apply_gain(f"{l_name}:{LEVEL}", m, noisy[index],
                                              ms.member("validation", m)[index])) for m in names}
    scored = mix(outs, None if bands else weights, l_name, PCS, bands)
    ok, ids = True, [r["segment_id"] for r in read_manifest("validation")]
    print("file | 16-bit steps max / mean | PESQ submission path / scoring path")
    for j, i in enumerate(index):
        r = compare_paths(enhance(model, noisy[i], ms.SAMPLE_RATE, device), scored[j], clean[i])
        fine = r["max_steps"] <= args.max_steps and abs(r["pesq_submitted"] - r["pesq_scored"]) <= args.max_pesq
        ok &= fine
        print(f"{ids[i]} | {r['max_steps']:.0f} / {r['mean_steps']:.3f} | {r['pesq_submitted']:.4f} / "
              f"{r['pesq_scored']:.4f} | {'ok' if fine else 'DIFFERENT'}", flush=True)
    print("parity: " + ("PASS" if ok else "FAIL")
          + f" (limits {args.max_steps:g} steps, {args.max_pesq:g} PESQ; setting `{decision.get('final_key', key_of(weights))}`)")
    return 0 if ok else 1


# ---------------------------------------------------------------- shared
def write_report(path: Path, lines: list[str]) -> None:
    text = "\n".join(lines) + "\n"
    print(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def save_decision(new: dict) -> None:
    old = json.loads(DECISION.read_text()) if DECISION.exists() else {}
    DECISION.parent.mkdir(parents=True, exist_ok=True)
    DECISION.write_text(json.dumps({**old, **new}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("mslot")
    a.add_argument("--base", default="R")
    a.add_argument("--cands", nargs="+", required=True)
    a.add_argument("--l", default="Z")
    b = sub.add_parser("ratio")
    b.add_argument("--l")
    b.add_argument("--m")
    for p in (a, b):
        p.add_argument("--workers", type=int, default=8)
        p.add_argument("--force", action="store_true")
        p.add_argument("--out", type=Path)
    c = sub.add_parser("parity")
    c.add_argument("--paths", nargs=3, required=True, metavar="NAME=WEIGHTS",
                   help="the weight files of L, F and M by their member names")
    c.add_argument("--out", type=Path, required=True, help="the ensemble file to build")
    c.add_argument("--n", type=int, default=5)
    c.add_argument("--max-steps", type=float, default=2.0)
    c.add_argument("--max-pesq", type=float, default=0.002)
    c.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    return {"mslot": cmd_mslot, "ratio": cmd_ratio, "parity": cmd_parity}[args.cmd](args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
