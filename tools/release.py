"""Submission rounds: record them, tag them, push them, keep README in sync.

    python tools/release.py prepare 1 --summary "MaskCNN (course example settings)"
    python tools/release.py tag 1                  # after committing
    python tools/release.py push 1                 # secret scan, then push main + submission-1
    python tools/release.py submitted 1 [--date 2026-11-24]   # after the Learn Us post
    python tools/release.py leaderboard 1 --pesq 1.70 [--snr 12.9]
    python tools/release.py readme                 # only re-render README blocks

prepare  checks results/submissions/roundN/ (validation) and roundN/train/ were
         scored with the current code and weights (fingerprint), then writes the
         round into submissions.json and README: the results table and the
         reproduction block the notice asks for (seed, epochs, selected epoch and
         its validation score, settings, weight path). Commit afterwards.
tag      requires a clean working tree and a matching fingerprint, creates the
         annotated tag submission-N on HEAD.
push     runs tools/secret_scan.py, then `git push origin main` and the tag.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.common import (CHALLENGE, DEADLINE, REPO_URL, ROOT, TEAM, WEIGHTS,  # noqa: E402
                          fingerprint, get_round, git, load_submissions, round_dir,
                          save_submissions, tag_name)

README = ROOT / "README.md"
BLOCKS = {"submissions": ("<!-- submissions:start -->", "<!-- submissions:end -->"),
          "reproduce": ("<!-- reproduce:start -->", "<!-- reproduce:end -->")}


def round_result(n: int, split: str = "validation") -> dict:
    d = round_dir(n) if split == "validation" else round_dir(n) / split
    if not (d / "run_config.json").exists():
        sys.exit(f"{d.relative_to(ROOT)} missing. Run:  python evaluate.py --round {n}")
    info = json.loads((d / "run_config.json").read_text(encoding="utf-8"))
    with open(d / "summary.csv", encoding="utf-8-sig") as f:
        rows = {r["method"]: r for r in csv.DictReader(f)}
    return {"files": info["files"], "pesq": round(float(rows["submission"]["pesq"]), 4),
            "snr_db": round(float(rows["submission"]["snr_db"]), 3),
            "noisy_pesq": round(float(rows["noisy_input"]["pesq"]), 4),
            "noisy_snr_db": round(float(rows["noisy_input"]["snr_db"]), 3),
            "fingerprint": info.get("code_fingerprint")}


def require_fingerprint(n: int) -> dict:
    now = fingerprint()
    res = {}
    for split in ("validation", "train"):
        res[split] = round_result(n, split)
        if res[split]["fingerprint"] != now:
            sys.exit(f"round {n} {split} results were scored with code/weights "
                     f"{res[split]['fingerprint']}, current is {now}.\n"
                     f"Re-run:  python evaluate.py --round {n}")
    return res


SETTING_KEYS = ("batch_size", "lr", "adam_betas", "weight_decay", "max_epochs", "min_epochs",
                "patience", "min_delta", "lr_factor", "lr_patience", "min_lr", "optimizer",
                "scheduler", "lr_gamma", "select_by", "ema_decay", "discriminator",
                "init_discriminator", "loss_weights", "data.segment_seconds", "data.remix_prob",
                "data.remix_snr_db", "data.gain_db", "data.speed_factors", "data.speed_prob",
                "data.external_noise", "data.external_noise_prob", "data.external_speech",
                "data.external_speech_prob", "data.remix_recipes", "data.reverb_prob",
                "data.reverb_rt60")
# settings added after round 1: left out while switched off, so older rounds read as before
NEWER_KEYS = ("select_by", "ema_decay", "init_discriminator", "loss_weights",
              "data.remix_recipes", "data.reverb_prob", "data.reverb_rt60")


def run_settings(cfg: dict) -> dict:
    """The settings of a training run the notice asks for, from the config stored in its weights."""
    t = {**cfg.get("train", {}), **{f"data.{k}": v for k, v in cfg.get("data", {}).items()}}
    for k in ("discriminator", "init_discriminator", "loss_weights"):
        if cfg.get(k):
            t[k] = cfg[k]
    if not t.get("data.reverb_prob"):
        t.pop("data.reverb_rt60", None)
    if t.get("select_by") == ["validation"]:
        t.pop("select_by")
    return {k: t[k] for k in SETTING_KEYS
            if k in t and not (k in NEWER_KEYS and not t[k])}


def init_of(cfg: dict) -> tuple:
    from se.checkpoint import read_checkpoint
    init = cfg.get("init_weights") or ""
    source = None
    if init and (ROOT / init).is_file():
        source = read_checkpoint(ROOT / init)["meta"].get("source")
    return init, source


def member_info(m: dict) -> dict:
    """A member of an ensemble file, with the training details read from the member's own file."""
    from se.checkpoint import read_checkpoint
    out = dict(m)
    f = ROOT / m["file"]
    if not f.is_file():
        return out
    meta = read_checkpoint(f)["meta"]
    cfg = meta.get("config") or {}
    if not cfg:                                   # published weights used as they are
        return out
    init, source = init_of(cfg)
    select = meta.get("select_pesq")
    out.update({"trained_here": True, "init_weights": init, "init_source": source,
                "selection": meta.get("selection"), "train_settings": run_settings(cfg),
                "ema": f.stem.endswith("_ema"),
                "select_pesq": float(select) if select is not None else None,
                "torch": meta.get("torch"), "device": meta.get("device")})
    return out


def weights_info() -> dict:
    from se.checkpoint import read_checkpoint
    ck = read_checkpoint(WEIGHTS)
    m = ck["meta"]
    cfg = m.get("config") or {}
    init, init_source = init_of(cfg)
    members = [member_info(x) for x in m["members"]] if m.get("members") else None
    model_args = ({k: v for k, v in ck["model_args"].items() if k != "members"}
                  if members else ck["model_args"])
    return {"model": ck["model"], "model_args": model_args,
            "init_weights": init, "init_source": init_source,
            "parameters": m.get("parameters"), "loss": m.get("loss"),
            "seed": m.get("seed"), "epochs_completed": m.get("epochs_completed"),
            "best_epoch": m.get("best_epoch"), "stop_reason": m.get("stop_reason"),
            "best_val_pesq_training": m.get("best_val_pesq"),
            "config_path": m.get("config_path"), "overrides": m.get("overrides") or [],
            "run_id": m.get("run_id"), "device": m.get("device"), "torch": m.get("torch"),
            "source": m.get("source"), "members": members,
            "selection": m.get("selection"),
            "train_settings": run_settings(cfg),
            "weights_mb": round(WEIGHTS.stat().st_size / 2 ** 20, 2)}


def render_submissions(data: dict) -> str:
    lines = [f"팀명: **{data['team']}** · 저장소: {data['repository']}", "",
             "| 회차 | 태그 | 커밋 | 런어스 제출일 | 모델 | Validation PESQ | Validation SNR (dB) "
             "| Train PESQ | Train SNR (dB) | 히든 테스트 PESQ |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(data["rounds"], key=lambda r: r["round"]):
        v, tr, lb = r.get("validation") or {}, r.get("train") or {}, r.get("leaderboard") or {}
        lines.append("| {n} | `{tag}` | {c} | {sub} | {m} | {vp} | {vs} | {tp} | {ts} | {lb} |".format(
            n=r["round"], tag=r["tag"], c=f"`{r['commit'][:7]}`" if r.get("commit") else "태그 참조",
            sub=r.get("submitted_at") or "-", m=r.get("method_summary") or r["weights"]["model"],
            vp=f"{v['pesq']:.3f}" if v else "-", vs=f"{v['snr_db']:.2f}" if v else "-",
            tp=f"{tr['pesq']:.3f}" if tr else "-", ts=f"{tr['snr_db']:.2f}" if tr else "-",
            lb=f"{lb['pesq']:.3f}" if lb.get("pesq") is not None else "-"))
    lines += ["", "평가할 코드 버전 = 해당 회차 **태그**가 가리키는 커밋 (`git checkout <태그>`). "
              "점수는 `denoise.py`가 쓰는 16비트 WAV 그대로 채점한 Validation 164개·Train 1,296개 "
              "전체의 파일별 평균이며, 상세 결과는 [`results/submissions/`](results/submissions/) "
              "(train은 `roundN/train/`)."]
    return "\n".join(lines)


OUTSIDE = {"external_noise": {"esc50": "ESC-50 fold 1~4 잡음",
                              "esc50_wide": "ESC-50 fold 1~4 잡음 중 광대역·고역·정상 잡음",
                              "babble_zeroth": "Zeroth-Korean 105명의 말소리를 겹친 배경 말소리"},
           "external_speech": {"zeroth": "Zeroth-Korean 105명의 말소리"}}


def outside_data(ts: dict) -> str:
    """The outside training data of a run in words (README's outside-data table has the details)."""
    used = []
    for key, names in OUTSIDE.items():
        name = ts.get(f"data.{key}")
        if name:
            used.append(f"{names.get(name, name)} (재혼합 항목의 {ts.get(f'data.{key}_prob', 0):.0%})")
    for r in ts.get("data.remix_recipes") or []:
        for key, name in (("external_speech", r["speech"]), ("external_noise", r["noise"])):
            if name in OUTSIDE[key]:
                used.append(f"{OUTSIDE[key][name]} (재혼합 항목의 {r['share']:.0%})")
    return (", ".join(used) + " · 학습에만 사용, 출처·사용 범위는 아래 외부 데이터 표") if used \
        else "없음 (배포 train 데이터만)"


def render_reproduce(data: dict) -> str:
    if not data["rounds"]:
        return "_아직 제출 기록이 없습니다._"
    r = max(data["rounds"], key=lambda r: r["round"])
    w, v = r["weights"], r.get("validation") or {}
    cmd = "python train.py" + (f" --config {w['config_path']}" if w.get("config_path") else "") \
        + "".join(f" --set {s}" for s in w.get("overrides") or [])
    ts = w.get("train_settings") or {}
    settings = ", ".join(f"{k}={v}" for k, v in ts.items()) or "-"
    if w.get("members"):
        return render_ensemble(r, w, v)
    rows = [
        ("제출 회차", f"{r['round']}회차 (`{r['tag']}`)"),
        ("모델", f"`{w['model']}` {json.dumps(w['model_args'], ensure_ascii=False)}, "
                f"파라미터 {w['parameters']:,}개" if w.get("parameters") else f"`{w['model']}`"),
        ("가중치 파일", f"`weights/submission.pt` ({w['weights_mb']} MB, 설정 포함)"),
    ]
    if w.get("init_weights"):
        rows.append(("시작 가중치", f"`{w['init_weights']}`에서 이어 학습 (공개 사전학습 가중치, 출처: "
                                f"{w.get('init_source') or '아래 사용한 공개 코드 표'})"))
    elif "init_weights" in w:
        rows.append(("시작 가중치", "무작위 초기값 (처음부터 학습, 사전학습 가중치 없음)"))
    rows += [
        ("손실 함수", f"`{w.get('loss')}`"),
        ("seed", str(w.get("seed"))),
        ("학습 epoch", f"{w.get('epochs_completed')} epoch 실행 ({w.get('stop_reason')}), "
                     f"**{w.get('best_epoch')} epoch 가중치 선택**"),
        ("제출 가중치의 선택 근거", w.get("selection") or "학습 중 Validation PESQ-WB가 가장 높은 epoch"),
        ("선택 가중치의 검증 점수", f"학습 중 Validation PESQ-WB {w.get('best_val_pesq_training'):.4f} "
                             f"(float 출력) · 제출 경로(16비트 WAV) {v.get('pesq', float('nan')):.4f}"
         if w.get("best_val_pesq_training") is not None else f"{v.get('pesq')}"),
        ("학습 설정", settings),
        *([("외부 데이터", outside_data(ts))] if any(k.startswith("data.external_") for k in ts) else []),
        ("학습 명령", f"`{cmd}`"),
        ("학습 환경", f"PyTorch {w.get('torch')}, {w.get('device')}"),
        ("출처", w.get("source") or w.get("run_id") or "-"),
    ]
    return "\n".join(["| 항목 | 값 |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows])


def render_ensemble(r: dict, w: dict, v: dict) -> str:
    """Reproduction block of a weight file that holds several models (tools/make_ensemble.py)."""
    args = w.get("model_args") or {}
    members = w["members"]
    if args.get("combine") == "mag":
        how = ("STFT(창 400, 이동 100) **크기를 고정 비율로 평균**하고 위상은 모델 "
               f"{args.get('phase_member', 0) + 1}의 것을 씁니다")
    else:
        how = "출력 파형을 고정 비율로 평균합니다"
    if args.get("band_weights"):
        how += (". 평균 비율은 주파수 3대역(0~300 / 300~3400 / 3400~8000 Hz, 경계는 부드럽게 겹침)마다 "
                f"따로 씁니다(멤버 순서대로 저역 {args['band_weights'][0]}, 중역 {args['band_weights'][1]}, "
                f"고역 {args['band_weights'][2]})")
    if args.get("pcs"):
        how += f". 그 뒤 후처리 PCS(Perceptual Contrast Stretching)를 강도 {args['pcs']:g}로 적용합니다"
    cmd = ("python tools/make_ensemble.py --members " + " ".join(m["file"] for m in members)
           + " --weights " + " ".join(f"{m['weight']:g}" for m in members)
           + "".join(f" --member-set {i}:{k}={val}" for i, m in enumerate(members)
                     for k, val in (m.get("model_args_added") or {}).items())
           + (f" --combine {args['combine']}" if args.get("combine") else "")
           + (f" --phase-member {args.get('phase_member', 0)}" if args.get("combine") == "mag" else "")
           + (f" --pcs {args['pcs']:g}" if args.get("pcs") else "")
           + (" --band-weights " + " ".join(f"{v:g}" for row in args["band_weights"] for v in row)
              if args.get("band_weights") else "")
           + " --out weights/submission.pt")
    rows = [
        ("제출 회차", f"{r['round']}회차 (`{r['tag']}`)"),
        ("모델", f"`ensemble`: 아래 {len(members)}개 모델이 같은 입력을 각각 처리하고, {how} "
                f"(모든 파일에 같은 비율·같은 강도). 파라미터 합계 {w['parameters']:,}개"),
        ("가중치 파일", f"`weights/submission.pt` ({w['weights_mb']} MB, 모든 모델의 가중치와 설정 포함)"),
        ("선택 가중치의 검증 점수",
         f"제출 경로(16비트 WAV) Validation PESQ-WB {v.get('pesq', float('nan')):.4f}"),
        ("만드는 명령", f"`{cmd}`"),
    ]
    for i, m in enumerate(members, 1):
        name = f"모델 {i} (비율 {m['weight']:g})"
        head = f"`{m['model']}` · `{m['file']}` · 파라미터 {m.get('parameters'):,}개"
        if m.get("model_args_added"):
            head += " · 추가 설정 " + json.dumps(m["model_args_added"], ensure_ascii=False)
        if not m.get("trained_here"):
            rows.append((name, f"{head} · 공개 사전학습 가중치를 그대로 사용 (이어 학습 없음) · "
                               f"{m.get('source') or m.get('run_id') or '-'}"))
            continue
        ts = m.get("train_settings") or {}
        kind = "가중치 이동 평균(EMA)" if m.get("ema") else "가중치"
        rows.append((name, f"{head} · 이 저장소에서 이어 학습 (`{m.get('run_id')}`)"))
        rows.append((f"모델 {i} 시작 가중치",
                     f"`{m['init_weights']}`에서 이어 학습 (공개 사전학습 가중치, 출처: "
                     f"{m.get('init_source') or '아래 사용한 공개 코드 표'})"
                     if m.get("init_weights") else "무작위 초기값 (처음부터 학습, 사전학습 가중치 없음)"))
        rows.append((f"모델 {i} seed", str(m.get("seed"))))
        rows.append((f"모델 {i} 학습 epoch", f"**{m.get('best_epoch')} epoch의 {kind} 선택**"))
        score = (f"학습 중 Validation PESQ-WB {m['best_val_pesq']:.4f}"
                 if m.get("best_val_pesq") is not None else "-")
        if m.get("select_pesq") is not None:
            score += f", 선택 점수 {m['select_pesq']:.4f}"
        rows.append((f"모델 {i} 제출 가중치의 선택 근거",
                     f"{m.get('selection') or '학습 중 Validation PESQ-WB가 가장 높은 epoch'} ({score})"))
        rows.append((f"모델 {i} 학습 설정", ", ".join(f"{k}={val}" for k, val in ts.items()) or "-"))
        if any(k.startswith("data.external_") for k in ts):
            rows.append((f"모델 {i} 외부 데이터", outside_data(ts)))
        rows.append((f"모델 {i} 학습 명령", f"`python train.py --config {m['config_path']}`"
                     if m.get("config_path") else "-"))
        rows.append((f"모델 {i} 학습 환경", f"PyTorch {m.get('torch')}, {m.get('device')}"))
    return "\n".join(["| 항목 | 값 |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows])


def write_readme(data: dict) -> None:
    text = README.read_text(encoding="utf-8")
    for name, render in (("submissions", render_submissions), ("reproduce", render_reproduce)):
        start, end = BLOCKS[name]
        if start not in text or end not in text:
            sys.exit(f"README.md has no {start} ... {end} block")
        a, b = text.index(start) + len(start), text.index(end)
        text = text[:a] + "\n" + render(data) + "\n" + text[b:]
    README.write_text(text, encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("round", type=int)
    p.add_argument("--summary", help="one-line description of the model for the table")
    for name in ("tag", "push"):
        p = sub.add_parser(name); p.add_argument("round", type=int)
    p = sub.add_parser("submitted"); p.add_argument("round", type=int)
    p.add_argument("--date", default=date.today().isoformat())
    p = sub.add_parser("leaderboard"); p.add_argument("round", type=int)
    p.add_argument("--pesq", type=float, required=True); p.add_argument("--snr", type=float)
    sub.add_parser("readme")
    args = ap.parse_args(argv)

    data = load_submissions()
    data.update({"challenge": CHALLENGE, "deadline": DEADLINE, "repository": REPO_URL})
    data["team"] = data.get("team") or TEAM

    if args.cmd == "prepare":
        both = require_fingerprint(args.round)
        r = get_round(data, args.round)
        if r is None:
            r = {"round": args.round}
            data["rounds"].append(r)
        keys = ("files", "pesq", "snr_db", "noisy_pesq", "noisy_snr_db")
        r.update({"tag": tag_name(args.round), "weights": weights_info(),
                  "results": f"results/submissions/round{args.round}/",
                  "validation": {k: both["validation"][k] for k in keys},
                  "train": {k: both["train"][k] for k in keys},
                  "code_fingerprint": both["validation"]["fingerprint"]})
        if args.summary:
            r["method_summary"] = args.summary
        for k in ("commit", "submitted_at", "leaderboard"):
            r.setdefault(k, None)
        save_submissions(data)
        write_readme(data)
        print(f"round {args.round} recorded: validation PESQ {r['validation']['pesq']:.4f} "
              f"SNR {r['validation']['snr_db']:.2f} dB, train PESQ {r['train']['pesq']:.4f}\n"
              f"Next: commit, then  python tools/release.py tag {args.round}")

    elif args.cmd == "tag":
        if get_round(data, args.round) is None:
            sys.exit(f"round {args.round} not in submissions.json; run prepare first")
        require_fingerprint(args.round)
        if git("status", "--porcelain"):
            sys.exit("working tree is not clean: commit first (the tag must match what is pushed)")
        tag = tag_name(args.round)
        if git("tag", "--list", tag):
            sys.exit(f"tag {tag} already exists ({git('rev-list', '-n1', tag)[:7]})")
        git("tag", "-a", tag, "-m", f"{TEAM} submission round {args.round}")
        print(f"created {tag} -> {git('rev-parse', 'HEAD')[:7]}\n"
              f"Next:  python tools/release.py push {args.round}")

    elif args.cmd == "push":
        tag = tag_name(args.round)
        if not git("tag", "--list", tag):
            sys.exit(f"no tag {tag}; run  python tools/release.py tag {args.round}")
        scan = subprocess.run([sys.executable, str(ROOT / "tools" / "secret_scan.py"), "--staged"])
        if scan.returncode:
            sys.exit("secret scan failed: nothing pushed")
        for ref in ("main", tag):
            subprocess.run(["git", "push", "origin", ref], cwd=ROOT, check=True)
        print(f"pushed main and {tag}. Next: python tools/check_submission.py --round {args.round}")

    elif args.cmd == "submitted":
        r = get_round(data, args.round)
        tag = tag_name(args.round)
        if r is None or not git("tag", "--list", tag):
            sys.exit(f"round {args.round} has no tag {tag} yet")
        r["commit"] = git("rev-list", "-n1", tag)
        r["submitted_at"] = args.date
        save_submissions(data)
        write_readme(data)
        print(f"round {args.round}: commit {r['commit'][:7]}, submitted {args.date}")

    elif args.cmd == "leaderboard":
        r = get_round(data, args.round)
        if r is None:
            sys.exit(f"round {args.round} not in submissions.json")
        r["leaderboard"] = {"pesq": args.pesq, "snr_db": args.snr}
        save_submissions(data)
        write_readme(data)
        print(f"round {args.round}: hidden-test PESQ {args.pesq}")

    else:
        save_submissions(data)
        write_readme(data)
        print("README blocks updated")


if __name__ == "__main__":
    main()
