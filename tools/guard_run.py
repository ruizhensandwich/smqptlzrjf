"""Run train.py and stop it early when the run leaves agreed limits (stage 6-A, 2026-12-02).

    python tools/guard_run.py --config configs/tflocoformer_ft_6a.json --tag 6a

train.py itself stops on `patience` epochs without a `min_delta` gain of the selection score.
This guard reads the run's history.csv after every epoch and stops the run for reasons train.py
does not know (user decision 2026-12-02):

  alpha     the epoch mean of alpha_db (the gain that brings the output to the clean speech,
            se/losses.py) above --alpha-high or below --alpha-low for --alpha-epochs epochs in
            a row: the ensemble's level correction is limited to 1.35-1.65 (2.6-4.3 dB)
  baseline  validation or new-noise PESQ of the trained weights --drop or more below their
            epoch 0 value for --drop-epochs epochs in a row
  nan       a loss or score that is not finite

A stopped run is closed the way CLAUDE.md describes for a run stopped by hand: max_epochs in
the run's config.json becomes the last finished epoch and `train.py --resume` writes the
summary and scores best.pt. The reason goes to <run>/guard.json either way ("none" when the
run ended by itself).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
LIMITS = {"alpha_high": 4.2, "alpha_low": 2.6, "alpha_epochs": 2, "drop": 0.05, "drop_epochs": 3}
FINITE = ("train_loss", "validation_pesq_wb", "newnoise_pesq", "select_pesq", "alpha_db")
BASELINE = ("validation_pesq_wb", "newnoise_pesq")


def read_history(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [{k: float(v) for k, v in r.items() if v != ""} for r in csv.DictReader(f)]


def verdict(history: list[dict], limits: dict = LIMITS) -> str:
    """Why this run should stop now ("" = keep going). Row 0 is epoch 0, the start weights."""
    epochs = [h for h in history if h["epoch"] >= 1]
    if not epochs:
        return ""
    for h in epochs:
        bad = [k for k in FINITE if k in h and not math.isfinite(h[k])]
        if bad:
            return f"nan: {', '.join(bad)} not finite at epoch {int(h['epoch'])}"
    n = limits["alpha_epochs"]
    tail = [h["alpha_db"] for h in epochs[-n:] if "alpha_db" in h]
    if len(tail) == n and all(a > limits["alpha_high"] for a in tail):
        return f"alpha: above {limits['alpha_high']} dB for {n} epochs ({tail})"
    if len(tail) == n and all(a < limits["alpha_low"] for a in tail):
        return f"alpha: below {limits['alpha_low']} dB for {n} epochs ({tail})"
    start = next((h for h in history if h["epoch"] == 0), None)
    n = limits["drop_epochs"]
    if start is not None and len(epochs) >= n:
        low = [k for k in BASELINE if k in start
               and all(h.get(k, math.inf) <= start[k] - limits["drop"] for h in epochs[-n:])]
        if low:
            return (f"baseline: {', '.join(low)} at least {limits['drop']} below epoch 0 "
                    f"for {n} epochs")
    return ""


def stop_tree(proc: subprocess.Popen, grace: float = 60.0) -> None:
    """Stop the training process AND every process it started.

    The trainer's helper processes (data loader workers, the PESQ pool) are forked after CUDA is up
    and keep the device open: if only the trainer is stopped they can hold its GPU memory, and the
    next run on the same card dies of memory shortage (6-B, 2026-12-03: 17.9 GB stayed taken).
    The trainer runs in its own session (see main), so the whole group can be signalled.
    """
    def signal_all(sig) -> None:
        if os.name == "posix":
            try:
                os.killpg(proc.pid, sig)
                return
            except (ProcessLookupError, PermissionError):
                pass
        if proc.poll() is None:
            proc.send_signal(sig)

    signal_all(signal.SIGTERM)
    try:
        proc.wait(grace)
    except subprocess.TimeoutExpired:
        pass
    if os.name == "posix":
        signal_all(signal.SIGKILL)          # whatever of the group is still there
    elif proc.poll() is None:
        proc.kill()
    proc.wait()


def close_run(run: Path, python: str) -> None:
    """Finish a stopped run at its last finished epoch (summary, score of best.pt)."""
    if not (run / "last.pt").is_file():
        return
    done = int(read_history(run / "history.csv")[-1]["epoch"])
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    cfg["train"]["max_epochs"] = max(1, done)
    cfg["train"]["min_epochs"] = min(cfg["train"]["min_epochs"], cfg["train"]["max_epochs"])
    (run / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n",
                                     encoding="utf-8")
    subprocess.run([python, "train.py", "--resume", str(run)], cwd=ROOT, check=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--poll", type=float, default=30.0, help="seconds between looks")
    for k, v in LIMITS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    args = ap.parse_args(argv)
    limits = {k: getattr(args, k) for k in LIMITS}

    before = {p.name for p in RUNS.glob("*")} if RUNS.is_dir() else set()
    cmd = [sys.executable, "train.py", "--config", args.config, "--tag", args.tag]
    if args.note:
        cmd += ["--note", args.note]
    train = subprocess.Popen(cmd, cwd=ROOT, start_new_session=(os.name == "posix"))
    run, reason, seen = None, "", -1
    while train.poll() is None:
        time.sleep(args.poll)
        if run is None:
            new = sorted(p for p in RUNS.glob(f"*_{args.tag}") if p.name not in before)
            run = new[-1] if new else None
        if run is None or not (run / "history.csv").is_file():
            continue
        try:
            history = read_history(run / "history.csv")
        except (OSError, ValueError):
            continue                                    # being written: look again
        if not history or history[-1]["epoch"] == seen:
            continue
        seen = history[-1]["epoch"]
        reason = verdict(history, limits)
        if reason:
            print(f"guard: stopping the run after epoch {int(seen)}: {reason}", flush=True)
            stop_tree(train)
            close_run(run, sys.executable)
            break
    code = train.returncode
    if run is not None:
        (run / "guard.json").write_text(json.dumps(
            {"stopped_by_guard": bool(reason), "reason": reason or "none", "limits": limits,
             "train_exit_code": code}, indent=2) + "\n", encoding="utf-8")
        print(f"guard: {run.name} finished ({reason or 'run ended by itself'}, train exit {code})",
              flush=True)
    return 0 if reason else (code or 0)


if __name__ == "__main__":
    raise SystemExit(main())
