"""Build the "snrsweep" split: the same speech and noise at -5, 0, 5, 10 and 15 dB.

    python tools/make_snr_sweep.py          # needs the tau split (tools/make_tau_split.py) and its clips

Why: to tell how much of a model's loss comes from the SNR and how much from the kind of noise,
every validation clean file is mixed with two noises at each of five SNRs:
  course   its own validation noise (noisy - clean of the same pair): noise the models know
  tau      the TAU urban-scene window the tau split gave it: noise no model has trained on
so 164 x 2 x 5 = 1,640 pairs. noise_difficulty is "<source>_<snr>" (e.g. "tau_-5"), so
evaluate.py --split snrsweep prints one line per source and SNR; noise_category is the TAU scene
(or the course noise category). Same SNR definition and clipping rule as the other splits.
Output: <data>/snrsweep/{clean,noisy}/*.wav and samples.csv. Students' recordings: never publish.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from se import SAMPLE_RATE  # noqa: E402
from se.data import data_root, load_waveforms, read_manifest  # noqa: E402
from tools.make_newnoise import mix, to_16k_mono  # noqa: E402
from tools.make_tau_split import tau_dir  # noqa: E402

SPLIT = "snrsweep"
SNRS = (-5, 0, 5, 10, 15)


def tau_windows(root: Path, n: int) -> dict[str, tuple[np.ndarray, str]]:
    """validation segment id -> (the tau split's noise window, scene)."""
    files = {p.name: p for p in tau_dir().rglob("*.wav")}
    out = {}
    with open(root / "tau" / "samples.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            x, rate = sf.read(str(files[r["noise_code"]]), dtype="float64")
            x = to_16k_mono(x, rate)
            a = int(round(float(r["noise_start_s"]) * SAMPLE_RATE))
            out[r["source_segment_id"]] = (x[a:a + n], r["noise_category"])
    return out


def main() -> int:
    root = data_root()
    rows_v = read_manifest("validation", root)
    pairs = load_waveforms("validation", root).astype(np.float64)
    n = pairs.shape[-1]
    tau = tau_windows(root, n)
    out = root / SPLIT
    for sub in ("clean", "noisy"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for old in (out / sub).glob("*.wav"):
            old.unlink()
    rows = []
    for v, (noisy0, clean0) in zip(rows_v, pairs):
        own = noisy0 - clean0
        noises = {"course": (own, v["noise_category"]), "tau": tau[v["segment_id"]]}
        for source, (noise, category) in noises.items():
            if noise.size != n:
                raise ValueError(f"short noise for {v['segment_id']} ({source})")
            for snr in SNRS:
                noisy, clean, gain_db = mix(clean0, noise, float(snr))
                sid = f"{v['segment_id']}_{source}_{snr:+d}"
                paths = {"clean": f"{SPLIT}/clean/{sid}.wav", "noisy": f"{SPLIT}/noisy/{sid}_noisy.wav"}
                sf.write(str(root / paths["clean"]), clean, SAMPLE_RATE, subtype="PCM_16")
                sf.write(str(root / paths["noisy"]), noisy, SAMPLE_RATE, subtype="PCM_16")
                rows.append({"segment_id": sid, "clean_path": paths["clean"], "noisy_path": paths["noisy"],
                             "sample_rate_hz": SAMPLE_RATE, "num_samples": n,
                             "noise_category": category, "noise_collection": source,
                             "noise_code": v["noise_code"] if source == "course" else category,
                             "noise_difficulty": f"{source}_{snr:+d}", "target_snr_db": float(snr),
                             "split": SPLIT, "source_segment_id": v["segment_id"],
                             "gain_db": round(gain_db, 2)})
    with open(out / "samples.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{SPLIT}: {len(rows)} pairs ({len(rows_v)} files x 2 noises x {len(SNRS)} SNRs) -> {out.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
