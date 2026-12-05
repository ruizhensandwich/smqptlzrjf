"""Build the WHAM! noise pool for training.

    python tools/make_wham_noise.py --zip /path/wham_noise.zip            # zip -> pool
    python tools/make_wham_noise.py --zip /path/wham_noise.zip --fetch    # download the zip first
    python tools/make_wham_noise.py --zip Z --clips 10000 --seed 0

WHAM! noise dataset (Wichern, Antognini, Flynn, Zhu, McQuinn, Crow, Manilow, Le Roux, "WHAM!:
Extending Speech Separation to Noisy Environments", Interspeech 2019; http://wham.whisper.ai/):
about 80 hours recorded at 44 places in the San Francisco Bay Area (coffee shops, restaurants,
bars, office buildings, parks), segments with intelligible speech removed by its authors.
Licence: Creative Commons Attribution-NonCommercial 4.0 International.
Archive: https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/wham_noise.zip
(17 GB, 35 GB unzipped; 16 kHz, 2 channels, 32-bit float WAV; folders tr / cv / tt, split by
recording place).

Only the training split (wham_noise/tr/) is read, straight from the zip (nothing is unzipped
to disk). --clips files are drawn at random; of each, one random 3 s window of the first
channel, skipped when next to silent (mean power below -60 dB), scaled to a peak of 0.5 (the
level a training item hears is set later by its SNR, se/data.py RemixedSpeech).

Output, read by se/data.py (config data.remix_recipes, noise "wham"):
    data/external/wham/train_noise_16k.npy     [clips, 48000] int16
    data/external/wham/train_noise_16k.csv     filename, split, start_s, peak
Nothing here is committed: data/ is git-ignored. Not for evaluation: the validation sets of
this repository use other noise (ESC-50 fold 5, TAU).
"""
from __future__ import annotations

import argparse
import csv
import io
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from se import SAMPLE_RATE  # noqa: E402
from se.data import EXTERNAL_NOISE, data_root  # noqa: E402

URL = "https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/wham_noise.zip"
SECONDS = 3
MIN_POWER = 1e-6                # -60 dB
PEAK = 0.5
SPLIT = "tr"


def training_members(names: list[str]) -> list[str]:
    """The WAV files of the training split, sorted; an error if there are none."""
    keep = sorted(n for n in names if n.lower().endswith(".wav")
                  and Path(n).parent.name == SPLIT and not Path(n).name.startswith("."))
    if not keep:
        raise ValueError(f"no .wav under a folder named {SPLIT!r} in the archive")
    return keep


def window(x: np.ndarray, rate: int, rng: np.random.Generator):
    """One random 3 s window of the first channel as (int16 clip, start in s, peak before
    scaling), or None when the file is not 16 kHz, too short or the window next to silent."""
    n = SECONDS * SAMPLE_RATE
    x = x[:, 0] if x.ndim == 2 else x
    if rate != SAMPLE_RATE or len(x) < n:
        return None
    start = int(rng.integers(0, len(x) - n + 1))
    w = x[start:start + n].astype(np.float64)
    peak = float(np.abs(w).max())
    if not np.isfinite(w).all() or np.mean(w ** 2) < MIN_POWER:
        return None
    w = w * (PEAK / peak)
    return np.round(w * 32768).astype(np.int16), start / SAMPLE_RATE, peak


def build(zip_path: Path, clips: int, seed: int) -> tuple[np.ndarray, list[dict]]:
    rng = np.random.default_rng(seed)
    out, rows = [], []
    with zipfile.ZipFile(zip_path) as z:
        members = training_members(z.namelist())
        for i in rng.permutation(len(members)):
            if len(out) == clips:
                break
            with z.open(members[i]) as f:
                x, rate = sf.read(io.BytesIO(f.read()), dtype="float32", always_2d=True)
            got = window(x, rate, rng)
            if got is None:
                continue
            out.append(got[0])
            rows.append({"filename": Path(members[i]).name, "split": SPLIT,
                         "start_s": round(got[1], 2), "peak": round(got[2], 5)})
            if len(out) % 1000 == 0:
                print(f"{len(out)} clips", flush=True)
    if not out:
        raise ValueError("no usable clip")
    print(f"training split: {len(members)} files, {len(out)} clips taken")
    return np.stack(out), rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True, help="where wham_noise.zip is (or is downloaded to)")
    ap.add_argument("--fetch", action="store_true", help="download the archive first (17 GB)")
    ap.add_argument("--clips", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    zip_path = Path(args.zip)
    if args.fetch:
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-L", "--fail", "--retry", "5", "-C", "-", "-o", str(zip_path), URL],
                       check=True)
    clips, rows = build(zip_path, args.clips, args.seed)
    out = data_root() / EXTERNAL_NOISE["wham"]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, clips, allow_pickle=False)
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} clips of WHAM! {SPLIT} -> {out.as_posix()} ({out.stat().st_size / 2 ** 20:.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
