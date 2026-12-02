"""Build the babble noise pool for training: several Zeroth-Korean talkers at once.

    python tools/make_babble.py                       # speech pool -> babble pool
    python tools/make_babble.py --clips 2000 --talkers 3 8 --spread-db 3 --seed 0

Reads the training speech pool of tools/make_external_speech.py (Zeroth-Korean, OpenSLR 40,
CC BY 4.0: data/external/zeroth/train_speech_16k.npy with one row per clip in the .csv, 105
speakers) and writes clips of background speech. The original FLAC files are not needed.

Per clip: a number of talkers drawn uniformly from --talkers (both ends included), all of
different speakers; one pool clip of each, shifted in time by a random amount (wrapping
around, so pauses do not line up), brought to the same RMS and then moved by a random
-spread..+spread dB so that the talkers are not equally loud; the sum is scaled to a peak of
0.5. The level a training item hears is set later by its SNR (se/data.py RemixedSpeech).

In training these clips are *noise* under the course's own speech (config data.remix_recipes,
noise "babble_zeroth"); Zeroth is never the target there.

The 10 speakers left out of the speech pool (se.data.HELD_OUT_ZEROTH_SPEAKERS) are the talkers
of the hard set's babble subset (tools/make_hardset.py). A speech pool that lists one of them
is refused, and se.data.load_external_noise checks the written list again.

Output next to the speech pool, read by se/data.py:
    babble_noise_16k.npy     [clips, 48000] int16
    babble_noise_16k.csv     n_talkers, speakers (a|b|c), clips (rows of the speech pool)
Nothing here is committed: data/ is git-ignored.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from se.data import EXTERNAL_NOISE, EXTERNAL_SPEECH, HELD_OUT_ZEROTH_SPEAKERS, data_root  # noqa: E402

PEAK = 0.5


def check_speakers(speakers: list[str], most_talkers: int) -> list[str]:
    """The pool's speakers, sorted; an error if a held-out one is among them or they are too few."""
    names = sorted(set(speakers))
    bad = sorted(set(names) & set(HELD_OUT_ZEROTH_SPEAKERS))
    if bad:
        raise ValueError(f"the speech pool holds {bad}: the talkers of the hard set's babble subset")
    if len(names) < most_talkers:
        raise ValueError(f"{len(names)} speakers cannot give {most_talkers} different talkers")
    return names


def babble_clip(speech: np.ndarray, speakers: list[str], k: int, rng: np.random.Generator,
                spread_db: float = 3.0) -> tuple[np.ndarray, list[str], list[int]]:
    """k talkers of different speakers at once: (float64 mix with peak PEAK, speakers, pool rows)."""
    names = sorted(set(speakers))
    chosen = [names[i] for i in rng.choice(len(names), size=k, replace=False)]
    rows, mix = [], np.zeros(speech.shape[-1])
    for name in chosen:
        own = [i for i, s in enumerate(speakers) if s == name]
        row = own[int(rng.integers(len(own)))]
        x = np.roll(speech[row].astype(np.float64), int(rng.integers(speech.shape[-1])))
        rms = np.sqrt(np.mean(x ** 2))
        if rms <= 0:
            raise ValueError(f"speech pool clip {row} is silent")
        mix += x / rms * 10 ** (rng.uniform(-spread_db, spread_db) / 20)
        rows.append(row)
    return mix * (PEAK / np.max(np.abs(mix))), chosen, rows


def build(speech: np.ndarray, speakers: list[str], clips: int, talkers: tuple[int, int],
          spread_db: float, seed: int) -> tuple[np.ndarray, list[dict]]:
    low, high = talkers
    if not 2 <= low <= high:
        raise ValueError("--talkers is LOW HIGH with 2 <= LOW <= HIGH")
    check_speakers(speakers, high)
    rng = np.random.default_rng(seed)
    out, rows = np.empty((clips, speech.shape[-1]), dtype=np.int16), []
    for c in range(clips):
        k = int(rng.integers(low, high + 1))
        mix, names, used = babble_clip(speech, speakers, k, rng, spread_db)
        out[c] = np.round(mix * 32768).astype(np.int16)
        rows.append({"n_talkers": k, "speakers": "|".join(names),
                     "clips": "|".join(str(u) for u in used)})
    return out, rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=int, default=2000)
    ap.add_argument("--talkers", type=int, nargs=2, default=(3, 8), metavar=("LOW", "HIGH"))
    ap.add_argument("--spread-db", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    source = data_root() / EXTERNAL_SPEECH["zeroth"]
    if not source.is_file():
        raise SystemExit(f"{source} is missing: run python tools/make_external_speech.py")
    with open(source.with_suffix(".csv"), encoding="utf-8") as f:
        speakers = [r["speaker"] for r in csv.DictReader(f)]
    speech = np.load(source, mmap_mode="r", allow_pickle=False)
    if len(speakers) != len(speech):
        raise SystemExit(f"{source}: {len(speech)} clips but {len(speakers)} rows in its list")
    pool, rows = build(speech, speakers, args.clips, tuple(args.talkers), args.spread_db, args.seed)
    out = data_root() / EXTERNAL_NOISE["babble_zeroth"]
    np.save(out, pool, allow_pickle=False)
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    counts = np.bincount([r["n_talkers"] for r in rows])
    print(f"{out}: {len(pool)} clips of {pool.shape[-1] / 16000:g} s from {len(set(speakers))} "
          f"speakers; talkers per clip: "
          + ", ".join(f"{k}: {n}" for k, n in enumerate(counts) if n), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
