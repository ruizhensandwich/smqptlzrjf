"""Human sounds of the 100 Nonspeech Sounds: a training noise pool and a held-out crowd check split.

    python tools/make_human_noise.py --zip data/external/nonspeech/Nonspeech.zip [--fetch]   # pool
    python tools/make_human_noise.py --zip data/external/nonspeech/Nonspeech.zip --split     # data/crowd/

Source: 100 Nonspeech Sounds (collected by Guoning Hu, Ohio State PNL), the collection the course's
Nonspeech noise comes from. The original address is gone; Wayback Machine copy of 2024-04-15:
    http://web.archive.org/web/20240415114942id_/http://web.cse.ohio-state.edu/pnl/corpus/HuNonspeech/Nonspeech.zip
(Nonspeech.zip, 10,455,790 bytes). Its page (HuCorpus.html) states no licence and asks to cite
Hu G. and Wang D.L. (2010), "A tandem algorithm for pitch estimation and voiced speech segregation",
IEEE Trans. Audio, Speech, and Language Processing 18, 2067-2079.

The course train and validation data use 74 of the 100 sounds: every one except the 26 human sounds
(N1-N17 crowd, N83-N85 cough, N87 snore, N89-N90 laugh, N91-N92 yawn, N93 cry; checked against
both samples.csv on 2026-12-04). The idea, the choice of sounds and the held-out five are the
teammate's (gaga00-gaga00/Hero, branch human-pool); this file is written for this repository's
recipe-based remixing.

Pool (config data.remix_recipes, noise "human"): 21 sounds, i.e. the 26 minus crowd N1, N3, N7, N11,
N12 (se.data.HELD_OUT_HUMAN, drawn once by the teammate with seed 2026). The sounds are short, so
each is tiled and cut at random offsets; the sounds take turns, so each has the same number of
windows. Windows next to silent (mean power below -60 dB) are drawn again; each is scaled to a peak
of 0.5 (the level a training item hears is set later by its SNR).
    data/external/nonspeech/train_noise_16k.npy   [clips, 48000] int16
    data/external/nonspeech/train_noise_16k.csv   filename, category, start_s

Check split "crowd" (--split): every validation clean file with a window of one of the five held-out
crowd sounds (in turn) at its target SNR minus 2 dB. Scoring only; the loader refuses a pool that
lists one of the five. Nothing here is committed: data/ is git-ignored.
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from se import SAMPLE_RATE  # noqa: E402
from se.data import (EXTERNAL_NOISE, HELD_OUT_HUMAN, HUMAN_SOUNDS, data_root, human_name,  # noqa: E402
                     load_waveforms, read_manifest)
from tools.make_newnoise import mix, to_16k_mono  # noqa: E402

URL = ("http://web.archive.org/web/20240415114942id_/http://web.cse.ohio-state.edu/pnl/corpus/"
       "HuNonspeech/Nonspeech.zip")
SECONDS = 3
MIN_POWER = 1e-6                # -60 dB
PEAK = 0.5
SPLIT, SNR_SHIFT_DB = "crowd", -2.0


def training_sounds() -> list[int]:
    return sorted(set(HUMAN_SOUNDS) - set(HELD_OUT_HUMAN))


def read_sounds(zip_path: Path, codes) -> dict[int, np.ndarray]:
    """{code: 16 kHz mono float64} for n<code>.wav anywhere in the archive; all must be there."""
    want, got = set(codes), {}
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            m = re.fullmatch(r"n(\d+)\.wav", Path(name).name.lower())
            if m and int(m.group(1)) in want:
                x, rate = sf.read(io.BytesIO(z.read(name)), dtype="float64")
                got[int(m.group(1))] = to_16k_mono(x, rate)
    if set(got) != want:
        raise ValueError(f"{zip_path}: sounds {sorted(want - set(got))} are missing")
    return got


def cut(sound: np.ndarray, n: int, rng) -> tuple[np.ndarray, int]:
    """A random n-sample window of the tiled sound and its start."""
    w = np.tile(sound, n // len(sound) + 2)
    a = int(rng.integers(0, len(w) - n))
    return w[a:a + n], a


def windows(sounds: dict[int, np.ndarray], count: int, n: int, rng) -> tuple[np.ndarray, list[dict]]:
    """count windows of n samples as int16 at peak 0.5; the sounds take turns."""
    codes, clips, rows, k = sorted(sounds), [], [], 0
    while len(clips) < count:
        if k > 50 * count:
            raise ValueError("the sounds are next to silent")
        code = codes[k % len(codes)]
        k += 1
        w, a = cut(sounds[code], n, rng)
        if np.mean(w ** 2) < MIN_POWER:
            continue
        clips.append(np.round(w * (PEAK / np.abs(w).max()) * 32768).astype(np.int16))
        rows.append({"filename": human_name(code), "category": HUMAN_SOUNDS[code],
                     "start_s": round(a / SAMPLE_RATE, 2)})
    return np.stack(clips), rows


def build_pool(zip_path: Path, count: int, seed: int) -> Path:
    sounds = read_sounds(zip_path, training_sounds())
    clips, rows = windows(sounds, count, SECONDS * SAMPLE_RATE, np.random.default_rng(seed))
    out = data_root() / EXTERNAL_NOISE["human"]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, clips, allow_pickle=False)
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} windows of {len(sounds)} human sounds {sorted(sounds)} "
          f"(held out: {list(HELD_OUT_HUMAN)}) -> {out.as_posix()}")
    return out


def crowd_rows(val_rows: list[dict], clean_all: np.ndarray, sounds: dict[int, np.ndarray], seed: int):
    """Yield (manifest row, noisy, clean) of the check split."""
    rng = np.random.default_rng(seed)
    codes = sorted(sounds)
    turn = rng.permutation(len(val_rows))            # which file gets which sound is not file order
    n = clean_all.shape[-1]
    for i, (v, clean) in enumerate(zip(val_rows, clean_all)):
        code = codes[int(np.where(turn == i)[0][0]) % len(codes)]
        for _ in range(100):
            noise, a = cut(sounds[code], n, rng)
            if np.mean(noise ** 2) >= MIN_POWER:
                break
        else:
            raise ValueError(f"n{code}.wav is next to silent")
        snr = float(v["target_snr_db"]) + SNR_SHIFT_DB
        noisy, clean, gain_db = mix(clean, noise, snr)
        sid = f"{v['segment_id']}_crowd"
        yield ({"segment_id": sid, "clean_path": f"{SPLIT}/clean/{sid}.wav",
                "noisy_path": f"{SPLIT}/noisy/{sid}_noisy.wav", "sample_rate_hz": SAMPLE_RATE,
                "num_samples": n, "noise_category": "crowd", "noise_collection": "Nonspeech",
                "noise_code": f"N{code:03d}", "noise_difficulty": "heldout", "target_snr_db": snr,
                "split": SPLIT, "source_segment_id": v["segment_id"],
                "noise_start_s": round(a / SAMPLE_RATE, 2), "gain_db": round(gain_db, 2)}, noisy, clean)


def build_split(zip_path: Path, seed: int) -> Path:
    root = data_root()
    sounds = read_sounds(zip_path, HELD_OUT_HUMAN)
    clean_all = load_waveforms("validation", root)[:, 1].astype(np.float64)
    out = root / SPLIT
    for sub in ("clean", "noisy"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for old in (out / sub).glob("*.wav"):
            old.unlink()
    rows = []
    for row, noisy, clean in crowd_rows(read_manifest("validation", root), clean_all, sounds, seed):
        sf.write(str(root / row["clean_path"]), clean, SAMPLE_RATE, subtype="PCM_16")
        sf.write(str(root / row["noisy_path"]), noisy, SAMPLE_RATE, subtype="PCM_16")
        rows.append(row)
    with open(out / "samples.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} files, held-out crowd sounds {sorted(sounds)} at target SNR {SNR_SHIFT_DB:+g} dB "
          f"-> {out.as_posix()}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True, type=Path, help="where Nonspeech.zip is (or is downloaded to)")
    ap.add_argument("--fetch", action="store_true", help="download the archive first (10 MB)")
    ap.add_argument("--split", action="store_true", help="build the crowd check split instead of the pool")
    ap.add_argument("--clips", type=int, default=1596, help="windows in the pool (76 per sound)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.fetch and not args.zip.is_file():
        args.zip.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-L", "--fail", "--retry", "5", "-o", str(args.zip), URL], check=True)
    if args.split:
        build_split(args.zip, args.seed)
    else:
        build_pool(args.zip, args.clips, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
