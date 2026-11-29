"""Build the "tau" split: validation speech mixed with noise NO model here has trained on.

    python tools/make_tau_split.py --list            # which TAU zip holds which scenes (reads only the zip indexes)
    python tools/make_tau_split.py --fetch           # download the zips that cover all 10 scenes, then build
    python tools/make_tau_split.py                   # build from zips already there
    python tools/make_tau_split.py --low             # the "taulow" split: same clips at -5 or 0 dB

Why: the newnoise split's noise is ESC-50 fold 5, the same 50 classes (and the same Freesound
origin) as the ESC-50 folds 1-4 we train with, and MUSAN/FSD50K are Freesound too, while DEMAND
is in the DNS Challenge and VoiceBank-DEMAND data the pretrained models learned from. So none
of them says how a model does on noise it has truly never heard. TAU Urban Acoustic Scenes 2019
(Mesaros, Heittola, Virtanen; https://zenodo.org/records/2589280; non-commercial academic use)
was recorded by its authors in 10 European cities: airport, shopping mall, metro station,
pedestrian street, public square, street with traffic, tram, bus, metro, park (10 s clips,
48 kHz stereo). It is used ONLY here, never for training.

This split keeps the 164 validation clean files and their SNRs (as the newnoise split does)
and takes one TAU clip per file: scenes in turn (16 or 17 files each), no recording location
twice, a random 3 s window of the 10 s clip (--seed), channels averaged, resampled to 16 kHz,
scaled so power(clean) / power(noise) over the whole file is the file's target SNR; noisy and
clean are lowered together if the mixture would clip. The scene is in noise_difficulty, so
evaluate.py --split tau prints one line per scene.

With --low the same speech and the same noise windows are mixed at -5 or 0 dB instead (drawn per
file, --seed) into the "taulow" split: unseen noise AND low SNR, like the hard split's newlow
subset but with noise from outside ESC-50.

Only the zips needed to cover the 10 scenes are downloaded (--list shows the choice; each zip is
about 1.7 GB). Output: <data>/tau/{clean,noisy}/*.wav (PCM_16) and samples.csv in the course
format. The files contain students' recordings: data/ is git-ignored, nothing may be published.
"""
from __future__ import annotations

import argparse
import csv
import json
import struct
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from se import SAMPLE_RATE  # noqa: E402
from se.data import data_root, load_waveforms, read_manifest  # noqa: E402
from tools.make_newnoise import mix, to_16k_mono  # noqa: E402

SPLIT = "tau"
LOW_SPLIT, LOW_SNRS = "taulow", (-5.0, 0.0)
API = "https://zenodo.org/api/records/2589280"
SCENES = ("airport", "bus", "metro", "metro_station", "park", "public_square", "shopping_mall",
          "street_pedestrian", "street_traffic", "tram")
MIN_NOISE_POWER = 1e-8


def tau_dir() -> Path:
    return data_root() / "external" / "tau2019"


def zenodo_files() -> list[dict]:
    with urllib.request.urlopen(API) as r:
        return json.load(r)["files"]


def _get(url: str, first: int, last: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
    with urllib.request.urlopen(req) as r:
        return r.read()


def remote_names(url: str, size: int) -> list[str]:
    """File names inside a remote zip, from its central directory (two range requests)."""
    tail = _get(url, max(0, size - 65536), size - 1)
    k = tail.rfind(b"PK\x05\x06")
    if k < 0:
        raise ValueError(f"no end of central directory in {url}")
    cd_size, cd_offset = struct.unpack("<II", tail[k + 12:k + 20])
    cd, names, i = _get(url, cd_offset, cd_offset + cd_size - 1), [], 0
    while i + 46 <= len(cd) and cd[i:i + 4] == b"PK\x01\x02":
        n_name, n_extra, n_comment = struct.unpack("<HHH", cd[i + 28:i + 34])
        names.append(cd[i + 46:i + 46 + n_name].decode("utf-8", "replace"))
        i += 46 + n_name + n_extra + n_comment
    return names


def scene_of(name: str) -> str:
    stem = Path(name).name
    for s in sorted(SCENES, key=len, reverse=True):          # metro_station before metro
        if stem.startswith(s + "-"):
            return s
    return ""


def choose_zips(index: dict[str, set]) -> list[str]:
    """Fewest zips that hold all 10 scenes (greedy)."""
    left, chosen = set(SCENES), []
    while left:
        best = max(sorted(index), key=lambda z: len(index[z] & left))
        if not index[best] & left:
            raise ValueError(f"no zip holds {sorted(left)}")
        chosen.append(best)
        left -= index[best]
    return sorted(chosen)


def list_zips() -> tuple[list[dict], dict[str, set]]:
    files = [f for f in zenodo_files() if ".audio." in f["key"]]
    index = {}
    for f in sorted(files, key=lambda f: int(f["key"].split(".")[-2])):
        names = remote_names(f["links"]["self"], f["size"])
        index[f["key"]] = {scene_of(n) for n in names} - {""}
        print(f"  {f['key']}: {len(names)} files, scenes {sorted(index[f['key']])}", flush=True)
    return files, index


def fetch(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    files, index = list_zips()
    chosen = choose_zips(index)
    print(f"downloading {chosen} ({sum(f['size'] for f in files if f['key'] in chosen) / 1e9:.1f} GB)",
          flush=True)
    for f in files:
        if f["key"] not in chosen:
            continue
        target = folder / f["key"]
        if not target.is_file() or target.stat().st_size != f["size"]:
            tmp = target.with_suffix(".part")
            urllib.request.urlretrieve(f["links"]["self"], tmp)
            tmp.replace(target)
        with zipfile.ZipFile(target) as z:
            z.extractall(folder)
        print(f"  {f['key']} unpacked", flush=True)


def clips_by_scene(folder: Path) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    for p in sorted(folder.rglob("*.wav")):
        s = scene_of(p.name)
        if s:
            out.setdefault(s, []).append(p)
    return out


def location(path: Path) -> str:
    """'airport-barcelona-0-0-a.wav' -> 'airport-barcelona-0' (one recording location)."""
    return "-".join(path.stem.split("-")[:3])


def plan(n_files: int, by_scene: dict[str, list[Path]], rng: np.random.Generator) -> list[Path]:
    """Scenes in turn, random order of files and clips; a scene's locations are spread out:
    every location once before any location twice (the downloaded zips hold only some of a
    scene's locations), never the same clip twice."""
    pools = {}
    for s in SCENES:
        clips = list(by_scene.get(s, []))
        rng.shuffle(clips)
        by_loc: dict[str, list[Path]] = {}
        for c in clips:
            by_loc.setdefault(location(c), []).append(c)
        order, rounds = [], list(by_loc.values())
        while any(rounds):                                 # round robin over the locations
            order += [r.pop() for r in rounds if r]
        pools[s] = order[::-1]                             # pop() from the end = first in order
    missing = [s for s in SCENES if not pools[s]]
    if missing:
        raise ValueError(f"no clips of scenes {missing}: run --fetch")
    chosen, k = [], 0
    while len(chosen) < n_files:
        s = SCENES[k % len(SCENES)]
        if not pools[s]:
            raise ValueError(f"not enough {s} clips")
        chosen.append(pools[s].pop())
        k += 1
    return [chosen[i] for i in rng.permutation(n_files)]


def build(folder: Path, seed: int, low: bool = False) -> list[dict]:
    root = data_root()
    val_rows = read_manifest("validation", root)
    clean_all = load_waveforms("validation", root)[:, 1].astype(np.float64)
    n = clean_all.shape[-1]
    rng = np.random.default_rng(seed)
    chosen = plan(len(val_rows), clips_by_scene(folder), rng)
    split = LOW_SPLIT if low else SPLIT
    low_rng = np.random.default_rng(seed + 1)
    out = root / split
    for sub in ("clean", "noisy"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for old in (out / sub).glob("*.wav"):
            old.unlink()
    rows = []
    for v, path, clean in zip(val_rows, chosen, clean_all):
        x, rate = sf.read(str(path), dtype="float64")
        x = to_16k_mono(x, rate)
        start = int(rng.integers(0, x.size - n + 1))
        noise = x[start:start + n]
        if np.mean(noise ** 2) < MIN_NOISE_POWER or np.mean(clean ** 2) <= 0:
            raise ValueError(f"silent material: {path.name} / {v['segment_id']}")
        low_snr = LOW_SNRS[int(low_rng.integers(len(LOW_SNRS)))]  # drawn always: same windows either way
        snr = low_snr if low else float(v["target_snr_db"])
        noisy, clean, gain_db = mix(clean, noise, snr)
        sid = f"{v['segment_id']}_{split}"
        paths = {"clean": f"{split}/clean/{sid}.wav", "noisy": f"{split}/noisy/{sid}_noisy.wav"}
        sf.write(str(root / paths["clean"]), clean, SAMPLE_RATE, subtype="PCM_16")
        sf.write(str(root / paths["noisy"]), noisy, SAMPLE_RATE, subtype="PCM_16")
        rows.append({"segment_id": sid, "clean_path": paths["clean"], "noisy_path": paths["noisy"],
                     "sample_rate_hz": SAMPLE_RATE, "num_samples": n,
                     "noise_category": scene_of(path.name), "noise_collection": "TAU2019",
                     "noise_code": path.name, "noise_difficulty": scene_of(path.name),
                     "target_snr_db": snr, "split": split, "source_segment_id": v["segment_id"],
                     "noise_start_s": round(start / SAMPLE_RATE, 2), "gain_db": round(gain_db, 2)})
    with open(out / "samples.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="show the scenes of every zip and the choice")
    ap.add_argument("--fetch", action="store_true", help="download the chosen zips first")
    ap.add_argument("--low", action="store_true", help="build the taulow split (-5 / 0 dB)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.list:
        _, index = list_zips()
        print(f"zips covering all scenes: {choose_zips(index)}")
        return 0
    folder = tau_dir()
    if args.fetch:
        fetch(folder)
    rows = build(folder, args.seed, args.low)
    per_scene = {s: sum(r["noise_difficulty"] == s for r in rows) for s in SCENES}
    lowered = sum(r["gain_db"] < 0 for r in rows)
    split = LOW_SPLIT if args.low else SPLIT
    print(f"{split}: {len(rows)} pairs {per_scene}, {lowered} lowered -> {(data_root() / split).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
