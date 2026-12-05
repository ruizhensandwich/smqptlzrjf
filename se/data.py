"""Paired noisy/clean data (train, validation) with the notebook's waveform cache.

Data location: the environment variable DATA_ROOT if set, otherwise
<repo>/data. That folder holds train/ and validation/ exactly as distributed
(each with samples.csv, clean/, noisy/). No absolute path is needed anywhere.

The first load reads every WAV, checks rate and length, and stores the split
as one float32 array [pairs, 2 (noisy, clean), samples] in
<data>/.waveform_cache/; later loads read that file (rebuilt when samples.csv
changes).
"""
from __future__ import annotations

import csv
import os
import math
from copy import copy
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import torch
from scipy.signal import fftconvolve, resample_poly
from torch.utils.data import Dataset

from se import SAMPLE_RATE
from se.rir import response_pool

REPO = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation")
# External noise pools for training (built by tools/make_external_noise.py, never committed).
# ESC-50 fold 5 is the noise of the "newnoise" evaluation split and is never part of a pool.
# "babble_zeroth" = several Zeroth-Korean talkers at once (tools/make_babble.py), built from the
# training speech pool only: the 10 speakers left out of that pool are the talkers of the hard
# set's babble subset and are never part of it.
# "wham" = WHAM! noise (recordings in cafes, restaurants, bars, parks...; CC BY-NC 4.0), training
# split only (tools/make_wham_noise.py).
# "human" = human sounds of the 100 Nonspeech Sounds that the course data leave out
# (tools/make_human_noise.py), without the five crowd sounds kept for checking.
EXTERNAL_NOISE = {"esc50": "external/esc50/train_noise_16k.npy",
                  "babble_zeroth": "external/zeroth/babble_noise_16k.npy",
                  "wham": "external/wham/train_noise_16k.npy",
                  "human": "external/nonspeech/train_noise_16k.npy"}
# The 26 human sounds of the 100 Nonspeech Sounds (none is in the course train or validation data).
HUMAN_SOUNDS = {**{i: "crowd" for i in range(1, 18)}, 83: "cough", 84: "cough", 85: "cough",
                87: "snore", 89: "laugh", 90: "laugh", 91: "yawn", 92: "yawn", 93: "cry"}
# Crowd sounds kept for the "crowd" check split only (drawn once by the teammate, seed 2026;
# gaga00-gaga00/Hero): never in a training pool.
HELD_OUT_HUMAN = (1, 3, 7, 11, 12)
HELD_OUT_ESC_FOLD = 5
HELD_OUT_ZEROTH_SPEAKERS = ("174", "183", "189", "194", "197", "203", "204", "206", "209", "217")
# External clean speech pools for training (tools/make_external_speech.py, never committed).
EXTERNAL_SPEECH = {"zeroth": "external/zeroth/train_speech_16k.npy"}
MANIFEST_COLUMNS = {"segment_id", "clean_path", "noisy_path", "sample_rate_hz", "num_samples",
                    "noise_category", "noise_collection", "noise_code", "noise_difficulty",
                    "target_snr_db", "split"}


def data_root() -> Path:
    root = Path(os.environ["DATA_ROOT"]).expanduser() if os.environ.get("DATA_ROOT") \
        else REPO / "data"
    if not all((root / s / "samples.csv").is_file() for s in SPLITS):
        raise FileNotFoundError(
            f"{root} has no train/samples.csv and validation/samples.csv. Copy the distributed "
            "train/ and validation/ folders into data/ or set DATA_ROOT to their parent folder.")
    return root


def read_manifest(split: str, root: Path | None = None) -> list[dict]:
    root = root or data_root()
    text = (root / split / "samples.csv").read_text(encoding="utf-8-sig")
    rows = list(csv.DictReader(StringIO(text)))
    if not rows or not MANIFEST_COLUMNS <= set(rows[0]):
        raise ValueError(f"{split}/samples.csv: missing columns {MANIFEST_COLUMNS - set(rows[0] if rows else [])}")
    ids = [r["segment_id"] for r in rows]
    if len(set(ids)) != len(ids) or any(r["split"] != split for r in rows):
        raise ValueError(f"{split}/samples.csv: duplicated ids or wrong split column")
    return rows


def read_wav(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32")
    if sr != SAMPLE_RATE or x.ndim != 1:
        raise ValueError(f"16 kHz mono WAV required: {path}")
    return x


def load_waveforms(split: str, root: Path | None = None, rebuild: bool = False) -> np.ndarray:
    root = root or data_root()
    rows = read_manifest(split, root)
    n = int(rows[0]["num_samples"])
    if n <= 0 or any(int(r["num_samples"]) != n for r in rows):
        raise ValueError(f"{split}: all files must have the same positive num_samples")
    key = sha256((root / split / "samples.csv").read_bytes()).hexdigest()[:20]
    cache = root / ".waveform_cache" / f"{split}_v1_{SAMPLE_RATE}_{key}.npy"
    shape = (len(rows), 2, n)
    if cache.is_file() and not rebuild:
        try:
            w = np.load(cache, allow_pickle=False)
            if w.shape == shape and w.dtype == np.float32:
                return w
        except (OSError, ValueError, EOFError):
            pass
    w = np.empty(shape, dtype=np.float32)
    for i, r in enumerate(rows):
        noisy, clean = read_wav(root / r["noisy_path"]), read_wav(root / r["clean_path"])
        if noisy.size != n or clean.size != n:
            raise ValueError(f"length mismatch: {r['segment_id']}")
        w[i, 0], w[i, 1] = noisy, clean
    cache.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache.parent) as tmp:   # never leave a half-written cache
        t = Path(tmp) / cache.name
        np.save(t, w, allow_pickle=False)
        t.replace(cache)
    return w


def human_name(code: int) -> str:
    """How a Nonspeech sound is written in the human pool's list."""
    return f"n{int(code)}.wav"


def load_external_noise(name: str, root: Path | None = None) -> torch.Tensor:
    """The pool `name` as float32 [clips, samples]; its list must not contain held-out material
    (ESC-50 fold 5; for babble, the Zeroth speakers of the hard set's babble subset; for WHAM!,
    anything outside its training split; for human
    sounds, the five held-out crowd sounds)."""
    if name not in EXTERNAL_NOISE:
        raise ValueError(f"unknown external noise {name!r}; known: {sorted(EXTERNAL_NOISE)}")
    path = (root or data_root()) / EXTERNAL_NOISE[name]
    if not path.is_file():
        tool = {"babble_zeroth": "make_babble.py", "wham": "make_wham_noise.py --zip wham_noise.zip",
                "human": "make_human_noise.py --zip Nonspeech.zip --fetch"}             .get(name, "make_external_noise.py --fetch")
        raise FileNotFoundError(f"{path} is missing: run python tools/{tool}")
    with open(path.with_suffix(".csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if name == "babble_zeroth":
        talkers = {t for r in rows for t in r["speakers"].split("|")}
        if not talkers or talkers & set(HELD_OUT_ZEROTH_SPEAKERS):
            raise ValueError(f"{path} lists no talker or one of the hard set's babble talkers "
                             f"{sorted(talkers & set(HELD_OUT_ZEROTH_SPEAKERS))}")
    elif name == "wham":
        if not rows or {r["split"] for r in rows} != {"tr"}:
            raise ValueError(f"{path} must list clips of WHAM!'s training split (tr) only")
    elif name == "human":
        allowed = {human_name(c) for c in set(HUMAN_SOUNDS) - set(HELD_OUT_HUMAN)}
        if not rows or not {r["filename"] for r in rows} <= allowed:
            raise ValueError(f"{path} must list human Nonspeech sounds other than the held-out "
                             f"crowd sounds {HELD_OUT_HUMAN} only")
    elif HELD_OUT_ESC_FOLD in {int(r["fold"]) for r in rows}:
        raise ValueError(f"{path} contains fold {HELD_OUT_ESC_FOLD}, the newnoise evaluation noise")
    return torch.from_numpy(np.load(path, allow_pickle=False).astype(np.float32) / 32768.0)


def load_external_speech(name: str, root: Path | None = None) -> torch.Tensor:
    """The clean speech pool `name` as float32 [clips, samples]."""
    if name not in EXTERNAL_SPEECH:
        raise ValueError(f"unknown external speech {name!r}; known: {sorted(EXTERNAL_SPEECH)}")
    path = (root or data_root()) / EXTERNAL_SPEECH[name]
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run python tools/make_external_speech.py")
    return torch.from_numpy(np.load(path, allow_pickle=False).astype(np.float32) / 32768.0)


class PairedSpeech(Dataset):
    """(noisy, clean) float32 tensors of one split, all in memory."""

    def __init__(self, split: str, root: Path | None = None, rebuild: bool = False):
        self.root = root or data_root()
        self.split = split
        self.manifest = read_manifest(split, self.root)
        self.waveforms = torch.from_numpy(load_waveforms(split, self.root, rebuild))

    def subset(self, name: str) -> "PairedSpeech":
        """The files whose noise_difficulty is `name` (e.g. "newlow" of the hard split)."""
        keep = [i for i, r in enumerate(self.manifest) if r["noise_difficulty"] == name]
        if not keep:
            raise ValueError(f"{self.split}: no file with noise_difficulty {name!r}")
        out = copy(self)
        out.manifest = [self.manifest[i] for i in keep]
        out.waveforms = self.waveforms[keep]
        return out

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, i):
        noisy, clean = self.waveforms[i]
        return noisy, clean


# --------------------------------------------------------------------------
# dynamic remixing (training only)
# A train pair's noise is noisy - clean. That holds only if the noisy file is the clean file
# plus noise, sample for sample; tools/check_mixing.py reports these numbers for every file
# (plus the cross-correlation lag) and results/mixing_check/summary.json has their distribution.
REMIX_LIMITS = {"max_gain_error": 0.1, "max_abs_corr": 0.1, "max_snr_error_db": 1.0,
                "max_quiet_frac": 0.5, "max_clip_frac": 0.001}
_FRAME = 320                       # 20 ms
_QUIET_RMS = 10 ** (-70 / 20)      # a noise frame below -70 dBFS counts as silent


def mixing_stats(noisy: np.ndarray, clean: np.ndarray) -> dict:
    """How well  noisy = clean + noise  holds for one pair (see REMIX_LIMITS)."""
    noisy, clean = noisy.astype(np.float64), clean.astype(np.float64)
    noise = noisy - clean
    cc, nn = float(clean @ clean), float(noise @ noise)
    a, b = noise - noise.mean(), clean - clean.mean()
    den = float(np.sqrt((a @ a) * (b @ b)))
    frames = noise[: noise.size // _FRAME * _FRAME].reshape(-1, _FRAME)
    return {"gain": float(noisy @ clean) / cc if cc > 0 else float("nan"),
            "corr": float(a @ b) / den if den > 0 else float("nan"),
            "snr_db": float(10 * np.log10(cc / nn)) if cc > 0 and nn > 0 else float("nan"),
            "noise_rms": float(np.sqrt(nn / noise.size)),
            "quiet_frac": float(np.mean(np.sqrt(np.mean(frames ** 2, axis=1)) < _QUIET_RMS)),
            "clip_frac": float(np.mean(np.abs(noisy) >= 0.999))}


def remix_problems(stats: dict, target_snr_db: float, limits: dict = REMIX_LIMITS) -> list[str]:
    """Reasons not to use this pair's noise as remixing material (empty = usable)."""
    if not all(np.isfinite(stats[k]) for k in ("gain", "corr", "snr_db")):
        return ["not_finite"]
    checks = [("gain", abs(stats["gain"] - 1) > limits["max_gain_error"]),
              ("corr", abs(stats["corr"]) > limits["max_abs_corr"]),
              ("snr", abs(stats["snr_db"] - target_snr_db) > limits["max_snr_error_db"]),
              ("quiet", stats["quiet_frac"] > limits["max_quiet_frac"]),
              ("clip", stats["clip_frac"] > limits["max_clip_frac"])]
    return [name for name, bad in checks if bad]


# --------------------------------------------------------------------------
# "wide" noise: the kind the ensemble is weakest on (validation broadband_noise and hf_channel).
# Measured on the train noises (2026-12-03): broadband_noise has a flat spectrum (flatness 0.58
# and more); hf_channel is NOT high-frequency noise (0.6 % of its power above 3.5 kHz) but a
# steady radio-channel noise inside the speech band (97 % of its power in 300-3400 Hz, frame
# level moving by 0.7 dB). A noise counts as wide if it is flat, or heavy above 3.5 kHz, or
# steady inside the speech band.
WIDE_LIMITS = {"min_flatness": 0.3, "min_hf_share": 0.3,
               "max_steady_db": 1.0, "min_mid_share": 0.5, "min_steady_flatness": 0.05}
WIDE_NOISE = ("train_wide", "esc50_wide", "synth_wide")     # recipe noise names (se/config.py)


def noise_profile(x: np.ndarray, sr: int = SAMPLE_RATE) -> dict:
    """Long-term spectrum shape and steadiness of a noise recording.

    flatness: geometric over arithmetic mean of the power spectrum, 100-7500 Hz (white = 1,
    a tone = 0). hf_share: share of the power above 100 Hz that lies above 3.5 kHz. mid_share:
    the same for 300-3400 Hz. steady_db: standard deviation of the frame level in dB.
    """
    x = np.asarray(x, dtype=np.float64)
    frames = np.lib.stride_tricks.sliding_window_view(x, 512)[::256] * np.hanning(512)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2 + 1e-20
    f = np.fft.rfftfreq(512, 1 / sr)
    mean, band, audible = power.mean(0), (f >= 100) & (f <= 7500), f >= 100
    return {"flatness": float(np.exp(np.mean(np.log(mean[band]))) / np.mean(mean[band])),
            "hf_share": float(mean[f >= 3500].sum() / mean[audible].sum()),
            "mid_share": float(mean[(f >= 300) & (f <= 3400)].sum() / mean[audible].sum()),
            "steady_db": float(np.std(10 * np.log10(power[:, audible].sum(1))))}


def is_wide(profile: dict, limits: dict = WIDE_LIMITS) -> bool:
    return (profile["flatness"] >= limits["min_flatness"]
            or profile["hf_share"] >= limits["min_hf_share"]
            or (profile["steady_db"] <= limits["max_steady_db"]
                and profile["mid_share"] >= limits["min_mid_share"]
                and profile["flatness"] >= limits["min_steady_flatness"]))


def select_wide(pool: torch.Tensor) -> torch.Tensor:
    """The clips of a [clips, samples] noise pool that count as wide (see WIDE_LIMITS)."""
    keep = [i for i, clip in enumerate(pool.numpy()) if is_wide(noise_profile(clip))]
    if not keep:
        raise ValueError("no clip of the pool is a wide noise")
    return pool[keep]


def synth_wide_noise(n: int, sr: int = SAMPLE_RATE) -> torch.Tensor:
    """n samples of steady synthetic noise with unit power, drawn from torch's global generator.

    One of three shapes: a spectral tilt of -6 to +6 dB per octave around 1 kHz (pink-like to
    blue-like), a high band (full level above a cutoff of 2-5 kHz, 10-25 dB less below), or a
    channel (a pass band from 150-600 Hz to 2.5-4 kHz, 25-40 dB less outside, like the
    radio-channel noise). Edges are one octave wide, so nothing rings.
    """
    spectrum = torch.fft.rfft(torch.randn(n, dtype=torch.float64))
    f = torch.fft.rfftfreq(n, 1 / sr).double().clamp_min(20.0)
    octave = torch.log2(f)
    u = lambda low, high: low + (high - low) * float(torch.rand(()))       # noqa: E731

    def step(cutoff_hz: float) -> torch.Tensor:                 # 0 below, 1 above, one octave wide
        return (octave - math.log2(cutoff_hz) + 0.5).clamp(0, 1)

    kind = int(torch.randint(0, 3, (1,)))
    if kind == 0:
        gain_db = u(-6.0, 6.0) * (octave - math.log2(1000.0))
    elif kind == 1:
        gain_db = -u(10.0, 25.0) * (1 - step(u(2000.0, 5000.0)))
    else:
        inside = step(u(150.0, 600.0)) * (1 - step(u(2500.0, 4000.0)))
        gain_db = -u(25.0, 40.0) * (1 - inside)
    x = torch.fft.irfft(spectrum * 10 ** (gain_db / 20), n=n)
    return (x / x.pow(2).mean().sqrt()).float()


class RemixedSpeech(Dataset):
    """Train pairs as random segments, a share of them remixed in memory.

    Each item is pair i either as recorded (same random segment of noisy and
    clean) or, with probability remix_prob, its clean speech plus the noise of
    another train pair (noisy - clean of a random usable file, its own random
    segment) at a random SNR. SNR is defined like the dataset's: power of the
    whole clean file over power of the whole noise file.

    A remixed item's speech is, with probability speed_prob, first played at
    one of speed_factors (0.9 = 10 % slower and lower, 1.1 = faster and
    higher; polyphase resampling). That changes tempo, pitch and formants
    together, so the 35 train speakers sound like more voices. It is only
    possible for remixed items, where the noisy signal is built from the
    clean one.

    With external_noise (a [clips, samples] tensor of recordings that are not
    course data) a remixed item takes its noise from that pool with probability
    external_prob instead of from another train pair; SNR is again power of the
    whole clean file over power of the whole noise clip.

    With external_speech (a [clips, samples] tensor of clean speech that is not
    course data) a remixed item takes its speech from that pool with probability
    speech_prob instead of pair i's clean file, scaled to the power of pair i's
    clean file (so levels stay the course's; less if that would pass full scale). The noise is drawn as before.

    With reverb_prob any item (as recorded or remixed) gets, with that probability, its speech
    convolved with a room response from se/rir.py (RT60 uniform in reverb_rt60) before the
    noise is added; the target stays the dry speech. The responses have their direct sound at
    sample 0 with value 1, so the dry speech is inside the input unchanged and undelayed. The
    noise and its level are as without reverberation (SNR counts the dry speech).

    With recipes the remixed items follow a list instead of the two probabilities above: each
    recipe is {"share", "speech", "noise", "snr_db"}; a remixed item takes one recipe (drawn by
    share) and with it its speech (None = pair i's clean file, or a [clips, samples] tensor used
    like external_speech), its noise (None = another train pair's, or a [clips, samples] tensor
    used like external_noise) and its SNR range. So speech and noise are chosen together, e.g.
    "course speech + babble at 5-15 dB" next to "course speech + ESC-50 at -5-20 dB".
    A recipe's noise may also be "train_wide" (another train pair's noise, only those that are
    wide: is_wide) or "synth_wide" (steady synthetic noise made for the item, synth_wide_noise).

    Nothing is written to disk; the draws come from torch's global generator,
    so train.py's seed reproduces them. Only train data is used: the noise
    recordings are the same, their combinations, levels and the voices vary.
    """

    def __init__(self, base: PairedSpeech, segment_samples: int = 0, remix_prob: float = 0.0,
                 snr_db=(-5.0, 20.0), gain_db=(0.0, 0.0), speed_factors=(), speed_prob: float = 0.0,
                 external_noise: torch.Tensor | None = None, external_prob: float = 0.0,
                 external_speech: torch.Tensor | None = None, speech_prob: float = 0.0,
                 reverb_prob: float = 0.0, reverb_rt60=(0.2, 0.6), recipes=()):
        n = base.waveforms.shape[-1]
        self.recipes = self._read_recipes(recipes, n)
        if self.recipes and (remix_prob <= 0 or speech_prob > 0 or external_prob > 0):
            raise ValueError("recipes need remix_prob > 0 and replace speech_prob / external_prob")
        if not 0 <= reverb_prob <= 1:
            raise ValueError("reverb_prob is a probability")
        self.reverb_prob = reverb_prob
        self.rooms = response_pool(reverb_rt60) if reverb_prob > 0 else []
        if not 0 <= speech_prob <= 1 or (speech_prob > 0 and (
                external_speech is None or remix_prob <= 0 or external_speech.shape[-1] < n)):
            raise ValueError("speech_prob needs remix_prob > 0 and an external_speech pool of "
                             "clips at least as long as the train files")
        self.speech = external_speech[:, :n] if speech_prob > 0 else None
        self.speech_prob = speech_prob
        if self.speech is not None:
            self.speech_power = self.speech.double().pow(2).mean(-1)
            self.speech_peak = self.speech.abs().amax(-1).tolist()
            if float(self.speech_power.min()) <= 0:
                raise ValueError("the external speech pool has a silent clip")
        if not 0 <= external_prob <= 1 or (external_prob > 0 and (
                external_noise is None or remix_prob <= 0 or external_noise.shape[-1] < n)):
            raise ValueError("external_prob needs remix_prob > 0 and an external_noise pool of "
                             "clips at least as long as the train files")
        self.external = external_noise if external_prob > 0 else None
        self.external_prob = external_prob
        if self.external is not None:
            self.external_power = self.external.double().pow(2).mean(-1)
            if float(self.external_power.min()) <= 0:
                raise ValueError("the external noise pool has a silent clip")
        if not 0 <= segment_samples <= n or not 0 <= remix_prob <= 1 or not 0 <= speed_prob <= 1:
            raise ValueError(f"need 0 <= segment_samples <= {n} and probabilities in [0, 1]")
        if snr_db[0] > snr_db[1] or gain_db[0] > gain_db[1]:
            raise ValueError("snr_db and gain_db are [low, high]")
        if any(not 0.5 <= f <= 2.0 for f in speed_factors):
            raise ValueError("speed_factors must be within [0.5, 2]")
        self.base, self.segment = base, segment_samples or n
        self.remix_prob, self.snr_db, self.gain_db = remix_prob, tuple(snr_db), tuple(gain_db)
        self.speed_prob = speed_prob if speed_factors else 0.0
        # speed f = resample by 1 / f: f = 19/20 -> up 20, down 19
        self.speed_ratios = [Fraction(float(f)).limit_denominator(100) for f in speed_factors]
        self.material, self.excluded = [], {}
        if remix_prob > 0:
            w = base.waveforms.numpy()
            for i, r in enumerate(base.manifest):
                why = remix_problems(mixing_stats(w[i, 0], w[i, 1]), float(r["target_snr_db"]))
                if why:
                    self.excluded[r["segment_id"]] = why
                else:
                    self.material.append(i)
            if not self.material:
                raise ValueError("no train pair is usable as remixing material")
            self.wide = []
            if any(r["noise"] == "train_wide" for r in self.recipes):
                self.wide = [i for i in self.material if is_wide(noise_profile(w[i, 0] - w[i, 1]))]
                if not self.wide:
                    raise ValueError("no usable train pair has a wide noise")
        clean = base.waveforms[:, 1].double()
        noise = base.waveforms[:, 0].double() - clean
        self.clean_power = clean.pow(2).mean(-1)
        self.noise_power = noise.pow(2).mean(-1)

    def __len__(self):
        return len(self.base)

    @staticmethod
    def _read_recipes(recipes, n: int) -> list[dict]:
        """Recipes with their pools prepared: speech (clips, power, peak), noise (clips, power)."""
        out = []
        for r in recipes:
            if set(r) != {"share", "speech", "noise", "snr_db"} or not r["share"] > 0 \
                    or r["snr_db"][0] > r["snr_db"][1]:
                raise ValueError("a recipe is {share > 0, speech, noise, snr_db [low, high]}")
            speech, noise = r["speech"], r["noise"]
            if isinstance(noise, str) and noise not in ("train_wide", "synth_wide"):
                raise ValueError("a recipe's noise is None, a pool, 'train_wide' or 'synth_wide'")
            for pool in (speech, noise):
                if pool is not None and not isinstance(pool, str) and (pool.dim() != 2 or pool.shape[-1] < n
                                         or float(pool.double().pow(2).mean(-1).min()) <= 0):
                    raise ValueError("a recipe's pool is [clips, samples] with clips at least as "
                                     "long as the train files and none silent")
            if speech is not None:
                speech = speech[:, :n]
                speech = (speech, speech.double().pow(2).mean(-1), speech.abs().amax(-1).tolist())
            if noise is not None and not isinstance(noise, str):
                noise = (noise, noise.double().pow(2).mean(-1))
            out.append({"share": float(r["share"]), "speech": speech, "noise": noise,
                        "snr_db": tuple(r["snr_db"])})
        if out and abs(sum(r["share"] for r in out) - 1) > 1e-6:
            raise ValueError("the recipes' shares must add up to 1")
        return out

    def _recipe(self) -> dict:
        u, total = float(torch.rand(())), 0.0
        for r in self.recipes:
            total += r["share"]
            if u < total:
                return r
        return self.recipes[-1]

    @staticmethod
    def _randint(high: int) -> int:
        return int(torch.randint(0, high, (1,))) if high > 1 else 0

    @staticmethod
    def _uniform(low: float, high: float) -> float:
        return low + (high - low) * float(torch.rand(()))

    def _segment(self, x: torch.Tensor) -> torch.Tensor:
        """A random segment of x (zero-padded at the end if x is shorter)."""
        room = x.shape[-1] - self.segment
        if room < 0:
            return torch.nn.functional.pad(x, (0, -room))
        a = self._randint(room + 1)
        return x[..., a:a + self.segment]

    def _reverberate(self, clean: torch.Tensor) -> torch.Tensor:
        """[clean, clean in a random room] when this item is drawn for reverberation, else clean."""
        if self.reverb_prob <= 0 or float(torch.rand(())) >= self.reverb_prob:
            return clean
        h = self.rooms[self._randint(len(self.rooms))]
        wet = fftconvolve(clean.numpy().astype(np.float64), h)[:clean.shape[-1]]
        return torch.stack([clean, torch.from_numpy(wet).float()])

    def _remixed(self, i: int):
        clean = self.base.waveforms[i, 1]
        power = self.clean_power[i]
        recipe = self._recipe() if self.recipes else None
        if recipe is not None:
            voices = recipe["speech"]
        else:
            voices = (self.speech, self.speech_power, self.speech_peak) \
                if self.speech is not None and float(torch.rand(())) < self.speech_prob else None
        if voices is not None:
            pool, pool_power, pool_peak = voices
            k = self._randint(len(pool))                         # same level as pair i's speech
            scale = min(float(torch.sqrt(power / pool_power[k])), 0.99 / pool_peak[k])
            clean, power = pool[k] * scale, pool_power[k] * scale ** 2
        if self.speed_prob > 0 and float(torch.rand(())) < self.speed_prob:
            ratio = self.speed_ratios[self._randint(len(self.speed_ratios))]
            clean = torch.from_numpy(resample_poly(
                clean.numpy().astype(np.float64), ratio.denominator, ratio.numerator)).float()
            power = clean.double().pow(2).mean()
        clean_seg = self._segment(self._reverberate(clean))     # [2, segment] if reverberated
        clean_seg, speech_seg = (clean_seg, clean_seg) if clean_seg.dim() == 1 else clean_seg
        if recipe is not None:
            outside = recipe["noise"]
        else:
            outside = (self.external, self.external_power) \
                if self.external is not None and float(torch.rand(())) < self.external_prob else None
        if outside == "synth_wide":
            noise = synth_wide_noise(self.base.waveforms.shape[-1])
            noise_power = noise.double().pow(2).mean()
        elif outside is not None and outside != "train_wide":
            j = self._randint(len(outside[0]))
            noise, noise_power = outside[0][j], outside[1][j]
        else:
            source = self.wide if outside == "train_wide" else self.material
            j = source[self._randint(len(source))]
            noise = self.base.waveforms[j, 0] - self.base.waveforms[j, 1]
            noise_power = self.noise_power[j]
        if self.segment == noise.shape[-1]:           # whole file: shift the noise in time instead
            noise = torch.roll(noise, self._randint(self.segment))
        else:
            noise = self._segment(noise)
        snr = self._uniform(*(recipe["snr_db"] if recipe is not None else self.snr_db))
        scale = torch.sqrt(power / (noise_power * 10 ** (snr / 10)))
        return speech_seg + noise * scale.float(), clean_seg

    def __getitem__(self, i):
        if self.remix_prob > 0 and float(torch.rand(())) < self.remix_prob \
                and float(self.clean_power[i]) > 0:
            noisy_seg, clean_seg = self._remixed(i)
        else:
            noisy, clean = self.base.waveforms[i]
            a = self._randint(noisy.shape[-1] - self.segment + 1)
            noisy_seg, clean_seg = noisy[a:a + self.segment], clean[a:a + self.segment]
            both = self._reverberate(clean)
            if both.dim() == 2:                       # recorded noise + reverberated speech
                noisy_seg = noisy_seg - clean_seg + both[1, a:a + self.segment]
        gain = 10 ** (self._uniform(*self.gain_db) / 20)
        peak = float(noisy_seg.abs().max()) * gain
        if peak > 0.99:                               # keep the mixture inside full scale
            gain *= 0.99 / peak
        return noisy_seg * gain, clean_seg * gain
