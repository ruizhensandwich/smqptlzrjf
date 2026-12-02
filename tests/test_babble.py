"""Babble noise pool (tools/make_babble.py) and remix recipes (data.remix_recipes)."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from se.config import DEFAULTS, load_config
from se.data import (EXTERNAL_NOISE, HELD_OUT_ZEROTH_SPEAKERS, RemixedSpeech, load_external_noise)
from tests.test_external_noise import Base
from tools import release
from tools.make_babble import PEAK, babble_clip, build, check_speakers

ROOT = Path(__file__).resolve().parents[1]


def speech_pool(speakers=6, per_speaker=3, n=1600, seed=0):
    rng = np.random.default_rng(seed)
    clips = np.round(3000 * rng.standard_normal((speakers * per_speaker, n))).astype(np.int16)
    return clips, [str(101 + i // per_speaker) for i in range(len(clips))]


# -- the pool -----------------------------------------------------------------------------------

def test_a_babble_clip_is_k_different_speakers_at_peak_half():
    speech, speakers = speech_pool()
    rng = np.random.default_rng(1)
    for k in (2, 4, 6):
        mix, names, rows = babble_clip(speech, speakers, k, rng)
        assert len(names) == len(set(names)) == len(rows) == k
        assert [speakers[r] for r in rows] == names
        assert mix.shape == (1600,) and abs(np.max(np.abs(mix)) - PEAK) < 1e-9
    one, _, rows = babble_clip(speech, speakers, 2, np.random.default_rng(3), spread_db=0.0)
    a, b = (speech[r].astype(np.float64) for r in rows)             # equal RMS, each shifted
    best = max(abs(np.dot(one, np.roll(a, k))) for k in range(1600))
    assert best / (np.linalg.norm(one) * np.linalg.norm(a)) > 0.6   # each talker holds half the power


def test_build_is_reproducible_and_stays_inside_the_talker_range():
    speech, speakers = speech_pool()
    pool, rows = build(speech, speakers, 40, (3, 5), 3.0, seed=7)
    again, rows2 = build(speech, speakers, 40, (3, 5), 3.0, seed=7)
    other, _ = build(speech, speakers, 40, (3, 5), 3.0, seed=8)
    assert pool.dtype == np.int16 and pool.shape == (40, 1600)
    assert np.array_equal(pool, again) and rows == rows2 and not np.array_equal(pool, other)
    assert {r["n_talkers"] for r in rows} == {3, 4, 5}
    assert all(len(set(r["speakers"].split("|"))) == r["n_talkers"] for r in rows)
    assert np.abs(pool).max() <= 32768 * PEAK + 1 and np.abs(pool).max(axis=1).min() > 16000
    for bad in ((1, 4), (5, 3)):
        with pytest.raises(ValueError):
            build(speech, speakers, 2, bad, 3.0, 0)


def test_the_hard_sets_babble_talkers_can_never_enter(tmp_path):
    speech, speakers = speech_pool()
    assert check_speakers(speakers, 6) == sorted(set(speakers))
    with pytest.raises(ValueError):                                # fewer speakers than talkers
        check_speakers(speakers, 7)
    for held_out in HELD_OUT_ZEROTH_SPEAKERS:
        with pytest.raises(ValueError):
            build(speech, [held_out, *speakers[1:]], 2, (2, 3), 3.0, 0)
    # the loader checks the written list again
    path = tmp_path / EXTERNAL_NOISE["babble_zeroth"]
    path.parent.mkdir(parents=True)
    np.save(path, np.full((2, 16000), 100, dtype=np.int16))
    for names, ok in (("101|102", True), (f"101|{HELD_OUT_ZEROTH_SPEAKERS[0]}", False)):
        with open(path.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["n_talkers", "speakers", "clips"])
            w.writeheader()
            w.writerows({"n_talkers": 2, "speakers": names, "clips": "0|1"} for _ in range(2))
        if ok:
            assert load_external_noise("babble_zeroth", tmp_path).shape == (2, 16000)
        else:
            with pytest.raises(ValueError):
                load_external_noise("babble_zeroth", tmp_path)
    assert EXTERNAL_NOISE["babble_zeroth"].startswith("external/zeroth/")


# -- recipes ------------------------------------------------------------------------------------

TONE = 0.3 * torch.sin(torch.arange(16000) * 0.2).repeat(3, 1)
HUM = 0.3 * torch.sin(torch.arange(16000) * 1.3).repeat(3, 1)


def kind(noise: torch.Tensor) -> str:
    """Which pool a noise came from: its strongest frequency bin."""
    peak = int(torch.fft.rfft(noise).abs().argmax()) / noise.shape[-1] * 2 * torch.pi
    return "tone" if abs(peak - 0.2) < 0.05 else "hum" if abs(peak - 1.3) < 0.05 else "train"


def test_a_recipe_sets_noise_and_snr_together():
    base = Base()
    torch.manual_seed(1)
    items = RemixedSpeech(base, 0, 1.0, (-5.0, 20.0), recipes=[
        {"share": 1.0, "speech": None, "noise": TONE, "snr_db": [7.0, 7.0]}])
    for i in range(4):
        noisy, clean = items[i]
        noise = noisy - clean
        snr = 10 * torch.log10(clean.pow(2).mean() / noise.pow(2).mean())
        assert torch.equal(clean, base.waveforms[i, 1]) and abs(float(snr) - 7.0) < 1e-3
        assert kind(noise) == "tone"


def test_recipes_are_drawn_by_share_and_keep_their_own_snr_range():
    base = Base()
    torch.manual_seed(2)
    items = RemixedSpeech(base, 0, 1.0, recipes=[
        {"share": 0.3, "speech": None, "noise": TONE, "snr_db": [5.0, 15.0]},
        {"share": 0.5, "speech": None, "noise": HUM, "snr_db": [-5.0, 0.0]},
        {"share": 0.2, "speech": None, "noise": None, "snr_db": [18.0, 20.0]}])
    seen = {"tone": [], "hum": [], "train": []}
    for i in range(1200):
        noisy, clean = items[i % 4]
        noise = noisy - clean
        seen[kind(noise)].append(float(10 * torch.log10(clean.pow(2).mean() / noise.pow(2).mean())))
    share = {k: len(v) / 1200 for k, v in seen.items()}
    assert abs(share["tone"] - 0.3) < 0.04 and abs(share["hum"] - 0.5) < 0.04
    assert 5 - 1e-3 <= min(seen["tone"]) and max(seen["tone"]) <= 15 + 1e-3
    assert max(seen["hum"]) <= 1e-3 and min(seen["train"]) >= 18 - 1e-3


def test_a_recipe_ties_its_speech_to_its_noise():
    base = Base()
    voice = 0.2 * torch.sign(torch.sin(torch.arange(16000) * 0.05)).repeat(2, 1)   # square wave
    torch.manual_seed(3)
    items = RemixedSpeech(base, 0, 1.0, recipes=[
        {"share": 0.5, "speech": voice, "noise": TONE, "snr_db": [10.0, 10.0]},
        {"share": 0.5, "speech": None, "noise": HUM, "snr_db": [10.0, 10.0]}])
    pairs = set()
    for i in range(200):
        noisy, clean = items[i % 4]
        own = any(torch.equal(clean, base.waveforms[j, 1]) for j in range(4))
        pairs.add(("course" if own else "pool", kind(noisy - clean)))
    assert pairs == {("pool", "tone"), ("course", "hum")}


def test_recipes_must_be_complete_and_replace_the_two_probabilities():
    base = Base()
    good = {"share": 1.0, "speech": None, "noise": TONE, "snr_db": [0.0, 5.0]}
    for bad in ([{**good, "share": 0.6}],                                   # shares: 0.6
                [{**good, "share": 0.0}, good],
                [{**good, "snr_db": [5.0, 0.0]}],
                [{k: v for k, v in good.items() if k != "noise"}],
                [{**good, "noise": TONE[:, :100]}],                         # shorter than the files
                [{**good, "noise": torch.zeros(2, 16000)}]):                # silent
        with pytest.raises(ValueError):
            RemixedSpeech(base, 0, 1.0, recipes=bad)
    with pytest.raises(ValueError):
        RemixedSpeech(base, 0, 0.0, recipes=[good])                         # nothing is remixed
    with pytest.raises(ValueError):
        RemixedSpeech(base, 0, 1.0, external_noise=TONE, external_prob=0.5, recipes=[good])


def test_no_recipes_means_the_old_draws():
    base = Base()
    torch.manual_seed(0)
    old = [RemixedSpeech(base, 8000, 0.5)[i] for i in range(4)]
    torch.manual_seed(0)
    new = [RemixedSpeech(base, 8000, 0.5, recipes=())[i] for i in range(4)]
    assert all(torch.equal(a, c) and torch.equal(b, d) for (a, b), (c, d) in zip(old, new))


# -- configuration ------------------------------------------------------------------------------

def write(tmp_path, data: dict) -> Path:
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"data": data}), encoding="utf-8")
    return path


def test_config_checks_the_recipes(tmp_path):
    assert DEFAULTS["data"]["remix_recipes"] == []
    one = {"share": 1.0, "speech": "course", "noise": "babble_zeroth", "snr_db": [5.0, 15.0]}
    cfg = load_config(write(tmp_path, {"remix_prob": 0.5, "remix_recipes": [one]}))
    assert cfg["data"]["remix_recipes"] == [one]
    for data in ({"remix_prob": 0.0, "remix_recipes": [one]},
                 {"remix_prob": 0.5, "remix_recipes": [{**one, "share": 0.5}]},
                 {"remix_prob": 0.5, "remix_recipes": [{**one, "noise": "tau"}]},
                 {"remix_prob": 0.5, "remix_recipes": [{**one, "speech": "babble_zeroth"}]},
                 {"remix_prob": 0.5, "remix_recipes": [{**one, "snr_db": [15.0, 5.0]}]},
                 {"remix_prob": 0.5, "remix_recipes": [{**one, "extra": 1}]},
                 {"remix_prob": 0.5, "remix_recipes": [one], "external_noise": "esc50",
                  "external_noise_prob": 0.5}):
        with pytest.raises(ValueError):
            load_config(write(tmp_path, data))


def test_the_babble_experiment_changes_only_the_data_mix():
    cfg = load_config(ROOT / "configs" / "mpsenet_ft_babble.json")
    ref = load_config(ROOT / "configs" / "mpsenet_ft_esc_pdisc_metric02_rir.json")
    d = cfg["data"]
    assert cfg["init_weights"] == "weights/candidates/mpsenet_ft_esc_pdisc_metric02_rir_ema.pt"
    for key in ("model", "model_args", "loss", "discriminator", "init_discriminator", "loss_weights"):
        assert cfg[key] == ref[key]
    for key in ("segment_seconds", "gain_db", "reverb_prob", "reverb_rt60", "speed_prob"):
        assert d[key] == ref["data"][key]
    share = {r["noise"]: r["share"] * d["remix_prob"] for r in d["remix_recipes"]}
    assert 0.15 <= share["babble_zeroth"] <= 0.20                 # 15-20 % of all items
    assert abs(share["train"] - share["esc50"]) < 1e-9            # experiment 8's 1 : 1
    assert abs((1 - d["remix_prob"]) - (share["train"] + share["esc50"])) < 0.03   # and its 2 : 1 : 1
    babble = next(r for r in d["remix_recipes"] if r["noise"] == "babble_zeroth")
    assert babble["snr_db"] == [5.0, 15.0]
    assert all(r["speech"] == "course" for r in d["remix_recipes"])       # Zeroth is never the target
    assert not d["external_speech"] and not d["external_speech_prob"]
    text = json.dumps({k: cfg[k] for k in ("data", "init_weights")}) + json.dumps(cfg["train"]["select_by"])
    assert "tau" not in text                                      # TAU: watched, never trained on
    assert cfg["train"]["select_by"] == ref["train"]["select_by"]
    assert "hard:babble" in cfg["train"]["watch"] and cfg["train"]["save_every_epoch"]


def test_readme_block_names_the_outside_data_of_recipes():
    cfg = load_config(ROOT / "configs" / "mpsenet_ft_babble.json")
    ts = release.run_settings(cfg)
    assert "data.remix_recipes" in ts
    words = release.outside_data(ts)
    assert "ESC-50 fold 1~4" in words and "Zeroth-Korean" in words and "배경 말소리" in words
    assert "data.remix_recipes" not in release.run_settings(
        load_config(ROOT / "configs" / "mpsenet_ft_esc_pdisc_metric02_rir.json"))
