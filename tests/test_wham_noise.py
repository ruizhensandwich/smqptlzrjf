"""WHAM! noise pool: only the training split is read, the pool's list is checked on load, and
the experiment's config is one change against stage 6-A."""
import csv
import io
import json
import sys
import zipfile

import numpy as np
import pytest
import soundfile as sf

import train
from se.config import load_config
from se.data import EXTERNAL_NOISE, load_external_noise

sys.path.insert(0, str(train.HERE / "tools"))
import make_wham_noise as mw  # noqa: E402


def wav_bytes(x, rate=16000):
    buf = io.BytesIO()
    sf.write(buf, x, rate, format="WAV", subtype="FLOAT")
    return buf.getvalue()


def make_zip(path):
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(path, "w") as z:
        for i in range(6):
            z.writestr(f"wham_noise/tr/a{i}.wav", wav_bytes(0.01 * rng.standard_normal((64000, 2))))
        z.writestr("wham_noise/tr/short.wav", wav_bytes(0.01 * rng.standard_normal((16000, 2))))
        z.writestr("wham_noise/tr/silent.wav", wav_bytes(np.zeros((64000, 2))))
        z.writestr("wham_noise/tr/rate8k.wav", wav_bytes(0.01 * rng.standard_normal((64000, 2)), 8000))
        z.writestr("wham_noise/cv/c0.wav", wav_bytes(0.01 * rng.standard_normal((64000, 2))))
        z.writestr("wham_noise/tt/t0.wav", wav_bytes(0.01 * rng.standard_normal((64000, 2))))


def test_only_usable_training_files_enter_the_pool(tmp_path):
    make_zip(tmp_path / "w.zip")
    clips, rows = mw.build(tmp_path / "w.zip", 100, seed=0)
    assert clips.shape == (6, 48000) and clips.dtype == np.int16
    assert {r["filename"] for r in rows} == {f"a{i}.wav" for i in range(6)}
    assert {r["split"] for r in rows} == {"tr"}
    assert np.abs(clips).max(axis=1).min() >= 16383          # every clip at peak 0.5
    again, _ = mw.build(tmp_path / "w.zip", 100, seed=0)
    assert np.array_equal(clips, again)                      # same seed, same pool
    few, _ = mw.build(tmp_path / "w.zip", 2, seed=0)
    assert few.shape[0] == 2
    with pytest.raises(ValueError):
        mw.training_members(["wham_noise/cv/c0.wav", "wham_noise/tt/t0.wav"])


def test_the_loader_refuses_a_pool_with_another_split(tmp_path):
    path = tmp_path / EXTERNAL_NOISE["wham"]
    path.parent.mkdir(parents=True)
    np.save(path, np.ones((2, 48000), dtype=np.int16))

    def write(splits):
        with open(path.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["filename", "split"])
            w.writeheader()
            w.writerows({"filename": f"{i}.wav", "split": s} for i, s in enumerate(splits))

    write(["tr", "tr"])
    assert load_external_noise("wham", tmp_path).shape == (2, 48000)
    write(["tr", "tt"])
    with pytest.raises(ValueError):
        load_external_noise("wham", tmp_path)


def test_the_config_is_one_change_against_6a():
    new = load_config(train.HERE / "configs/tflocoformer_ft_w1.json")
    old = load_config(train.HERE / "configs/tflocoformer_ft_6a.json")
    share = {r["noise"]: r["share"] * new["data"]["remix_prob"] for r in new["data"]["remix_recipes"]}
    assert share == {"train": 0.25, "esc50": 0.125, "wham": 0.125}
    assert all(r["speech"] == "course" and r["snr_db"] == old["data"]["remix_snr_db"]
               for r in new["data"]["remix_recipes"])
    same_data = ("segment_seconds", "remix_prob", "gain_db", "reverb_prob", "reverb_rt60")
    assert all(new["data"][k] == old["data"][k] for k in same_data)
    skip = {"watch"}
    assert {k: v for k, v in new["train"].items() if k not in skip} == \
           {k: v for k, v in old["train"].items() if k not in skip}
    assert (new["model"], new["loss"], new["init_weights"]) == (old["model"], old["loss"], old["init_weights"])
    raw = json.loads((train.HERE / "configs/tflocoformer_ft_w1.json").read_text(encoding="utf-8"))
    assert "external_noise" not in raw["data"]
