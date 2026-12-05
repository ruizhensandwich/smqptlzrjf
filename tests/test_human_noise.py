"""Human-sound noise pool: the held-out crowd sounds never enter it, the loader refuses a pool
that lists one, the check split uses only them, and the experiment's config is one change
against stage 6-A."""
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
from se.data import EXTERNAL_NOISE, HELD_OUT_HUMAN, HUMAN_SOUNDS, human_name, load_external_noise

sys.path.insert(0, str(train.HERE / "tools"))
import make_human_noise as mh  # noqa: E402


def make_zip(path, codes, rate=20000):
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(path, "w") as z:
        for i, c in enumerate(codes):
            buf = io.BytesIO()
            sf.write(buf, 0.05 * rng.standard_normal(9000 + 500 * i), rate, format="WAV", subtype="PCM_16")
            z.writestr(f"Nonspeech/n{c}.wav", buf.getvalue())
        z.writestr("Nonspeech/readme.txt", "x")


def test_training_sounds_leave_out_the_held_out_crowd():
    codes = mh.training_sounds()
    assert len(HUMAN_SOUNDS) == 26 and len(codes) == 21
    assert not set(codes) & set(HELD_OUT_HUMAN) and set(codes) | set(HELD_OUT_HUMAN) == set(HUMAN_SOUNDS)
    assert all(HUMAN_SOUNDS[c] == "crowd" for c in HELD_OUT_HUMAN)


def test_pool_windows_take_turns_and_are_repeatable(tmp_path):
    make_zip(tmp_path / "n.zip", range(1, 101))
    sounds = mh.read_sounds(tmp_path / "n.zip", mh.training_sounds())
    assert sorted(sounds) == mh.training_sounds()
    assert all(abs(len(x) - (9000 + 500 * (c - 1)) * 0.8) < 2 for c, x in sounds.items())   # 20 kHz -> 16 kHz
    clips, rows = mh.windows(sounds, 42, 4800, np.random.default_rng(0))
    assert clips.shape == (42, 4800) and clips.dtype == np.int16
    assert np.abs(clips).max(axis=1).min() >= 16383                     # every window at peak 0.5
    names = [r["filename"] for r in rows]
    assert names[:21] == [human_name(c) for c in mh.training_sounds()] and names[21:] == names[:21]
    again, _ = mh.windows(sounds, 42, 4800, np.random.default_rng(0))
    assert np.array_equal(clips, again)
    with pytest.raises(ValueError):
        mh.read_sounds(tmp_path / "n.zip", [101])


def test_the_loader_refuses_a_pool_with_a_held_out_or_other_sound(tmp_path):
    path = tmp_path / EXTERNAL_NOISE["human"]
    path.parent.mkdir(parents=True)
    np.save(path, np.ones((2, 48000), dtype=np.int16))

    def write(codes):
        with open(path.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["filename", "category", "start_s"])
            w.writeheader()
            w.writerows({"filename": human_name(c), "category": "x", "start_s": 0} for c in codes)

    write([2, 83])
    assert load_external_noise("human", tmp_path).shape == (2, 48000)
    for bad in ([2, HELD_OUT_HUMAN[0]], [2, 50]):                       # held out; not a human sound
        write(bad)
        with pytest.raises(ValueError):
            load_external_noise("human", tmp_path)


def test_the_check_split_uses_only_the_held_out_sounds_two_db_lower(tmp_path):
    make_zip(tmp_path / "n.zip", range(1, 101))
    sounds = mh.read_sounds(tmp_path / "n.zip", HELD_OUT_HUMAN)
    rng = np.random.default_rng(1)
    clean = 0.1 * rng.standard_normal((10, 8000))
    val = [{"segment_id": f"s{i}", "target_snr_db": str(5.0 * (i % 4))} for i in range(10)]
    out = list(mh.crowd_rows(val, clean, sounds, seed=0))
    codes = [int(r["noise_code"][1:]) for r, _, _ in out]
    assert set(codes) == set(HELD_OUT_HUMAN) and max(codes.count(c) for c in set(codes)) == 2
    for (row, noisy, cl), v in zip(out, val):
        assert row["split"] == "crowd" and row["target_snr_db"] == float(v["target_snr_db"]) - 2.0
        noise = noisy - cl
        snr = 10 * np.log10(np.mean(cl ** 2) / np.mean(noise ** 2))
        assert abs(snr - row["target_snr_db"]) < 1e-6 and np.abs(noisy).max() <= 0.99 + 1e-9


def test_the_config_is_one_change_against_6a():
    new = load_config(train.HERE / "configs/tflocoformer_ft_h1.json")
    old = load_config(train.HERE / "configs/tflocoformer_ft_6a.json")
    w1 = load_config(train.HERE / "configs/tflocoformer_ft_w1.json")
    share = {r["noise"]: r["share"] * new["data"]["remix_prob"] for r in new["data"]["remix_recipes"]}
    assert share == {"train": 0.25, "esc50": 0.125, "human": 0.125}
    assert all(r["speech"] == "course" and r["snr_db"] == old["data"]["remix_snr_db"]
               for r in new["data"]["remix_recipes"])
    same_data = ("segment_seconds", "remix_prob", "gain_db", "reverb_prob", "reverb_rt60")
    assert all(new["data"][k] == old["data"][k] for k in same_data)
    assert {k: v for k, v in new["train"].items() if k != "watch"} == \
           {k: v for k, v in old["train"].items() if k != "watch"}
    assert new["train"] == w1["train"]
    assert (new["model"], new["loss"], new["init_weights"]) == (old["model"], old["loss"], old["init_weights"])
    raw = json.loads((train.HERE / "configs/tflocoformer_ft_h1.json").read_text(encoding="utf-8"))
    assert "external_noise" not in raw["data"]
