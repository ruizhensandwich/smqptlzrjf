"""Stage 6-B: wide-noise selection and synthesis, the metric discriminator on a loss of named
terms (warm-up, ramp), and the experiment's config."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from conftest import SMALL
from se import trainers
from se.config import load_config
from se.data import (WIDE_LIMITS, RemixedSpeech, is_wide, noise_profile, select_wide,
                     synth_wide_noise)
from se.trainers import MetricGANTrainer, MetricTermsTrainer, Trainer, build_trainer
from tests.test_external_noise import Base
from tests.test_tfloco_train import Wave, speech

ROOT = Path(__file__).resolve().parents[1]
SR = 16000


def shaped(low: float, high: float, n: int = 48000, seed: int = 0) -> np.ndarray:
    """Steady noise with all its power between low and high Hz."""
    rng = np.random.default_rng(seed)
    z = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    z[(f < low) | (f > high)] = 0
    return np.fft.irfft(z, n=n)


# -- which noises are wide -----------------------------------------------------------------------

def test_profile_tells_flat_high_band_and_steady_speech_band_noise_apart():
    white = noise_profile(shaped(0, 8000))
    high = noise_profile(shaped(4000, 8000))
    band, floor = shaped(400, 3000), shaped(0, 8000, seed=1)     # like the train set's hf_channel:
    channel = noise_profile(band / band.std() + floor / floor.std() * (0.01 * 8000 / 2600) ** 0.5)
    bare = noise_profile(band)                    # nothing at all outside the band: a filter, not a noise
    rumble = noise_profile(shaped(20, 250))
    tone = noise_profile(0.1 * np.sin(np.arange(48000) * 2 * np.pi * 1000 / SR))
    clicks = np.zeros(48000)
    clicks[::8000] = 1.0
    bursts = shaped(400, 3000) * (np.sin(np.arange(48000) / 2000.0) > 0)       # not steady
    assert white["flatness"] > 0.9 and abs(white["hf_share"] - 4500 / 7900) < 0.05
    assert high["hf_share"] > 0.95 and channel["mid_share"] > 0.9 and channel["steady_db"] < 1.0
    assert channel["flatness"] < WIDE_LIMITS["min_flatness"] and channel["hf_share"] < 0.05
    assert not is_wide(bare)
    assert is_wide(white) and is_wide(high) and is_wide(channel)
    assert not is_wide(rumble) and not is_wide(tone) and not is_wide(noise_profile(bursts))
    assert noise_profile(clicks)["steady_db"] > WIDE_LIMITS["max_steady_db"]


def test_select_wide_keeps_only_the_wide_clips():
    pool = torch.from_numpy(np.stack([shaped(0, 8000), shaped(20, 250), shaped(4000, 8000),
                                      np.sin(np.arange(48000) * 0.3)])).float()
    kept = select_wide(pool)
    assert kept.shape == (2, 48000) and torch.equal(kept[0], pool[0]) and torch.equal(kept[1], pool[2])
    with pytest.raises(ValueError):
        select_wide(pool[[1, 3]])


def test_synthetic_noise_is_steady_unit_power_and_reproducible():
    torch.manual_seed(5)
    a = [synth_wide_noise(48000) for _ in range(40)]
    torch.manual_seed(5)
    b = synth_wide_noise(48000)
    assert torch.equal(a[0], b) and not torch.equal(a[0], a[1])
    profiles = [noise_profile(x.numpy()) for x in a]
    assert all(x.shape == (48000,) and abs(float(x.pow(2).mean()) - 1) < 1e-4 for x in a)
    assert all(p["steady_db"] < 1.5 for p in profiles)                       # never bursts
    assert np.mean([is_wide(p) for p in profiles]) > 0.8
    assert max(p["hf_share"] for p in profiles) > 0.5 and min(p["hf_share"] for p in profiles) < 0.05


class Mixed(Base):
    """Train pairs whose noises are white (0, 1) or a 440 Hz tone (2, 3)."""

    def __init__(self):
        super().__init__()
        clean = self.waveforms[:, 1]
        tone = 0.1 * 10 ** (-10 / 20) * 2 ** 0.5 * torch.sin(torch.arange(16000) * 2 * torch.pi * 440 / SR)
        noisy = self.waveforms[:, 0].clone()
        noisy[2:] = clean[2:] + tone
        self.waveforms = torch.stack((noisy, clean), dim=1)


def test_wide_recipes_take_only_wide_train_noise_or_make_their_own():
    base = Mixed()
    one = {"share": 1.0, "speech": None, "snr_db": [4.0, 4.0]}
    torch.manual_seed(0)
    items = RemixedSpeech(base, 0, 1.0, recipes=[{**one, "noise": "train_wide"}])
    assert items.wide == [0, 1] and items.material == [0, 1, 2, 3]
    for i in range(12):
        noisy, clean = items[i % 4]
        noise = noisy - clean
        assert torch.equal(clean, base.waveforms[i % 4, 1])
        assert noise_profile(noise.numpy())["flatness"] > 0.5              # never the tone
        assert abs(float(10 * torch.log10(clean.pow(2).mean() / noise.pow(2).mean())) - 4.0) < 1e-3
    items = RemixedSpeech(base, 0, 1.0, recipes=[{**one, "noise": "synth_wide"}])
    a, b = items[0][0] - items[0][1], items[0][0] - items[0][1]
    assert a.shape == (16000,) and not torch.equal(a, b)                    # made anew each time
    assert abs(float(10 * torch.log10(base.waveforms[0, 1].pow(2).mean() / a.pow(2).mean())) - 4.0) < 1e-3
    assert RemixedSpeech(base, 0, 0.5).wide == []                           # nothing asked for it
    with pytest.raises(ValueError):
        RemixedSpeech(base, 0, 1.0, recipes=[{**one, "noise": "tau"}])


# -- the discriminator on a loss of named terms --------------------------------------------------

def staged_config(tmp_path, **train):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({
        "model": "mask_cnn", "model_args": SMALL, "loss": "tflocoformer", "discriminator": "metric",
        "loss_weights": {"metric": 0.05},
        "train": {"lr": 1e-3, "min_lr": 1e-4, "scheduler": "cosine", "warmup_steps": 2, "grad_clip": 5.0,
                  "batch_size": 2, "accum_steps": 2, "optimizer": "adamw", "max_epochs": 3, "min_epochs": 1,
                  "ema_decay": 0.9, **train}}), encoding="utf-8")
    return load_config(path)


def loader(n=8):
    noisy, clean = speech(n)
    return DataLoader(TensorDataset(noisy, clean), batch_size=2)


def flat(module) -> torch.Tensor:
    return torch.cat([p.detach().flatten().clone() for p in module.parameters()])


def test_warm_up_trains_the_discriminator_and_leaves_the_generator_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(trainers, "pesq_pair", lambda pair: 2.5)
    cfg = staged_config(tmp_path, disc_warmup_batches=6, metric_ramp_batches=4, disc_lr=2e-3)
    torch.manual_seed(0)
    model = Wave()
    trainer = build_trainer(model, cfg, torch.device("cpu"))
    assert isinstance(trainer, MetricTermsTrainer) and trainer.optimizer_d.param_groups[0]["lr"] == 2e-3
    g0, d0 = flat(model), flat(trainer.disc)
    trainer.warm_discriminator(loader())                  # 4 batches per pass: one and a half passes
    assert trainer.warm_batches == 6 and trainer.steps == 0 and trainer.metric_batches == 0
    assert torch.equal(flat(model), g0) and not torch.equal(flat(trainer.disc), d0)
    d1 = flat(trainer.disc)
    trainer.warm_discriminator(loader())                  # done: nothing more
    assert torch.equal(flat(trainer.disc), d1)
    # the generator term then rises linearly to its weight
    assert [round(trainer.metric_weight(), 6)] == [0.0125]
    stats = trainer.train_epoch(loader())
    assert trainer.metric_batches == 4 and trainer.steps == 2          # 4 batches, 2 optimizer steps
    assert abs(stats["metric_weight"] - np.mean([0.0125, 0.025, 0.0375, 0.05])) < 1e-9
    assert trainer.metric_weight() == 0.05
    assert not torch.equal(flat(model), g0) and stats["train_pesq"] == 2.5
    assert {"mag", "pha", "com", "time", "metric", "disc_loss", "alpha_db", "grad_norm"} <= set(stats)
    assert all(np.isfinite(v) for v in stats.values())


def test_without_warm_up_and_ramp_the_term_has_its_weight_at_once(tmp_path, monkeypatch):
    monkeypatch.setattr(trainers, "pesq_pair", lambda pair: float("nan"))   # PESQ fails: still trains
    cfg = staged_config(tmp_path)
    trainer = build_trainer(Wave(), cfg, torch.device("cpu"))
    assert trainer.metric_weight() == 0.05
    stats = trainer.train_epoch(loader())
    assert trainer.warm_batches == 0 and np.isnan(stats["train_pesq"]) and np.isfinite(stats["train_loss"])
    # resume: the discriminator, its optimizer and both counters come back
    state = trainer.state_dict()
    other = build_trainer(Wave(), cfg, torch.device("cpu"))
    other.load_state_dict(state)
    assert other.metric_batches == 4 and torch.equal(flat(other.disc), flat(trainer.disc))


def test_which_trainer_and_which_settings_go_together(tmp_path):
    assert type(build_trainer(Wave(), staged_config(tmp_path), torch.device("cpu"))) is MetricTermsTrainer

    def cfg(**top):
        path = tmp_path / "c.json"
        path.write_text(json.dumps({"model": "mask_cnn", "model_args": SMALL, **top}), encoding="utf-8")
        return load_config(path)

    plain = cfg(loss="tflocoformer")
    assert type(build_trainer(Wave(), plain, torch.device("cpu"))) is Trainer
    assert MetricGANTrainer is not MetricTermsTrainer
    with pytest.raises(ValueError):                       # warm-up without a discriminator
        cfg(loss="tflocoformer", train={"disc_warmup_batches": 10})
    with pytest.raises(ValueError):                       # the MP-SENet trainer has no stages
        cfg(loss="mpsenet", discriminator="metric", train={"metric_ramp_batches": 10})
    with pytest.raises(ValueError):                       # nor a cosine schedule
        cfg(loss="mpsenet", discriminator="metric", train={"scheduler": "cosine"})
    with pytest.raises(ValueError):
        cfg(loss="log_mag_l1", discriminator="metric")
    with pytest.raises(ValueError):                       # "stft" is MP-SENet's term
        cfg(loss="tflocoformer", discriminator="metric", loss_weights={"stft": 0.1})
    assert cfg(loss="tflocoformer", discriminator="metric",
               loss_weights={"metric": 0.1, "pha": 0.2})["loss_weights"]["metric"] == 0.1


# -- the experiment ------------------------------------------------------------------------------

def test_experiment_6b_is_two_runs_that_each_change_one_thing_against_6a():
    ref = load_config(ROOT / "configs" / "tflocoformer_ft_6a.json")
    disc = load_config(ROOT / "configs" / "tflocoformer_ft_6b_disc.json")
    wide = load_config(ROOT / "configs" / "tflocoformer_ft_6b_wide.json")
    assert not (ROOT / "configs" / "tflocoformer_ft_6b.json").exists()
    staged = ("disc_warmup_batches", "metric_ramp_batches", "disc_lr")
    for cfg in (disc, wide):
        t = cfg["train"]
        assert cfg["init_weights"] == "weights/candidates/tfloco_6a_ema.pt"
        assert (cfg["model"], cfg["model_args"], cfg["loss"]) == (ref["model"], ref["model_args"], ref["loss"])
        for key in ("segment_seconds", "gain_db", "reverb_prob", "reverb_rt60"):    # reverberation kept
            assert cfg["data"][key] == ref["data"][key]
        for key in ("batch_size", "accum_steps", "grad_clip", "scheduler", "select_by", "seed", "ema_decay"):
            assert t[key] == ref["train"][key]
        assert t["save_every_epoch"] and t["lr"] < ref["train"]["lr"] and t["max_epochs"] <= 15
        assert set(t["watch"]) >= {"tau", "taulow", "hard:reverb"}
        text = json.dumps(cfg["data"]) + json.dumps(t["select_by"]) + cfg["init_weights"]
        assert "tau" not in text and "babble" not in text and "zeroth" not in text
    # the two runs share everything but their one change
    assert {k: v for k, v in disc["train"].items() if k not in staged} \
        == {k: v for k, v in wide["train"].items() if k not in staged}
    # disc: the data of 6-A, plus the discriminator with its warm-up and ramp
    assert disc["data"] == ref["data"]
    assert disc["discriminator"] == "metric" and disc["loss_weights"] == {"metric": 0.05}
    assert disc["init_discriminator"].endswith("metric_discriminator_semamba.pt")
    assert disc["train"]["disc_warmup_batches"] > 0 and disc["train"]["metric_ramp_batches"] > 0
    # wide: the loss of 6-A without a discriminator, plus 30 % wide noise
    assert not wide["discriminator"] and not wide["loss_weights"] and not wide["init_discriminator"]
    assert all(not wide["train"][k] for k in staged)
    d = wide["data"]
    share = {r["noise"]: r["share"] * d["remix_prob"] for r in d["remix_recipes"]}
    assert set(share) == {"train", "esc50", "train_wide", "esc50_wide", "synth_wide"}
    assert abs(sum(v for k, v in share.items() if k.endswith("_wide")) - 0.30) < 1e-9
    assert abs(share["train"] - share["esc50"]) < 1e-9
    assert all(r["speech"] == "course" for r in d["remix_recipes"])
