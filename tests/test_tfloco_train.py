"""TF-Locoformer fine-tuning: loss and level gain, training scope, schedule, record-only sets,
the epoch 0 check, the dry run and what the training loader may read."""
import inspect
import json
import math

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import train
from conftest import SMALL
from se.config import DEFAULTS, apply_overrides, load_config, validate
from se.data import EXTERNAL_NOISE, EXTERNAL_SPEECH, PairedSpeech
from se.losses import (LEVEL_FALLBACK, LOSSES, TFLOCO_WEIGHTS, level_gain, tflocoformer_terms,
                       weighted)
from se.models import build_model, count_parameters
from se.rir import response_pool
from se.trainers import Trainer, build_trainer, set_train_scope
from test_finetune import InlinePool, fake_pesq, make_split, read_history

ROOT = train.HERE


class Wave(nn.Module):
    """A waveform model small enough for a test: one convolution, output 3.5 dB down."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, 9, padding=4)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[0, 0, 4] = 1 / LEVEL_FALLBACK
            self.conv.bias.zero_()

    def train_forward(self, noisy):
        with torch.autocast("cpu", enabled=False):      # as the real model: float32 inside
            return self.conv(noisy.float()[:, None])[:, 0]

    def enhance(self, noisy):
        return self.train_forward(noisy)


def speech(n=2, t=8000, seed=0):
    g = torch.Generator().manual_seed(seed)
    clean = 0.1 * torch.randn(n, t, generator=g) * (torch.sin(torch.arange(t) / 400.0) > 0)
    return clean + 0.03 * torch.randn(n, t, generator=g), clean


def test_level_gain_is_the_least_squares_gain_within_its_limits():
    _, clean = speech()
    assert torch.allclose(level_gain(clean, clean / 1.484), torch.full((2,), 1.484), atol=1e-5)
    assert level_gain(clean, clean * 10).tolist() == [0.5, 0.5]             # 0.1 -> lower limit
    assert level_gain(clean, clean / 10).tolist() == [3.0, 3.0]             # 10 -> upper limit
    assert level_gain(clean, -clean).tolist() == [0.5, 0.5]                 # never negative
    assert torch.allclose(level_gain(clean, torch.zeros_like(clean)),
                          torch.full((2,), LEVEL_FALLBACK))                 # silent output
    assert not level_gain(clean, (clean / 2).requires_grad_()).requires_grad


def test_loss_compares_at_the_clean_level_and_leaves_the_output_level_alone():
    noisy, clean = speech()

    class Scaled(nn.Module):                # returns the clean speech 3.5 dB down
        def train_forward(self, x):
            return clean / 1.484

    terms, aux = tflocoformer_terms(Scaled(), noisy, clean)
    assert set(terms) == set(TFLOCO_WEIGHTS) == {"mag", "pha", "com", "time"}
    assert all(float(v) < 1e-4 for k, v in terms.items() if k != "pha")     # no level penalty
    assert torch.allclose(aux["alpha_db"], torch.full((2,), 20 * math.log10(1.484)), atol=1e-3)
    assert torch.allclose(aux["out_rms"], (clean / 1.484).pow(2).mean(-1).sqrt())
    # the loss is the weighted sum of exactly these four terms
    model = Wave()
    terms, _ = tflocoformer_terms(model, noisy, clean)
    assert torch.allclose(LOSSES["tflocoformer"](model, noisy, clean),
                          weighted(terms, TFLOCO_WEIGHTS))
    assert all(v.dtype == torch.float32 for v in terms.values())


def test_gradients_stay_finite_for_silence_and_under_autocast():
    model = Wave()
    noisy, clean = speech()
    for x, c in ((noisy, clean), (torch.zeros_like(noisy), torch.zeros_like(clean))):
        model.zero_grad()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            terms, aux = tflocoformer_terms(model, x, c)
        loss = weighted(terms, TFLOCO_WEIGHTS)
        loss.backward()
        assert loss.dtype == torch.float32 and torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        assert torch.isfinite(aux["alpha_db"]).all()


def test_scope_trains_everything_but_the_position_frequencies_and_the_named_prefixes():
    model = build_model("tflocoformer", {})
    total = count_parameters(model)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 2306   # as built
    fixed = sum(p.numel() for n, p in model.named_parameters() if n.endswith(".rope.freqs"))
    assert fixed == 2 * 16          # one table per path (frequency, time), shared by the blocks
    assert set_train_scope(model, []) == total - fixed
    conv = sum(p.numel() for n, p in model.named_parameters() if n.startswith("separator.conv"))
    assert conv == 2688 and set_train_scope(model, ["separator.conv"]) == total - fixed - conv
    assert not any(p.requires_grad for n, p in model.named_parameters()
                   if n.startswith("separator.conv"))
    with pytest.raises(ValueError):
        set_train_scope(model, ["no.such.layer"])
    plain = build_model("mask_cnn", SMALL)             # other models: nothing changes
    assert set_train_scope(plain, []) == count_parameters(plain)


def test_gradient_checkpointing_gives_the_same_output_and_gradients():
    torch.manual_seed(0)
    model = build_model("tflocoformer", {})
    set_train_scope(model, [])
    model.train()
    x = 0.1 * torch.randn(1, 3200)
    results = []
    for flag in (False, True):
        model.grad_checkpoint = flag
        model.zero_grad()
        y = model.train_forward(x)
        y.pow(2).sum().backward()
        results.append((y.detach(), {n: p.grad.clone() for n, p in model.named_parameters()
                                     if p.grad is not None}))
    (y0, g0), (y1, g1) = results
    assert torch.allclose(y0, y1, atol=1e-6) and g0.keys() == g1.keys() and len(g0) > 100
    assert all(torch.allclose(g0[n], g1[n], rtol=1e-4, atol=1e-7) for n in g0)
    with pytest.raises(ValueError):
        model.train_forward(torch.zeros(1, 48001))


def settings(**train_settings):
    cfg = apply_overrides(DEFAULTS, [f"model_args={json.dumps(SMALL)}"])
    cfg["train"].update(train_settings)
    return validate(cfg)


def loader_of(batches, size=2):
    g = torch.Generator().manual_seed(0)
    x = 0.1 * torch.randn(batches * size, 4000, generator=g)
    return DataLoader(TensorDataset(x + 0.01, x), batch_size=size, shuffle=False)


def test_warmup_cosine_clip_and_accumulation_count_optimizer_steps():
    cfg = settings(scheduler="cosine", warmup_steps=4, lr=1e-3, min_lr=1e-4, max_epochs=2,
                   min_epochs=1, accum_steps=2, grad_clip=0.5, ema_decay=0.5)
    torch.manual_seed(0)
    model = build_model("mask_cnn", SMALL)
    trainer = build_trainer(model, cfg, torch.device("cpu"))
    assert trainer.scheduler is None and trainer.lr == pytest.approx(1e-3 / 4)
    seen = []
    trainer.ema.update = lambda m, real=trainer.ema.update: (seen.append(trainer.steps), real(m))
    stats = trainer.train_epoch(loader_of(5))           # 5 batches -> groups of 2, 2, 1
    assert trainer.steps == 3 and trainer.total_steps == 6 and seen == [1, 2, 3]
    assert stats["grad_norm"] > 0 and math.isfinite(stats["train_loss"])
    assert [trainer.lr_at(i) for i in range(4)] == pytest.approx([2.5e-4, 5e-4, 7.5e-4, 1e-3])
    assert trainer.lr_at(5) == pytest.approx(1e-4 + 9e-4 * 0.5 * (1 + math.cos(math.pi / 2)))
    assert trainer.lr_at(6) == pytest.approx(1e-4) == trainer.lr_at(60)
    assert trainer.lr == pytest.approx(trainer.lr_at(3))
    trainer.end_epoch(1.0)                               # no epoch schedule to step
    assert trainer.lr == pytest.approx(trainer.lr_at(3))
    # --resume: the step count comes back, and with it the place in the schedule
    again = build_trainer(build_model("mask_cnn", SMALL), cfg, torch.device("cpu"))
    again.load_state_dict(trainer.state_dict())
    again.plan(5)
    assert again.steps == 3 and again.lr == pytest.approx(trainer.lr)


def test_accumulated_gradient_is_the_mean_of_the_batches():
    def after(batch, accum):
        torch.manual_seed(0)
        model = build_model("mask_cnn", SMALL)
        cfg = settings(optimizer="adam", lr=1e-3, accum_steps=accum, batch_size=batch)
        Trainer(model, cfg, torch.device("cpu")).train_epoch(loader_of(8 // batch, batch))
        return torch.cat([p.detach().flatten() for p in model.parameters()])

    # 4 optimizer steps either way: batches of 2, or batches of 1 in groups of 2
    assert torch.allclose(after(2, 1), after(1, 2), atol=2e-5)


def test_term_loss_logs_its_terms_the_level_and_takes_other_weights():
    cfg = apply_overrides(DEFAULTS, [f"model_args={json.dumps(SMALL)}", "loss=tflocoformer",
                                     'loss_weights={"pha": 0.1}'])
    cfg["train"].update(grad_clip=5.0, lr=1e-3)
    cfg = validate(cfg)
    model = Wave()
    trainer = build_trainer(model, cfg, torch.device("cpu"))
    assert type(trainer) is Trainer and trainer.weights == {**TFLOCO_WEIGHTS, "pha": 0.1}
    noisy, clean = speech(4)
    stats = trainer.train_epoch(DataLoader(TensorDataset(noisy, clean), batch_size=2))
    assert set(stats) == {"train_loss", "mag", "pha", "com", "time", "alpha_db", "out_rms",
                          "grad_norm"}
    assert 0 < stats["alpha_db"] < 20 * math.log10(1.484) and stats["out_rms"] > 0


def test_settings_are_checked_and_record_only_sets_cannot_select():
    def bad(*overrides, **train_settings):
        cfg = apply_overrides(DEFAULTS, [f"model_args={json.dumps(SMALL)}", *overrides])
        cfg["train"].update(train_settings)
        with pytest.raises(ValueError):
            validate(cfg)

    bad(select_by=["tau"])                                    # TAU never selects
    bad(select_by=["validation", "taulow"])
    bad(select_by=["hard:babble"], watch=["hard:babble"])     # watched = not selected by
    bad(watch=["nosuchsplit"])
    bad(watch=["tau", "tau"])
    bad(warmup_steps=10)                                      # warmup belongs to cosine
    bad(accum_steps=0)
    bad(grad_clip=-1.0)
    bad(freeze="separator.conv")
    bad(expect_epoch0={"validation": 3.0})                    # needs start weights
    bad('loss_weights={"pha": 0.1}')                          # this loss has no named terms
    bad("loss=tflocoformer", 'loss_weights={"stft": 0.1}')    # no consistency term
    bad("loss=tflocoformer", 'loss_weights={"metric": 0.1}')  # no discriminator term
    bad("loss=mpsenet", "model=mpsenet", "model_args={}", "discriminator=metric",
        scheduler="cosine")
    ok = settings(watch=["tau", "taulow", "hard:babble"], select_by=["newnoise", "hard:newlow"])
    assert ok["train"]["watch"] == ["tau", "taulow", "hard:babble"]


def test_experiment_6a_config_is_the_agreed_one():
    cfg = load_config(ROOT / "configs" / "tflocoformer_ft_6a.json")
    t, d = cfg["train"], cfg["data"]
    assert (cfg["model"], cfg["model_args"], cfg["loss"]) == ("tflocoformer", {}, "tflocoformer")
    assert cfg["discriminator"] == "" and cfg["init_discriminator"] == "" and not cfg["loss_weights"]
    assert TFLOCO_WEIGHTS == {"mag": 0.9, "pha": 0.3, "com": 0.2, "time": 0.2}
    assert (d["remix_prob"], d["external_noise"], d["external_noise_prob"]) == (0.5, "esc50", 0.5)
    assert d["reverb_prob"] == 0.2 and d["external_speech_prob"] == 0
    assert (t["lr"], t["warmup_steps"], t["scheduler"], t["grad_clip"]) == (5e-5, 200, "cosine", 5.0)
    assert t["select_by"] == ["newnoise", "hard:newlow"]
    assert set(t["watch"]) == {"tau", "hard:babble"} and not set(t["watch"]) & set(t["select_by"])
    assert t["expect_epoch0"] == {"validation": 3.297, "newnoise": 3.424}
    assert t["expect_tolerance"] == 0.005 and t["freeze"] == []
    # run of 2026-12-02 (user decision): 30 epochs, stop after 8 stale ones, best and last only
    assert (t["max_epochs"], t["min_epochs"], t["patience"], t["min_delta"]) == (30, 8, 8, 0.01)
    assert not t["save_every_epoch"] and t["save_epochs"] == []


def test_epoch0_mismatch_names_what_is_off():
    got = {"validation_pesq": 3.2990, "newnoise_pesq": 3.4301}
    assert train.epoch0_mismatch({"validation": 3.297, "newnoise": 3.424}, 0.005,
                                 {**got, "newnoise_pesq": 3.4262}) == []
    off = train.epoch0_mismatch({"validation": 3.297, "newnoise": 3.424, "tau": 3.5}, 0.005, got)
    assert len(off) == 2 and off[0].startswith("newnoise: 3.4301") and "not scored" in off[1]
    assert train.epoch0_mismatch({"validation": 3.297}, 0.005, {"validation_pesq": float("nan")})


@pytest.fixture
def small_data(tmp_path, monkeypatch):
    data = tmp_path / "data"
    make_split(data, "train", ["easy"] * 4, 0)
    make_split(data, "validation", ["easy"] * 2, 1)
    make_split(data, "newnoise", ["new"] * 2, 2)
    make_split(data, "hard", ["newlow", "babble", "newlow", "babble"], 3)
    make_split(data, "tau", ["bus", "park"], 4)
    monkeypatch.setenv("DATA_ROOT", str(data))
    monkeypatch.setattr(train, "HERE", tmp_path)
    monkeypatch.setattr(train, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(train, "TRAINING_LOG", tmp_path / "training_runs.csv")
    monkeypatch.setattr(train, "ProcessPoolExecutor", InlinePool)
    monkeypatch.setattr(train, "pesq_score", fake_pesq)
    return tmp_path


def run_config(tmp_path, tiny_weights, tag="a", **train_settings):
    config = tmp_path / "c.json"
    config.write_text(json.dumps({
        "model": "mask_cnn", "model_args": SMALL, "init_weights": str(tiny_weights),
        "train": {"batch_size": 2, "max_epochs": 2, "min_epochs": 1, "save_epochs": [],
                  "select_by": ["newnoise", "hard:newlow"], **train_settings}}), encoding="utf-8")
    return ["--config", str(config), "--tag", tag, "--no-eval", "--device", "cpu"]


def test_watched_sets_are_recorded_and_change_nothing(small_data, tiny_weights):
    assert train.main(run_config(small_data, tiny_weights)) == 0
    assert train.main(run_config(small_data, tiny_weights, "b", watch=["tau", "hard:babble"])) == 0
    plain, watched = [read_history(next((small_data / "runs").glob(f"*_{tag}"))) for tag in "ab"]
    assert "tau_pesq" not in plain[0] and all(r["tau_pesq"] and r["hard_babble_pesq"]
                                              for r in watched)
    for a, b in zip(plain, watched):        # same training, same selection score, same choice
        assert all(a[k] == b[k] for k in ("train_loss", "select_pesq", "best_epoch",
                                          "validation_pesq_wb", "newnoise_pesq"))


def test_wrong_epoch0_score_stops_before_the_first_step(small_data, tiny_weights):
    args = run_config(small_data, tiny_weights, expect_epoch0={"validation": 1.0, "newnoise": 1.0})
    with pytest.raises(SystemExit) as stop:
        train.main(args)
    assert "epoch 0 does not reproduce" in str(stop.value) and "validation" in str(stop.value)
    run = next((small_data / "runs").glob("*_a"))
    assert [r["epoch"] for r in read_history(run)] == ["0"] and not (run / "last.pt").exists()
    # the true scores pass
    first = read_history(run)[0]
    args = run_config(small_data, tiny_weights, "b", expect_epoch0={
        "validation": float(first["validation_pesq_wb"]), "newnoise": float(first["newnoise_pesq"])})
    assert train.main(args) == 0
    # --epoch0-only: the check, then nothing else
    args = run_config(small_data, tiny_weights, "c", expect_epoch0={
        "validation": float(first["validation_pesq_wb"])})
    assert train.main([*args, "--epoch0-only"]) == 0
    only = next((small_data / "runs").glob("*_c"))
    assert [r["epoch"] for r in read_history(only)] == ["0"] and not (only / "last.pt").exists()


def test_dry_run_prints_every_term_and_overfits_two_files(small_data, monkeypatch, capsys):
    monkeypatch.setattr(train, "build_model", lambda name, args: Wave())
    config = small_data / "d.json"
    config.write_text(json.dumps({
        "model": "mask_cnn", "model_args": SMALL, "loss": "tflocoformer",
        "data": {"segment_seconds": 0.5},
        "train": {"lr": 3e-3, "min_lr": 3e-4, "scheduler": "cosine", "warmup_steps": 2,
                  "grad_clip": 5.0, "batch_size": 2}}), encoding="utf-8")
    assert train.main(["--config", str(config), "--dry-steps", "40", "--dry-files", "2",
                       "--dry-grad-steps", "2", "--device", "cpu"]) == 0
    out = capsys.readouterr().out
    lines = [x for x in out.splitlines() if x.startswith("step")]
    assert len(lines) == 40 and all(k in lines[0] for k in ("mag", "pha", "com", "time", "alpha"))
    assert lines[0].count("grad ") == 5 and lines[2].count("grad ") == 1     # 4 terms + total
    loss = [float(x.split("| loss ")[1].split()[0]) for x in lines]
    assert loss[-1] < 0.9 * loss[0]                         # the same two files: it must fall
    assert not (small_data / "runs").exists()               # nothing written
    # a loss without named terms (or the metric discriminator): the trainer's own steps, timed
    monkeypatch.setattr(train, "build_model", build_model)
    assert train.main(["--dry-steps", "3", "--device", "cpu"]) == 0
    out = capsys.readouterr().out
    assert len([x for x in out.splitlines() if x.startswith("step")]) == 3
    assert "s per step" in out and "min of training per epoch" in out
    assert not (small_data / "runs").exists()


# -- what the training loader may read --------------------------------------------------------

def test_training_reads_the_train_split_and_the_two_pools_only(small_data, monkeypatch):
    import se.data
    opened = []
    real = se.data.read_manifest
    monkeypatch.setattr(se.data, "read_manifest",
                        lambda split, root=None: (opened.append(split), real(split, root))[1])
    d = {**DEFAULTS["data"], "segment_seconds": 0.5, "reverb_prob": 0.5}
    items = train.training_items(d, PairedSpeech("train"))
    [items[i] for i in range(len(items))]
    assert set(opened) == {"train"}
    for split in ("validation", "newnoise", "hard", "tau"):          # never a scoring split
        with pytest.raises(ValueError):
            train.training_items(d, PairedSpeech(split))
    held_out = ("tau", "taulow", "newnoise", "hard", "lowband", "validation", "snrsweep")
    for path in (*EXTERNAL_NOISE.values(), *EXTERNAL_SPEECH.values()):
        parts = path.replace("\\", "/").split("/")
        assert parts[0] == "external" and not set(parts) & set(held_out)
    # the only places train.py builds a dataset from: train for training, the rest for scoring
    source = inspect.getsource(train)
    assert source.count("training_items(") == 3            # definition, main, dry run
    assert "RemixedSpeech(train_set" in source and source.count("RemixedSpeech(") == 1


def test_training_reverberation_is_not_the_hard_sets_generator():
    import tools.make_hardset as hardset
    source = inspect.getsource(hardset)
    assert "se.rir" not in source and "response_pool" not in source and "shoebox" not in source
    rooms = response_pool((0.3, 0.6), size=6)
    rng = np.random.default_rng(0)
    for h in rooms:
        rt60 = len(h) / 16000
        other = hardset.room_response(rt60, rng)
        n = min(len(h), len(other))
        assert not np.allclose(h[:n], other[:n])
        # image sources: a few reflections in the first 20 ms; the hard set's tail is dense noise
        early = slice(int(0.0025 * 16000), 320)
        assert np.count_nonzero(h[early]) < 0.5 * np.count_nonzero(other[early])
