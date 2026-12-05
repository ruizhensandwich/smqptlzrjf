"""se/pesq_loss.py (differentiable PESQ approximation, training only) and the loss that uses it."""
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.signal import butter, lfilter

import train
from se.config import load_config
from se.losses import (LOSSES, TERM_LOSSES, TFLOCO_PESQ_WEIGHTS, TFLOCO_WEIGHTS,
                       tflocoformer_pesq_terms, weighted)
from se.pesq_loss import PRE_FILTER, PesqLoss


def speechlike(seed: int, n: int = 32000) -> torch.Tensor:
    """A harmonic tone with a syllable-rate envelope: enough structure for the hearing model."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(n) / 16000
    f0 = 120 + 40 * torch.sin(2 * torch.pi * 0.7 * t + torch.rand(1, generator=g) * 6)
    phase = torch.cumsum(2 * torch.pi * f0 / 16000, 0)
    wave = sum(torch.sin(k * phase) / k for k in range(1, 25))
    envelope = (0.55 + 0.45 * torch.sin(2 * torch.pi * 3.1 * t)).clamp_min(0) ** 2
    return (0.1 * wave * envelope).float()[None]


def test_filters_in_the_frequency_domain_equal_the_recursion():
    loss = PesqLoss()
    x = torch.randn(2, 32000, generator=torch.Generator().manual_seed(0))
    for which, (b, a) in (("pre", PRE_FILTER), ("power", butter(5, [325, 3250], fs=16000, btype="band"))):
        exact = lfilter(b, a, x.double().numpy(), axis=-1)
        ours = loss._filter(x, which).double().numpy()
        assert np.abs(ours - exact).max() < 2e-3 * np.abs(exact).max()


def test_distance_is_small_for_equal_signals_and_grows_with_noise():
    loss, clean = PesqLoss(), speechlike(0)
    noise = torch.randn(1, 32000, generator=torch.Generator().manual_seed(1))
    values = [float(loss(clean, clean + level * noise)) for level in (0.0, 0.0001, 0.0003, 0.001, 0.003)]
    assert values[0] < 0.01 and all(a < b for a, b in zip(values, values[1:]))
    mos = [float(loss.mos(clean, clean + level * noise)) for level in (0.0, 0.001)]
    assert 4.6 < mos[0] < 4.65 and 1.0 < mos[1] < mos[0]


def test_level_of_the_degraded_signal_does_not_matter():
    loss, clean = PesqLoss(), speechlike(2)
    deg = clean + 0.01 * torch.randn(1, 32000, generator=torch.Generator().manual_seed(3))
    assert float(loss(clean, 0.3 * deg)) == pytest.approx(float(loss(clean, deg)), abs=2e-3)


def test_gradient_is_finite_also_without_any_disturbance():
    loss, clean = PesqLoss(), speechlike(4)
    for deg in (clean.clone(), clean + 0.02 * torch.randn(1, 32000), torch.zeros(1, 32000) + 1e-6,
                torch.cat([clean[:, :16000], torch.zeros(1, 16000)], dim=1)):
        deg.requires_grad_(True)
        value = loss(clean, deg).sum()
        value.backward()
        assert torch.isfinite(value) and torch.isfinite(deg.grad).all()


def test_agrees_with_the_real_pesq_on_validation_files():
    pesq = pytest.importorskip("pesq").pesq
    sf = pytest.importorskip("soundfile")
    root = train.HERE / "data/validation"
    names = sorted(p.name for p in (root / "noisy").glob("*.wav"))[::14]
    if len(names) < 10:
        pytest.skip("validation files are not here")
    loss, ours, real = PesqLoss(), [], []
    for name in names:
        clean = sf.read(root / "clean" / name.replace("_noisy", ""))[0]
        noisy = sf.read(root / "noisy" / name)[0]
        with torch.no_grad():
            ours.append(float(loss.mos(torch.from_numpy(clean).float()[None],
                                       torch.from_numpy(noisy).float()[None])))
        real.append(pesq(16000, clean, noisy, "wb"))
    assert np.corrcoef(ours, real)[0, 1] > 0.97 and np.abs(np.subtract(ours, real)).mean() < 0.12


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(0.6))

    def train_forward(self, noisy):
        return self.gain * noisy


def test_the_loss_adds_one_term_to_the_tflocoformer_loss():
    assert TFLOCO_PESQ_WEIGHTS == {**TFLOCO_WEIGHTS, "tpesq": 0.05}
    assert TERM_LOSSES["tflocoformer_pesq"] == (tflocoformer_pesq_terms, TFLOCO_PESQ_WEIGHTS)
    model, clean = Toy(), speechlike(5).repeat(2, 1)
    noisy = clean + 0.0005 * torch.randn(2, 32000, generator=torch.Generator().manual_seed(6))
    terms, aux = tflocoformer_pesq_terms(model, noisy, clean)
    base, _ = TERM_LOSSES["tflocoformer"][0](model, noisy, clean)
    assert set(terms) == {*TFLOCO_WEIGHTS, "tpesq"} and set(aux) == {"alpha_db", "out_rms"}
    for k in base:
        assert terms[k].item() == pytest.approx(base[k].item(), rel=1e-6)
    assert 0 < float(terms["tpesq"]) < 5.9          # 0.1 * 45 + 0.0309 * 45 is the ceiling
    total = LOSSES["tflocoformer_pesq"](model, noisy, clean)
    assert float(total) == pytest.approx(float(weighted(terms, TFLOCO_PESQ_WEIGHTS)), rel=1e-6)
    total.backward()
    assert torch.isfinite(model.gain.grad)


def test_p1_is_6a_with_the_pesq_term_only():
    new = load_config(train.HERE / "configs/tflocoformer_ft_p1.json")
    old = load_config(train.HERE / "configs/tflocoformer_ft_6a.json")
    assert new["loss"] == "tflocoformer_pesq" and old["loss"] == "tflocoformer"
    assert set(new["loss_weights"]) == {"tpesq"} and not old["loss_weights"]
    assert {k: v for k, v in new["train"].items() if k != "watch"} == \
           {k: v for k, v in old["train"].items() if k != "watch"}
    skip = ("train", "note", "loss", "loss_weights")
    assert {k: v for k, v in new.items() if k not in skip} == {k: v for k, v in old.items() if k not in skip}
    assert not set(new["train"]["watch"]) & set(new["train"]["select_by"])
    assert not Path(train.HERE / "se/inference.py").read_text(encoding="utf-8").count("pesq_loss")


def test_first_use_inside_inference_mode_does_not_break_training():
    """train.py scores the start weights (validation loss, inference mode) before the first
    training step: the loss's tables and filter responses are first made there."""
    import se.losses as losses
    losses._PESQ_LOSS.clear()
    model, clean = Toy(), speechlike(7).repeat(2, 1)
    noisy = clean + 0.0005 * torch.randn(2, 32000, generator=torch.Generator().manual_seed(8))
    with torch.inference_mode():
        first = LOSSES["tflocoformer_pesq"](model, noisy, clean)
        other_length = LOSSES["tflocoformer_pesq"](model, noisy[:, :24000], clean[:, :24000])
    assert torch.isfinite(first) and torch.isfinite(other_length)
    for n in (32000, 24000):                              # both cached filter responses
        model.zero_grad()
        LOSSES["tflocoformer_pesq"](model, noisy[:, :n], clean[:, :n]).backward()
        assert torch.isfinite(model.gain.grad)
