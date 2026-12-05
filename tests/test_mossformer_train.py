"""MossFormerGAN fine-tuning: the differentiable pass equals the inference pass and the
fine-tuning config is valid."""
import pytest
import torch

import train
from se.config import load_config
from se.losses import TFLOCO_WEIGHTS, tflocoformer_terms, weighted
from se.models import build_model


def test_train_forward_equals_enhance_and_has_finite_gradients():
    pytest.importorskip("einops")
    torch.manual_seed(0)
    model = build_model("mossformer_gan_se").eval()
    x = 0.05 * torch.randn(2, 3250)                       # not a multiple of the hop
    x[1] *= 4                                             # items at different levels
    with torch.no_grad():
        a, b = model.enhance(x), model.train_forward(x)
    assert b.shape == x.shape
    assert (a - b).abs().max() < 1e-5 * a.pow(2).mean().sqrt() + 1e-7
    terms, aux = tflocoformer_terms(model, x, 0.5 * x)
    weighted(terms, TFLOCO_WEIGHTS).backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0
    with pytest.raises(ValueError):
        model.train_forward(torch.zeros(1, 160001))


def test_train_forward_survives_a_silent_item():
    pytest.importorskip("einops")
    torch.manual_seed(1)
    model = build_model("mossformer_gan_se").eval()
    x = 0.05 * torch.randn(2, 3200)
    x[1] = 0.0
    terms, _ = tflocoformer_terms(model, x, x.clone())
    weighted(terms, TFLOCO_WEIGHTS).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_the_fine_tuning_config_loads():
    cfg = load_config(train.HERE / "configs/mossformergan_ft_f1.json")
    assert cfg["model"] == "mossformer_gan_se" and cfg["loss"] == "tflocoformer"
    assert not cfg["discriminator"] and cfg["data"]["reverb_prob"] == 0.3
    assert cfg["train"]["select_by"] == ["newnoise", "hard:newlow"]
