"""BSRNN (ESPnet's implementation, se/arch/bsrnn.py): interface, band plan, level option."""
import pytest
import torch

from se.models import build_model

SMALL = {"num_channels": 8, "num_layers": 1}


def test_bsrnn_keeps_length_and_follows_level():
    torch.manual_seed(0)
    model = build_model("bsrnn", SMALL).eval().double()
    x = 0.1 * torch.randn(2, 4050, dtype=torch.float64)            # not a multiple of the hop
    with torch.inference_mode():
        y = model.enhance(x)
        loud = model.enhance(10 * x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    assert torch.allclose(10 * y, loud, rtol=1e-6, atol=1e-9)      # input is scaled to unit std


def test_bsrnn_uses_the_bands_below_nyquist():
    model = build_model("bsrnn", SMALL)
    split = model.separator.bsrnn.band_split
    assert len(split.subbands) == 34 and split.subbands[-1] == (421, 480)
    feat = torch.randn(1, 5, 161, 2)                                # 16 kHz: 161 bins of 50 Hz
    assert split(feat, fs=16000).shape == (1, 8, 5, 27)             # 20 + 6 + the 7-9 kHz band
    assert model.n_fft == 320 and model.hop == 160


def test_bsrnn_state_dict_has_the_source_names():
    keys = set(build_model("bsrnn", SMALL).state_dict())
    for name in ("band_split.norm.0.weight", "band_split.fc.33.bias", "rnn_time.0.weight_ih_l0_reverse",
                 "fc_freq.0.weight", "mask_decoder.mlp_mask.0.3.weight",
                 "mask_decoder.mlp_residual.33.1.bias"):
        assert "separator.bsrnn." + name in keys


def test_bsrnn_level_proj_limits_the_gain():
    torch.manual_seed(1)
    plain = build_model("bsrnn", SMALL).eval()
    proj = build_model("bsrnn", {**SMALL, "level": "proj", "level_lo": 0.5, "level_hi": 0.5}).eval()
    proj.load_state_dict(plain.state_dict())
    x = 0.1 * torch.randn(1, 3200)
    with torch.inference_mode():
        assert torch.allclose(proj.enhance(x), 0.5 * plain.enhance(x), atol=1e-7)
    with pytest.raises(ValueError):
        build_model("bsrnn", {"level": "const"})
