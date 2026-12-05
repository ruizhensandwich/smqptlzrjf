"""TF-GridNet v3 (ESPnet's implementation, se/arch/tfgridnet.py): interface, names, level."""
import pytest
import torch

from se.models import build_model

SMALL = {"n_layers": 1, "lstm_hidden_units": 8, "emb_dim": 8}


def test_tfgridnet_keeps_length_and_follows_level():
    torch.manual_seed(0)
    model = build_model("tfgridnet", SMALL).eval().double()
    x = 0.1 * torch.randn(2, 4050, dtype=torch.float64)            # not a multiple of the hop
    with torch.inference_mode():
        y = model.enhance(x)
        loud = model.enhance(10 * x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    assert torch.allclose(10 * y, loud, rtol=1e-6, atol=1e-9)      # input is scaled to unit std
    assert model.n_fft == 512 and model.hop == 256                 # 32 ms / 16 ms at 16 kHz


def test_tfgridnet_state_dict_has_the_source_names():
    keys = set(build_model("tfgridnet", SMALL).state_dict())
    for name in ("conv.0.weight", "conv.1.bias", "blocks.0.intra_norm.weight",
                 "blocks.0.intra_rnn.weight_ih_l0_reverse", "blocks.0.inter_linear.bias",
                 "blocks.0.attn_conv_Q.weight", "blocks.0.attn_norm_K.act.weight",
                 "blocks.0.attn_norm_V.gamma", "blocks.0.attn_concat_proj.1.weight",
                 "blocks.0.attn_concat_proj.2.beta", "deconv.weight"):
        assert "separator." + name in keys
    assert len(build_model("tfgridnet", {}).state_dict()) == 270   # as in the published file


def test_tfgridnet_level_proj_limits_the_gain():
    torch.manual_seed(1)
    plain = build_model("tfgridnet", SMALL).eval()
    proj = build_model("tfgridnet", {**SMALL, "level": "proj", "level_lo": 0.5, "level_hi": 0.5}).eval()
    proj.load_state_dict(plain.state_dict())
    x = 0.1 * torch.randn(1, 3200)
    with torch.inference_mode():
        assert torch.allclose(proj.enhance(x), 0.5 * plain.enhance(x), atol=1e-7)
    with pytest.raises(ValueError):
        build_model("tfgridnet", {"level": "const"})
