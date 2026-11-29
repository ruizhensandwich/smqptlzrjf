"""Training-time reverberation: direct sound at sample 0, dry target, no delay."""
import numpy as np
import pytest
import torch
from scipy.signal import correlate

from se.config import DEFAULTS, apply_overrides, validate
from se.data import RemixedSpeech
from se.rir import decay_time, response_pool, shoebox_response


class Base:
    """Stands in for PairedSpeech: 6 pairs of 1 s, speech-like bursts plus weak noise."""

    def __init__(self):
        rng = np.random.default_rng(0)
        t = np.arange(16000) / 16000
        # noise bursts, not tones: a tone's correlation peaks again every period
        clean = np.stack([0.1 * rng.standard_normal(16000) * (np.sin(2 * np.pi * (2 + i) * t) > 0)
                          for i in range(6)])
        noisy = clean + 0.02 * rng.standard_normal(clean.shape)
        self.waveforms = torch.from_numpy(np.stack([noisy, clean], 1)).float()
        snr = 10 * np.log10((clean ** 2).mean(1) / ((noisy - clean) ** 2).mean(1))
        self.manifest = [{"segment_id": f"s{i}", "target_snr_db": str(snr[i])} for i in range(6)]

    def __len__(self):
        return len(self.waveforms)


def lag(a, b, reach=400):
    """Shift of a against b at the peak of their cross-correlation (0 = aligned)."""
    c = correlate(np.asarray(a, np.float64), np.asarray(b, np.float64), "full")
    mid = len(b) - 1
    return int(np.argmax(c[mid - reach:mid + reach + 1])) - reach


def test_direct_sound_is_sample_0_and_the_decay_is_the_one_asked_for():
    rng = np.random.default_rng(1)
    for rt60 in (0.2, 0.4, 0.6):
        for _ in range(4):
            h = shoebox_response(rt60, rng)
            assert h[0] == 1.0 and int(np.argmax(np.abs(h))) == 0 and h.size == int(rt60 * 16000)
            assert abs(decay_time(h) - rt60) < 0.05
    a, b = response_pool((0.2, 0.6), size=4), response_pool((0.2, 0.6), size=4)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))          # same pool on every machine


def test_reverberated_items_keep_the_dry_target_undelayed():
    base = Base()
    torch.manual_seed(0)
    plain = RemixedSpeech(base, 8000, remix_prob=0.5)
    torch.manual_seed(0)
    wet = RemixedSpeech(base, 8000, remix_prob=0.5, reverb_prob=1.0, reverb_rt60=(0.2, 0.6))
    wet.rooms = wet.rooms[:8]
    torch.manual_seed(5)
    for i in list(range(6)) * 4:
        noisy, clean = wet[i]
        assert noisy.shape == clean.shape == (8000,)
        assert lag(noisy.numpy(), clean.numpy()) == 0               # no delay between input and target
        assert float((noisy - clean).pow(2).mean()) > 1e-6
    # as recorded + reverberation: input = recorded noise + wet speech, target = the dry file
    only = RemixedSpeech(base, 0, reverb_prob=1.0)
    noisy, clean = only[2]
    assert torch.equal(clean, base.waveforms[2, 1])
    room = noisy - (base.waveforms[2, 0] - base.waveforms[2, 1])    # = wet speech
    assert lag(room.numpy(), clean.numpy()) == 0
    assert float((room - clean).pow(2).mean()) > 1e-6               # there is a tail
    # with reverb_prob 0 nothing changes, not even the random draws
    torch.manual_seed(7)
    a = [plain[i] for i in range(6)]
    torch.manual_seed(7)
    b = [RemixedSpeech(base, 8000, remix_prob=0.5)[i] for i in range(6)]
    assert all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(a, b))


def test_reverb_settings_are_checked():
    assert DEFAULTS["data"]["reverb_prob"] == 0
    validate(apply_overrides(DEFAULTS, ["data.reverb_prob=0.3", "data.reverb_rt60=[0.2,0.6]"]))
    for bad in ("data.reverb_prob=1.5", "data.reverb_rt60=[0.6,0.2]", "data.reverb_rt60=[0.2]"):
        with pytest.raises(ValueError):
            validate(apply_overrides(DEFAULTS, [bad]))
