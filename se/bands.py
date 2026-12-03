"""Three frequency bands with smooth crossovers, for band-wise ensemble weights.

Bands of a 400-point STFT at 16 kHz (201 bins, 40 Hz apart): low 0-300 Hz, mid 300-3400 Hz,
high 3400-8000 Hz. Around each edge the two neighbouring bands cross over with a raised cosine
(EDGES_HZ +- WIDTH_HZ / 2), so a member's weight never jumps from one bin to the next. The three
masks add up to 1 in every bin; with weights that add up to 1 in every band, the members'
weights add up to 1 in every bin as well.

Only three bands on purpose: every extra band is one more set of weights fitted to the
validation data (se/models.py Ensemble `band_weights`, tools/stage7.py).
"""
from __future__ import annotations

import math

import torch

BANDS = ("low", "mid", "high")
EDGES_HZ = (300.0, 3400.0)
WIDTH_HZ = (200.0, 400.0)          # crossover 200-400 Hz and 3200-3600 Hz


def band_masks(n_bins: int = 201, sample_rate: int = 16000) -> torch.Tensor:
    """[3 (low, mid, high), n_bins] float64, each column adds up to 1."""
    f = torch.linspace(0, sample_rate / 2, n_bins, dtype=torch.float64)

    def rise(centre: float, width: float) -> torch.Tensor:
        t = ((f - (centre - width / 2)) / width).clamp(0, 1)
        return 0.5 - 0.5 * torch.cos(math.pi * t)

    up1, up2 = rise(EDGES_HZ[0], WIDTH_HZ[0]), rise(EDGES_HZ[1], WIDTH_HZ[1])
    return torch.stack([1 - up1, up1 - up2, up2])


def bin_weights(band_weights, n_bins: int = 201, sample_rate: int = 16000) -> torch.Tensor:
    """band_weights [3 bands][members] (used divided by each band's sum) -> [members, n_bins]."""
    w = torch.as_tensor(band_weights, dtype=torch.float64)
    if w.dim() != 2 or w.shape[0] != len(BANDS) or bool((w < 0).any()) \
            or bool((w.sum(1) <= 0).any()):
        raise ValueError("band_weights is 3 rows (low, mid, high) of non-negative member weights, "
                         "each row with a sum above 0")
    return (w / w.sum(1, keepdim=True)).T @ band_masks(n_bins, sample_rate)
