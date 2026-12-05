"""Training losses: loss(model, noisy, clean) -> scalar tensor.

Register new losses in LOSSES; the config's "loss" picks one.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def log_mag_l1(model, noisy: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
    """Course notebook: L1 between log(1+|S_hat|) and log(1+|S|) (spectral-mask models)."""
    estimate = model(noisy)
    target = model.spectrum(clean)
    return nn.functional.l1_loss(torch.log1p(estimate.abs()), torch.log1p(target.abs()))


# --------------------------------------------------------------------------
# MP-SENet (source: https://github.com/yxlu-0102/MP-SENet train.py and models/model.py, MIT
# License, Copyright (c) 2023 Yexin Lu; see se/arch/mpsenet.py). Weights as in its train.py.
MPSENET_WEIGHTS = {"mag": 0.9, "pha": 0.3, "com": 0.1, "stft": 0.1, "time": 0.2}
METRIC_WEIGHT = 0.05        # generator's metric-discriminator term (se/trainers.py)


def anti_wrapping(x: torch.Tensor) -> torch.Tensor:
    """|x| folded into [0, pi]: phase differences that differ by 2 pi cost the same."""
    return torch.abs(x - torch.round(x / (2 * math.pi)) * 2 * math.pi)


def phase_loss(target: torch.Tensor, estimate: torch.Tensor) -> torch.Tensor:
    """Instantaneous phase + group delay (difference along frequency) + instantaneous
    angular frequency (difference along time), each anti-wrapped. Phases are [B, F, T]."""
    ip = anti_wrapping(target - estimate).mean()
    gd = anti_wrapping(torch.diff(target, dim=1) - torch.diff(estimate, dim=1)).mean()
    iaf = anti_wrapping(torch.diff(target, dim=2) - torch.diff(estimate, dim=2)).mean()
    return ip + gd + iaf


def mpsenet_terms(model, noisy: torch.Tensor, clean: torch.Tensor):
    """Loss terms of a magnitude+phase model (analysis / forward / synthesis interface).

    Returns (terms, aux): terms are the unweighted losses, aux holds what the
    metric discriminator needs (normalised clean and enhanced waveforms and
    their compressed magnitudes; the enhanced magnitude is recomputed from the
    waveform, i.e. what a listener or PESQ actually gets).
    """
    scale = model.norm_factor(noisy)
    noisy, clean = noisy * scale, clean * scale
    noisy_mag, noisy_pha, _ = model.analysis(noisy)
    mag, pha, com = model(noisy_mag, noisy_pha)
    audio = model.synthesis(mag, pha)
    clean = clean[..., :audio.shape[-1]]
    clean_mag, clean_pha, clean_com = model.analysis(clean)
    mag_hat, _, com_hat = model.analysis(audio)
    terms = {"mag": F.mse_loss(clean_mag, mag),                 # compressed magnitude
             "pha": phase_loss(clean_pha, pha),                 # anti-wrapping phase
             "com": F.mse_loss(clean_com, com) * 2,             # complex spectrum
             "stft": F.mse_loss(com, com_hat) * 2,              # consistency: STFT(iSTFT(S)) = S
             "time": F.l1_loss(clean, audio)}                   # waveform
    return terms, {"clean": clean, "audio": audio, "clean_mag": clean_mag, "mag_hat": mag_hat}


def weighted(terms: dict, weights: dict = MPSENET_WEIGHTS) -> torch.Tensor:
    return sum(weights[k] * v for k, v in terms.items())


def mpsenet(model, noisy: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
    """MP-SENet generator loss without the metric-discriminator term."""
    return weighted(mpsenet_terms(model, noisy, clean)[0])


# --------------------------------------------------------------------------
# TF-Locoformer fine-tuning (se/arch/tflocoformer). The model returns a waveform, so every term
# is measured on its STFT; there is no predicted spectrum to be consistent with (no "stft" term)
# and no discriminator. Terms and weights follow the MP-SENet loss above.
TFLOCO_WEIGHTS = {"mag": 0.9, "pha": 0.3, "com": 0.2, "time": 0.2}
LEVEL_LIMITS = (0.5, 3.0)       # range of the level gain alpha
LEVEL_FALLBACK = 1.484          # alpha when the output is silent: the published model's median
PHASE_FLOOR = 1e-2              # magnitude below which a bin's phase gradient is scaled down


def level_gain(clean: torch.Tensor, estimate: torch.Tensor) -> torch.Tensor:
    """alpha [B]: the least-squares gain that brings the model's output to the clean speech.

    The published TF-Locoformer returns the speech about 3.5 dB below its level in the input
    (it was trained with a scale-invariant loss), and the ensemble corrects that with
    level="proj". The loss compares alpha * output with the clean speech, alpha without a
    gradient, so the loss does not push the output level anywhere: validation, inference and
    weight interpolation keep the published model's level convention. Used in the loss only.
    """
    c, y = clean.detach().double(), estimate.detach().double()
    energy = (y * y).sum(-1)
    gain = ((c * y).sum(-1) / energy.clamp_min(1e-30)).nan_to_num(LEVEL_FALLBACK)
    gain = gain.clamp(*LEVEL_LIMITS)
    gain = torch.where(energy > 1e-10 * y.shape[-1], gain, torch.full_like(gain, LEVEL_FALLBACK))
    return gain.float()


def _spectrum(wave: torch.Tensor, compress: float = 0.3):
    """(compressed magnitude, phase, compressed complex [.., 2], magnitude) of an STFT 400/100."""
    window = torch.hann_window(400, device=wave.device, dtype=wave.dtype)
    z = torch.stft(wave, 400, 100, window=window, return_complex=True)
    mag = torch.sqrt(z.real ** 2 + z.imag ** 2 + 1e-9)
    pha = torch.atan2(z.imag + 1e-10, z.real + 1e-5)
    com = torch.view_as_real(z) * mag.pow(compress - 1).unsqueeze(-1)
    return mag.pow(compress), pha, com, mag


def tflocoformer_terms(model, noisy: torch.Tensor, clean: torch.Tensor, keep: dict | None = None):
    """Loss terms of a waveform model with `train_forward(noisy[B, T]) -> [B, T]`.

    Everything from the model's output on is float32 with autocast off (STFT, atan2, the terms).
    Both signals are scaled by 1 / std of the noisy input, the model's own input scale. A bin's
    phase comes from atan2 of the output's STFT, whose gradient grows as 1 / magnitude; below
    PHASE_FLOOR it is scaled by magnitude / PHASE_FLOOR so that near-silent bins cannot dominate.
    aux: alpha in dB and the RMS of the raw output per item (to watch the level).
    keep (a dict, optional) receives "clean" and "audio" = alpha * output at the input's own
    level (with gradient): what a metric discriminator compares (se/trainers.py).
    """
    estimate = model.train_forward(noisy)
    with torch.autocast(device_type=noisy.device.type, enabled=False):
        estimate, noisy, clean = estimate.float(), noisy.float(), clean.float()
        clean = clean[..., :estimate.shape[-1]]
        alpha = level_gain(clean, estimate)
        scale = 1 / noisy.std(dim=-1, keepdim=True).nan_to_num(0.).clamp_min(1e-8)
        if keep is not None:
            keep.update({"clean": clean, "audio": estimate * alpha[:, None]})
        y, c = estimate * alpha[:, None] * scale, clean * scale
        y_mag, y_pha, y_com, y_lin = _spectrum(y)
        c_mag, c_pha, c_com, _ = _spectrum(c)
        share = (y_lin / y_lin.clamp_min(PHASE_FLOOR)).detach()
        y_pha = y_pha.detach() + share * (y_pha - y_pha.detach())
        terms = {"mag": F.mse_loss(c_mag, y_mag),
                 "pha": phase_loss(c_pha, y_pha),
                 "com": F.mse_loss(c_com, y_com) * 2,
                 "time": F.l1_loss(c, y)}
        aux = {"alpha_db": 20 * torch.log10(alpha),
               "out_rms": estimate.detach().pow(2).mean(-1).sqrt()}
    return terms, aux


def compressed_magnitude(wave: torch.Tensor) -> torch.Tensor:
    """[B, T] -> magnitude ** 0.3 of an STFT 400/100, the metric discriminator's input."""
    return _spectrum(wave)[0]


def tflocoformer(model, noisy: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
    return weighted(tflocoformer_terms(model, noisy, clean)[0], TFLOCO_WEIGHTS)


# --------------------------------------------------------------------------
# The same loss with one more term, "tpesq": a differentiable approximation of wide-band PESQ
# (se/pesq_loss.py, from torch-pesq) between the clean speech and alpha * output. It is the
# amount by which raw PESQ falls below 4.5, about 1.3 at PESQ 3.5 and 2.1 at PESQ 2.5. PESQ
# aligns the level of its two inputs itself, so this term cannot hold the output level either.
TFLOCO_PESQ_WEIGHTS = {**TFLOCO_WEIGHTS, "tpesq": 0.05}
_PESQ_LOSS = {}


def pesq_term(clean: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
    key = str(audio.device)
    if key not in _PESQ_LOSS:
        from se.pesq_loss import PesqLoss
        with torch.inference_mode(False):       # see PesqLoss.__init__
            _PESQ_LOSS[key] = PesqLoss().to(audio.device)
    return _PESQ_LOSS[key](clean, audio).mean()


def tflocoformer_pesq_terms(model, noisy: torch.Tensor, clean: torch.Tensor,
                            keep: dict | None = None):
    keep = {} if keep is None else keep
    terms, aux = tflocoformer_terms(model, noisy, clean, keep)
    with torch.autocast(device_type=noisy.device.type, enabled=False):
        terms["tpesq"] = pesq_term(keep["clean"], keep["audio"])
    return terms, aux


def tflocoformer_pesq(model, noisy: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
    return weighted(tflocoformer_pesq_terms(model, noisy, clean)[0], TFLOCO_PESQ_WEIGHTS)


LOSSES = {
    "log_mag_l1": log_mag_l1,
    "mpsenet": mpsenet,
    "tflocoformer": tflocoformer,
    "tflocoformer_pesq": tflocoformer_pesq,
}

# losses whose terms the plain trainer logs one by one: name -> (terms function, default weights)
TERM_LOSSES = {"tflocoformer": (tflocoformer_terms, TFLOCO_WEIGHTS),
               "tflocoformer_pesq": (tflocoformer_pesq_terms, TFLOCO_PESQ_WEIGHTS)}
