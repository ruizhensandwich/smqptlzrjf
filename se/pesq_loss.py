"""A differentiable approximation of wide-band PESQ, used as a training loss only.

Source: torch-pesq 0.1.2 (https://github.com/audiolabs/torch-pesq, MIT License, Copyright (c)
2022 International Audio Laboratories Erlangen; PyPI wheel sha256 6f3fa836...), files
torch_pesq/loss.py, bark.py and loudness.py. It follows ITU-T P.862 without the time alignment
and with an IIR filter for the level alignment (the package's own two differences).

The tables and the computation are the package's. What was changed here, and why:
  * 16 kHz input and the reference's 49 Bark bands only (no resampling, no other band counts);
  * the two IIR filters are applied in the frequency domain (spectrum times the filter's
    response, on a zero-padded signal) instead of torchaudio's sample-by-sample recursion, which
    is a Python loop over every sample on a GPU. The package also needs torchaudio, torchtyping
    and typeguard for nothing else, so none of them is required;
  * nothing is modified in place (the package scales its input tensors' edges in place);
  * the roots that end the computation get a small constant under them: a stretch of frames
    with no audible disturbance has a distance of exactly 0, where the gradient of x ** (1/6)
    and of sqrt is infinite and training would turn to NaN.
tests/test_pesq_loss.py compares this file with the package's code run unchanged (exact IIR
filters) and with the real PESQ.

inference never imports this file.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# fmt: off
BINS_PER_BAND = [1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 2, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3,
                 3, 4, 3, 4, 5, 4, 5, 6, 6, 7, 8, 9, 9, 12, 12, 15, 16, 18, 21, 25, 20]
CENTRE_BARK = [
    0.078672, 0.316341, 0.636559, 0.961246, 1.290450, 1.624217, 1.962597, 2.305636, 2.653383,
    3.005889, 3.363201, 3.725371, 4.092449, 4.464486, 4.841533, 5.223642, 5.610866, 6.003256,
    6.400869, 6.803755, 7.211971, 7.625571, 8.044611, 8.469146, 8.899232, 9.334927, 9.776288,
    10.223374, 10.676242, 11.134952, 11.599563, 12.070135, 12.546731, 13.029408, 13.518232,
    14.013264, 14.514566, 15.022202, 15.536238, 16.056736, 16.583761, 17.117382, 17.657663,
    18.204674, 18.758478, 19.319147, 19.886751, 20.461355, 21.043034]
WIDTH_BARK = [
    0.157344, 0.317994, 0.322441, 0.326934, 0.331474, 0.336061, 0.340697, 0.345381, 0.350114,
    0.354897, 0.359729, 0.364611, 0.369544, 0.374529, 0.379565, 0.384653, 0.389794, 0.394989,
    0.400236, 0.405538, 0.410894, 0.416306, 0.421773, 0.427297, 0.432877, 0.438514, 0.444209,
    0.449962, 0.455774, 0.461645, 0.467577, 0.473569, 0.479621, 0.485736, 0.491912, 0.498151,
    0.504454, 0.510819, 0.517250, 0.523745, 0.530308, 0.536934, 0.543629, 0.550390, 0.557220,
    0.564119, 0.571085, 0.578125, 0.585232]
POW_DENS_CORRECTION = [
    100.000000, 99.999992, 100.000000, 100.000008, 100.000008, 100.000015, 99.999992, 99.999969,
    50.000027, 100.000000, 99.999969, 100.000015, 99.999947, 100.000061, 53.047077, 110.000046,
    117.991989, 65.000000, 68.760147, 69.999931, 71.428818, 75.000038, 76.843384, 80.968781,
    88.646126, 63.864388, 68.155350, 72.547775, 75.584831, 58.379192, 80.950836, 64.135651,
    54.384785, 73.821884, 64.437073, 59.176456, 65.521278, 61.399822, 58.144047, 57.004543,
    64.126297, 54.311001, 61.114979, 55.077751, 56.849335, 55.628868, 53.137054, 54.985844,
    79.546974]
ABS_THRESH_POWER = [
    51286152.000000, 2454709.500000, 70794.593750, 4897.788574, 1174.897705, 389.045166,
    104.712860, 45.708820, 17.782795, 9.772372, 4.897789, 3.090296, 1.905461, 1.258925, 0.977237,
    0.724436, 0.562341, 0.457088, 0.389045, 0.331131, 0.295121, 0.269153, 0.257040, 0.251189,
    0.251189, 0.251189, 0.251189, 0.263027, 0.288403, 0.309030, 0.338844, 0.371535, 0.398107,
    0.436516, 0.467735, 0.489779, 0.501187, 0.501187, 0.512861, 0.524807, 0.524807, 0.524807,
    0.512861, 0.478630, 0.426580, 0.371535, 0.363078, 0.416869, 0.537032]
# fmt: on
SP, SL, ZWICKER_POWER = 6.910853e-006, 1.866055e-001, 0.23
PRE_FILTER = ([2.740826, -5.4816519, 2.740826], [1.0, -1.9444777, 0.94597794])   # b, a
N_FFT, HOP, BANDS = 512, 256, 49
FILTER_TAIL = 4096       # zeros after the signal: both filters' responses have died out by then
ROOT_FLOOR = 1e-10       # under the closing roots, see the note at the top


def _response(b, a, length: int) -> np.ndarray:
    """Frequency response of an IIR filter on the bins of a real FFT of `length` samples."""
    z = np.exp(-2j * np.pi * np.arange(length // 2 + 1) / length)
    return np.polyval(np.asarray(b, dtype=np.float64)[::-1], z) / \
        np.polyval(np.asarray(a, dtype=np.float64)[::-1], z)


class PesqLoss(nn.Module):
    """forward(ref[B, T], deg[B, T]) -> [B]: 0.1 * symmetric + 0.0309 * asymmetric disturbance,
    the amount by which raw PESQ falls below 4.5 (lower is better). mos() is the MOS-LQO value."""

    def __init__(self):
        super().__init__()
        from scipy.signal import butter
        # The first use may be inside torch.inference_mode (the validation loss before the first
        # training step). Tensors made there cannot take part in a later backward pass, so the
        # tables are always made outside it (_tables, and _filter for the filter responses).
        with torch.inference_mode(False):
            self._tables()
        # 325 Hz to 3.25 kHz, the band whose power the level alignment uses
        self.power_filter = tuple(np.asarray(butter(5, [325, 3250], fs=16000, btype="band")))
        self._responses = {}

    def _tables(self):
        fbank, start = torch.zeros(BANDS, N_FFT // 2), 0
        for i, n in enumerate(BINS_PER_BAND):
            fbank[i, start:start + n] = 1.0
            start += n
        centre = torch.tensor(CENTRE_BARK, dtype=torch.float64)
        exponent = (6 / (centre + 2.0)).clamp(1.0, 2.0) ** 0.15 * ZWICKER_POWER
        width = torch.tensor(WIDTH_BARK, dtype=torch.float64)
        for name, value in (("fbank", fbank),
                            ("correction", torch.tensor(POW_DENS_CORRECTION, dtype=torch.float64) * SP),
                            ("width", width), ("total_width", width[1:].sum()),
                            ("thresh", torch.tensor(ABS_THRESH_POWER, dtype=torch.float64)),
                            ("exponent", exponent)):
            self.register_buffer(name, value.float(), persistent=False)

    # ------------------------------------------------------------------ filters
    def _filter(self, x: torch.Tensor, which: str) -> torch.Tensor:
        n = x.shape[-1]
        length = 1 << (n + FILTER_TAIL - 1).bit_length()
        key = (which, length)
        if key not in self._responses:
            b, a = self.power_filter if which == "power" else PRE_FILTER
            with torch.inference_mode(False):
                self._responses[key] = torch.from_numpy(_response(b, a, length)).to(torch.complex64)
        h = self._responses[key].to(x.device)
        return torch.fft.irfft(torch.fft.rfft(x, length) * h, length)[..., :n]

    def _align_level(self, x: torch.Tensor) -> torch.Tensor:
        band = self._filter(x, "power")
        power = (band ** 2).sum(dim=1, keepdim=True) / (band.shape[1] + 5120) / 1.04684
        return x * (1e7 / power.clamp_min(1e-20)).sqrt()

    def _preemphasize(self, x: torch.Tensor) -> torch.Tensor:
        ramp = torch.arange(1, 16, device=x.device, dtype=x.dtype) / 16.0
        taper = torch.ones(x.shape[-1], device=x.device, dtype=x.dtype)
        taper[:15] = ramp
        taper[-15:] = taper[-15:] * ramp.flip(0)
        return self._filter(x * taper, "pre")

    # ------------------------------------------------------------------ hearing model
    def _bark(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (0, x.shape[1] % HOP))
        window = torch.hann_window(N_FFT, device=x.device, dtype=x.dtype)
        spec = torch.stft(x, N_FFT, HOP, window=window, center=False, return_complex=True)
        power = (spec.real ** 2 + spec.imag ** 2).transpose(1, 2)[:, :, :N_FFT // 2]
        power = torch.cat([torch.zeros_like(power[:, :, :1]), power[:, :, 1:]], dim=2)   # no DC
        return torch.einsum("ij,klj->kli", self.fbank, power) * self.correction

    def _audible(self, x: torch.Tensor, factor: float) -> torch.Tensor:
        return (x * (x > self.thresh * factor)).sum(dim=2)

    def _loudness(self, x: torch.Tensor) -> torch.Tensor:
        loud = (2.0 * self.thresh) ** self.exponent * ((0.5 + 0.5 * x / self.thresh) ** self.exponent - 1)
        return torch.where(x <= self.thresh, torch.zeros_like(loud), loud) * SL

    def _norm(self, x: torch.Tensor, p: int) -> torch.Tensor:
        x = (self.width * x / self.total_width ** (1 / p))[:, :, 1:]
        value = x.abs().sum(dim=2) if p == 1 else (x.pow(2).sum(dim=2) + 1e-20).sqrt()
        return self.total_width * value

    @staticmethod
    def _over_time(d: torch.Tensor) -> torch.Tensor:
        """Frames -> one number: L6 over 20 frames (hop 10), then L2 over those."""
        if d.shape[1] < 20:
            d = F.pad(d, (0, 20 - d.shape[1]))
        chunks = d.unfold(1, 20, 10)
        psqm = (chunks.pow(6).mean(dim=2) + ROOT_FLOOR).pow(1.0 / 6)
        return (psqm.pow(2).mean(dim=1) + ROOT_FLOOR).sqrt()

    # ------------------------------------------------------------------ distances
    def raw(self, ref: torch.Tensor, deg: torch.Tensor):
        """(symmetric, asymmetric) disturbance, each [B]."""
        peak = torch.max(deg.abs().amax(dim=1, keepdim=True), ref.abs().amax(dim=1, keepdim=True))
        deg, ref = deg / peak.clamp_min(1e-20), ref / peak.clamp_min(1e-20)
        ref, deg = self._preemphasize(self._align_level(ref)), self._preemphasize(self._align_level(deg))
        deg, ref = self._bark(deg), self._bark(ref)

        silent = self._audible(ref, 1e2) < 1e7
        keep = (~silent).unsqueeze(2)
        mean_deg = (deg * ((deg > self.thresh * 100.0) & keep)).mean(dim=1)
        mean_ref = (ref * ((ref > self.thresh * 100.0) & keep)).mean(dim=1)
        equ_ref = ((mean_deg + 1000) / (mean_ref + 1000)).unsqueeze(1).clamp(0.01, 100.0) * ref

        ratio = (self._audible(equ_ref, 1) + 5e3) / (self._audible(deg, 1) + 5e3)
        ratio = torch.cat([ratio[:, :1], ratio[:, 1:] * 0.8 + ratio[:, :-1] * 0.2], dim=1)
        equ_deg = ratio.clamp(3e-4, 5.0).unsqueeze(2) * deg

        deg_loud, ref_loud = self._loudness(equ_deg), self._loudness(equ_ref)
        disturbance = deg_loud - ref_loud
        deadzone = 0.25 * torch.min(deg_loud, ref_loud)
        disturbance = disturbance.sign() * (disturbance.abs() - deadzone).clamp(min=0)

        symm = self._norm(disturbance, 2).clamp(min=1e-20)
        scaling = ((equ_deg + 50.0) / (equ_ref + 50.0)) ** 1.2
        scaling = torch.where(scaling < 3.0, torch.zeros_like(scaling), scaling).clamp(max=12.0)
        asymm = self._norm(disturbance * scaling, 1).clamp(min=1e-20)

        h = ((self._audible(equ_ref, 1) + 1e5) / 1e7) ** 0.04
        return self._over_time((symm / h).clamp(max=45.0)), self._over_time((asymm / h).clamp(max=45.0))

    def forward(self, ref: torch.Tensor, deg: torch.Tensor) -> torch.Tensor:
        symm, asymm = self.raw(ref, deg)
        return 0.1 * symm + 0.0309 * asymm

    def mos(self, ref: torch.Tensor, deg: torch.Tensor) -> torch.Tensor:
        return 0.999 + 4 / (1 + torch.exp(-1.3669 * (4.5 - self(ref, deg)) + 3.8224))
