"""BSRNN (band-split RNN) speech enhancement, as implemented in ESPnet.

Source: https://github.com/espnet/espnet (Apache-2.0), espnet2/enh/layers/bsrnn.py (itself
ported from https://github.com/sungwon23/BSRNN), read from the master branch on 2026-12-03.
Papers: Yu, Chen, Luo, Gu, Weng, "High fidelity speech enhancement with band-split RNN",
Interspeech 2023; Yu and Luo, "Efficient monaural speech enhancement with universal sample
rate band-split RNN", ICASSP 2023.

What is here: the classes BSRNN, BandSplit and MaskDecoder of that file for the non-causal
setting with group normalisation (the only one the published checkpoint uses), with the
same parameter names, so the checkpoint's "separator.bsrnn.*" tensors load as they are.
Left out: causal normalisation layers, custom mel / ERB subbands, more than one output.
Added: `enhance(noisy[B, T]) -> [B, T]` (se/models.py), which repeats what ESPnet's
enhancement model does around the separator for the checkpoint
wyz/vctk_dns2020_whamr_bsrnn_medium_noncausal (Hugging Face, CC BY 4.0; config.yaml there):
divide the input by its standard deviation (normalize_variance_per_ch), STFT with a 20 ms
Hann window and a 10 ms hop (n_fft 960 / hop 480 at 48 kHz, scaled to the input's sampling
rate: 320 / 160 at 16 kHz), separator on the bins below the Nyquist frequency, inverse STFT,
multiply by the standard deviation again.

Not checked against ESPnet itself: the package is not installed here, so the port has only
been checked by loading every tensor strictly and by scoring.
"""
from itertools import accumulate

import torch
from torch import nn


def _norm1d(channels):          # espnet2/enh/layers/tcn.py choose_norm("GN")
    return nn.GroupNorm(1, channels, eps=1e-8)


def _norm2d(channels):          # espnet2/enh/layers/bsrnn.py choose_norm("GN")
    return nn.GroupNorm(1, channels)


class BandSplit(nn.Module):
    def __init__(self, input_dim=481, target_fs=48000, channels=128):
        super().__init__()
        if input_dim != 481 or target_fs != 48000:
            raise ValueError("only the source's 48 kHz band plan (481 bins) is defined")
        # 20 bands of 200 Hz up to 4 kHz, 6 of 500 Hz up to 7 kHz, 7 of 2 kHz up to 21 kHz,
        # one of 3 kHz
        sizes = (5,) + (4,) * 19 + (10,) * 6 + (40,) * 7 + (60,)
        edges = tuple(accumulate((0,) + sizes))
        self.subbands = tuple((edges[i], edges[i + 1] - 1) for i in range(len(sizes)))
        freqs = torch.fft.rfftfreq((input_dim - 1) * 2, 1.0 / target_fs).tolist()
        self.subband_freqs = tuple((freqs[st], freqs[et]) for st, et in self.subbands)
        self.norm = nn.ModuleList(_norm1d((et - st + 1) * 2) for st, et in self.subbands)
        self.fc = nn.ModuleList(nn.Conv1d((et - st + 1) * 2, channels, 1)
                                for st, et in self.subbands)

    def forward(self, x, fs=None):                     # x [B, T, F, 2]
        bands = []
        for i, (st, et) in enumerate(self.subbands):
            if st >= x.size(2) or (fs is not None and self.subband_freqs[i][0] >= fs / 2):
                break
            width = et - st + 1
            band = x[:, :, st:et + 1, :]
            if width > band.size(2):                   # the band that crosses Nyquist
                band = nn.functional.pad(band, (0, 0, 0, width - band.size(2)))
            band = band.reshape(band.size(0), band.size(1), -1)
            bands.append(self.fc[i](self.norm[i](band.transpose(1, 2))))
        return torch.stack(bands, dim=-1)              # [B, N, T, K]


class MaskDecoder(nn.Module):
    def __init__(self, freq_dim, subbands, channels=128):
        super().__init__()
        self.subbands, self.freq_dim = subbands, freq_dim

        def mlp(width):
            return nn.Sequential(_norm1d(channels), nn.Conv1d(channels, 4 * channels, 1),
                                 nn.Tanh(), nn.Conv1d(4 * channels, width * 4, 1),
                                 nn.GLU(dim=1))
        self.mlp_mask = nn.ModuleList(mlp(et - st + 1) for st, et in subbands)
        self.mlp_residual = nn.ModuleList(mlp(et - st + 1) for st, et in subbands)

    def forward(self, x):                              # x [B, N, T, K]
        m = x.new_zeros(x.size(0), x.size(2), self.freq_dim, 2)
        r = x.new_zeros(x.size(0), x.size(2), self.freq_dim, 2)
        for i, (st, et) in enumerate(self.subbands):
            if i >= x.size(-1):
                break
            band = x[:, :, :, i]
            out = self.mlp_mask[i](band).transpose(1, 2)
            m[:, :, st:et + 1, :] += out.reshape(out.size(0), out.size(1), -1, 2)
            res = self.mlp_residual[i](band).transpose(1, 2)
            r[:, :, st:et + 1, :] += res.reshape(res.size(0), res.size(1), -1, 2)
        return m, r


class BSRNN(nn.Module):
    def __init__(self, input_dim=481, num_channel=128, num_layer=6, target_fs=48000):
        super().__init__()
        self.num_layer = num_layer
        self.band_split = BandSplit(input_dim, target_fs=target_fs, channels=num_channel)
        hdim = 2 * num_channel
        self.norm_time, self.rnn_time, self.fc_time = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        self.norm_freq, self.rnn_freq, self.fc_freq = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for _ in range(num_layer):
            self.norm_time.append(_norm2d(num_channel))
            self.rnn_time.append(nn.LSTM(num_channel, hdim, batch_first=True, bidirectional=True))
            self.fc_time.append(nn.Linear(hdim * 2, num_channel))
            self.norm_freq.append(_norm2d(num_channel))
            self.rnn_freq.append(nn.LSTM(num_channel, hdim, batch_first=True, bidirectional=True))
            self.fc_freq.append(nn.Linear(4 * num_channel, num_channel))
        self.mask_decoder = MaskDecoder(input_dim, self.band_split.subbands, channels=num_channel)

    def forward(self, x, fs=None):                     # x [B, T, F, 2] -> [B, T, F] complex
        z = self.band_split(x, fs=fs)
        B, N, T, K = z.shape
        skip = z
        for i in range(self.num_layer):
            out = self.norm_time[i](skip)
            out = out.transpose(1, 3).reshape(B * K, T, N)
            out, _ = self.rnn_time[i](out)
            out = self.fc_time[i](out)
            skip = skip + out.reshape(B, K, T, N).transpose(1, 3)

            out = self.norm_freq[i](skip)
            out = out.permute(0, 2, 3, 1).contiguous().reshape(B * T, K, N)
            out, _ = self.rnn_freq[i](out)
            out = self.fc_freq[i](out)
            skip = skip + out.reshape(B, T, K, N).permute(0, 3, 1, 2).contiguous()
        m, r = self.mask_decoder(skip)
        x = torch.view_as_complex(x.contiguous())
        m = torch.view_as_complex(m)[..., :x.size(-1)]
        r = torch.view_as_complex(r)[..., :x.size(-1)]
        return m * x + r


class _Separator(nn.Module):                           # keeps the checkpoint's key prefix
    def __init__(self, num_channels, num_layers):
        super().__init__()
        self.bsrnn = BSRNN(num_channel=num_channels, num_layer=num_layers)


class BSRNNDenoiser(nn.Module):
    """`level`: the checkpoint was trained with a scale-invariant loss and returns the speech
    about 24 times (27.5 dB) louder than it is in the input (gain to the clean reference
    0.041 to 0.042 on 8 validation files, 2026-12-03). "none" is the model as published;
    "proj" multiplies each file's output by the least-squares gain towards the noisy input,
    g = <noisy, y> / <y, y>, limited to [level_lo, level_hi] (as for TF-Locoformer)."""

    def __init__(self, num_channels=128, num_layers=6, sample_rate=16000, level="none",
                 level_const=0.042, level_lo=0.038, level_hi=0.047):
        super().__init__()
        if level not in ("none", "proj"):
            raise ValueError("level must be 'none' or 'proj'")
        self.level, self.level_const = level, float(level_const)
        self.level_lo, self.level_hi = float(level_lo), float(level_hi)
        self.sample_rate = int(sample_rate)
        self.n_fft = 960 * self.sample_rate // 48000
        self.hop = 480 * self.sample_rate // 48000
        self.separator = _Separator(num_channels, num_layers)

    def enhance(self, noisy: torch.Tensor) -> torch.Tensor:
        std = noisy.std(dim=1, keepdim=True).clamp_min(1e-8)
        window = torch.hann_window(self.n_fft, device=noisy.device, dtype=noisy.dtype)
        spec = torch.stft(noisy / std, n_fft=self.n_fft, hop_length=self.hop, window=window,
                          center=True, pad_mode="reflect", return_complex=True)
        feat = torch.view_as_real(spec.transpose(1, 2))             # [B, T, F, 2]
        out = self.separator.bsrnn(feat, fs=self.sample_rate)       # [B, T, F]
        wave = torch.istft(out.transpose(1, 2), n_fft=self.n_fft, hop_length=self.hop,
                           window=window, center=True, length=noisy.shape[-1])
        wave = wave * std
        if self.level == "proj":
            power = (wave * wave).sum(dim=1, keepdim=True)
            gain = (noisy * wave).sum(dim=1, keepdim=True) / power.clamp_min(1e-20)
            gain = torch.where(power > 1e-12, gain, torch.full_like(gain, self.level_const))
            wave = wave * gain.clamp(self.level_lo, self.level_hi)
        return wave
