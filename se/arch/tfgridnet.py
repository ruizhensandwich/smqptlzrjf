"""TF-GridNet (version 3, sampling-frequency independent), as implemented in ESPnet.

Source: https://github.com/kohei0209/espnet, branch urgent2025 (a fork of
https://github.com/espnet/espnet, Apache-2.0), espnet2/enh/separator/tfgridnetv3_separator.py,
read on 2026-12-03. The fork is the code the checkpoint below was trained with.
Papers: Wang, Cornell, Choi, Lee, Kim, Watanabe, "TF-GridNet: Integrating full- and sub-band
modeling for speech separation", IEEE/ACM TASLP 2023; "TF-GridNet: Making time-frequency
domain models great again for monaural speaker separation", ICASSP 2023.

What is here: the classes TFGridNetV3, GridNetV3Block, LayerNormalization and
AllHeadPReLULayerNormalization4DC of that file for one microphone and one output, with the
same parameter names, so the checkpoint's "separator.*" tensors load as they are.
Left out: the emb_ks == emb_hs branch (the checkpoint uses 4 and 1), half precision casts,
more than one source.
Added: `enhance(noisy[B, T]) -> [B, T]` (se/models.py), which repeats what ESPnet's
enhancement model does around the separator for the checkpoint
kohei0209/tfgridnet_urgent25 (Hugging Face, CC BY 4.0; the URGENT 2025 challenge baseline,
config.yaml there): divide the input by its standard deviation (normalize_variance_per_ch),
STFT with a Hann window of n_fft 256 / hop 128 at 8 kHz scaled to the input's sampling rate
(512 / 256 at 16 kHz), separator (complex mapping), inverse STFT, multiply by the standard
deviation again.

Not checked against ESPnet itself: the package is not installed here, so the port has only
been checked by loading every tensor strictly and by scoring.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


class LayerNormalization(nn.Module):
    def __init__(self, input_dim, dim=1, total_dim=4, eps=1e-5):
        super().__init__()
        self.dim = dim if dim >= 0 else total_dim + dim
        size = [1 if i != self.dim else input_dim for i in range(total_dim)]
        self.gamma = nn.Parameter(torch.ones(*size))
        self.beta = nn.Parameter(torch.zeros(*size))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(dim=self.dim, keepdim=True)
        std = torch.sqrt(x.var(dim=self.dim, unbiased=False, keepdim=True) + self.eps)
        return (x - mu) / std * self.gamma + self.beta


class AllHeadPReLULayerNormalization4DC(nn.Module):
    def __init__(self, input_dimension, eps=1e-5):
        super().__init__()
        H, E = input_dimension
        self.gamma = nn.Parameter(torch.ones(1, H, E, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, H, E, 1, 1))
        self.act = nn.PReLU(num_parameters=H, init=0.25)
        self.eps, self.H, self.E = eps, H, E

    def forward(self, x):                                   # [B, H*E, T, F]
        B, _, T, Fq = x.shape
        x = self.act(x.view(B, self.H, self.E, T, Fq))
        mu = x.mean(dim=2, keepdim=True)
        std = torch.sqrt(x.var(dim=2, unbiased=False, keepdim=True) + self.eps)
        return (x - mu) / std * self.gamma + self.beta


class GridNetV3Block(nn.Module):
    def __init__(self, emb_dim, emb_ks, emb_hs, hidden_channels, n_head=4,
                 qk_output_channel=4, eps=1e-5):
        super().__init__()
        if emb_ks == emb_hs:
            raise ValueError("emb_ks == emb_hs is not ported")
        in_channels = emb_dim * emb_ks
        self.intra_norm = nn.LayerNorm(emb_dim, eps=eps)
        self.intra_rnn = nn.LSTM(in_channels, hidden_channels, 1, batch_first=True,
                                 bidirectional=True)
        self.intra_linear = nn.ConvTranspose1d(hidden_channels * 2, emb_dim, emb_ks,
                                               stride=emb_hs)
        self.inter_norm = nn.LayerNorm(emb_dim, eps=eps)
        self.inter_rnn = nn.LSTM(in_channels, hidden_channels, 1, batch_first=True,
                                 bidirectional=True)
        self.inter_linear = nn.ConvTranspose1d(hidden_channels * 2, emb_dim, emb_ks,
                                               stride=emb_hs)
        E = qk_output_channel
        assert emb_dim % n_head == 0
        self.attn_conv_Q = nn.Conv2d(emb_dim, n_head * E, 1)
        self.attn_norm_Q = AllHeadPReLULayerNormalization4DC((n_head, E), eps=eps)
        self.attn_conv_K = nn.Conv2d(emb_dim, n_head * E, 1)
        self.attn_norm_K = AllHeadPReLULayerNormalization4DC((n_head, E), eps=eps)
        self.attn_conv_V = nn.Conv2d(emb_dim, n_head * emb_dim // n_head, 1)
        self.attn_norm_V = AllHeadPReLULayerNormalization4DC((n_head, emb_dim // n_head), eps=eps)
        self.attn_concat_proj = nn.Sequential(
            nn.Conv2d(emb_dim, emb_dim, 1), nn.PReLU(),
            LayerNormalization(emb_dim, dim=-3, total_dim=4, eps=eps))
        self.emb_dim, self.emb_ks, self.emb_hs, self.n_head = emb_dim, emb_ks, emb_hs, n_head

    def _path(self, x, norm, rnn, linear):                  # x [B, A, L, C], RNN along L
        B, A, L, C = x.shape
        y = norm(x).view(B * A, L, C).transpose(1, 2)       # [BA, C, L]
        y = F.unfold(y[..., None], (self.emb_ks, 1), stride=(self.emb_hs, 1))  # [BA, C*I, -1]
        y, _ = rnn(y.transpose(1, 2))                       # [BA, -1, 2H]
        y = linear(y.transpose(1, 2))                       # [BA, C, L]
        return y.view(B, A, C, L).transpose(-2, -1) + x

    def forward(self, x):                                   # [B, C, T, Q]
        B, C, old_T, old_Q = x.shape
        ks, hs = self.emb_ks, self.emb_hs
        olp = ks - hs
        T = math.ceil((old_T + 2 * olp - ks) / hs) * hs + ks
        Q = math.ceil((old_Q + 2 * olp - ks) / hs) * hs + ks
        x = x.permute(0, 2, 3, 1)                           # [B, old_T, old_Q, C]
        x = F.pad(x, (0, 0, olp, Q - old_Q - olp, olp, T - old_T - olp))       # [B, T, Q, C]

        intra = self._path(x, self.intra_norm, self.intra_rnn, self.intra_linear)
        intra = intra.transpose(1, 2)                       # [B, Q, T, C]
        inter = self._path(intra, self.inter_norm, self.inter_rnn, self.inter_linear)
        inter = inter.permute(0, 3, 2, 1)                   # [B, C, T, Q]
        inter = inter[..., olp:olp + old_T, olp:olp + old_Q]

        q = self.attn_norm_Q(self.attn_conv_Q(inter))       # [B, H, E, T, Q]
        k = self.attn_norm_K(self.attn_conv_K(inter))
        v = self.attn_norm_V(self.attn_conv_V(inter))
        q = q.reshape(-1, *q.shape[2:]).transpose(1, 2).flatten(start_dim=2)   # [B', T, E*Q]
        k = k.reshape(-1, *k.shape[2:]).transpose(2, 3)
        k = k.contiguous().view(B * self.n_head, -1, old_T)                    # [B', E*Q, T]
        v = v.reshape(-1, *v.shape[2:]).transpose(1, 2)     # [B', T, C/H, Q]
        v_shape = v.shape
        v = v.flatten(start_dim=2)
        attn = F.softmax(torch.matmul(q, k) / (q.shape[-1] ** 0.5), dim=2)     # [B', T, T]
        v = torch.matmul(attn, v).reshape(v_shape).transpose(1, 2)             # [B', C/H, T, Q]
        out = v.contiguous().view(B, self.n_head * v.shape[1], old_T, old_Q)
        return self.attn_concat_proj(out) + inter


class TFGridNetV3(nn.Module):
    def __init__(self, n_layers=6, lstm_hidden_units=200, attn_n_head=4,
                 attn_qk_output_channel=2, emb_dim=48, emb_ks=4, emb_hs=1, eps=1e-5):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2, emb_dim, (3, 3), padding=(1, 1)),
                                  nn.GroupNorm(1, emb_dim, eps=eps))
        self.blocks = nn.ModuleList(
            GridNetV3Block(emb_dim, emb_ks, emb_hs, lstm_hidden_units, n_head=attn_n_head,
                           qk_output_channel=attn_qk_output_channel, eps=eps)
            for _ in range(n_layers))
        self.deconv = nn.ConvTranspose2d(emb_dim, 2, (3, 3), padding=(1, 1))

    def forward(self, spec):                                # complex [B, T, F] -> the same
        x = self.conv(torch.stack([spec.real, spec.imag], dim=1))
        for block in self.blocks:
            x = block(x)
        x = self.deconv(x)                                  # [B, 2, T, F]
        return torch.complex(x[:, 0], x[:, 1])


class TFGridNetDenoiser(nn.Module):
    """`level`: the checkpoint returns the speech about 1.83 times (5.3 dB) quieter than it is
    in the input (gain to the clean reference 1.78 to 1.87 on 8 validation files, 2026-12-03;
    its training loss normalises the variance, so the scale is free). "none" is the model as
    published; "proj" multiplies each file's output by the least-squares gain towards the
    noisy input, g = <noisy, y> / <y, y>, limited to [level_lo, level_hi] (as for
    TF-Locoformer)."""

    def __init__(self, n_layers=6, lstm_hidden_units=200, attn_n_head=4,
                 attn_qk_output_channel=2, emb_dim=48, emb_ks=4, emb_hs=1, eps=1e-5,
                 sample_rate=16000, level="none", level_const=1.835, level_lo=1.65, level_hi=2.05):
        super().__init__()
        if level not in ("none", "proj"):
            raise ValueError("level must be 'none' or 'proj'")
        self.level, self.level_const = level, float(level_const)
        self.level_lo, self.level_hi = float(level_lo), float(level_hi)
        self.sample_rate = int(sample_rate)
        self.n_fft = 256 * self.sample_rate // 8000
        self.hop = 128 * self.sample_rate // 8000
        self.separator = TFGridNetV3(n_layers, lstm_hidden_units, attn_n_head,
                                     attn_qk_output_channel, emb_dim, emb_ks, emb_hs, eps)

    def enhance(self, noisy: torch.Tensor) -> torch.Tensor:
        std = noisy.std(dim=1, keepdim=True).clamp_min(1e-8)
        window = torch.hann_window(self.n_fft, device=noisy.device, dtype=noisy.dtype)
        spec = torch.stft(noisy / std, n_fft=self.n_fft, hop_length=self.hop, window=window,
                          center=True, pad_mode="reflect", return_complex=True)
        out = self.separator(spec.transpose(1, 2))          # [B, T, F]
        wave = torch.istft(out.transpose(1, 2), n_fft=self.n_fft, hop_length=self.hop,
                           window=window, center=True, length=noisy.shape[-1])
        wave = wave * std
        if self.level == "proj":
            power = (wave * wave).sum(dim=1, keepdim=True)
            gain = (noisy * wave).sum(dim=1, keepdim=True) / power.clamp_min(1e-20)
            gain = torch.where(power > 1e-12, gain, torch.full_like(gain, self.level_const))
            wave = wave * gain.clamp(self.level_lo, self.level_hi)
        return wave
