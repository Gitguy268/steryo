"""Steryo: turn mono audio into stereo. Usage: python steryo.py in.wav out.wav [--weights steryo.safetensors]"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from dsp import N_BANDS, N_FEAT, SR, features, params, render, stft


class Steryo(nn.Module):
    """Frame encoder (2 causal convs) + whole-clip context (mean of the encoding over the file) -> GRU ->
    per band: stereo width in dB (side/mid energy) and |alpha| (how much of the side is the panned mid).
    Most of the width of a mix is set per song, so the clip context carries most of the signal."""

    def __init__(self, h=192, p=.3):
        super().__init__()
        self.norm, self.enc_norm = nn.BatchNorm1d(N_FEAT), nn.LayerNorm(h)
        self.c1, self.c2 = nn.Conv1d(N_FEAT, h, 3), nn.Conv1d(h, h, 3)
        self.ctx = nn.Sequential(nn.Dropout(p), nn.Linear(2 * h, h), nn.GELU())
        self.gru = nn.GRU(2 * h, h, 2, batch_first=True, dropout=p)
        self.drop = nn.Dropout(p)
        self.head = nn.Linear(h, N_BANDS * 2)
        nn.init.zeros_(self.head.weight), nn.init.zeros_(self.head.bias)
        # per-band medians of the training set, filled in by train.py: the model learns the difference from them
        self.register_buffer('median', torch.stack([torch.full((N_BANDS,), -12.), torch.zeros(N_BANDS)], -1))

    def forward(self, x):
        """x [B, T, 128] -> width dB [B, T, 48], |alpha| [B, T, 48]."""
        y = F.gelu(self.c1(F.pad(self.norm(x.transpose(1, 2)), (2, 0))))
        y = self.enc_norm(F.gelu(self.c2(F.pad(y, (2, 0)))).transpose(1, 2))
        g = self.ctx(torch.cat([y.mean(1), y.std(1)], -1))[:, None].expand(-1, y.shape[1], -1)
        z, _ = self.gru(torch.cat([y, g], -1))
        o = self.head(self.drop(z)).unflatten(-1, (N_BANDS, 2))
        return 10 * o[..., 0] + self.median[:, 0], .1 * o[..., 1] + self.median[:, 1]


def decode(width, abs_a, ms=80):
    """Model outputs [T, 48] -> render alpha, beta, smoothed by a causal one-pole of ~ms."""
    c = math.exp(-1 / (ms / 1000 * SR / 512))
    k = (1 - c) * c ** torch.arange(32, dtype=width.dtype, device=width.device)
    k = (k / k.sum()).flip(0)[None, None]
    sm = lambda v: F.conv1d(F.pad(v.T[:, None], (31, 0), mode='replicate'), k)[:, 0].T
    return params(sm(width.clamp(-40, 3)), sm(abs_a.clamp(0, 1)))


def load_model(weights):
    model = Steryo()
    if str(weights).endswith('.safetensors'):
        from safetensors.torch import load_file
        model.load_state_dict(load_file(weights))
    else:
        model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=False)['model'])
    return model.eval()


@torch.no_grad()
def upmix(model, m):
    """Mono float tensor [n] at 44.1 kHz -> stereo [2, n]."""
    w, a = model(features(stft(m))[None])
    return render(m, *decode(w[0], a[0]))


def main(argv=None):
    import soundfile as sf
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--weights', default=str(Path(__file__).with_name('steryo.safetensors')))
    a = p.parse_args(argv)
    x, sr = sf.read(a.input, dtype='float32', always_2d=True)
    if x.shape[1] > 1:
        print(f'{a.input} has {x.shape[1]} channels, using their average', file=sys.stderr)
    m = x.mean(1)
    if sr != SR:
        from scipy.signal import resample_poly
        g = math.gcd(sr, SR)
        m = resample_poly(m, SR // g, sr // g).astype(np.float32)
    y = upmix(load_model(a.weights), torch.from_numpy(np.ascontiguousarray(m))).T.numpy()
    sub = 'FLOAT' if a.output.lower().endswith('.wav') else None  # float WAV never clips, so (L+R)/2 stays the input
    sf.write(a.output, y, SR, subtype=sub)


if __name__ == '__main__':
    main()
