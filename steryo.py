"""Steryo: turn mono audio into stereo. Usage: python steryo.py in.wav out.wav [--weights steryo.safetensors]"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from dsp import A_BINS, B_BINS, N_BANDS, N_FEAT, SR, features, render, stft

NA, NB = len(A_BINS), len(B_BINS)


class Steryo(nn.Module):
    """Causal: 2 conv layers (3 frames each) -> 2-layer GRU -> per-band alpha/beta class logits."""

    def __init__(self, h=192):
        super().__init__()
        self.c1, self.c2 = nn.Conv1d(N_FEAT, h, 3), nn.Conv1d(h, h, 3)
        self.gru = nn.GRU(h, h, 2, batch_first=True)
        self.head = nn.Linear(h, N_BANDS * (NA + NB))

    def forward(self, x):
        """x [B, T, 128] -> alpha logits [B, T, 48, 31], beta logits [B, T, 48, 16]."""
        y = F.gelu(self.c1(F.pad(x.transpose(1, 2), (2, 0))))
        y, _ = self.gru(F.gelu(self.c2(F.pad(y, (2, 0)))).transpose(1, 2))
        o = self.head(y).unflatten(-1, (N_BANDS, NA + NB))
        return o[..., :NA], o[..., NA:]


def decode(la, lb, ms=80):
    """Logits [T, 48, *] -> alpha (argmax) and beta (expected value), smoothed by a causal one-pole of ~ms."""
    a = A_BINS.to(la.device)[la.argmax(-1)]
    b = (lb.softmax(-1) * B_BINS.to(lb.device)).sum(-1)
    c = math.exp(-1 / (ms / 1000 * SR / 512))
    k = (1 - c) * c ** torch.arange(32, dtype=a.dtype, device=a.device)
    k = (k / k.sum()).flip(0)[None, None]
    sm = lambda v: F.conv1d(F.pad(v.T[:, None], (31, 0), mode='replicate'), k)[:, 0].T
    return sm(a), sm(b)


def load_model(weights):
    model = Steryo()
    if str(weights).endswith('.safetensors'):
        from safetensors.torch import load_file
        model.load_state_dict(load_file(weights))
    else:
        model.load_state_dict(torch.load(weights, map_location='cpu')['model'])
    return model.eval()


@torch.no_grad()
def upmix(model, m):
    """Mono float tensor [n] at 44.1 kHz -> stereo [2, n]."""
    la, lb = model(features(stft(m))[None])
    return render(m, *decode(la[0], lb[0]))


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
