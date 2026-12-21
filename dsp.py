"""STFT, bands, parametric-stereo targets and rendering, shared by training, eval and the CLI.

Stereo is rebuilt in mid/side: L = M + S', R = M - S', with S' = alpha*M + beta*D(M) per band and frame.
D rotates every bin of M by +-90 degrees (a random-phase decorrelator), then is matched to the energy of M
and made orthogonal to it per band, so the rendered side energy follows alpha^2 + beta^2.
"""
import math

import numpy as np
import torch

SR, N_FFT, HOP = 44100, 2048, 512
N_BINS = N_FFT // 2 + 1
N_FEAT, N_BANDS = 128, 48
A_BINS = torch.linspace(-1, 1, 31)
B_BINS = torch.cat([torch.zeros(1), torch.logspace(math.log10(0.02), math.log10(1.6), 15)])
SMOOTH = 5  # frames (~58 ms) of covariance smoothing for targets
FLOOR = 1e-2  # mean power per bin below which a band counts as silent (~-74 dB under a full-scale sine)


def band_edges(n):
    erb = lambda f: 21.4 * np.log10(1 + 0.00437 * f)
    hz = (10 ** (np.linspace(0, erb(SR / 2), n + 1) / 21.4) - 1) / 0.00437
    e = np.round(hz / (SR / N_FFT)).astype(int)
    e[-1] = N_BINS
    for i in range(1, n + 1):
        e[i] = max(e[i], e[i - 1] + 1)
    assert e[-1] == N_BINS and np.all(np.diff(e) > 0)
    return e


def _onehot(n):
    e, w = band_edges(n), torch.zeros(n, N_BINS)
    for b in range(n):
        w[b, e[b]:e[b + 1]] = 1
    return w


W_FEAT, W_BAND = _onehot(N_FEAT), _onehot(N_BANDS)
BIN_BAND = W_BAND.argmax(0)
WINDOW = torch.hann_window(N_FFT)
ROT = torch.complex(torch.zeros(N_BINS), torch.where(torch.rand(N_BINS, generator=torch.Generator().manual_seed(0)) < .5, -1., 1.))


def stft(x):
    """[..., n] float -> [..., F, T] complex."""
    return torch.stft(x, N_FFT, HOP, window=WINDOW.to(x.device), return_complex=True)


def istft(X, length):
    return torch.istft(X, N_FFT, HOP, window=WINDOW.to(X.device), length=length)


def features(M):
    """Mid STFT [F, T] -> model input [T, 128]: scaled log mean power per band."""
    p = (M.abs() ** 2).T @ (W_FEAT / W_FEAT.sum(1, keepdim=True)).T
    return (torch.log10(p + 1e-4) - 2) / 3


def smooth_t(x, k):
    """Centred moving average over dim 0 of [T, ...]."""
    if k <= 1:
        return x
    p = torch.nn.functional.pad(x.T[None], (k // 2, k - 1 - k // 2), mode='replicate')
    return torch.nn.functional.avg_pool1d(p, k, 1)[0].T


def band_stats(M, S):
    """Band sums per frame [T, NB]: mid energy, side energy, Re<S, M*>."""
    W = W_BAND.T
    return (M.abs() ** 2).T @ W, (S.abs() ** 2).T @ W, (S * M.conj()).real.T @ W


def targets(M, S):
    """True alpha, beta and a valid mask per frame and band, each [T, 48]."""
    em, es, c = (smooth_t(v, SMOOTH) for v in band_stats(M, S))
    a = (c / (em + 1e-12)).clamp(-1, 1)
    b = ((es - 2 * a * c + a * a * em).clamp(min=0) / (em + 1e-12)).sqrt().clamp(max=1.6)
    return a, b, em / W_BAND.sum(1) > FLOOR


def quantize(a, b, mask):
    """Class indices (uint8) for the CE loss, 255 where masked."""
    ia = ((a + 1) * 15).round().long()
    ib = (torch.log(b[..., None] + .01) - torch.log(B_BINS + .01)).abs().argmin(-1)
    return ia.masked_fill(~mask, 255).to(torch.uint8), ib.masked_fill(~mask, 255).to(torch.uint8)


def decorrelate(m, M):
    """STFT of a signal with the band energies of M and no correlation with it."""
    D = stft(istft(ROT.to(M.device)[:, None] * M, m.shape[-1]))  # back through the time domain so D is a real STFT
    em, ed, c = (smooth_t(v, SMOOTH) for v in band_stats(M, D))
    k = c / (em + 1e-12)
    g = (em / (ed - k * c).clamp(min=1e-12)).sqrt()
    return (D - k[:, BIN_BAND].T * M) * g[:, BIN_BAND].T


def render(m, a, b):
    """Mono [n] + params [T, 48] -> stereo [2, n]. (L+R)/2 is m exactly."""
    M = stft(m)
    s = istft(a[:, BIN_BAND].T * M + b[:, BIN_BAND].T * decorrelate(m, M), m.shape[-1])
    return torch.stack([m + s, m - s])
