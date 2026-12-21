"""README figure: side/mid width per band over time for a demo clip.
python figure.py DEMO_DIR TRACK_ID results.json out.png"""
import json
import sys

import matplotlib
import numpy as np
import soundfile as sf
import torch

from dsp import N_BANDS, band_edges, band_stats, render, smooth_t, stft, N_FFT, SR

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402


def width(y):
    m = torch.from_numpy(y.T.copy()).float()
    em, es, _ = (smooth_t(v, 22) for v in band_stats(stft((m[0] + m[1]) / 2), stft((m[0] - m[1]) / 2)))
    return (10 * torch.log10(es / (em + 1e-12) + 1e-4)).T.numpy()


demo, tid, res, out = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3])), sys.argv[4]
orig, _ = sf.read(f'{demo}/{tid}_original.flac', dtype='float32')
ster, _ = sf.read(f'{demo}/{tid}_steryo.flac', dtype='float32')
m = torch.from_numpy(orig.mean(1))
T = stft(m).shape[-1]
fixed = render(m, torch.zeros(T, N_BANDS), torch.tensor(res['fixed_beta_per_band']).expand(T, -1)).T.numpy()
hz = band_edges(N_BANDS) * SR / N_FFT
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True, constrained_layout=True)
for ax, (name, y) in zip(axs, [('Original stereo', orig), ('Steryo (from the mono mix)', ster), ('Fixed width baseline', fixed)]):
    im = ax.imshow(width(y), origin='lower', aspect='auto', vmin=-40, vmax=0, cmap='magma',
                   extent=[0, len(y) / SR, 0, N_BANDS])
    ax.set_title(name, fontsize=11)
    ax.set_xlabel('seconds')
ticks = [0, 12, 24, 36, 47]
axs[0].set_yticks(ticks, [f'{hz[i] / 1000:.1f}k' if hz[i] >= 1000 else f'{hz[i]:.0f}' for i in ticks])
axs[0].set_ylabel('band (Hz)')
fig.colorbar(im, ax=axs, label='side / mid (dB)', shrink=.9)
fig.savefig(out, dpi=110)
