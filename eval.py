"""Gate eval on the held-out test clips against two baselines; writes results.json and 3 demo triples.

  python eval.py AUDIO_DIR WEIGHTS OUT [--limit N]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bench import rtf
from dsp import FLOOR, N_BANDS, SR, W_BAND, band_stats, params, render, stft
from prep import HERE, audio_root, find_audio, load
from steryo import load_model, upmix

SEG = 86  # frames per scored segment (~1 s)


def segments(m, y):
    """Per 1 s segment and band: side/mid width in dB, |alpha|, and a valid mask. Each [n_seg, 48]."""
    em, es, c = band_stats(stft(m), stft((y[0] - y[1]) / 2))
    n = len(em) // SEG * SEG
    em, es, c = (v[:n].reshape(-1, SEG, N_BANDS).sum(1) for v in (em, es, c))
    width = 10 * torch.log10(es / (em + 1e-12) + 1e-4)  # floor -40 dB, also what mono scores
    return width, (c / (em + 1e-12)).abs().clamp(max=1), em / (SEG * W_BAND.sum(1)) > FLOOR


def calibrate(root, tids):
    """Per band, the beta whose width is the median true width over validation segments, and the median |alpha|."""
    w, a, _ = (torch.cat(v) for v in zip(*(segments((x[0] + x[1]) / 2, x) for x in (load(find_audio(root, t)) for t in tids))))
    return 10 ** (w.median(0).values / 20), a.median(0).values


def main():
    p = argparse.ArgumentParser()
    p.add_argument('audio')
    p.add_argument('weights')
    p.add_argument('out', type=Path)
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    root, model = audio_root(a.audio), load_model(a.weights)
    df = pd.read_csv(HERE / 'tracks.csv', index_col=0)
    attr = pd.read_csv(HERE / 'ATTRIBUTION.csv', index_col=0)
    val = [t for t in df.index[df.split == 'val'] if find_audio(root, t)][:100]
    beta_c, alpha_c = calibrate(root, val)
    names = ['mono passthrough', 'fixed width (best constant beta per band)', 'steryo',
             'fixed width and fixed |alpha|']  # the last one is reported, not part of the gate
    errs, clips, down = {n: [[], []] for n in names}, [], 0.0
    test = [t for t in df.index[df.split == 'test'] if find_audio(root, t)][:a.limit]
    for tid in test:
        try:
            x = load(find_audio(root, tid))
        except Exception as e:
            print('skip', tid, e)
            continue
        m = (x[0] + x[1]) / 2
        if ((x[0] - x[1]) / 2).pow(2).sum() < 1e-4 * m.pow(2).sum():  # mono release: dropped like in training
            continue
        w_true, a_true, ok = segments(m, x)
        if not ok.any():
            continue
        T = stft(m).shape[-1]
        outs = {names[0]: torch.stack([m, m]),
                names[1]: render(m, torch.zeros(T, N_BANDS), beta_c.expand(T, -1)),
                names[2]: upmix(model, m),
                names[3]: render(m, *(v.expand(T, -1) for v in params(20 * torch.log10(beta_c), alpha_c)))}
        down = max(down, (outs[names[2]].mean(0) - m).abs().max().item())
        row = {'track_id': int(tid)}
        for n, y in outs.items():
            w, al, _ = segments(m, y)
            ew, ea = (w - w_true)[ok].abs(), (al - a_true)[ok].abs()
            errs[n][0].append(ew), errs[n][1].append(ea)
            row[n] = [ew.mean().item(), ea.mean().item()]
        clips.append(row)
    res = {'clips_scored': len(clips), 'downmix_max_abs_error': down, 'baselines': {}, 'per_clip': clips}
    for n in names:
        res['baselines'][n] = {'width_error_db': torch.cat(errs[n][0]).mean().item(),
                               'abs_alpha_error': torch.cat(errs[n][1]).mean().item()}
    res['cpu_realtime_factor'] = rtf(a.weights)
    s, b = res['baselines']['steryo'], res['baselines'][names[1]]
    res['gate'] = {'width_20pct_better_than_fixed': s['width_error_db'] <= .8 * b['width_error_db'],
                   'alpha_better_than_fixed': s['abs_alpha_error'] < b['abs_alpha_error'],
                   'downmix_le_1e-6': down <= 1e-6,
                   'realtime_ge_50x': res['cpu_realtime_factor'] >= 50}
    res['gate']['pass'] = all(res['gate'].values())
    res['fixed_beta_per_band'] = beta_c.tolist()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'results.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'per_clip'}, indent=1))
    demos(root, model, clips, attr, a.out / 'demos')


def demos(root, model, clips, attr, out):
    """Clips at the 25th, 50th and 75th percentile of steryo width error (with a source URL), not the best ones."""
    import soundfile as sf
    out.mkdir(parents=True, exist_ok=True)
    ranked = sorted((c for c in clips if isinstance(attr.track_url.get(c['track_id']), str)), key=lambda c: c['steryo'][0])
    picks = [ranked[int(q * (len(ranked) - 1))] for q in (.25, .5, .75)] if ranked else []
    for c in picks:
        tid = c['track_id']
        x = load(find_audio(root, tid))
        m = (x[0] + x[1]) / 2
        y = upmix(model, m)
        g = 1 / max(1.0, y.abs().max().item(), x.abs().max().item())  # same gain on all three so they compare fairly
        for name, v in (('mono', torch.stack([m, m])), ('steryo', y), ('original', x)):
            sf.write(out / f'{tid}_{name}.flac', (v.T * g).numpy(), SR, subtype='PCM_24')
        print('demo', tid, attr.loc[tid, 'artist_name'], '-', attr.loc[tid, 'track_title'], attr.loc[tid, 'license_title'])


if __name__ == '__main__':
    main()
