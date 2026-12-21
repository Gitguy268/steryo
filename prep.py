"""Data prep.

  python prep.py select META_DIR     # local: licence filter + artist split -> tracks.csv, ATTRIBUTION.csv
  python prep.py features AUDIO_DIR OUT_DIR [--limit N]   # decode train/val clips -> features + targets
"""
import argparse
import hashlib
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from dsp import SR, TARGET_SMOOTH, band_stats, features, stft, targets

HERE = Path(__file__).parent
PD = ('public domain', 'public domain mark 1.0')  # "Public Domain / Sound Recording Common Law Protection" is not PD


def permissive(lic):
    """CC BY (any version), CC0 or public domain: usable for Apache-2.0 weights with attribution."""
    s = str(lic).lower().strip()
    if 'cc0' in s or s in PD:
        return True
    return 'attribution' in s and not any(k in s for k in ('noncommercial', 'non-commercial', 'share', 'noderiv', 'no deriv'))


def select(meta):
    import pandas as pd
    t = pd.read_csv(Path(meta) / 'tracks.csv', index_col=0, header=[0, 1], low_memory=False)
    raw = pd.read_csv(Path(meta) / 'raw_tracks.csv', index_col=0, low_memory=False)
    ok = t[('track', 'license')].map(permissive) & (t[('track', 'bit_rate')] >= 192000)
    t = t[ok & t[('set', 'subset')].isin(['small', 'medium', 'large'])]
    df = pd.DataFrame({'artist_id': t[('artist', 'id')]})
    df['key'] = [hashlib.md5(str(a).encode()).hexdigest() for a in df.artist_id]
    df = df.sort_values(['key']).groupby('artist_id', sort=False).head(60)  # cap busy artists
    # artists in hash order: first ones fill test (<=4 clips each) to 200, then val to 5%, rest train
    df['split'] = 'train'
    n_test = n_val = 0
    for a, g in df.groupby('key', sort=True):
        if n_test < 200:
            idx, n_test, split = g.index[:4], n_test + min(4, len(g)), 'test'
        elif n_val < .05 * len(df):
            idx, n_val, split = g.index[:4], n_val + min(4, len(g)), 'val'
        else:
            continue
        df.loc[g.index, 'split'] = 'drop'
        df.loc[idx, 'split'] = split
    df = df[df.split != 'drop'].drop(columns='key')
    df.index.name = 'track_id'
    df.sort_index().to_csv(HERE / 'tracks.csv')
    r = raw.loc[df.index, ['artist_name', 'track_title', 'license_title', 'license_url', 'track_url']]
    r.index.name = 'track_id'
    r.sort_index().to_csv(HERE / 'ATTRIBUTION.csv')
    print(df.split.value_counts().to_string(), '\nartists', df.artist_id.nunique())


def load(path):
    """Any audio file -> float32 [2, n] at 44.1 kHz (ffmpeg)."""
    out = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-'],
                         capture_output=True, check=True).stdout
    return torch.from_numpy(np.frombuffer(out, np.float32).reshape(-1, 2).T.copy())


def find_audio(root, tid):
    p = Path(root) / f'{tid:06d}'[:3] / f'{tid:06d}.mp3'
    return p if p.exists() else None


def one(job):
    root, tid = job
    torch.set_num_threads(1)
    try:
        x = load(find_audio(root, tid))
    except Exception as e:
        return tid, f'decode failed: {e}'
    if x.shape[1] < 10 * SR:
        return tid, 'shorter than 10 s'
    M, S = stft((x[0] + x[1]) / 2), stft((x[0] - x[1]) / 2)
    em, es, _ = band_stats(M, S)
    if es.sum() < 1e-4 * em.sum():
        return tid, 'mono (side under -40 dB)'
    a, _, w, mask = targets(M, S, TARGET_SMOOTH)
    return tid, (features(M).half().numpy(), w.half().numpy(), a.abs().half().numpy(), mask.numpy())


def audio_root(base):
    """Folder holding 000/000614.mp3 etc., wherever the dataset nests it."""
    hit = next(Path(base).rglob('[0-9]*.mp3'), None) or sys.exit(f'no FMA audio under {base}')
    return hit.parent.parent


def build(audio, out, limit=None, workers=4):
    import pandas as pd
    root, out = audio_root(audio), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(HERE / 'tracks.csv', index_col=0)
    for split in ('val', 'test', 'train'):
        tids = [t for t in df.index[df.split == split] if find_audio(root, t)][:limit]
        feats, width, alpha, mask, lens, skipped = [], [], [], [], [], {}
        with Pool(workers) as pool:
            for i, (tid, r) in enumerate(pool.imap(one, [(root, t) for t in tids], chunksize=4)):
                if isinstance(r, str):
                    skipped[tid] = r
                    continue
                feats.append(r[0]), width.append(r[1]), alpha.append(r[2]), mask.append(r[3]), lens.append(len(r[0]))
                if i % 500 == 0:
                    print(f'{split} {i}/{len(tids)}', flush=True)
        for name, v in (('feats', feats), ('width', width), ('alpha', alpha), ('mask', mask)):
            np.save(out / f'{split}_{name}.npy', np.concatenate(v))
        np.save(out / f'{split}_lens.npy', np.array(lens))
        print(f'{split}: {len(lens)} clips, {sum(lens)} frames, skipped {len(skipped)}', dict(list(skipped.items())[:5]),
              f'missing {sum(df.split == split) - len(tids)}' if limit is None else '', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['select', 'features'])
    p.add_argument('src')
    p.add_argument('out', nargs='?')
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    select(a.src) if a.cmd == 'select' else build(a.src, a.out, a.limit)
