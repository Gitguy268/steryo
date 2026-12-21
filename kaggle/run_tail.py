# Appended to MODE/STEPS/SRC by kaggle/build.py.
# MODE 'feats' (CPU kernel): decode clips -> /kaggle/working/feats. MODE 'train' (GPU kernel): train + eval on them.
import base64
import json
import os
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

src, work = Path('/tmp/steryo/src'), Path('/kaggle/working')
src.mkdir(parents=True, exist_ok=True)
for name, text in json.loads(zlib.decompress(base64.b64decode(SRC))).items():
    (src / name).write_text(text)
if not shutil.which('ffmpeg'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'imageio-ffmpeg'], check=True)
    import imageio_ffmpeg
    os.symlink(imageio_ffmpeg.get_ffmpeg_exe(), '/usr/local/bin/ffmpeg')


def run(*args):
    print('$', *args, flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=src, check=True)


audio = Path('/kaggle/input')  # prep/eval find the FMA folder themselves (audio_root); the layout nests with 2 inputs
if MODE == 'feats':
    run('prep.py', 'features', audio, work / 'feats')
else:
    feats = next(Path('/kaggle/input').rglob('train_feats.npy')).parent
    subprocess.run(['nvidia-smi', '-L'])
    run('bench.py', 'train', '--device', 'cuda')
    import torch
    val = {}
    for name, cfg in dict(a=('--lr', 1e-3), b=('--lr', 3e-4), c=('--lr', 1e-3, '--dropout', .5)).items():
        run('train.py', feats, work / 'runs' / name, '--steps', STEPS, '--minutes', 60, '--batch', 128, '--crop', 860, *cfg)
        val[name] = float(torch.load(work / 'runs' / name / 'best.pt', map_location='cpu', weights_only=False)['val_width_db'])
    best = min(val, key=val.get)  # chosen on validation; only this one sees the test clips
    print('validation width error', val, '-> eval', best, flush=True)
    shutil.copy(work / 'runs' / best / 'best.pt', work / 'best.pt')
    run('eval.py', audio, work / 'best.pt', work / 'eval')
