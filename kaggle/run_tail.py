# Appended to MODE/STEPS/SRC by kaggle/build.py; runs bench, prep, train and eval on the Kaggle GPU.
import os
import shutil
import subprocess
import sys
from pathlib import Path

src, work = Path('/tmp/steryo/src'), Path('/kaggle/working')
src.mkdir(parents=True, exist_ok=True)
for name, text in SRC.items():
    (src / name).write_text(text)
if not shutil.which('ffmpeg'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'imageio-ffmpeg'], check=True)
    import imageio_ffmpeg
    os.symlink(imageio_ffmpeg.get_ffmpeg_exe(), '/usr/local/bin/ffmpeg')
smoke = MODE == 'smoke'


def run(*args):
    print('$', *args, flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=src, check=True)


subprocess.run(['nvidia-smi'])
run('bench.py', 'train', '--device', 'cuda')
run('prep.py', 'features', '/kaggle/input', '/tmp/steryo/feats', *(['--limit', 50] if smoke else []))
run('train.py', '/tmp/steryo/feats', work / 'runs', '--steps', STEPS, '--minutes', 5 if smoke else 200)
run('eval.py', '/kaggle/input', work / 'runs' / 'best.pt', work / 'eval', *(['--limit', 10] if smoke else []))
