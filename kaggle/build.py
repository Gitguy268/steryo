"""Bundle the code into one Kaggle script kernel, then push it:
  python kaggle/build.py feats && kaggle kernels push -p kaggle/job-feats
  python kaggle/build.py train 20000 && kaggle kernels push -p kaggle/job-train --accelerator NvidiaTeslaT4"""
import base64
import json
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ['dsp.py', 'steryo.py', 'prep.py', 'train.py', 'eval.py', 'bench.py', 'tracks.csv', 'ATTRIBUTION.csv']
mode, steps = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
job = ROOT / 'kaggle' / f'job-{mode}'
job.mkdir(exist_ok=True)
src = base64.b64encode(zlib.compress(json.dumps({f: (ROOT / f).read_text() for f in FILES}).encode(), 9)).decode()
(job / 'run.py').write_text(f'MODE = {mode!r}\nSTEPS = {steps}\nSRC = {src!r}\n' + (ROOT / 'kaggle' / 'run_tail.py').read_text())
meta = dict(id=f'lucasvandeweerd/steryo-{mode}', title=f'steryo {mode}', code_file='run.py', language='python',
            kernel_type='script', is_private=True, enable_gpu=mode == 'train', enable_tpu=False, enable_internet=True,
            dataset_sources=['brunosette/fma-large'], competition_sources=[],
            kernel_sources=['lucasvandeweerd/steryo-feats'] if mode == 'train' else [], model_sources=[])
(job / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
