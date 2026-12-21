"""Bundle the code into one Kaggle script kernel: python kaggle/build.py smoke|full STEPS, then
kaggle kernels push -p kaggle/job --accelerator NvidiaTeslaT4"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ['dsp.py', 'steryo.py', 'prep.py', 'train.py', 'eval.py', 'bench.py', 'tracks.csv', 'ATTRIBUTION.csv']
mode, steps = sys.argv[1], int(sys.argv[2])
job = ROOT / 'kaggle' / 'job'
job.mkdir(exist_ok=True)
src = {f: (ROOT / f).read_text() for f in FILES}
(job / 'run.py').write_text(f'MODE = {mode!r}\nSTEPS = {steps}\nSRC = {src!r}\n' + (ROOT / 'kaggle' / 'run_tail.py').read_text())
meta = dict(id='lucasvandeweerd/steryo-train', title='steryo train', code_file='run.py', language='python',
            kernel_type='script', is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
            dataset_sources=['brunosette/fma-large'], competition_sources=[], kernel_sources=[], model_sources=[])
(job / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
