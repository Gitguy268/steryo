"""Export trained weights: python export.py runs/best.pt exports/ -> steryo.safetensors, steryo.onnx, config.json"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from dsp import FLOOR, HOP, N_BANDS, N_FEAT, N_FFT, SIGN, SMOOTH, SR, TARGET_SMOOTH, features, stft
from steryo import Steryo, load_model

src, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
model = load_model(src)
save_file({k: v.contiguous() for k, v in model.state_dict().items()}, out / 'steryo.safetensors')
x = features(stft(torch.randn(SR * 5) * .1))[None]
torch.onnx.export(model, (x,), out / 'steryo.onnx', input_names=['features'], output_names=['width_db', 'abs_alpha'],
                  dynamic_axes={'features': {1: 'frames'}, 'width_db': {1: 'frames'}, 'abs_alpha': {1: 'frames'}},
                  opset_version=17, dynamo=False)
(out / 'config.json').write_text(json.dumps(dict(
    sample_rate=SR, n_fft=N_FFT, hop=HOP, window='hann', n_features=N_FEAT, n_bands=N_BANDS, alpha_sign=SIGN.tolist(),
    decorrelator_smoothing_frames=SMOOTH, target_smoothing_frames=TARGET_SMOOTH, silence_floor=FLOOR,
    params=sum(p.numel() for p in model.parameters())), indent=1))

import onnxruntime as ort  # parity check on fresh audio

x = features(stft(torch.randn(SR * 12) * .05))[None]
ref = [t.detach().numpy() for t in load_model(out / 'steryo.safetensors')(x)]
got = ort.InferenceSession(str(out / 'steryo.onnx')).run(None, {'features': x.numpy()})
err = max(np.abs(r - g).max() for r, g in zip(ref, got))
print(f'ONNX max abs logit diff {err:.2e}')
assert err < 1e-3
