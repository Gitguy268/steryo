from pathlib import Path

import numpy as np
import pytest
import torch

from dsp import SR, params, render, stft, targets
from steryo import Steryo, decode, features, load_model, upmix

torch.manual_seed(0)
x = torch.randn(SR * 3) * .1
EXPORTS = Path(__file__).with_name('exports')


def test_downmix_is_the_input():
    y = upmix(Steryo().eval(), x)
    assert y.shape == (2, x.numel())
    assert (y.mean(0) - x).abs().max() <= 1e-6


def test_targets_rebuild_a_panned_and_wide_mix():
    amb = torch.randn_like(x) * .03  # uncorrelated side signal
    L, R = .8 * x + amb, .3 * x - amb
    M, S = stft((L + R) / 2), stft((L - R) / 2)
    a, b, w, mask = targets(M, S)
    assert mask.float().mean() > .9
    assert abs(a[mask].median() - (.8 - .3) / (.8 + .3)) < .02
    side_db = 10 * torch.log10(((.25 * x).pow(2).sum() + amb.pow(2).sum()) / (.55 * x).pow(2).sum())
    assert abs(w[mask].median() - side_db) < .5
    y = render((L + R) / 2, a, b)
    s_true, s_est = (L - R) / 2, (y[0] - y[1]) / 2
    e = slice(SR // 4, -SR // 4)
    assert abs(10 * torch.log10(s_est[e].pow(2).sum() / s_true[e].pow(2).sum())) < .5  # side energy within 0.5 dB
    # the panned part comes back exactly; the ambience is a decorrelated stand-in, so it adds no x
    assert abs((s_est[e] * x[e]).sum() / (x[e] * x[e]).sum() - .25) < .01


def test_params_give_the_predicted_width():
    width, abs_a = torch.full((10, 48), -12.), torch.full((10, 48), .1)
    a, b = params(width, abs_a)
    assert torch.allclose(10 * torch.log10(a * a + b * b), width, atol=1e-4)
    assert (a[:, 0] > 0).all() and (a[:, 1] < 0).all()  # panned part alternates side per band


def test_onnx_matches_torch():
    if not (EXPORTS / 'steryo.onnx').exists():
        pytest.skip('run export.py first')
    ort = pytest.importorskip('onnxruntime')
    model = load_model(EXPORTS / 'steryo.safetensors')
    f = features(stft(x))[None]
    w, al = model(f)
    ow, oa = ort.InferenceSession(str(EXPORTS / 'steryo.onnx')).run(None, {'features': f.numpy()})
    assert np.abs(ow - w.detach().numpy()).max() < 1e-3 and np.abs(oa - al.detach().numpy()).max() < 1e-3
    a1, b1 = decode(w[0], al[0])
    a2, b2 = decode(torch.from_numpy(ow[0]), torch.from_numpy(oa[0]))
    assert (a1 - a2).abs().max() < 1e-3 and (b1 - b2).abs().max() < 1e-3
