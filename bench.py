"""Timing. python bench.py train [--device mps|cuda]  ->  ms per training step (random data, real shapes)
          python bench.py rtf [--weights W]           ->  real-time factor of upmix on CPU (30 s of audio)"""
import argparse
import time

import torch

from dsp import N_BANDS, N_FEAT, SR
from steryo import Steryo, load_model, upmix
from train import loss_fn


def sync(dev):
    torch.cuda.synchronize() if dev == 'cuda' else torch.mps.synchronize() if dev == 'mps' else None


def train_step_ms(dev, steps=200, batch=32, crop=1720):
    model = Steryo().to(dev)
    opt = torch.optim.AdamW(model.parameters(), 1e-3)
    amp = dev == 'cuda'
    scaler = torch.amp.GradScaler(enabled=amp)
    x = torch.randn(batch, crop, N_FEAT, device=dev)
    w, al = torch.rand(batch, crop, N_BANDS, device=dev) * -40, torch.rand(batch, crop, N_BANDS, device=dev)
    m = torch.ones(batch, crop, N_BANDS, dtype=torch.bool, device=dev)
    for i in range(steps + 20):
        if i == 20:
            sync(dev)
            t0 = time.time()
        with torch.autocast('cuda', torch.float16, enabled=amp):
            ca, cb = loss_fn(model, x, w, al, m)
        opt.zero_grad()
        scaler.scale(ca + cb).backward()
        scaler.step(opt), scaler.update()
    sync(dev)
    return (time.time() - t0) / steps * 1000


def rtf(weights=None, seconds=30):
    model = load_model(weights) if weights else Steryo().eval()
    m = torch.randn(SR * seconds) * .1
    upmix(model, m)
    t0 = time.time()
    for _ in range(3):
        upmix(model, m)
    return seconds * 3 / (time.time() - t0)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['train', 'rtf'])
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'mps')
    p.add_argument('--weights')
    a = p.parse_args()
    if a.what == 'train':
        print(f'train step on {a.device}: {train_step_ms(a.device):.1f} ms')
    else:
        print(f'CPU real-time factor: {rtf(a.weights):.0f}x ({torch.get_num_threads()} threads)')
