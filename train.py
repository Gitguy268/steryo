"""Train Steryo on features from prep.py. Resumes from OUT/last.pt.

  python train.py FEATS OUT [--steps 40000] [--minutes 150] [--device cuda]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from steryo import NA, NB, Steryo


def load_split(d, split, device):
    f = torch.from_numpy(np.load(d / f'{split}_feats.npy')).to(device)
    ya = torch.from_numpy(np.load(d / f'{split}_a.npy')).to(device)
    yb = torch.from_numpy(np.load(d / f'{split}_b.npy')).to(device)
    lens = np.load(d / f'{split}_lens.npy')
    return f, ya, yb, np.concatenate([[0], np.cumsum(lens)[:-1]]), lens


def crops(split, n, crop, rng):
    f, ya, yb, offs, lens = split
    i = rng.integers(len(lens), size=n)
    s = offs[i] + (rng.random(n) * (lens[i] - crop)).astype(int)
    idx = torch.from_numpy(s[:, None] + np.arange(crop)).to(f.device)
    return f[idx].float(), ya[idx].long(), yb[idx].long()


def loss_fn(model, x, ya, yb):
    la, lb = model(x)
    ca = F.cross_entropy(la.reshape(-1, NA).float(), ya.reshape(-1), ignore_index=255)
    cb = F.cross_entropy(lb.reshape(-1, NB).float(), yb.reshape(-1), ignore_index=255)
    return ca, cb


def main():
    p = argparse.ArgumentParser()
    p.add_argument('feats', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--steps', type=int, default=40000)
    p.add_argument('--minutes', type=float, default=150)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--crop', type=int, default=344)  # ~4 s
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'mps')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev, t0 = a.device, time.time()
    train, val = load_split(a.feats, 'train', dev), load_split(a.feats, 'val', dev)
    vrng = np.random.default_rng(1)
    vbatches = [crops(val, 64, a.crop, vrng) for _ in range(8)]  # fixed validation crops
    model = Steryo().to(dev)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=.03)
    amp = dev == 'cuda'
    scaler = torch.amp.GradScaler(enabled=amp)
    step, best = 0, float('inf')
    if (a.out / 'last.pt').exists():
        ck = torch.load(a.out / 'last.pt', map_location=dev)
        model.load_state_dict(ck['model']), opt.load_state_dict(ck['opt']), sched.load_state_dict(ck['sched'])
        step, best = ck['step'], ck['best']
        print('resumed at step', step)
    print(f'{sum(p.numel() for p in model.parameters())} params, {len(train[4])} train clips, loaded in {time.time() - t0:.0f}s')
    rng, log = np.random.default_rng(step), open(a.out / 'train.jsonl', 'a')
    t0 = time.time()
    while step < a.steps:
        x, ya, yb = crops(train, a.batch, a.crop, rng)
        x = x + (torch.rand(len(x), 1, 1, device=dev) - .5) * .8  # random gain, +-12 dB
        with torch.autocast('cuda', torch.float16, enabled=amp):
            ca, cb = loss_fn(model, x, ya, yb)
        opt.zero_grad(set_to_none=True)
        scaler.scale(ca + cb).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt), scaler.update(), sched.step()
        step += 1
        out_of_time = time.time() - t0 > a.minutes * 60
        if step % 1000 == 0 or step == a.steps or out_of_time:
            model.eval()
            with torch.no_grad(), torch.autocast('cuda', torch.float16, enabled=amp):
                v = np.mean([[t.item() for t in loss_fn(model, *b)] for b in vbatches], 0)
            model.train()
            rec = dict(step=step, train_a=ca.item(), train_b=cb.item(), val_a=v[0], val_b=v[1], lr=sched.get_last_lr()[0],
                       min=round((time.time() - t0) / 60, 1))
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + '\n'), log.flush()
            if v.sum() < best:
                best = v.sum()
                torch.save({'model': model.state_dict(), 'step': step}, a.out / 'best.pt')
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'step': step,
                        'best': best}, a.out / 'last.pt')
        if out_of_time:
            print('time limit reached')
            break


if __name__ == '__main__':
    main()
