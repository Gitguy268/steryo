"""Train Steryo on features from prep.py. Resumes from OUT/last.pt; keeps OUT/best.pt by validation width error.

  python train.py FEATS OUT [--steps 20000] [--minutes 150] [--device cuda]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from steryo import Steryo

SEG = 86  # frames per scored segment (~1 s), as in eval.py


def load_split(d, split, device):
    t = {k: torch.from_numpy(np.load(d / f'{split}_{k}.npy')).to(device) for k in ('feats', 'width', 'alpha', 'mask')}
    lens = np.load(d / f'{split}_lens.npy')
    return t, np.concatenate([[0], np.cumsum(lens)[:-1]]), lens


def crops(split, n, crop, rng):
    t, offs, lens = split
    i = rng.choice(np.flatnonzero(lens >= crop), size=n)
    s = offs[i] + (rng.random(n) * (lens[i] - crop)).astype(int)
    idx = torch.from_numpy(s[:, None] + np.arange(crop)).to(t['feats'].device)
    return t['feats'][idx].float(), t['width'][idx].float(), t['alpha'][idx].float(), t['mask'][idx]


def loss_fn(model, x, w, a, mask):
    pw, pa = model(x)
    m = mask.float()
    return ((pw.float() - w).abs() * m).sum() / m.sum(), ((pa.float() - a).abs() * m).sum() / m.sum()


def seg_width_error(pred, w, mask):
    """Mean |error| of 1 s segment widths in dB, like eval.py (segment mean of frame widths, valid frames only)."""
    n = pred.shape[1] // SEG * SEG
    m = mask[:, :n].float().unflatten(1, (-1, SEG))
    avg = lambda v: (v[:, :n].unflatten(1, (-1, SEG)) * m).sum(2) / m.sum(2).clamp(min=1)
    ok = m.mean(2) > .5
    return (avg(pred) - avg(w)).abs()[ok].mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('feats', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--minutes', type=float, default=150)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--crop', type=int, default=1720)  # ~20 s, so the clip context sees most of a clip
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--dropout', type=float, default=.3)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'mps')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev, t0 = a.device, time.time()
    train, val = load_split(a.feats, 'train', dev), load_split(a.feats, 'val', dev)
    tm = train[0]['mask']
    median, median_a = (torch.stack([train[0][k][tm[:, b], b].float().median() for b in range(tm.shape[1])])
                        for k in ('width', 'alpha'))  # fixed-width baseline, per band
    vrng = np.random.default_rng(1)
    vbatches = [crops(val, 32, a.crop, vrng) for _ in range(8)]  # fixed validation crops
    base = np.mean([seg_width_error(median.expand_as(w), w, m) for _, w, _, m in vbatches])
    model = Steryo(p=a.dropout).to(dev)
    med = torch.stack([median, median_a], -1)
    model.median.copy_(torch.where(med.isnan(), model.median, med))  # a band can be silent in a small set
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=.05)
    amp = dev == 'cuda'
    scaler = torch.amp.GradScaler(enabled=amp)
    step, best = 0, float('inf')
    if (a.out / 'last.pt').exists():
        ck = torch.load(a.out / 'last.pt', map_location=dev)
        model.load_state_dict(ck['model']), opt.load_state_dict(ck['opt']), sched.load_state_dict(ck['sched'])
        step, best = ck['step'], ck['best']
        print('resumed at step', step)
    print(f'{sum(p.numel() for p in model.parameters())} params, {len(train[2])} train clips, '
          f'val width error of the fixed baseline {base:.2f} dB, loaded in {time.time() - t0:.0f}s', flush=True)
    rng, log = np.random.default_rng(step), open(a.out / 'train.jsonl', 'a')
    t0 = time.time()
    while step < a.steps:
        x, w, al, m = crops(train, a.batch, a.crop, rng)
        x = x + (torch.rand(len(x), 1, 1, device=dev) - .5) * .8  # random gain, +-12 dB
        with torch.autocast('cuda', torch.float16, enabled=amp):
            lw, la = loss_fn(model, x, w, al, m)
        opt.zero_grad(set_to_none=True)
        scaler.scale(lw + 10 * la).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt), scaler.update(), sched.step()
        step += 1
        out_of_time = time.time() - t0 > a.minutes * 60
        if step % 500 == 0 or step == a.steps or out_of_time:
            model.eval()
            with torch.no_grad(), torch.autocast('cuda', torch.float16, enabled=amp):
                v = [(seg_width_error(model(x)[0].float(), w, m), loss_fn(model, x, w, al, m)[1].item())
                     for x, w, al, m in vbatches]
            model.train()
            vw, va = np.mean(v, 0)
            rec = dict(step=step, train_w=lw.item(), train_a=la.item(), val_seg_width_db=vw, val_alpha=va,
                       val_fixed_db=base, lr=sched.get_last_lr()[0], min=round((time.time() - t0) / 60, 1))
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + '\n'), log.flush()
            if vw < best:
                best = vw
                torch.save({'model': model.state_dict(), 'step': step, 'val_width_db': vw}, a.out / 'best.pt')
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'step': step,
                        'best': best}, a.out / 'last.pt')
        if out_of_time:
            print('time limit reached')
            break


if __name__ == '__main__':
    main()
