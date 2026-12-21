# Steryo progress

Plan: ~/.claude/plans/create-polymorphic-widget-of-4b6156c8-0c87-4ee0-8d12-889fa370ed41.md (approved 2026-12-21).

## 2026-12-21
- Data: fma_medium had only 1,717 permissive clips (< 2,000), so fma_large (Kaggle `brunosette/fma-large`) is used.
  Licence filter (prep.py `permissive`) + bit rate >= 192k + max 30 clips per artist -> 4,532 clips, 1,069 artists.
  Split by artist hash: train 4,071 / val 260 / test 201 (<= 4 clips per test/val artist). Mono clips are dropped at feature time.
- Decorrelator fix: a plain +-90 degree per-bin rotation lost ~3 dB of side energy after iSTFT (inconsistent STFT).
  dsp.decorrelate now goes back through the time domain, removes the projection on M and matches band energy. Test passes.
- Timing (bench.py train, batch 64 x 344 frames): M4 MPS 197 ms/step, Kaggle T4 40.4 ms/step -> Kaggle.
  CPU upmix real-time factor: M4 271x, Kaggle CPU 55x.
- Smoke run (Kaggle v1, 50 clips, 200 steps): pipeline OK, downmix error 6e-8.
  Fixed-width baseline width error 7.6 dB on 10 test clips (the gate bar is 0.8x of the full-test value).
- Full run: Kaggle `lucasvandeweerd/steryo-train` v2, 60k steps.
- Full run result (Kaggle v2, 2026-12-21 21:14): prep 18 min (3,664 train / 235 val clips after mono drop), 60k steps in 44 min.
  Val loss was lowest at step 3,000 and then rose (overfit to clip identity), so best.pt is close to the prior.
  Test (201 clips): width error steryo 8.19 dB vs fixed 8.14 vs mono 26.8; |alpha| error 0.1037 vs 0.1034. Gate FAILED
  (width and alpha); downmix 6e-8 and real time (M4 271x, Kaggle CPU 52x) pass. Logs + results in runs/kaggle-v2/.
  Weights (best.pt) are still only in the Kaggle kernel output (version 2), not downloaded.

## PAUSED 2026-12-21 ~21:20 at Lucas's request
Nothing running (no Kaggle job, no downloads). Kaggle GPU left: 11.6 h until 2026-12-26.
Was about to: download val/test clips to data/fma_eval (37 of 436 done, partial) and measure how much width is
predictable (per-band median vs per-clip oracle), then retrain with longer target smoothing, dropout and selection on
a val width metric, caching features as a Kaggle kernel output so prep is not repeated. Nothing published yet.
