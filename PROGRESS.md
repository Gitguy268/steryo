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
