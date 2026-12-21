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

## RESUMED 2026-12-21 ~21:22 ("continue")
- Predictability check on 151 local val/test clips (Kaggle single-file downloads hit 429 rate limits after ~170):
  per-band median 7.96 dB; ORACLE one width offset per clip 4.33 dB; ORACLE per-clip per-band median 2.17 dB;
  ridge on segment stats 8.36; ridge clip offset 7.69. So the width of a mix is mostly a per-song property.
- v2 design: frame encoder + whole-clip context (mean/std pooling) -> GRU -> per band width dB (L1) and |alpha| (L1);
  targets smoothed 43 frames (0.5 s); 20 s crops; dropout 0.3, weight decay 1e-2; best.pt by val segment width error.
  Panned part gets a fixed alternating sign per band (mono cannot say left or right). 832k params.
- Per-artist cap 30 -> 60: train 4,616, val 297 (5% of a larger pool), test 201 (identical clips to v1).
- eval.py skips mono test releases (side < -40 dB), the same rule as training.
- Kaggle: script source limit is 1 MiB (400 Bad Request above), so the bundle is now zlib+base64.
  CPU job lucasvandeweerd/steryo-feats (v2) writes features; GPU job steryo-train attaches it as a kernel source.
- Features job done (27 min CPU): train 4,124 / val 270 / test 183 clips after dropping mono releases.
- steryo-train v3 failed at once (input folder lookup; Kaggle nests /kaggle/input when two sources are attached).
  v4 launched 2026-12-21 22:07 with the fix: 20k steps, then eval on the 183 stereo test clips.
- v2 result (Kaggle v4, 184 stereo test clips, runs/kaggle-v4): width 6.38 dB vs fixed 6.48 (1.5% better, gate wants 20%),
  |alpha| 0.094 vs 0.111. Gate FAILED. The |alpha| win is weak: that baseline has alpha = 0, and a constant |alpha|
  scores about the same, so eval.py now also reports "fixed width and fixed |alpha|" (not part of the gate).
  Val stayed at the prior for 12k steps: an optimisation problem.
- v3 (Kaggle v5, launched 2026-12-21): BatchNorm on the input, LayerNorm on the encoder, outputs start at the train
  medians, 128 clips x 10 s per step. Three settings (lr 1e-3, lr 3e-4, dropout .5), 8k steps each; the best on
  VALIDATION is scored on test. This is the third time a model is scored on the test set: say so on the card.
- v3 result (Kaggle v5, 184 test clips, runs/kaggle-v5): width 6.59 dB vs fixed 6.48 (95% CI of the difference -0.23..+0.56 dB),
  |alpha| 0.096 vs 0.111, but a constant |alpha| scores 0.097. Validation picked setting b (lr 3e-4, 6.06 vs 6.55 dB).
  Gate FAILED on width. M4 CPU 328x real time (Kaggle CPU 46x), downmix 6e-8, ONNX diff 7e-6.
- Released v3 because validation chose it. v2 scored 6.38 on test, but choosing it for that would be selecting on test.
- Published 2026-12-21: GitHub Gitguy268/steryo, HF Lucasgitguy-co/Steryo (card source in hf/README.md).
