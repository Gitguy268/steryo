# Contributing

Thanks for helping with Steryo.

By taking part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately: see [SECURITY.md](SECURITY.md).

## Bad results

Open an [issue](https://github.com/Gitguy268/steryo/issues/new/choose) that says what the audio was (genre, speech, an old mono recording), its format and sample rate, and what went wrong. Don't attach audio you don't have the rights to share.

## Making a change

1. Fork the repository and create a branch from `main`.
2. Run `python -m pytest`. To retrain, follow "Train it" in the README.
3. If you change the model or `dsp.py`, run `python export.py` again: it fails if ONNX and PyTorch disagree.
4. Don't change the test split in `tracks.csv` or the measures in `eval.py` to make a number go up.
5. Keep training data to CC BY, CC0 or public domain audio, so the weights can stay Apache-2.0. Add every new track to `ATTRIBUTION.csv`.
6. Open a pull request with the template filled in.
