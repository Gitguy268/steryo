# Security policy

## Reporting a vulnerability

Please report security problems privately, not in a public issue.

Use GitHub's private reporting form: <https://github.com/Gitguy268/steryo/security/advisories/new>

Say what you found and how to reproduce it. You should get a reply within a week. Please give the fix time to ship before you publish details.

## Scope

The most useful reports are about:

- `prep.py` and `eval.py`, which pass audio files to ffmpeg;
- `steryo.py`, which reads audio files with libsndfile and loads weights (use the `.safetensors` file, not a `.pt` pickle from someone you don't trust);
- the GitHub Actions workflow in this repository.

## Supported versions

Only the latest version on the `main` branch and the newest model on Hugging Face are supported.
