---
license: apache-2.0
library_name: pytorch
pipeline_tag: audio-to-audio
tags: [audio, music, stereo, mono-to-stereo, upmix, parametric-stereo, onnx]
---

# Steryo

[Code on GitHub](https://github.com/Gitguy268/steryo)

Steryo is a small model (833k parameters) that makes stereo from mono music. It listens to the whole file, predicts how wide each of 48 frequency bands should be over time, and builds a side signal to match. Averaging the left and right channels gives you the mono input back.

It failed the release gate I set before training. On average it is no better than a fixed widening effect with well chosen settings. I publish it anyway, with the scores, because the code, the data list and the negative result may be useful to someone.

![Stereo width per frequency band over time for one test clip: the original, Steryo and the fixed baseline](width.png)

The clip is The Architect by Mercury and the Architects (CC BY 4.0), from the held-out test set. It is the median clip by error, not a good one I picked. Steryo changes the width over time, but it misses most of what the original does.

## Listen

Test clips at the 25th, 50th and 75th percentile of width error, so one better, one typical and one worse. Use headphones.

| Track | Mono input | Steryo | Original stereo |
|---|---|---|---|
| [A.W.A.R.M. Signal Long](http://freemusicarchive.org/music/P_C_III/AWARM_Signal_Long_1_hour_long/AWARM_Signal_Long) by P C III | <audio controls src="https://huggingface.co/Lucasgitguy-co/Steryo/resolve/main/demos/138846_mono.flac"></audio> | <audio controls src="https://huggingface.co/Lucasgitguy-co/Steryo/resolve/main/demos/138846_steryo.flac"></audio> | <audio controls src="https://huggingface.co/Lucasgitguy-co/Steryo/resolve/main/demos/138846_original.flac"></audio> |
| [The Architect](http://freemusicarchive.org/music/Mercury_and_the_Architects/Poets__The_Beast_EP/05_Mercury__The_Architects_The_Architect) by Mercury and the Architects | <audio controls src="https://huggingface.co/Lucasgitguy-co/Steryo/resolve/main/demos/133875_mono.flac"></audio> | <audio controls src="https://huggingface.co/Lucasgitguy-co/Steryo/resolve/main/demos/133875_steryo.flac"></audio> | <audio controls src="https://huggingface.co/Lucasgitguy-co/Steryo/resolve/main/demos/133875_original.flac"></audio> |
| [Lucid Streaming](http://freemusicarchive.org/music/Graham_Bole/First_New_Day/Graham_Bole_-_04_-_Lucid_Streaming) by Graham Bole | <audio controls src="https://huggingface.co/Lucasgitguy-co/Steryo/resolve/main/demos/124164_mono.flac"></audio> | <audio controls src="https://huggingface.co/Lucasgitguy-co/Steryo/resolve/main/demos/124164_steryo.flac"></audio> | <audio controls src="https://huggingface.co/Lucasgitguy-co/Steryo/resolve/main/demos/124164_original.flac"></audio> |

All three tracks are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I cut them to 30 seconds, and the mono and Steryo versions are changed from the originals.

## Results

184 stereo test clips of 30 seconds, by artists that are not in the training data. Lower is better.

| | Width error | Panning error |
|---|---|---|
| Mono, unchanged | 28.93 dB | 0.113 |
| Fixed width | 6.48 dB | 0.111 |
| Fixed width and fixed panning | 6.48 dB | 0.097 |
| Steryo | 6.59 dB | 0.096 |

Width error is the average difference in side to mid level per band and second. Panning error compares how much of the side signal is a copy of the mid, ignoring left or right. The two fixed rows use the median of the validation clips per band.

| Gate check | Result | Limit | |
|---|---|---|---|
| Width error against fixed width | 1.8% worse | 20% better | fail |
| Panning error against fixed width | 0.096 against 0.111 | lower | pass |
| Average of left and right against the input | 6e-8 | 1e-6 | pass |
| Speed on an M4 CPU | 328x real time | 50x | pass |

The panning pass is weak. The gate baseline has no panning at all, and a constant amount of panning scores practically the same as Steryo. The width difference between Steryo and the fixed effect is within the noise too: the 95% interval over clips runs from 0.23 dB better to 0.56 dB worse.

<details>
<summary>Three rounds were scored on the same test clips</summary>

| Round | Change | Width error | Fixed width |
|---|---|---|---|
| 1 | GRU that classifies width and panning per frame | 8.19 dB | 8.14 dB |
| 2 | Whole-file context, direct width prediction, half second targets | 6.38 dB | 6.48 dB |
| 3, this release | Normalised inputs, start from the medians, best of three settings on validation | 6.59 dB | 6.48 dB |

Round 1 used other targets and also counted 17 mono releases, so its numbers can't be compared with the others. Round 3 is the release because it did best on the validation clips (6.06 dB against 6.55 dB for the fixed effect). Round 2 did slightly better on the test clips, but picking it for that would be choosing on the test set.

Why it is hard: the width of a mix is mostly a choice made per song. If a perfect helper told the fixed effect one width correction per clip, the error in my check on 78 test clips fell from 7.96 to 4.33 dB. The mono signal gives little away about that number, and the model memorises the training songs instead: training error keeps falling while validation error stays flat.

</details>

## Install

You need Python 3.12.

```sh
git clone https://github.com/Gitguy268/steryo && cd steryo
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt huggingface_hub
hf download Lucasgitguy-co/Steryo steryo.safetensors --local-dir .
python steryo.py mono.wav stereo.wav
```

It reads WAV, FLAC, OGG and MP3, and it writes 44.1 kHz. Use a `.wav` output if the average must stay equal to the input: that file is 32-bit float and never clips. Other formats can clip on loud music. A stereo input is averaged to mono first.

From Python:

```python
import soundfile as sf, torch
from steryo import load_model, upmix

mono, rate = sf.read("mono.wav", dtype="float32")   # must be 44.1 kHz, one channel
stereo = upmix(load_model("steryo.safetensors"), torch.from_numpy(mono))   # [2, samples]
```

`steryo.onnx` holds the network only: `features` (1, frames, 128) in, `width_db` and `abs_alpha` (1, frames, 48) out. The feature extraction and the rendering are in `dsp.py`.

## How it works

With M as the mono input, the output is L = M + S and R = M − S. S is a mix of two parts per band: a scaled copy of M, which sounds like panning, and a decorrelated version of M, which sounds like space around the music. The network only sets the two amounts, so it can't add or remove notes. The idea comes from [Serrà et al. 2023](https://arxiv.org/abs/2306.14647). I wrote the code from scratch.

## Tested

| What | How |
|---|---|
| Average of left and right equals the input | Unit test, all 184 test clips, and a 30 second song through the command line |
| 44.1 and 48 kHz WAV input | Command line on an M4 Mac, with a real song |
| ONNX against PyTorch | Largest difference 7e-6 |

| Not tested | |
|---|---|
| Listening | Nobody has compared it blind with the original or with the fixed effect |
| Speech, old mono records, files longer than 30 seconds | No scores. The model was trained on modern music clips |
| Windows | Not run |

## Limits

- It can't put instruments where they were. Mono doesn't say what was left or right, so the panned part alternates sides per band.
- It needs the whole file before it starts, so it doesn't work live.
- On Kaggle's slower CPU it ran at 46x real time.

## Data and licence

Code and weights are Apache 2.0. I trained on clips from the [Free Music Archive dataset](https://github.com/mdeff/fma) (Defferrard, Benzi, Vandergheynst and Bresson, 2017), and only on tracks released under CC BY, CC0 or as public domain. `ATTRIBUTION.csv` lists every track with its artist, licence and link. See `NOTICE` for the credits.
