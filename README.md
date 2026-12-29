<p align="center">
  <img src="assets/icon.svg" alt="Stem Fission" width="128">
</p>

<h1 align="center">Stem Fission</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.27694"><img src="assets/badge-arxiv.svg" alt="arXiv: 2612.27694" height="22"></a>
  <a href="https://huggingface.co/facebook/stem-fission"><img src="assets/badge-huggingface.svg" alt="Hugging Face Weights" height="22"></a>
  <a href="https://stemfission.com/"><img src="assets/badge-demos.svg" alt="Website Demos" height="22"></a>
  <a href="LICENSE"><img src="assets/badge-license.svg" alt="License: MIT" height="22"></a>
</p>

Stem Fission is a music source separation model. It takes a song and splits it into vocals, bass, drums, and other instruments. At the time of release, it's state-of-the-art, providing extremely high quality results. Human listeners rate the quality of its outputs just as highly as ground truth stems (on average).

| Model | Input | Stems | Total Parameters | Storage Needed | Peak VRAM (`fp16` / `bf16`) |
|---|---|---|---|---|---|
| `v1-Large` (default) | Song | `vocals`, `drums`, `bass`, `other` | 1034M | 4.1 GB | ~4.1 GiB compiled / ~5.7 GiB eager; ~2.2 GiB with `--low-vram` |
| `v1-Small` | Song | `vocals`, `drums`, `bass`, `other` | 444M | 1.8 GB | ~2.3 GiB compiled / ~3.1 GiB eager |
| `dereverb-v1-Large` | Isolated vocals | `vocals`, `reverb` | 909M | 3.6 GB | ~3.9 GiB compiled |

`v1-Large` is our highest quality model. `v1-Small` is our smaller model for on-device inference, and it runs around 40x faster than the large model. Use `v1-Small` when you need fast results, or when you need to run on consumer hardware.

This fork builds on the reference inference code with lossless speedups and broader accelerator support: automatic precision (`bfloat16` on TPU/XLA and Ampere+ CUDA, `float16` on pre-Ampere CUDA, `float32` on CPU), `torch.compile(mode="default")` enabled by default on CUDA (shared via `torch.func.functional_call` across `v1-Large`'s separators to cut warmup time), native CUDA `F.rms_norm` on PyTorch >= 2.14, Triton fused in-place RoPE on eager CUDA, `channels_last` 2D convolutions, padded/8-aligned `SpectralAttention`, cached rotary/window/mel tensors, batched resampling, TPU/XLA CPU STFT/ISTFT fallback, and `--low-vram` mode.

## Installation

Stem Fission needs Python 3.11 or later. A CUDA GPU or TPU (XLA/TorchTPU) is strongly recommended.

Install the command-line tool with [uv](https://docs.astral.sh/uv/getting-started/installation/). This example uses Python 3.12.

```bash
uv tool install --python 3.12 git+https://github.com/poiqazwsx/stem-fission
```

If your shell can't find `stem-fission`, run `uv tool update-shell` and restart your shell.

WAV files work out of the box. To read other formats, such as FLAC and MP3, please install the system libraries required for
[TorchCodec](https://github.com/meta-pytorch/torchcodec#installing-torchcodec).

## Command Line Usage

```bash
stem-fission song.wav
```

This writes `separated/song/vocals.wav`, `drums.wav`, `bass.wav` and `other.wav` as 32-bit float files with the length
and sample rate of the song. The weights are downloaded on first use.

```bash
# Separate only the vocals of several songs, faster but at a lower quality
stem-fission one.flac two.mp3 --stems vocals --quality medium

# Use the small model and choose the output directory
stem-fission song.wav --model v1-Small --output-dir stems

# Remove the reverb from isolated vocals, such as the vocals stem of the other models
stem-fission vocals.wav --model dereverb-v1-Large
```

`stem-fission --help` lists all options.

## Programmatic Usage

To use Stem Fission in Python, run `uv add` in your project directory.

```bash
uv add git+https://github.com/poiqazwsx/stem-fission
```

```python
from stem_fission import StemSeparator, load_audio, save_wav

separator = StemSeparator.from_pretrained("v1-Large", stems=["vocals", "other"])
waveform, sample_rate = load_audio("song.wav")
stems = separator.separate(waveform, sample_rate)
save_wav("vocals.wav", stems["vocals"], sample_rate)
```

`waveform` is a float tensor `[channels, samples]` with one or two channels at any sample rate. The result maps the name
of each stem to a stereo tensor `[2, samples]` at the same sample rate. The `other` stem of `v1-Large` and the `reverb`
stem of `dereverb-v1-Large` are the residuals after subtracting the other stems, rather than a model output specifically for other instruments.

## Quality Settings

All quality presets automatically benefit from the lossless optimizations above. Songs are separated in overlapping chunks of 8 seconds, and `v1-Large` can refine its estimates in several passes. The
quality setting (`--quality`, or `quality` in Python) sets both the overlap amounts, as well as how many passes are performed:

| Quality | Passes (`v1-Large` only) | Chunks per sample | Time for `v1-Large` | Time for `v1-Small` |
|---|---|---|---|---|
| `medium` | 1 | 2 | 1× | 1× |
| `high` | 3 | 2 | 3× | 1× |
| `highest` | 3 | 4 | 6× | 2× |
| `high-2p` | 2 | 2 | 2× | 1× |
| `highest-2p` | 2 | 4 | 4× | 2× |
| `highest-322` | 3 (`vocals`), 2 (`drums`, `bass`) | 4 | ~4.7× | 2× |

`v1-Small` defaults to `medium`, while the others default to `highest`. `medium`, `high`, and `highest` keep their exact original definitions.

Additional CLI flags (and matching arguments on `StemSeparator.from_pretrained`): `--passes-per-stem` (e.g. `vocals=3,drums=2,bass=2`), `--adaptive-exit-db` (early-exit threshold in dB, e.g. `-25`), `--low-vram` (staged encoder offload and micro-batching), `--fp8` (experimental dynamic FP8 W8A8 via `torchao` on `sm_89+` GPUs; `torchao 0.10.0` measured slower than `bf16` on L4, so leave off unless testing a newer `torchao`), `--no-compile` (skip `torch.compile(mode="default")` on CUDA), and `-q`/`--quiet` (hide the progress bar).

`v1-Large` runs one network per stem, so separating *only* the vocals (or bass, or drums) takes one third of the time (`other` is the residual and requires all three separators). `v1-Small` separates everything jointly, so that doesn't apply for it.

## Weights

Stem Fission downloads the weights it needs from [Hugging Face](https://huggingface.co/facebook/stem-fission)
on first use. PyTorch caches them in `~/.cache/torch/hub/checkpoints` by default. Use `--weights-dir`
(`weights_dir` in Python) to choose another directory. Any missing files are downloaded automatically.

Alternatively, you can download the files ahead of time with the optional `hf` CLI. For example, to use
`v1-Small` with manually downloaded weights, you can run this:

```bash
hf download facebook/stem-fission --include "stem-fission-v1-Small-*.pt" --local-dir weights
stem-fission song.wav --model v1-Small --weights-dir weights
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [code of conduct](CODE_OF_CONDUCT.md).

## License

The code and the weights are released under the [MIT license](LICENSE). The weights of the audio encoders
(`stem-fission-*-encoder-*.pt`) are derived from [PupuM2D](https://github.com/sizigi/PupuM2D) and are also covered by
its [MIT license](LICENSE_PupuM2D).

## Citation

If you use Stem Fission in your research, please cite [the paper](https://arxiv.org/abs/2612.27694):

```bibtex
@misc{dunn2026stemfissionsourceseparation,
      title={Stem Fission: Source Separation Using Pre-learned Embeddings},
      author={Reuben Dunn and Labinot Polisi and Zhentian Qian and Jiahui Cheng and Gene-Ping Yang},
      year={2026},
      eprint={2612.27694},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.27694},
}
```
