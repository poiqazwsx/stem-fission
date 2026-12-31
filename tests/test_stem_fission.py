# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import io
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import torch
from torch import Tensor, nn

from stem_fission import MODELS, QUALITY, StemSeparator, cli
from stem_fission.audio import load_audio, save_wav
from stem_fission.encoder import AudioEncoder, EncoderConfig
from stem_fission.pipeline import CHUNK_LENGTH, OPT_IN_PRESETS, _default_device, _default_dtype
from stem_fission.rotary import apply_rotary, rotary_embedding
from stem_fission.separator import HOP_LENGTH, SAMPLE_RATE, RMSNorm, Separator, SeparatorConfig

ENCODER = EncoderConfig(dim=128, depth=1, heads=2)
SEPARATOR = {
    "dim": 16,
    "heads": 2,
    "bands": 6,
    "spectral_dim": 8,
    "spectral_heads": 2,
    "feature_layers": 2,
    "strides": (1, 1),
}
VARIANTS = {
    "refinement": SeparatorConfig(stems=1, refinement_passes=2, **SEPARATOR),
    "pyramid": SeparatorConfig(stems=4, conv_kernel=3, value_gain=True, **{**SEPARATOR, "strides": (1, 2, 4, 2, 1)}),
    "band bias": SeparatorConfig(stems=1, value_gain=True, band_bias=True, **SEPARATOR),
}


def random_model(module: type[nn.Module], config: EncoderConfig | SeparatorConfig) -> nn.Module:
    torch.manual_seed(0)
    model = module(config).requires_grad_(False)
    for parameter in model.parameters():
        parameter.normal_(std=0.1)
    return model


class NoFeatures(nn.Module):
    """Stands in for an encoder."""

    def __init__(self) -> None:
        super().__init__()
        self.parameter = nn.Parameter(torch.zeros(1))  # StemSeparator runs on its device

    def forward(self, audio: Tensor) -> None:
        return None


class Identity(nn.Module):
    """Stands in for a separator and returns the mixture as its only stem."""

    def forward(self, mixture: Tensor, features: None, passes: int) -> Tensor:
        return mixture.unsqueeze(1)


class Counter(nn.Module):
    """Stands in for a separator and fills every chunk with its number."""

    def __init__(self) -> None:
        super().__init__()
        self.chunks = 0

    def forward(self, mixture: Tensor, features: None, passes: int) -> Tensor:
        self.chunks += 1
        return torch.full_like(mixture, self.chunks).unsqueeze(1)


class SeparatorTest(unittest.TestCase):
    def test_variants_separate_chunks_with_missing_features(self) -> None:
        mixture = 0.1 * torch.randn(2, 2, SAMPLE_RATE)
        for name, config in VARIANTS.items():
            separator = random_model(Separator, config)
            for frames in (SAMPLE_RATE // HOP_LENGTH, 7):
                with self.subTest(name, frames=frames):
                    stems = separator(mixture, torch.randn(2, frames, 2, 1024), passes=3)
                    self.assertEqual(stems.shape, (2, config.stems, 2, SAMPLE_RATE))
                    self.assertTrue(stems.isfinite().all())

    def test_chunks_in_a_batch_are_independent(self) -> None:
        mixture, features = 0.1 * torch.randn(2, 2, SAMPLE_RATE), torch.randn(2, 100, 2, 1024)
        for name, config in VARIANTS.items():
            with self.subTest(name):
                separator = random_model(Separator, config)
                expected = torch.cat([separator(m[None], f[None]) for m, f in zip(mixture, features)])
                torch.testing.assert_close(separator(mixture, features), expected, rtol=0, atol=1e-5)

    def test_pass_embedding_reaches_frames_without_features(self) -> None:
        separator = random_model(Separator, VARIANTS["refinement"])
        tokens = []
        separator.layers[0].register_forward_pre_hook(lambda layer, inputs: tokens.append(inputs[0]))
        mixture, features = 0.1 * torch.randn(1, 2, SAMPLE_RATE), torch.randn(1, 7, 2, 1024)
        embedding = separator.pass_embedding[0].clone()
        separator(mixture, features)
        separator.pass_embedding.zero_()
        separator(mixture, features)
        torch.testing.assert_close(tokens[0] - tokens[1], embedding.expand_as(tokens[0]), rtol=0, atol=1e-5)


class EncoderTest(unittest.TestCase):
    def test_features_cover_every_frame_of_the_audio(self) -> None:
        encoder = random_model(AudioEncoder, ENCODER)
        for samples in (1, HOP_LENGTH, HOP_LENGTH + 1, SAMPLE_RATE):
            with self.subTest(samples=samples):
                features = encoder(torch.randn(1, 2, samples))
                self.assertEqual(features.shape, (1, -(-samples // HOP_LENGTH), 2, 1024))

    def test_loudest_channel(self) -> None:
        encoder = random_model(AudioEncoder, EncoderConfig(dim=128, depth=1, heads=2, loudest_channel=True))
        loud, quiet = torch.randn(1, 1, SAMPLE_RATE), 0.1 * torch.randn(1, 1, SAMPLE_RATE)
        expected = encoder(loud.expand(-1, 2, -1))
        torch.testing.assert_close(encoder(torch.cat((quiet, loud), dim=1)), expected)
        torch.testing.assert_close(encoder(torch.cat((loud, quiet), dim=1)), expected)


class StemSeparatorTest(unittest.TestCase):
    def test_overlapping_chunks_add_up_to_the_song(self) -> None:
        for extend_edges in (True, False):
            separator = StemSeparator(NoFeatures(), {("a",): Identity()}, ["a"], extend_edges=extend_edges)
            for overlap in (1, 2, 4):
                separator.overlap = overlap
                for samples in (1, CHUNK_LENGTH // 2 + 1, CHUNK_LENGTH, 2 * CHUNK_LENGTH + 100):
                    with self.subTest(extend_edges=extend_edges, overlap=overlap, samples=samples):
                        song = torch.randn(2, samples)
                        torch.testing.assert_close(separator.separate(song, SAMPLE_RATE)["a"], song)

    def test_crossfades_are_continuous(self) -> None:
        lengths = (CHUNK_LENGTH // 2 + 1, CHUNK_LENGTH // 2 + 10000, CHUNK_LENGTH + 1, 2 * CHUNK_LENGTH + 100)
        for extend_edges in (True, False):
            for overlap in (2, 4):
                for samples in lengths:
                    with self.subTest(extend_edges=extend_edges, overlap=overlap, samples=samples):
                        separator = StemSeparator(
                            NoFeatures(), {("a",): Counter()}, ["a"], extend_edges=extend_edges, overlap=overlap
                        )
                        stem = separator.separate(torch.randn(2, samples), SAMPLE_RATE)["a"]
                        self.assertLess(stem.diff().abs().max(), 1e-3)

    def test_stems_have_the_length_of_the_song(self) -> None:
        separator = StemSeparator(NoFeatures(), {("a",): Identity()}, ["a", "rest"], residual="rest")
        for sample_rate, samples in ((48000, 11_520_031), (96000, 23_040_001)):
            with self.subTest(sample_rate=sample_rate, samples=samples):
                stems = separator.separate(torch.zeros(1, samples), sample_rate)
                self.assertEqual([stem.shape for stem in stems.values()], [(2, samples)] * 2)

    def test_residual_completes_the_song(self) -> None:
        separators = {(stem,): random_model(Separator, VARIANTS["refinement"]) for stem in ("a", "b")}
        separator = StemSeparator(random_model(AudioEncoder, ENCODER), separators, ["b", "rest", "a"], residual="rest")
        song = 0.1 * torch.randn(1, 24000)
        stems = separator.separate(song, 48000)
        self.assertEqual(list(stems), ["b", "rest", "a"])
        torch.testing.assert_close(sum(stems.values()), song.expand(2, -1))

    def test_rejects_invalid_input(self) -> None:
        separator = StemSeparator(NoFeatures(), {("a",): Identity()}, ["a"])
        for shape in ((SAMPLE_RATE,), (3, SAMPLE_RATE), (2, 0)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                separator.separate(torch.zeros(shape), SAMPLE_RATE)
        with self.assertRaisesRegex(ValueError, "not guitar"):
            StemSeparator.from_pretrained("v1-Small", stems=["vocals", "guitar"])
        with self.assertRaisesRegex(ValueError, "at least one stem"):
            StemSeparator.from_pretrained("v1-Small", stems=[])


class ModelsTest(unittest.TestCase):
    def test_download_access_error_explains_local_weights(self) -> None:
        error = HTTPError("https://huggingface.co", 401, "Unauthorized", None, None)
        with patch("torch.hub.load_state_dict_from_url", side_effect=error), self.assertRaises(HTTPError) as raised:
            StemSeparator.from_pretrained("v1-Small", device="cpu")
        self.assertIn("--weights-dir", raised.exception.__notes__[0])

    def test_released_models(self) -> None:
        parameters = {"v1-Large": 1_034_064_688, "v1-Small": 443_548_752, "dereverb-v1-Large": 908_617_092}
        for name, model in MODELS.items():
            with self.subTest(name), torch.device("meta"):
                networks = [AudioEncoder(model.encoder)]
                networks += [Separator(model.separator) for _ in model.separator_weights]
                self.assertEqual(sum(p.numel() for n in networks for p in n.parameters()), parameters[name])

    def test_stems(self) -> None:
        self.assertEqual(MODELS["v1-Small"].stems, MODELS["v1-Large"].stems)
        for name, model in MODELS.items():
            with self.subTest(name):
                separated = [stem for stems in model.separator_weights for stem in stems]
                residual = [] if model.residual is None else [model.residual]
                self.assertCountEqual(model.stems, separated + residual)

    def test_default_quality_depends_on_the_model(self) -> None:
        defaults = {"v1-Large": "highest", "v1-Small": "medium", "dereverb-v1-Large": "highest"}
        for name, default in defaults.items():
            for quality in (None, *QUALITY):
                with self.subTest(name, quality=quality), patch("stem_fission.pipeline.load_pretrained"):
                    separator = StemSeparator.from_pretrained(name, quality=quality)
                    self.assertEqual((separator.passes, separator.overlap), QUALITY[quality or default])


class AudioTest(unittest.TestCase):
    def test_wav_files_keep_samples_beyond_full_scale(self) -> None:
        waveform = 2 * torch.randn(2, 1000)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stem.wav"
            save_wav(path, waveform, 48000)
            loaded, sample_rate = load_audio(path)
        self.assertEqual(sample_rate, 48000)
        torch.testing.assert_close(loaded, waveform, rtol=0, atol=0)

    def test_reads_integer_wav_files(self) -> None:
        samples = torch.tensor([[-(2**15), -1, 0, 1, 2**15 - 1], [5, 4, 3, 2, 1]])
        for width in (2, 3, 4):
            with self.subTest(bits=8 * width), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "song.wav"
                with wave.open(str(path), "wb") as file:
                    file.setparams((2, width, 44100, 0, "NONE", None))
                    for sample in samples.T.flatten().tolist():
                        file.writeframesraw(sample.to_bytes(2, "little", signed=True).rjust(width, b"\0"))
                loaded, sample_rate = load_audio(path)
                self.assertEqual(sample_rate, 44100)
                torch.testing.assert_close(loaded, samples / 2**15, rtol=0, atol=0)

    def test_leaves_unusual_wav_files_to_torchcodec(self) -> None:
        def chunk(name: bytes, content: bytes) -> bytes:
            return name + struct.pack("<I", len(content)) + content

        header = struct.pack("<HHIIHH", 1, 2, 44100, 176400, 4, 16)
        header_chunk, data_chunk = chunk(b"fmt ", header), chunk(b"data", bytes(8))
        files = {
            "not a WAV file": b"AVI " + header_chunk + data_chunk,
            "no header": b"WAVE" + data_chunk,
            "short header": b"WAVE" + chunk(b"fmt ", header[:10]) + data_chunk,
            "short extensible header": b"WAVE" + chunk(b"fmt ", b"\xfe\xff" + header[2:]) + data_chunk,
            "no channels": b"WAVE" + chunk(b"fmt ", header[:2] + b"\0\0" + header[4:]) + data_chunk,
            "no data": b"WAVE" + header_chunk,
            "no samples": b"WAVE" + header_chunk + chunk(b"data", b""),
        }
        for name, content in files.items():
            with (
                self.subTest(name),
                tempfile.TemporaryDirectory() as directory,
                patch("torchcodec.decoders.AudioDecoder") as decoder,
            ):
                path = Path(directory) / "song.wav"
                path.write_bytes(chunk(b"RIFF", content))
                load_audio(path)
                decoder.assert_called_once_with(path)

    def test_saves_an_empty_waveform(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stem.wav"
            save_wav(path, torch.zeros(2, 0), 44100)
            self.assertTrue(path.read_bytes().endswith(b"data" + bytes(4)))

    def test_save_wav_streams_without_numpy(self) -> None:
        waveform = torch.randn(2, 48000 + 123)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(torch.Tensor, "numpy", side_effect=RuntimeError("Numpy is not available")),
        ):
            path = Path(directory) / "stem.wav"
            save_wav(path, waveform, 48000)
            loaded, sample_rate = load_audio(path)
        self.assertEqual(sample_rate, 48000)
        torch.testing.assert_close(loaded, waveform, rtol=0, atol=0)


class CommandLineTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.song = torch.randn(2, 1000)

    def run_cli(self, *arguments: str | Path) -> None:
        separator = StemSeparator(NoFeatures(), {("vocals",): Identity()}, ["vocals"])
        self.stderr = io.StringIO()
        with (
            patch.object(StemSeparator, "from_pretrained", return_value=separator) as self.from_pretrained,
            patch("sys.argv", ["stem-fission", *map(str, arguments)]),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(self.stderr),
        ):
            cli.main()

    def test_writes_stems_of_every_song(self) -> None:
        songs = [self.directory / name for name in ("a.wav", "b.wav")]
        for song in songs:
            save_wav(song, self.song, 44100)
        self.run_cli(*songs, "--output-dir", self.directory / "separated")
        for name in ("a", "b"):
            stem, sample_rate = load_audio(self.directory / "separated" / name / "vocals.wav")
            self.assertEqual(sample_rate, 44100)
            torch.testing.assert_close(stem, self.song)

    def test_defaults_to_the_large_model_at_its_own_quality(self) -> None:
        song = self.directory / "song.wav"
        save_wav(song, self.song, 44100)
        self.run_cli(song, "--output-dir", self.directory / "out")
        self.assertEqual(self.from_pretrained.call_args.args, ("v1-Large",))
        self.assertIsNone(self.from_pretrained.call_args.kwargs["quality"])

    def test_never_overwrites_a_song(self) -> None:
        song = self.directory / "song.wav"
        save_wav(song, self.song, 44100)
        for name, songs in {"vocals": [], "song": [song]}.items():
            with self.subTest(name):
                overwritten = self.directory / name / "vocals.wav"
                overwritten.parent.mkdir()
                save_wav(overwritten, self.song, 44100)
                with self.assertRaises(SystemExit):
                    self.run_cli(*songs, overwritten, "--output-dir", self.directory)
                torch.testing.assert_close(load_audio(overwritten)[0], self.song, rtol=0, atol=0)

    def test_checks_songs_before_loading_the_model(self) -> None:
        with self.assertRaises(SystemExit):
            self.run_cli(self.directory / "missing.wav")
        self.from_pretrained.assert_not_called()

    def test_rejects_dot_and_parent_directory_stems(self) -> None:
        for name in ("..wav", "...wav"):
            with self.subTest(name):
                song = self.directory / name
                save_wav(song, self.song, 44100)
                with self.assertRaises(SystemExit):
                    self.run_cli(song, "--output-dir", self.directory / "out")
                self.from_pretrained.assert_not_called()

    def test_rejects_output_hard_linked_to_another_song(self) -> None:
        first, second = self.directory / "first.wav", self.directory / "second.wav"
        save_wav(first, self.song, 44100)
        save_wav(second, -self.song, 44100)
        output = self.directory / "first" / "vocals.wav"
        output.parent.mkdir()
        output.hardlink_to(second)
        with self.assertRaises(SystemExit):
            self.run_cli(first, second, "--output-dir", self.directory)
        self.from_pretrained.assert_not_called()
        torch.testing.assert_close(load_audio(second)[0], -self.song, rtol=0, atol=0)

    def test_notes_cpu_fallback_only_when_device_is_omitted(self) -> None:
        song = self.directory / "song.wav"
        save_wav(song, self.song, 44100)
        self.run_cli(song, "--output-dir", self.directory / "out")
        self.assertIn("--device", self.stderr.getvalue())
        self.run_cli(song, "--device", "cpu", "--quiet", "--output-dir", self.directory / "out")
        self.assertEqual(self.stderr.getvalue(), "")
        self.run_cli(song, "--device", "cpu", "--output-dir", self.directory / "out")
        self.assertIn("song.wav", self.stderr.getvalue())


class Float16SafetyTest(unittest.TestCase):
    def test_rmsnorm_fp16_matches_fp32_on_extreme_inputs(self) -> None:
        ref = nn.RMSNorm(16, eps=1e-24).requires_grad_(False)
        norm = RMSNorm(16, eps=1e-24).requires_grad_(False)
        norm.load_state_dict(ref.state_dict())
        norm_fp16 = norm.to(torch.float16)
        self.assertIsInstance(norm_fp16, nn.RMSNorm)
        for name, value in (
            ("zeros", torch.zeros(2, 16)),
            ("subnormal", torch.full((2, 16), 1e-7)),
            ("normal", torch.randn(2, 16)),
            ("above_sqrt_max", torch.full((2, 16), 300.0)),
            ("large", torch.full((2, 16), 30000.0)),
        ):
            with self.subTest(name):
                y = norm_fp16(value.to(torch.float16))
                expected = ref(value.to(torch.float16).float()).to(torch.float16)
                self.assertTrue(y.isfinite().all())
                self.assertEqual(y.dtype, torch.float16)
                torch.testing.assert_close(y, expected, rtol=1e-3, atol=1e-3)

    def test_models_stay_finite_in_fp16_including_silence_and_extreme_level(self) -> None:
        t = torch.arange(SAMPLE_RATE, dtype=torch.float32) / SAMPLE_RATE
        inputs = {
            "silence": torch.zeros(1, 2, SAMPLE_RATE),
            "tiny": torch.full((1, 2, SAMPLE_RATE), 1e-7),
            "normal": 0.1 * torch.randn(1, 2, SAMPLE_RATE),
            "extreme_sine": (400.0 * torch.sin(2 * torch.pi * 1000 * t)).expand(1, 2, -1),
        }
        encoder = random_model(AudioEncoder, ENCODER).to(torch.float16)
        for variant, config in VARIANTS.items():
            separator = random_model(Separator, config).to(torch.float16)
            for name, audio in inputs.items():
                with self.subTest(variant=variant, input=name):
                    features = encoder(audio)
                    stems = separator(audio, features, passes=2)
                    self.assertTrue(features.isfinite().all())
                    self.assertTrue(stems.isfinite().all())
                    self.assertEqual(stems.dtype, torch.float32)

    def test_default_dtype_selects_fp16_on_pre_ampere_cuda(self) -> None:
        self.assertEqual(_default_dtype(torch.device("cpu")), torch.float32)
        with patch("torch.cuda.get_device_capability", return_value=(7, 5)):
            self.assertEqual(_default_dtype(torch.device("cuda")), torch.float16)
        with patch("torch.cuda.get_device_capability", return_value=(8, 0)):
            self.assertEqual(_default_dtype(torch.device("cuda")), torch.bfloat16)


class TpuSupportTest(unittest.TestCase):
    def test_real_rotary_matches_complex_reference(self) -> None:
        torch.manual_seed(0)
        angles = torch.randn(32, 16)
        x = torch.randn(2, 4, 32, 32)
        ref = torch.view_as_real(
            torch.view_as_complex(x.float().unflatten(-1, (-1, 2))) * torch.polar(torch.ones_like(angles), angles)
        ).flatten(-2)
        torch.testing.assert_close(apply_rotary(x, rotary_embedding(angles)), ref, rtol=1e-6, atol=1e-6)
        x_bf16 = x.to(torch.bfloat16)
        y_bf16 = apply_rotary(x_bf16, rotary_embedding(angles))
        self.assertEqual(y_bf16.dtype, torch.bfloat16)
        self.assertTrue(y_bf16.isfinite().all())

    def test_default_dtype_selects_bf16_for_tpu_and_xla(self) -> None:
        class FakeDevice:
            def __init__(self, device_type: str) -> None:
                self.type = device_type

        self.assertEqual(_default_dtype(FakeDevice("xla")), torch.bfloat16)
        self.assertEqual(_default_dtype(FakeDevice("tpu")), torch.bfloat16)

    def test_default_device_prefers_cuda_then_tpu_then_cpu(self) -> None:
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(_default_device(), torch.device("cuda"))
        fake_xr = type("FakeXR", (), {"device_type": staticmethod(lambda: "TPU")})
        fake_xla = type("FakeXLA", (), {"device": staticmethod(lambda: "xla:0"), "runtime": fake_xr, "__path__": []})
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch.dict("sys.modules", {"torch_xla": fake_xla, "torch_xla.runtime": fake_xr}),
        ):
            self.assertEqual(_default_device(), "xla:0")
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch.dict("sys.modules", {"torch_xla": None, "torch_xla.runtime": None}),
        ):
            self.assertEqual(_default_device(), torch.device("cpu"))

    def test_models_stay_finite_in_bfloat16(self) -> None:
        audio = 0.1 * torch.randn(1, 2, SAMPLE_RATE)
        encoder = random_model(AudioEncoder, ENCODER).to(torch.bfloat16)
        for variant, config in VARIANTS.items():
            separator = random_model(Separator, config).to(torch.bfloat16)
            with self.subTest(variant=variant):
                features = encoder(audio)
                stems = separator(audio, features, passes=2)
                self.assertTrue(features.isfinite().all())
                self.assertTrue(stems.isfinite().all())
                self.assertEqual(stems.dtype, torch.float32)


class PerformanceAndPresetsTest(unittest.TestCase):
    def test_existing_quality_definitions_unchanged_and_opt_in_presets_work(self) -> None:
        self.assertEqual(QUALITY, {"medium": (1, 2), "high": (3, 2), "highest": (3, 4)})
        self.assertEqual(set(OPT_IN_PRESETS), {"high-2p", "highest-2p", "highest-322"})
        for preset, (passes, overlap, pps) in OPT_IN_PRESETS.items():
            with self.subTest(preset=preset), patch("stem_fission.pipeline.load_pretrained"):
                sep = StemSeparator.from_pretrained("v1-Large", quality=preset, device="cpu")
                self.assertEqual((sep.passes, sep.overlap, sep.passes_per_stem), (passes, overlap, pps))

    def test_passes_per_stem_and_adaptive_exit_run_cleanly(self) -> None:
        encoder = random_model(AudioEncoder, ENCODER)
        separators = {
            ("vocals",): random_model(Separator, VARIANTS["refinement"]),
            ("drums",): random_model(Separator, VARIANTS["refinement"]),
        }
        sep = StemSeparator(
            encoder,
            separators,
            ["vocals", "drums", "other"],
            residual="other",
            passes=3,
            overlap=2,
            passes_per_stem={"vocals": 3, "drums": 2},
            adaptive_exit_db=-10.0,
        )
        song = 0.1 * torch.randn(2, 24000)
        stems = sep.separate(song, 48000)
        self.assertEqual(list(stems), ["vocals", "drums", "other"])
        for val in stems.values():
            self.assertEqual(val.shape, song.shape)
            self.assertTrue(val.isfinite().all())
        torch.testing.assert_close(sum(stems.values()), song)

    def test_micro_batch_matches_standard_separator(self) -> None:
        mixture = 0.1 * torch.randn(1, 2, SAMPLE_RATE)
        features = torch.randn(1, SAMPLE_RATE // HOP_LENGTH, 2, 1024)
        for name, config in VARIANTS.items():
            with self.subTest(name):
                sep = random_model(Separator, config)
                ref = sep(mixture, features, passes=2)
                batched = sep(mixture, features, passes=2, micro_batch=True)
                torch.testing.assert_close(batched, ref, rtol=1e-4, atol=1e-4)

    def test_cli_parses_passes_per_stem_and_opt_in_presets(self) -> None:
        parsed = cli._parse_passes_per_stem("vocals=3, drums=2, bass=2")
        self.assertEqual(parsed, {"vocals": 3, "drums": 2, "bass": 2})
        self.assertIsNone(cli._parse_passes_per_stem(None))

    def test_cli_rejects_unknown_or_residual_passes_per_stem(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            song = Path(directory) / "song.wav"
            save_wav(song, torch.randn(2, 1000), 44100)
            for bad in ("guitar=2", "other=2"):
                with (
                    self.subTest(bad=bad),
                    patch("sys.argv", ["stem-fission", str(song), "--passes-per-stem", bad, "--output-dir", directory]),
                    contextlib.redirect_stderr(io.StringIO()),
                    patch.object(StemSeparator, "from_pretrained") as fp,
                    self.assertRaises(SystemExit),
                ):
                    cli.main()
                fp.assert_not_called()

    def test_progress_callback_reports_completion(self) -> None:
        separator = StemSeparator(NoFeatures(), {("a",): Identity()}, ["a"], overlap=2)
        events: list[tuple[int, int]] = []
        song = torch.randn(2, 2 * CHUNK_LENGTH + 100)
        separator.separate(song, SAMPLE_RATE, progress=lambda done, total: events.append((done, total)))
        self.assertGreater(len(events), 2)
        self.assertEqual(events[0][0], 0)
        self.assertEqual(events[-1][0], events[-1][1])
        self.assertEqual([d for d, _ in events], list(range(events[-1][1] + 1)))

    def test_compile_model_skips_when_disabled_or_low_vram(self) -> None:
        fake_sep = random_model(Separator, VARIANTS["refinement"])
        fake_enc = random_model(AudioEncoder, ENCODER)
        with (
            patch("stem_fission.pipeline.load_pretrained", side_effect=[fake_enc, fake_sep, fake_sep, fake_sep]),
            patch("torch.compile") as mock_compile,
        ):
            StemSeparator.from_pretrained("v1-Large", device="cuda", dtype=torch.float16, compile_model=False)
            mock_compile.assert_not_called()
        with (
            patch("stem_fission.pipeline.load_pretrained", side_effect=[fake_enc, fake_sep, fake_sep, fake_sep]),
            patch("torch.compile") as mock_compile,
        ):
            StemSeparator.from_pretrained("v1-Large", device="cuda", dtype=torch.float16, low_vram=True)
            mock_compile.assert_not_called()

    def test_shared_compile_compiles_once_for_identical_separators(self) -> None:
        fake_enc = random_model(AudioEncoder, ENCODER)
        sep_a = random_model(Separator, VARIANTS["refinement"])
        sep_b = random_model(Separator, VARIANTS["refinement"])
        sep_c = random_model(Separator, VARIANTS["refinement"])
        for param in sep_b.parameters():
            param.mul_(1.1)
        for param in sep_c.parameters():
            param.mul_(0.9)
        with (
            patch("stem_fission.pipeline.load_pretrained", side_effect=[fake_enc, sep_a, sep_b, sep_c]),
            patch("torch.compile", side_effect=lambda fn, **_kwargs: fn) as mock_compile,
        ):
            model = StemSeparator.from_pretrained("v1-Large", device="cuda", dtype=torch.float16, compile_model=True)
            self.assertEqual(mock_compile.call_count, 1)
        mixture = 0.1 * torch.randn(1, 2, SAMPLE_RATE)
        features = fake_enc(mixture)
        for sep in model.separators.values():
            compiled_fn = sep._compiled_transform
            delattr(sep, "_compiled_transform")
            expected = sep(mixture, features, passes=1)
            sep._compiled_transform = compiled_fn
            got = sep(mixture, features, passes=1)
            torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)

    def test_fp8_rejects_cpu_and_pre_ada_cuda(self) -> None:
        with patch("stem_fission.pipeline.load_pretrained"), self.assertRaisesRegex(RuntimeError, "CUDA"):
            StemSeparator.from_pretrained("v1-Small", device="cpu", fp8=True)
        with (
            patch("stem_fission.pipeline.load_pretrained"),
            patch("torch.cuda.get_device_capability", return_value=(7, 5)),
            self.assertRaisesRegex(RuntimeError, "8.9"),
        ):
            StemSeparator.from_pretrained("v1-Small", device="cuda", dtype=torch.float16, fp8=True)


if __name__ == "__main__":
    unittest.main()
