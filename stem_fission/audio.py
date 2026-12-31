# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Reading and writing of audio files."""

import struct
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

# Sample formats of WAV files.
PCM = 1
FLOAT = 3
EXTENSIBLE = 0xFFFE


def load_audio(path: str | Path) -> tuple[Tensor, int]:
    """Reads an audio file into a waveform [channels, samples] and its sample rate.

    TorchCodec decodes everything but common WAV files.
    """
    path = Path(path)
    if path.suffix.lower() == ".wav" and (wav := _load_wav(path)) is not None:
        return wav
    from torchcodec.decoders import AudioDecoder  # needs FFmpeg

    samples = AudioDecoder(path).get_all_samples()
    return samples.data, samples.sample_rate


def _load_wav(path: Path) -> tuple[Tensor, int] | None:
    """Reads a WAV file of 16, 24 or 32-bit integers or 32-bit floats, or returns None if it is not one."""
    content = bytearray(path.read_bytes())
    if content[:4] != b"RIFF" or content[8:12] != b"WAVE":
        return None
    chunks = {}
    offset = 12
    while b"data" not in chunks and offset + 8 <= len(content):
        name, size = struct.unpack_from("<4sI", content, offset)
        chunks[name] = content[offset + 8 : offset + 8 + size]
        offset += 8 + size + size % 2

    try:
        sample_format, channels, sample_rate, _, _, bits = struct.unpack_from("<HHIIHH", chunks[b"fmt "])
        if sample_format == EXTENSIBLE:
            (sample_format,) = struct.unpack_from("<H", chunks[b"fmt "], 24)
        data = chunks[b"data"]
    except (KeyError, struct.error):  # missing or truncated chunks
        return None
    if (sample_format, bits) not in ((PCM, 16), (PCM, 24), (PCM, 32), (FLOAT, 32)):
        return None
    width = bits // 8
    frame_size = channels * width
    if not 0 < frame_size <= len(data):
        return None

    frames = len(data) // frame_size
    samples = torch.frombuffer(data, dtype=torch.uint8, count=frames * frame_size).view(frames, channels, width)
    if sample_format == PCM:
        samples = F.pad(samples, (4 - width, 0)).view(torch.int32) / 2**31
    else:
        samples = samples.view(torch.float32)
    return samples.squeeze(-1).T, sample_rate


def save_wav(path: str | Path, waveform: Tensor, sample_rate: int) -> None:
    """Writes ``waveform`` [channels, samples] to a 32-bit float WAV file."""
    channels, samples = waveform.shape
    frame_size = 4 * channels
    data_size = frame_size * samples
    fmt_chunk = struct.pack("<HHIIHHH", FLOAT, channels, sample_rate, frame_size * sample_rate, frame_size, 32, 0)
    fact_chunk = struct.pack("<I", samples)
    body_size = 4 + (8 + len(fmt_chunk)) + (8 + len(fact_chunk)) + (8 + data_size)
    with Path(path).open("wb") as file:
        file.write(b"RIFF" + struct.pack("<I", body_size) + b"WAVE")
        file.write(b"fmt " + struct.pack("<I", len(fmt_chunk)) + fmt_chunk)
        file.write(b"fact" + struct.pack("<I", len(fact_chunk)) + fact_chunk)
        file.write(b"data" + struct.pack("<I", data_size))
        if samples:
            cpu_wave = waveform.detach().to("cpu", torch.float32)
            chunk = max(1, sample_rate)
            buf = bytearray(frame_size * min(chunk, samples))
            mv = memoryview(buf)
            view = torch.frombuffer(buf, dtype=torch.float32)
            for start in range(0, samples, chunk):
                end = min(start + chunk, samples)
                n = (end - start) * channels
                view[:n].copy_(cpu_wave[:, start:end].T.flatten())
                file.write(mv[: 4 * n])
