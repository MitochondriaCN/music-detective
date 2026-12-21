"""Tests for PyAV decoding, 30s chunking, pooling, and MuQ wrapper (no model downloads)."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch
import torch.nn as nn

from src.backbone import (
    HOP_SAMPLES_PER_FRAME,
    SAMPLE_RATE,
    MuQFeatureExtractor,
    PoolingMode,
    decode_audio_bytes,
    decode_audio_path,
    pool_hidden_states,
    slice_audio_chunks,
    trim_silence,
)


def make_wav_bytes(duration_sec: float, freq_hz: float = 440.0, sr: int = 44100) -> bytes:
    """Encode a clean synthetic sine wave into WAV bytes using PyAV."""
    t = np.linspace(0.0, duration_sec, int(round(duration_sec * sr)), endpoint=False)
    samples = (0.5 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="wav") as container:
        stream = container.add_stream("pcm_s16le", rate=sr, layout="stereo")
        stereo = np.stack([samples, samples], axis=0)
        int16 = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
        frame = av.AudioFrame.from_ndarray(int16, format="s16p", layout="stereo")
        frame.sample_rate = sr
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return buf.getvalue()


def make_mp3_bytes(duration_sec: float, freq_hz: float = 440.0, sr: int = 44100) -> bytes:
    """Encode a synthetic sine wave into MP3 bytes using PyAV."""
    t = np.linspace(0.0, duration_sec, int(round(duration_sec * sr)), endpoint=False)
    samples = (0.4 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp3") as container:
        stream = container.add_stream("mp3", rate=sr, layout="mono")
        frame = av.AudioFrame.from_ndarray(samples[np.newaxis, :], format="fltp", layout="mono")
        frame.sample_rate = sr
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return buf.getvalue()


class DummyMuQ(nn.Module):
    """Lightweight deterministic stand-in for MuQ with identical forward signature."""

    def __init__(self, encoder_dim: int = 32, n_layers: int = 12) -> None:
        super().__init__()
        self.config = SimpleNamespace(encoder_dim=encoder_dim)
        self.n_layers = n_layers
        self.proj = nn.Linear(1, encoder_dim)

    def forward(self, x: torch.Tensor, output_hidden_states: bool = True) -> SimpleNamespace:
        batch, n_samples = x.shape
        n_frames = max(1, n_samples // HOP_SAMPLES_PER_FRAME)
        # Summarize each 960-sample frame by energy & spectral proxy (diff energy)
        trimmed = x[:, : n_frames * HOP_SAMPLES_PER_FRAME].reshape(
            batch, n_frames, HOP_SAMPLES_PER_FRAME
        )
        frame_energy = trimmed.abs().mean(dim=-1, keepdim=True)
        frame_diff = (trimmed[:, :, 1:] - trimmed[:, :, :-1]).abs().mean(dim=-1, keepdim=True)
        base = self.proj(frame_energy) + frame_diff.repeat(1, 1, self.config.encoder_dim)
        hidden_states = tuple(base * (1.0 + 0.05 * i) for i in range(self.n_layers + 1))
        return SimpleNamespace(
            last_hidden_state=hidden_states[-1],
            hidden_states=hidden_states if output_hidden_states else None,
        )


def test_decode_wav_and_mp3_bytes_and_path(tmp_path: Path) -> None:
    wav_bytes = make_wav_bytes(2.0, freq_hz=440.0, sr=44100)
    wav = decode_audio_bytes(wav_bytes, target_sr=SAMPLE_RATE)
    assert wav.dtype == np.float32
    assert wav.ndim == 1
    assert abs(len(wav) / SAMPLE_RATE - 2.0) < 0.05

    mp3_bytes = make_mp3_bytes(2.0, freq_hz=880.0, sr=44100)
    mp3_path = tmp_path / "sample.mp3"
    mp3_path.write_bytes(mp3_bytes)
    from_bytes = decode_audio_bytes(mp3_bytes, target_sr=SAMPLE_RATE)
    from_path = decode_audio_path(mp3_path, target_sr=SAMPLE_RATE)
    assert len(from_bytes) == len(from_path)
    assert abs(len(from_path) / SAMPLE_RATE - 2.0) < 0.1

    with pytest.raises(ValueError):
        decode_audio_bytes(b"")
    with pytest.raises(ValueError):
        decode_audio_bytes(b"not an audio file")


def test_trim_silence_and_slice_chunks() -> None:
    sr = SAMPLE_RATE
    silence = np.zeros(sr * 2, dtype=np.float32)
    tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(sr * 4) / sr)).astype(np.float32)
    padded = np.concatenate([silence, tone, silence])
    trimmed = trim_silence(padded, sample_rate=sr)
    assert 3.8 * sr <= len(trimmed) <= 4.3 * sr

    # Short 12s clip -> 1 padded chunk with exact valid_samples recorded
    short_wav = np.ones(sr * 12, dtype=np.float32) * 0.2
    chunks, valid = slice_audio_chunks(short_wav, sample_rate=sr, chunk_sec=30.0, max_chunks=5)
    assert chunks.shape == (1, 30 * sr)
    assert valid.tolist() == [12 * sr]

    # Full 240s song -> capped at max_chunks=5 evenly spaced 30s chunks
    long_wav = np.ones(sr * 240, dtype=np.float32) * 0.2
    chunks, valid = slice_audio_chunks(long_wav, sample_rate=sr, chunk_sec=30.0, max_chunks=5)
    assert chunks.shape == (5, 30 * sr)
    assert valid.tolist() == [30 * sr] * 5

    # Too short (<1s) raises ValueError
    with pytest.raises(ValueError):
        slice_audio_chunks(np.ones(int(sr * 0.4), dtype=np.float32), sample_rate=sr)


def test_pool_hidden_states_masking_and_modes() -> None:
    # Two items: first half valid, trailing half large garbage (should be masked out!)
    seq_len = 20
    dim = 16
    layer = torch.zeros((2, seq_len, dim), dtype=torch.float32)
    layer[0, :10, :] = 1.0
    layer[0, 10:, :] = 999.0  # masked out for item 0
    layer[1, :10, :] = 1.0
    layer[1, 10:, :] = 1.0

    hidden_states = tuple(layer.clone() for _ in range(13))
    valid_samples = [10 * HOP_SAMPLES_PER_FRAME, 20 * HOP_SAMPLES_PER_FRAME]

    mean_emb = pool_hidden_states(
        hidden_states, valid_samples, layer_start=6, layer_end=12, pooling=PoolingMode.MEAN
    )
    assert mean_emb.shape == (2, dim)
    np.testing.assert_allclose(mean_emb[0], mean_emb[1], atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(mean_emb, axis=1), [1.0, 1.0], atol=1e-5)

    ms_emb = pool_hidden_states(
        hidden_states, valid_samples, layer_start=6, layer_end=12, pooling=PoolingMode.MEAN_STD
    )
    assert ms_emb.shape == (2, dim * 2)
    np.testing.assert_allclose(np.linalg.norm(ms_emb, axis=1), [1.0, 1.0], atol=1e-5)


def test_muq_extractor_with_dummy_backbone() -> None:
    extractor = MuQFeatureExtractor(
        device="cpu",
        use_fp16=False,
        chunk_sec=5.0,
        max_chunks=3,
        pooling=PoolingMode.MEAN_STD,
        _model=DummyMuQ(encoder_dim=32),
    )
    wav = decode_audio_bytes(make_wav_bytes(12.0, freq_hz=440.0), target_sr=SAMPLE_RATE)
    embs = extractor.extract_waveform(wav, batch_size=2)
    assert embs.shape == (3, 64)
    np.testing.assert_allclose(np.linalg.norm(embs, axis=1), np.ones(3), atol=1e-5)


def test_real_muq_architecture_instantiation_without_downloading_weights() -> None:
    """Verify muq + transformers compatibility with a tiny random-init config (0 downloads)."""
    from muq import MuQ, MuQConfig
    from transformers import Wav2Vec2ConformerConfig

    w2v2 = Wav2Vec2ConformerConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=128,
        conv_depthwise_kernel_size=7,
        position_embeddings_type="rotary",
    ).to_dict()
    cfg = MuQConfig(
        encoder_dim=64,
        encoder_depth=2,
        conv_dim=16,
        codebook_size=64,
        w2v2_config=w2v2,
        stat={"melspec_2048_mean": 0.0, "melspec_2048_std": 1.0},
    )
    model = MuQ(cfg).eval()
    wav = torch.randn(1, SAMPLE_RATE * 2)
    with torch.inference_mode():
        out = model(wav, output_hidden_states=True)
    assert len(out.hidden_states) == 3  # input + 2 conformer layers
    assert out.last_hidden_state.shape[0] == 1
    assert out.last_hidden_state.shape[2] == 64
