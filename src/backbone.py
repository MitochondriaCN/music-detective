"""Shared MuQ audio feature extraction backbone, PyAV decoding, and 30s chunking."""

from __future__ import annotations

import io
import logging
from contextlib import nullcontext
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import av
import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_MODEL_NAME: Final[str] = "OpenMuQ/MuQ-large-msd-iter"
SAMPLE_RATE: Final[int] = 24_000
# MuQ uses hop_length=240 and 4x conv subsampling -> 960 samples per frame (25 Hz).
HOP_SAMPLES_PER_FRAME: Final[int] = 960
DEFAULT_CHUNK_SEC: Final[float] = 30.0
DEFAULT_MAX_CHUNKS: Final[int] = 5
MIN_AUDIO_SEC: Final[float] = 1.0
DEFAULT_LAYER_START: Final[int] = 6
DEFAULT_LAYER_END: Final[int] = 12


class PoolingMode(StrEnum):
    """How frame-level MuQ hidden states are pooled into a track/chunk vector.

    ``mean_std`` concatenates L2-normalized masked mean and std across time
    (2048-dim), capturing both arrangement/harmonic color and rhythmic/dynamic
    contrast. ``mean`` uses only masked temporal mean (1024-dim).
    """

    MEAN_STD = "mean_std"
    MEAN = "mean"


DEFAULT_POOLING: Final[PoolingMode] = PoolingMode.MEAN_STD

logger = logging.getLogger(__name__)


def setup_logging(level: str = "INFO") -> None:
    """Configure consistent backend logging format."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def _decode_container(container: av.container.InputContainer, target_sr: int) -> np.ndarray:
    """Decode the first audio stream of a PyAV container to mono float32 at target_sr."""
    if not container.streams.audio:
        raise ValueError("Container does not contain an audio stream.")
    stream = container.streams.audio[0]
    resampler = av.audio.resampler.AudioResampler(
        format="fltp",
        layout="mono",
        rate=target_sr,
    )
    chunks: list[np.ndarray] = []
    for frame in container.decode(stream):
        for resampled in resampler.resample(frame):
            arr = resampled.to_ndarray()
            chunks.append(arr.reshape(-1).astype(np.float32, copy=False))
    # Flush resampler internal delay buffer
    for resampled in resampler.resample(None):
        arr = resampled.to_ndarray()
        chunks.append(arr.reshape(-1).astype(np.float32, copy=False))

    if not chunks:
        raise ValueError("Decoded audio stream produced zero samples.")
    waveform = np.concatenate(chunks, axis=0)
    if not np.isfinite(waveform).all():
        waveform = np.nan_to_num(waveform, nan=0.0, posinf=1.0, neginf=-1.0)
    np.clip(waveform, -1.0, 1.0, out=waveform)
    return waveform


def decode_audio_path(path: Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode an audio file on disk to a 1D float32 mono waveform at target_sr."""
    try:
        with av.open(str(path), mode="r") as container:
            return _decode_container(container, target_sr=target_sr)
    except Exception as exc:
        raise ValueError(f"Failed to decode audio file '{path}': {exc}") from exc


def decode_audio_bytes(data: bytes, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode raw audio bytes (mp3/m4a/wav/flac/ogg/opus) to 1D float32 mono waveform."""
    if not data:
        raise ValueError("Empty audio payload.")
    try:
        with av.open(io.BytesIO(data), mode="r") as container:
            return _decode_container(container, target_sr=target_sr)
    except Exception as exc:
        raise ValueError(f"Failed to decode audio bytes: {exc}") from exc


def trim_silence(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    top_db: float = 50.0,
    frame_sec: float = 0.05,
) -> np.ndarray:
    """Trim leading and trailing near-silence without altering the active region."""
    if waveform.size == 0:
        return waveform
    peak = float(np.max(np.abs(waveform)))
    if peak <= 1e-7:
        return waveform

    frame_len = max(1, int(round(sample_rate * frame_sec)))
    n_frames = len(waveform) // frame_len
    if n_frames < 2:
        return waveform

    trimmed_view = waveform[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(trimmed_view * trimmed_view, axis=1) + 1e-12)
    threshold = peak * (10.0 ** (-top_db / 20.0))
    active = np.flatnonzero(rms >= threshold)
    if active.size == 0:
        return waveform

    start = int(active[0]) * frame_len
    end = min(len(waveform), (int(active[-1]) + 1) * frame_len)
    if end - start < int(sample_rate * MIN_AUDIO_SEC):
        return waveform
    return waveform[start:end]


def slice_audio_chunks(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    chunk_sec: float = DEFAULT_CHUNK_SEC,
    max_chunks: int = DEFAULT_MAX_CHUNKS,
    *,
    trim: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice a mono waveform into fixed-length chunks with valid-sample counts.

    - 30s previews yield 1 chunk (zero-padded only if shorter than chunk_sec,
      with valid_samples recorded so temporal pooling ignores padding).
    - Full-length songs skip brief intro/outro margins (when >= 2.5 * chunk_sec)
      and sample up to ``max_chunks`` evenly spaced ``chunk_sec`` windows so
      full songs match the 30s preview inference distribution and stay OOM-free.

    Returns:
        chunks: float32 array of shape [N, chunk_samples]
        valid_samples: int64 array of shape [N]
    """
    wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if trim:
        wav = trim_silence(wav, sample_rate=sample_rate)

    min_samples = int(round(MIN_AUDIO_SEC * sample_rate))
    if len(wav) < min_samples:
        dur = len(wav) / sample_rate
        raise ValueError(f"Audio too short after trimming ({dur:.2f}s < {MIN_AUDIO_SEC:.1f}s).")

    chunk_samples = max(min_samples, int(round(chunk_sec * sample_rate)))
    if len(wav) <= chunk_samples:
        buf = np.zeros(chunk_samples, dtype=np.float32)
        buf[: len(wav)] = wav
        return buf[np.newaxis, :], np.asarray([len(wav)], dtype=np.int64)

    # For full-length songs, trim a gentle intro/outro margin to focus on the musical body.
    if len(wav) >= int(round(2.5 * chunk_samples)):
        margin = min(int(round(15.0 * sample_rate)), int(round(0.10 * len(wav))))
        body = wav[margin : len(wav) - margin]
        if len(body) >= chunk_samples:
            wav = body

    n_chunks = min(max_chunks, max(1, int(np.ceil(len(wav) / chunk_samples))))
    max_start = len(wav) - chunk_samples
    if n_chunks == 1 or max_start <= 0:
        starts = [max(0, max_start // 2)]
    else:
        starts = [int(round(pos)) for pos in np.linspace(0, max_start, num=n_chunks)]

    chunks = np.stack([wav[s : s + chunk_samples] for s in starts], axis=0)
    valid = np.full(len(starts), chunk_samples, dtype=np.int64)
    return chunks, valid


def pool_hidden_states(
    hidden_states: tuple[torch.Tensor, ...] | list[torch.Tensor],
    valid_samples: np.ndarray | list[int] | None = None,
    *,
    layer_start: int = DEFAULT_LAYER_START,
    layer_end: int = DEFAULT_LAYER_END,
    pooling: PoolingMode = DEFAULT_POOLING,
) -> np.ndarray:
    """Aggregate selected MuQ transformer layers and pool over valid time frames.

    Args:
        hidden_states: tuple of tensors [B, T, D] (index 0 = input embed, 1..L = layers).
        valid_samples: valid raw sample counts per item in the batch (at 24 kHz).
        layer_start: 1-indexed inclusive start transformer layer.
        layer_end: 1-indexed inclusive end transformer layer.
        pooling: ``mean_std`` (2*D) or ``mean`` (D).
    """
    n_layers = len(hidden_states) - 1
    if n_layers < 1:
        raise ValueError(f"Expected at least 2 hidden state tensors, got {len(hidden_states)}.")
    lo = max(1, min(layer_start, n_layers))
    hi = max(lo, min(layer_end, n_layers))

    # Stack selected layers in FP32 for numerically stable statistics
    selected = torch.stack([h.float() for h in hidden_states[lo : hi + 1]], dim=0).mean(dim=0)
    batch_size, seq_len, _ = selected.shape

    if valid_samples is None:
        mask = torch.ones((batch_size, seq_len), dtype=torch.float32, device=selected.device)
    else:
        counts = [
            max(1, min(seq_len, int(round(int(v) / HOP_SAMPLES_PER_FRAME)))) for v in valid_samples
        ]
        positions = torch.arange(seq_len, device=selected.device).unsqueeze(0)
        lengths = torch.tensor(counts, device=selected.device).unsqueeze(1)
        mask = (positions < lengths).float()

    denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    weights = mask.unsqueeze(-1)
    mean = (selected * weights).sum(dim=1) / denom

    if pooling is PoolingMode.MEAN:
        pooled = F.normalize(mean, p=2, dim=-1)
    else:
        diff = (selected - mean.unsqueeze(1)) * weights
        var = (diff * diff).sum(dim=1) / denom
        std = torch.sqrt(var + 1e-6)
        mean_norm = F.normalize(mean, p=2, dim=-1)
        std_norm = F.normalize(std, p=2, dim=-1)
        pooled = F.normalize(torch.cat([mean_norm, std_norm], dim=-1), p=2, dim=-1)

    return pooled.cpu().numpy().astype(np.float32, copy=False)


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve execution device, preferring CUDA, then Apple MPS, else CPU."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        logger.warning("No GPU accelerator detected; falling back to CPU (FP32).")
        return torch.device("cpu")

    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device was explicitly requested, but CUDA is not available.")
    if device.type == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS device was explicitly requested, but MPS is not available.")
    return device


class MuQFeatureExtractor:
    """Frozen MuQ audio feature extractor with CUDA FP16 autocast and multi-layer pooling."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = "auto",
        use_fp16: bool = True,
        chunk_sec: float = DEFAULT_CHUNK_SEC,
        max_chunks: int = DEFAULT_MAX_CHUNKS,
        layer_start: int = DEFAULT_LAYER_START,
        layer_end: int = DEFAULT_LAYER_END,
        pooling: str | PoolingMode = DEFAULT_POOLING,
        *,
        _model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = resolve_device(device)
        # Keep weights in FP32 and use CUDA autocast FP16 so MelSTFT stays exact while
        # Conformer layers run on FP16 Tensor Cores (~1.24 GB weights, safe on 8 GB VRAM).
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        self.sample_rate = SAMPLE_RATE
        self.chunk_sec = float(chunk_sec)
        self.max_chunks = int(max_chunks)
        self.layer_start = int(layer_start)
        self.layer_end = int(layer_end)
        self.pooling = PoolingMode(pooling)

        if _model is not None:
            self.model = _model
        else:
            from muq import MuQ

            logger.info(
                "Loading backbone '%s' on device=%s fp16_autocast=%s layers=%d..%d pooling=%s ...",
                self.model_name,
                self.device,
                self.use_fp16,
                self.layer_start,
                self.layer_end,
                self.pooling.value,
            )
            self.model = MuQ.from_pretrained(self.model_name)

        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.model.to(self.device)

        encoder_dim = int(getattr(getattr(self.model, "config", None), "encoder_dim", 1024))
        self.embedding_dim = (
            encoder_dim * 2 if self.pooling is PoolingMode.MEAN_STD else encoder_dim
        )
        logger.info(
            "Backbone ready (embedding_dim=%d, chunk_sec=%.1f, max_chunks=%d).",
            self.embedding_dim,
            self.chunk_sec,
            self.max_chunks,
        )

    def _hidden_states(self, batch: torch.Tensor) -> tuple[torch.Tensor, ...]:
        inner = getattr(self.model, "model", None)
        if (
            self.use_fp16
            and self.device.type == "cuda"
            and inner is not None
            and "melspec_2048" in getattr(inner, "features", ())
            and all(hasattr(inner, name) for name in ("preprocessing", "normalize", "encoder"))
        ):
            # Keep log-mel preprocessing FP32; FP16 autocast overflows MelSTFT into NaN.
            with torch.amp.autocast(device_type="cuda", enabled=False):
                features = inner.preprocessing(batch.float(), features=["melspec_2048"])
                features = inner.normalize(features)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                _, hidden_states, _ = inner.encoder(features["melspec_2048"], is_features_only=True)
            return hidden_states
        output = self.model(batch, output_hidden_states=True)
        return output.hidden_states

    def extract_batch(
        self,
        waveforms: torch.Tensor | np.ndarray,
        valid_samples: np.ndarray | list[int] | None = None,
    ) -> np.ndarray:
        """Extract L2-normalized pooled embeddings for a batch of waveforms [B, T_samples]."""
        if isinstance(waveforms, np.ndarray):
            tensor = torch.from_numpy(waveforms.astype(np.float32, copy=False))
        else:
            tensor = waveforms.float()
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)

        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if self.use_fp16
            else nullcontext()
        )
        with torch.inference_mode(), autocast_ctx:
            batch = tensor.to(device=self.device, non_blocking=self.device.type == "cuda")
            hidden_states = self._hidden_states(batch)

        return pool_hidden_states(
            hidden_states,
            valid_samples=valid_samples,
            layer_start=self.layer_start,
            layer_end=self.layer_end,
            pooling=self.pooling,
        )

    def extract_waveform(self, waveform: np.ndarray, batch_size: int = 4) -> np.ndarray:
        """Slice a track waveform into 30s chunks and extract embeddings [N_chunks, D]."""
        chunks, valid_samples = slice_audio_chunks(
            waveform,
            sample_rate=self.sample_rate,
            chunk_sec=self.chunk_sec,
            max_chunks=self.max_chunks,
        )
        outputs: list[np.ndarray] = []
        for start in range(0, len(chunks), max(1, batch_size)):
            end = start + max(1, batch_size)
            outputs.append(self.extract_batch(chunks[start:end], valid_samples[start:end]))
        return np.concatenate(outputs, axis=0)
