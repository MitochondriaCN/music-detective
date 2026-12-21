"""Offline batch feature extraction from data/{train,eval}/{pos,neg} using MuQ."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import typer
from tqdm import tqdm

try:
    from src.backbone import (
        DEFAULT_CHUNK_SEC,
        DEFAULT_LAYER_END,
        DEFAULT_LAYER_START,
        DEFAULT_MAX_CHUNKS,
        DEFAULT_MODEL_NAME,
        DEFAULT_POOLING,
        SAMPLE_RATE,
        MuQFeatureExtractor,
        PoolingMode,
        decode_audio_path,
        setup_logging,
        slice_audio_chunks,
    )
    from src.layout import SPLITS, TrackEntry, scan_class_directory
except ModuleNotFoundError:
    from backbone import (
        DEFAULT_CHUNK_SEC,
        DEFAULT_LAYER_END,
        DEFAULT_LAYER_START,
        DEFAULT_MAX_CHUNKS,
        DEFAULT_MODEL_NAME,
        DEFAULT_POOLING,
        SAMPLE_RATE,
        MuQFeatureExtractor,
        PoolingMode,
        decode_audio_path,
        setup_logging,
        slice_audio_chunks,
    )
    from layout import SPLITS, TrackEntry, scan_class_directory

logger = logging.getLogger(__name__)
app = typer.Typer(help="Extract L2-normalized MuQ audio features into an .npz cache.")


@dataclass(slots=True)
class DecodedTrack:
    entry: TrackEntry
    chunks: np.ndarray
    valid_samples: np.ndarray


def _decode_and_slice(
    entry: TrackEntry,
    chunk_sec: float,
    max_chunks: int,
) -> DecodedTrack | None:
    """Decode one track and slice into 30s chunks; return None on corrupted files."""
    try:
        waveform = decode_audio_path(entry.path, target_sr=SAMPLE_RATE)
        chunks, valid_samples = slice_audio_chunks(
            waveform,
            sample_rate=SAMPLE_RATE,
            chunk_sec=chunk_sec,
            max_chunks=max_chunks,
        )
        return DecodedTrack(entry=entry, chunks=chunks, valid_samples=valid_samples)
    except Exception as exc:
        logger.warning("Skipping unreadable audio '%s': %s", entry.path, exc)
        return None


def extract_dataset(
    data_dir: Path,
    output_path: Path,
    extractor: MuQFeatureExtractor,
    *,
    batch_size: int = 4,
    num_workers: int = 4,
) -> dict[str, int]:
    """Run full feature extraction for data/{train,eval}/{pos,neg} and save .npz."""
    all_entries: list[TrackEntry] = []
    pos_candidates = 0
    neg_candidates = 0
    for split in SPLITS:
        pos_dir = data_dir / split / "pos"
        neg_dir = data_dir / split / "neg"
        pos_entries = (
            scan_class_directory(pos_dir, split, "pos", data_dir=data_dir)
            if pos_dir.is_dir()
            else []
        )
        neg_entries = (
            scan_class_directory(neg_dir, split, "neg", data_dir=data_dir)
            if neg_dir.is_dir()
            else []
        )
        if split == "train" and (not pos_entries or not neg_entries):
            raise ValueError(
                f"Both '{pos_dir}' ({len(pos_entries)}) and '{neg_dir}' ({len(neg_entries)}) "
                "must contain at least one audio file."
            )
        all_entries.extend(pos_entries)
        all_entries.extend(neg_entries)
        pos_candidates += len(pos_entries)
        neg_candidates += len(neg_entries)

    logger.info(
        "Extracting features for %d tracks (pos=%d, neg=%d, batch_size=%d, workers=%d)...",
        len(all_entries),
        pos_candidates,
        neg_candidates,
        batch_size,
        num_workers,
    )

    feature_chunks: list[np.ndarray] = []
    label_chunks: list[int] = []
    path_chunks: list[str] = []
    track_id_chunks: list[str] = []
    group_id_chunks: list[str] = []
    chunk_index_chunks: list[int] = []

    pending_waves: list[np.ndarray] = []
    pending_valid: list[int] = []
    pending_meta: list[tuple[TrackEntry, int]] = []

    def flush_pending(force: bool = False) -> None:
        while len(pending_waves) >= batch_size or (force and pending_waves):
            take = len(pending_waves) if (force and len(pending_waves) < batch_size) else batch_size
            batch_waves = np.stack(pending_waves[:take], axis=0)
            batch_valid = np.asarray(pending_valid[:take], dtype=np.int64)
            batch_meta = pending_meta[:take]
            del pending_waves[:take]
            del pending_valid[:take]
            del pending_meta[:take]

            embeddings = extractor.extract_batch(batch_waves, batch_valid)
            feature_chunks.append(embeddings)
            for entry, chunk_idx in batch_meta:
                label_chunks.append(entry.label_int)
                path_chunks.append(str(entry.path))
                track_id_chunks.append(entry.track_id)
                group_id_chunks.append(entry.group_id)
                chunk_index_chunks.append(chunk_idx)

    skipped = 0
    decode_fn = lambda e: _decode_and_slice(e, extractor.chunk_sec, extractor.max_chunks)  # noqa: E731

    if num_workers > 0:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            iterator = pool.map(decode_fn, all_entries)
            for decoded in tqdm(iterator, total=len(all_entries), desc="Extracting", unit="track"):
                if decoded is None:
                    skipped += 1
                    continue
                for idx in range(len(decoded.chunks)):
                    pending_waves.append(decoded.chunks[idx])
                    pending_valid.append(int(decoded.valid_samples[idx]))
                    pending_meta.append((decoded.entry, idx))
                flush_pending(force=False)
    else:
        for entry in tqdm(all_entries, desc="Extracting", unit="track"):
            decoded = decode_fn(entry)
            if decoded is None:
                skipped += 1
                continue
            for idx in range(len(decoded.chunks)):
                pending_waves.append(decoded.chunks[idx])
                pending_valid.append(int(decoded.valid_samples[idx]))
                pending_meta.append((decoded.entry, idx))
            flush_pending(force=False)

    flush_pending(force=True)

    if not feature_chunks:
        raise RuntimeError("No valid audio tracks were decoded. Aborting.")

    features = np.concatenate(feature_chunks, axis=0).astype(np.float32, copy=False)
    if not np.isfinite(features).all():
        bad_chunks = int((~np.isfinite(features).all(axis=1)).sum())
        raise RuntimeError(
            f"Feature extraction produced non-finite embeddings for {bad_chunks} chunk(s)."
        )
    labels = np.asarray(label_chunks, dtype=np.int64)
    paths = np.asarray(path_chunks, dtype=np.str_)
    track_ids = np.asarray(track_id_chunks, dtype=np.str_)
    group_ids = np.asarray(group_id_chunks, dtype=np.str_)
    chunk_indices = np.asarray(chunk_index_chunks, dtype=np.int64)

    pos_chunks = int(np.sum(labels == 1))
    neg_chunks = int(np.sum(labels == 0))
    if pos_chunks == 0 or neg_chunks == 0:
        raise RuntimeError(
            f"Extraction resulted in a single class (pos={pos_chunks}, neg={neg_chunks})."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        features=features,
        labels=labels,
        paths=paths,
        track_ids=track_ids,
        group_ids=group_ids,
        chunk_indices=chunk_indices,
        model_name=np.asarray(extractor.model_name),
        sample_rate=np.asarray(extractor.sample_rate),
        chunk_sec=np.asarray(extractor.chunk_sec),
        max_chunks=np.asarray(extractor.max_chunks),
        layer_start=np.asarray(extractor.layer_start),
        layer_end=np.asarray(extractor.layer_end),
        pooling=np.asarray(extractor.pooling.value),
    )

    stats = {
        "tracks_ok": len(all_entries) - skipped,
        "tracks_skipped": skipped,
        "chunks": int(len(labels)),
        "pos_chunks": pos_chunks,
        "neg_chunks": neg_chunks,
        "dim": int(features.shape[1]),
    }
    logger.info(
        "Saved feature cache '%s' | shape=%s | tracks=%d (skipped=%d) | pos_chunks=%d | "
        "neg_chunks=%d | layers=%d..%d | pooling=%s",
        output_path,
        features.shape,
        stats["tracks_ok"],
        stats["tracks_skipped"],
        stats["pos_chunks"],
        stats["neg_chunks"],
        extractor.layer_start,
        extractor.layer_end,
        extractor.pooling.value,
    )
    return stats


@app.command()
def main(
    data_dir: Path = typer.Option(
        Path("data"),
        "--data-dir",
        help="Root data directory containing train/ and eval/ split directories.",
    ),
    output_path: Path = typer.Option(
        Path("artifacts/features.npz"),
        "--output",
        "-o",
        help="Destination path for the cached .npz feature archive.",
    ),
    model_name: str = typer.Option(
        DEFAULT_MODEL_NAME,
        "--model-name",
        help="HuggingFace MuQ model ID.",
    ),
    batch_size: int = typer.Option(
        4,
        "--batch-size",
        "-b",
        min=1,
        help="Chunk batch size (4-8 is safe for RTX 4060 8GB on 30s audio in FP16).",
    ),
    num_workers: int = typer.Option(
        4,
        "--num-workers",
        "-w",
        min=0,
        help="Background audio decode threads (PyAV releases the GIL).",
    ),
    device: str = typer.Option(
        "auto",
        "--device",
        help="Torch device ('auto', 'cuda', 'mps', or 'cpu').",
    ),
    fp16: bool = typer.Option(
        True,
        "--fp16/--no-fp16",
        help="Enable CUDA FP16 autocast during inference.",
    ),
    chunk_sec: float = typer.Option(
        DEFAULT_CHUNK_SEC,
        "--chunk-sec",
        min=5.0,
        max=60.0,
        help="Window length in seconds per chunk (default 30.0 to match 30s previews).",
    ),
    max_chunks: int = typer.Option(
        DEFAULT_MAX_CHUNKS,
        "--max-chunks",
        min=1,
        max=20,
        help="Maximum 30s chunks sampled from a single full-length track.",
    ),
    layer_start: int = typer.Option(
        DEFAULT_LAYER_START,
        "--layer-start",
        min=1,
        max=12,
        help="1-indexed start Conformer layer for feature pooling.",
    ),
    layer_end: int = typer.Option(
        DEFAULT_LAYER_END,
        "--layer-end",
        min=1,
        max=12,
        help="1-indexed end Conformer layer for feature pooling.",
    ),
    pooling: PoolingMode = typer.Option(
        DEFAULT_POOLING,
        "--pooling",
        case_sensitive=False,
        help="Temporal pooling strategy: mean_std (2048-d) or mean (1024-d).",
    ),
    log_level: str = typer.Option("INFO", "--log-level", help="Logging verbosity."),
) -> None:
    """Scan data/{train,eval}/{pos,neg}, extract MuQ features, and save to .npz."""
    setup_logging(log_level)
    extractor = MuQFeatureExtractor(
        model_name=model_name,
        device=device,
        use_fp16=fp16,
        chunk_sec=chunk_sec,
        max_chunks=max_chunks,
        layer_start=layer_start,
        layer_end=layer_end,
        pooling=pooling,
    )
    try:
        extract_dataset(
            data_dir=data_dir,
            output_path=output_path,
            extractor=extractor,
            batch_size=batch_size,
            num_workers=num_workers,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
