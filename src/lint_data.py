"""Dataset linter: enforce the layout rules documented in data/README.md.

Checks run in increasing cost order and every failure names the offending path.
Exit code 1 means at least one error; warnings alone exit 0.

    uv run python -m src.lint_data
"""

from __future__ import annotations

import hashlib
import logging
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import typer

try:
    from src.backbone import SAMPLE_RATE, decode_audio_path, setup_logging
    from src.layout import (
        DATA_DIR,
        LABELS,
        SPLITS,
        SUPPORTED_AUDIO_EXTENSIONS,
        is_symlink_or_junction,
        parse_track_path,
    )
except ModuleNotFoundError:
    from backbone import SAMPLE_RATE, decode_audio_path, setup_logging
    from layout import (
        DATA_DIR,
        LABELS,
        SPLITS,
        SUPPORTED_AUDIO_EXTENSIONS,
        is_symlink_or_junction,
        parse_track_path,
    )

logger = logging.getLogger(__name__)
app = typer.Typer(help="Validate dataset layout, duplicates, decodability, and eval pool.")

MAX_SHOWN = 12


def _audio_files_in_dir(directory: Path) -> tuple[list[Path], list[str]]:
    files: list[Path] = []
    errors: list[str] = []
    for root, dirnames, filenames in os.walk(directory, followlinks=False):
        root_path = Path(root)
        valid_dirs: list[str] = []
        for d in sorted(dirnames):
            sub = root_path / d
            if is_symlink_or_junction(sub):
                errors.append(f"symlink/junction is not allowed: {sub}")
                continue
            try:
                os.listdir(sub)
            except PermissionError:
                errors.append(f"permission denied reading directory: {sub}")
                continue
            valid_dirs.append(d)
        dirnames[:] = valid_dirs

        for f in sorted(filenames):
            path = root_path / f
            if is_symlink_or_junction(path):
                errors.append(f"symlink/junction is not allowed: {path}")
                continue
            if path.is_file() and path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS:
                files.append(path)
    return files, errors


def check_layout(
    data_dir: Path = DATA_DIR,
) -> tuple[dict[str, dict[str, list[Path]]], list[str], list[str]]:
    """Return {split: {label: [audio_paths]}} plus error/warning lists."""
    errors: list[str] = []
    warnings: list[str] = []
    layout: dict[str, dict[str, list[Path]]] = {
        split: {label: [] for label in LABELS} for split in SPLITS
    }

    if not data_dir.is_dir():
        return layout, [f"missing data directory: {data_dir}"], []

    for entry in sorted(data_dir.iterdir()):
        if entry.is_dir() and entry.name not in SPLITS:
            errors.append(f"unexpected directory in {data_dir}/: {entry}")

    for split in SPLITS:
        root = data_dir / split
        if not root.is_dir():
            if split == "train":
                errors.append(f"missing split directory: {root}")
            else:
                warnings.append(f"missing eval directory (recommended for stable metrics): {root}")
            continue
        for label in LABELS:
            label_root = root / label
            if not label_root.is_dir():
                if split == "train":
                    errors.append(f"missing class directory: {label_root}")
                else:
                    warnings.append(f"missing eval class directory: {label_root}")
                continue

            # Flag empty top-level subdirectories inside pos/neg
            for entry in sorted(label_root.iterdir()):
                if is_symlink_or_junction(entry):
                    errors.append(f"symlink/junction is not allowed: {entry}")
                    continue
                if entry.is_dir():
                    try:
                        os.listdir(entry)
                    except PermissionError:
                        errors.append(f"permission denied reading directory: {entry}")
                        continue
                    sub_files, _ = _audio_files_in_dir(entry)
                    if not sub_files:
                        errors.append(f"subfolder contains no supported audio files: {entry}")

            files, walk_errors = _audio_files_in_dir(label_root)
            errors.extend(walk_errors)
            if not files:
                if split == "train":
                    errors.append(f"no audio files found in: {label_root}")
                else:
                    warnings.append(f"eval class directory is empty: {label_root}")
            layout[split][label] = files

    return layout, errors, warnings


def check_group_conflicts(
    layout: dict[str, dict[str, list[Path]]], data_dir: Path = DATA_DIR
) -> list[str]:
    """Flag identical subfolder/track group IDs appearing across multiple splits or labels."""
    seen: dict[str, set[str]] = defaultdict(set)
    for split in SPLITS:
        for label in LABELS:
            for path in layout[split][label]:
                _, _, group_id, _ = parse_track_path(path, data_dir=data_dir)
                seen[group_id].add(f"{split}/{label}")
    return [
        f"group id appears in multiple splits/labels: {gid} ({', '.join(sorted(locs))})"
        for gid, locs in sorted(seen.items())
        if len(locs) > 1
    ]


def check_cross_split_duplicates(layout: dict[str, dict[str, list[Path]]]) -> list[str]:
    """Flag byte-identical audio files appearing in more than one location."""

    def digest(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    seen: dict[str, list[str]] = defaultdict(list)
    for split in SPLITS:
        for label in LABELS:
            for path in layout[split][label]:
                seen[digest(path)].append(f"{split}/{label}/{path.name}")

    return [
        f"byte-identical audio appears multiple times: {', '.join(locations)}"
        for locations in seen.values()
        if len(locations) > 1
    ]


def check_eval_pool(layout: dict[str, dict[str, list[Path]]]) -> list[str]:
    """Warn if the frozen eval pool is missing a class or very small."""
    warnings: list[str] = []
    pos = len(layout["eval"]["pos"])
    neg = len(layout["eval"]["neg"])
    if pos == 0 or neg == 0:
        warnings.append(f"eval pool needs both pos and neg tracks (got pos={pos}, neg={neg})")
    elif pos + neg < 20:
        warnings.append(f"eval pool is small ({pos + neg} tracks); metrics may be noisy")
    return warnings


def check_decode(layout: dict[str, dict[str, list[Path]]]) -> list[str]:
    """Attempt decoding every audio file via PyAV to catch corrupted files early."""
    errors: list[str] = []
    for split in SPLITS:
        for label in LABELS:
            for path in layout[split][label]:
                try:
                    wav = decode_audio_path(path, target_sr=SAMPLE_RATE)
                    if len(wav) < SAMPLE_RATE:
                        errors.append(f"audio shorter than 1s: {path}")
                except ValueError as exc:
                    errors.append(f"corrupted audio '{path}': {exc}")
    return errors


def check_near_duplicates(features_path: Path, threshold: float) -> list[str]:
    """Report distinct tracks whose track-mean embeddings exceed cosine similarity threshold."""
    if not features_path.exists():
        return ["feature cache missing; run src.extract before the near-duplicate check"]

    with np.load(features_path, allow_pickle=False) as data:
        features = np.asarray(data["features"], dtype=np.float32)
        paths = np.asarray(data["paths"], dtype=str)

    # Compute L2-normalized track-mean embedding per unique file path
    buckets: dict[str, list[int]] = defaultdict(list)
    for idx, p in enumerate(paths):
        buckets[str(p)].append(idx)

    track_paths = sorted(buckets)
    if len(track_paths) < 2:
        return []

    track_vecs = np.zeros((len(track_paths), features.shape[1]), dtype=np.float32)
    for i, p in enumerate(track_paths):
        vec = features[buckets[p]].mean(axis=0)
        norm = float(np.linalg.norm(vec))
        track_vecs[i] = vec / norm if norm > 0 else vec

    sims = track_vecs @ track_vecs.T
    np.fill_diagonal(sims, -1.0)

    findings: list[tuple[float, str]] = []
    for i in range(len(track_paths)):
        for j in range(i + 1, len(track_paths)):
            sim = float(sims[i, j])
            if sim >= threshold:
                msg = (
                    f"near-duplicate tracks (sim={sim:.3f}): {track_paths[i]} <-> {track_paths[j]}"
                )
                findings.append((sim, msg))
    findings.sort(key=lambda item: -item[0])
    return [line for _, line in findings]


@app.command()
def main(
    data_dir: Path = typer.Option(DATA_DIR, "--data-dir", help="Dataset root directory."),
    features_path: Path = typer.Option(
        Path("artifacts/features.npz"), "--features", help="Cache used for near-duplicate check."
    ),
    near_duplicate_threshold: float = typer.Option(
        0.97,
        "--near-dup",
        help="Cosine similarity above which two tracks count as near-duplicates.",
    ),
    skip_features: bool = typer.Option(
        False, "--skip-features", help="Skip feature-cache near-duplicate check."
    ),
    decode_check: bool = typer.Option(
        False, "--check-decode", help="Decode every audio file with PyAV to verify integrity."
    ),
    log_level: str = typer.Option("INFO", "--log-level"),
) -> None:
    """Run dataset checks and summarise errors/warnings."""
    setup_logging(log_level)

    layout, errors, warnings = check_layout(data_dir)
    errors += check_group_conflicts(layout, data_dir)
    errors += check_cross_split_duplicates(layout)
    warnings += check_eval_pool(layout)

    if decode_check:
        errors += check_decode(layout)
    if not skip_features:
        warnings += check_near_duplicates(features_path, near_duplicate_threshold)

    total_tracks = sum(len(layout[split][label]) for split in SPLITS for label in LABELS)
    typer.echo("")
    typer.echo(f"tracks={total_tracks}")
    for split in SPLITS:
        split_total = sum(len(layout[split][label]) for label in LABELS)
        per_label = ", ".join(f"{label}={len(layout[split][label])}" for label in LABELS)
        typer.echo(f"  {split}: {split_total} tracks ({per_label})")

    def dump(title: str, items: list[str]) -> None:
        if not items:
            return
        typer.echo("")
        typer.echo(f"{title} ({len(items)}):")
        for line in items[:MAX_SHOWN]:
            typer.echo(f"  - {line}")
        if len(items) > MAX_SHOWN:
            typer.echo(f"  ... and {len(items) - MAX_SHOWN} more")

    dump("ERRORS", errors)
    dump("WARNINGS", warnings)
    if errors:
        typer.echo("\nlint failed")
        raise typer.Exit(code=1)
    typer.echo("\nlint passed")


if __name__ == "__main__":
    app()
