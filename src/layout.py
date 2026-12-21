"""Dataset layout conventions: split and label are encoded by directory location."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

DATA_DIR: Final[Path] = Path("data")
SPLITS: Final[tuple[str, ...]] = ("train", "eval")
LABELS: Final[tuple[str, ...]] = ("pos", "neg")
LABEL_TO_INT: Final[dict[str, int]] = {"pos": 1, "neg": 0}
SUPPORTED_AUDIO_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".mp3", ".m4a", ".aac", ".flac", ".wav", ".ogg", ".opus", ".wma"}
)


@dataclass(frozen=True, slots=True)
class TrackEntry:
    """Single labeled audio track discovered under data/<split>/<label>/."""

    path: Path
    split: str
    label: str
    label_int: int
    group_id: str
    track_id: str


def is_symlink_or_junction(path: Path) -> bool:
    """Return True if path is a symlink or a Windows NTFS junction."""
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)
    return bool(isjunction and isjunction(path))


def parse_track_path(path: Path, data_dir: Path | None = None) -> tuple[str, str, str, str]:
    """Parse (split, label, group_id, track_id) from a dataset audio file path.

    Layout rules:
    - Flat file:    data/<split>/<label>/<song>.mp3
        -> group_id = <song>, track_id = <song>
    - Subdirectory: data/<split>/<label>/<group>/.../<song>.mp3
        -> group_id = <group>, track_id = <group>/.../<song>
    """
    parts = path.parts
    if data_dir is not None:
        try:
            rel_parts = path.resolve().relative_to(data_dir.resolve()).parts
        except ValueError:
            rel_parts = None
    else:
        rel_parts = None

    if rel_parts is None:
        # Locate the last occurrence of (<split>, <label>) in path parts.
        match_idx = -1
        for i in range(len(parts) - 2):
            if parts[i] in SPLITS and parts[i + 1] in LABELS:
                match_idx = i
        if match_idx < 0:
            raise ValueError(f"Path does not match data/<split>/<label>/...: {path}")
        rel_parts = parts[match_idx:]

    if len(rel_parts) < 3:
        raise ValueError(f"Path is missing track file under <split>/<label>/: {path}")

    split, label = rel_parts[0], rel_parts[1]
    if split not in SPLITS or label not in LABELS:
        raise ValueError(f"Unknown split/label ({split}/{label}) in path: {path}")

    sub_parts = rel_parts[2:]
    if len(sub_parts) == 1:
        stem = Path(sub_parts[0]).stem
        return split, label, stem, stem

    group_id = sub_parts[0]
    rel_no_suffix = Path(*sub_parts).with_suffix("").as_posix()
    return split, label, group_id, rel_no_suffix


def scan_class_directory(
    directory: Path,
    split: str,
    label: str,
    *,
    data_dir: Path | None = None,
) -> list[TrackEntry]:
    """Recursively scan data/<split>/<label>/ for supported audio files (no symlinks)."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Expected class directory does not exist: {directory}")

    entries: list[TrackEntry] = []
    label_int = LABEL_TO_INT[label]

    for root, dirnames, filenames in os.walk(directory, followlinks=False):
        root_path = Path(root)
        dirnames[:] = sorted(d for d in dirnames if not is_symlink_or_junction(root_path / d))
        for filename in sorted(filenames):
            path = root_path / filename
            if is_symlink_or_junction(path) or not path.is_file():
                continue
            if path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
                continue
            _, _, group_id, track_id = parse_track_path(path, data_dir=data_dir)
            entries.append(
                TrackEntry(
                    path=path,
                    split=split,
                    label=label,
                    label_int=label_int,
                    group_id=group_id,
                    track_id=track_id,
                )
            )
    return entries


def splits_from_paths(paths: np.ndarray) -> np.ndarray:
    """Extract split ('train' or 'eval') from cached path strings."""
    return np.asarray([parse_track_path(Path(str(p)))[0] for p in paths], dtype=object)


def group_ids_from_paths(paths: np.ndarray) -> np.ndarray:
    """Extract group_id from cached path strings."""
    return np.asarray([parse_track_path(Path(str(p)))[2] for p in paths], dtype=object)


def track_ids_from_paths(paths: np.ndarray) -> np.ndarray:
    """Extract track_id from cached path strings."""
    return np.asarray([parse_track_path(Path(str(p)))[3] for p in paths], dtype=object)
