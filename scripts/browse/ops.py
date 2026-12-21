"""Filesystem operations for browsing and editing dataset audio tracks."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import urllib.parse
from pathlib import Path
from typing import Any

SPLITS = ("train", "eval")
LABELS = ("pos", "neg")
AUDIO_SUFFIXES = {".mp3", ".m4a", ".aac", ".flac", ".wav", ".ogg", ".opus", ".wma"}


class DatasetError(Exception):
    """Domain error with an HTTP status code."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


def _is_symlink_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)
    return bool(isjunction and isjunction(path))


def _validate_split_label(split: str, label: str, *, require_editable: bool = False) -> None:
    if split not in SPLITS:
        raise DatasetError(f"无效的 split: {split}", 400)
    if label not in LABELS:
        raise DatasetError(f"无效的 label: {label}", 400)
    if require_editable and split != "train":
        raise DatasetError("冻结评测池 eval 禁止编辑，仅允许修改 train 数据集", 403)


def _read_track_meta(audio_path: Path, label_root: Path) -> dict[str, Any]:
    """Read optional sibling meta.json if the audio lives in a track folder."""
    if audio_path.parent != label_root:
        meta_path = audio_path.parent / "meta.json"
        if meta_path.is_file():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                pass
    return {}


def resolve_track_path(
    data_dir: Path,
    split: str,
    label: str,
    rel_file: str,
    *,
    require_editable: bool = False,
) -> Path:
    _validate_split_label(split, label, require_editable=require_editable)
    if not rel_file or rel_file.startswith(("/", "\\")):
        raise DatasetError("无效的音频路径", 400)
    parts = Path(rel_file).parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise DatasetError("无效的音频路径", 400)

    label_root = (data_dir / split / label).resolve()
    raw_path = label_root.joinpath(*parts)
    if _is_symlink_or_junction(raw_path):
        raise DatasetError("不支持操作符号链接文件", 400)
    resolved = raw_path.resolve()
    try:
        resolved.relative_to(label_root)
    except ValueError as exc:
        raise DatasetError("无效的音频路径", 400) from exc
    if not resolved.is_file() or resolved.suffix.lower() not in AUDIO_SUFFIXES:
        raise DatasetError(f"音频不存在: {rel_file}", 404)
    return resolved


def list_tracks(data_dir: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    items: list[dict[str, Any]] = []
    counts = {split: {"total": 0, "pos": 0, "neg": 0} for split in SPLITS}

    for split in SPLITS:
        for label in LABELS:
            label_root = data_dir / split / label
            if not label_root.is_dir():
                continue
            for root, dirnames, filenames in os.walk(label_root, followlinks=False):
                root_path = Path(root)
                dirnames[:] = sorted(
                    d for d in dirnames if not _is_symlink_or_junction(root_path / d)
                )
                for fname in sorted(filenames):
                    path = root_path / fname
                    if _is_symlink_or_junction(path) or not path.is_file():
                        continue
                    if path.suffix.lower() not in AUDIO_SUFFIXES:
                        continue
                    rel = path.relative_to(label_root).as_posix()
                    rel_parts = Path(rel).parts
                    group_id = rel_parts[0] if len(rel_parts) > 1 else path.stem
                    meta = _read_track_meta(path, label_root)
                    title = str(meta.get("title") or path.stem)
                    artist = str(meta.get("artist") or (group_id if len(rel_parts) > 1 else ""))
                    try:
                        size = path.stat().st_size
                    except OSError:
                        size = 0
                    params = urllib.parse.urlencode({"split": split, "label": label, "file": rel})
                    items.append(
                        {
                            "split": split,
                            "label": label,
                            "file": rel,
                            "group": group_id,
                            "title": title,
                            "artist": artist,
                            "genre": str(meta.get("genre") or ""),
                            "year": str(meta.get("year") or ""),
                            "size": size,
                            "editable": split == "train",
                            "audio_url": f"/api/audio?{params}",
                        }
                    )
                    counts[split]["total"] += 1
                    counts[split][label] += 1

    items.sort(key=lambda i: (i["split"], i["label"], i["group"].lower(), i["title"].lower()))
    return items, counts


def _prune_empty_parents(start_dir: Path, stop_root: Path) -> None:
    cur = start_dir
    while cur != stop_root and stop_root in cur.parents:
        try:
            # Also remove orphaned sidecar meta.json/cover.jpg if no audio remains
            has_audio = any(
                p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES for p in cur.rglob("*")
            )
            if not has_audio:
                shutil.rmtree(cur)
                cur = cur.parent
                continue
        except OSError:
            break
        break


def delete_track(data_dir: Path, split: str, label: str, rel_file: str) -> dict[str, Any]:
    target = resolve_track_path(data_dir, split, label, rel_file, require_editable=True)
    label_root = (data_dir / split / label).resolve()
    parent = target.parent
    target.unlink()
    if parent != label_root:
        _prune_empty_parents(parent, label_root)
    return {"deleted": rel_file}


def move_track(
    data_dir: Path,
    split: str,
    from_label: str,
    rel_file: str,
    to_label: str,
) -> dict[str, Any]:
    _validate_split_label(split, to_label, require_editable=True)
    if from_label == to_label:
        raise DatasetError("目标 label 与当前相同", 400)

    src = resolve_track_path(data_dir, split, from_label, rel_file, require_editable=True)
    src_root = (data_dir / split / from_label).resolve()
    dst_root = (data_dir / split / to_label).resolve()
    dst_root.mkdir(parents=True, exist_ok=True)

    # If the track lives in a single-track folder (e.g. crawler deezer_123/), move the whole folder
    src_parent = src.parent
    if src_parent != src_root:
        siblings = [
            p for p in src_parent.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES
        ]
        if len(siblings) == 1 and src_parent.parent == src_root:
            dst_dir = dst_root / src_parent.name
            if dst_dir.exists():
                raise DatasetError(f"目标位置已存在同名目录: {dst_dir.name}", 409)
            shutil.move(str(src_parent), str(dst_dir))
            return {"moved_from": rel_file, "to_label": to_label}

    # Otherwise move the individual audio file preserving relative path
    dst_path = dst_root / rel_file
    if dst_path.exists():
        raise DatasetError(f"目标位置已存在同名文件: {rel_file}", 409)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst_path))
    if src_parent != src_root:
        with contextlib.suppress(OSError):
            if not any(src_parent.iterdir()):
                src_parent.rmdir()
    return {"moved_from": rel_file, "to_label": to_label}
