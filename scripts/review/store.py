"""Pending track loading and review decision persistence."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

AUDIO_SUFFIXES = {".mp3", ".m4a", ".aac", ".flac", ".wav", ".ogg", ".opus", ".wma"}
COVER_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _find_audio_file(directory: Path, meta: dict[str, Any]) -> str:
    declared = meta.get("audio_file")
    if isinstance(declared, str) and (directory / declared).is_file():
        return declared
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES:
            return path.name
    return ""


def _find_cover_file(directory: Path, meta: dict[str, Any]) -> str:
    declared = meta.get("cover_file")
    if isinstance(declared, str) and declared and (directory / declared).is_file():
        return declared
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in COVER_SUFFIXES:
            return path.name
    return ""


def load_items(pending_root: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not pending_root.is_dir():
        return items

    for directory in sorted(pending_root.iterdir()):
        if not directory.is_dir() or directory.name.startswith("."):
            continue
        meta_path = directory / "meta.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}

        audio_file = _find_audio_file(directory, meta)
        if not audio_file:
            continue
        cover_file = _find_cover_file(directory, meta)

        try:
            score = float(meta.get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        try:
            margin = float(meta.get("margin", score))
        except (TypeError, ValueError):
            margin = score

        items.append(
            {
                "tid": directory.name,
                "title": str(meta.get("title") or directory.name),
                "artist": str(meta.get("artist") or ""),
                "album": str(meta.get("album") or ""),
                "year": str(meta.get("year") or ""),
                "genre": str(meta.get("genre") or ""),
                "source": str(meta.get("source") or ""),
                "discovery": str(meta.get("discovery") or ""),
                "page_url": str(meta.get("page_url") or ""),
                "duration_sec": int(meta.get("duration_sec") or 0),
                "score": score,
                "margin": margin,
                "audio_file": audio_file,
                "cover_file": cover_file,
            }
        )

    # Sort by margin descending (better discrimination in high-score regime)
    items.sort(key=lambda item: (-item["margin"], -item["score"], item["tid"]))
    return items


def load_state(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    decisions = data.get("decisions") if isinstance(data, dict) else None
    if not isinstance(decisions, dict):
        decisions = {}
    return {"version": 1, "decisions": decisions}


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def counts_for(items: list[dict[str, Any]], decisions: dict[str, Any]) -> dict[str, int]:
    counts = {"keep": 0, "far": 0, "drop": 0, "skip": 0, "unreviewed": 0, "total": len(items)}
    for item in items:
        record = decisions.get(item["tid"])
        decision = record.get("decision") if isinstance(record, dict) else None
        if decision in {"keep", "far", "drop", "skip"}:
            counts[decision] += 1
        else:
            counts["unreviewed"] += 1
    return counts
