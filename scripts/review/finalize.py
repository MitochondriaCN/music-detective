"""Write reviewed pending tracks directly as flat audio files into data/train/{pos,neg}."""

from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

AUDIO_SUFFIXES = {".mp3", ".m4a", ".aac", ".flac", ".wav", ".ogg", ".opus", ".wma"}


def _safe_name(text: str, max_len: int = 120) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", text).strip(" .")
    return (cleaned or "track")[:max_len]


def _find_audio_and_display(track_dir: Path) -> tuple[Path | None, str]:
    meta_path = track_dir / "meta.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except (OSError, ValueError):
            meta = {}

    audio_name = str(meta.get("audio_file") or "")
    audio_src = track_dir / audio_name if audio_name else None
    if audio_src is None or not audio_src.is_file():
        candidates = [
            p
            for p in sorted(track_dir.iterdir())
            if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES
        ]
        audio_src = candidates[0] if candidates else None

    artist = str(meta.get("artist") or "").strip()
    title = str(meta.get("title") or track_dir.name).strip()
    display = f"{artist} - {title}" if artist else title
    return audio_src, _safe_name(display)


def _unique_flat_target(dst_root: Path, base_name: str, track_id: str, suffix: str) -> Path:
    dst_root.mkdir(parents=True, exist_ok=True)
    candidate = dst_root / f"{base_name}{suffix}"
    if not candidate.exists():
        return candidate
    return dst_root / f"{base_name}_{track_id}{suffix}"


def decision_of(decisions: dict[str, Any], track_id: str) -> str:
    record = decisions.get(track_id)
    if not isinstance(record, dict):
        return "unreviewed"
    decision = record.get("decision")
    return decision if decision in {"keep", "far", "drop", "skip"} else "unreviewed"


def list_pending(pending_root: Path) -> list[Path]:
    if not pending_root.is_dir():
        return []
    return sorted(
        path for path in pending_root.iterdir() if path.is_dir() and not path.name.startswith(".")
    )


def plan_finalize(
    decisions: dict[str, Any],
    pending_root: Path,
    out_root: Path,
    neg_root: Path,
) -> dict[str, Any]:
    pending_dirs = list_pending(pending_root)
    counts = Counter(decision_of(decisions, path.name) for path in pending_dirs)
    return {
        "to_keep": counts["keep"],
        "to_archive_neg": counts["far"],
        "to_delete": counts["drop"],
        "pos_root": str(out_root),
        "neg_root": str(neg_root),
        "skip_count": counts["skip"],
        "unreviewed_count": counts["unreviewed"],
        "left_default": counts["skip"] + counts["unreviewed"],
        "pending_counts": {
            key: counts[key] for key in ("keep", "far", "drop", "skip", "unreviewed")
        },
    }


def _copy_for_self_use(audio_path: Path, liked_root: Path, track_id: str) -> tuple[bool, str]:
    """Keep a personal copy of a kept track in artifacts/crawler/liked/."""
    try:
        target = _unique_flat_target(liked_root, audio_path.stem, track_id, audio_path.suffix)
        shutil.copy2(audio_path, target)
        return True, str(target)
    except OSError as exc:
        return False, f"personal copy failed: {exc}"


def _move_flat_audio(pending_dir: Path, dst_root: Path) -> tuple[bool, str]:
    audio_src, base_name = _find_audio_and_display(pending_dir)
    if audio_src is None:
        return False, f"no audio file found in {pending_dir}"
    try:
        target = _unique_flat_target(dst_root, base_name, pending_dir.name, audio_src.suffix)
        if target.exists():
            return False, f"target already exists: {target}"
        shutil.move(str(audio_src), str(target))
        shutil.rmtree(pending_dir, ignore_errors=True)
        return True, str(target)
    except OSError as exc:
        return False, f"move failed: {exc}"


def _delete_pending(path: Path) -> tuple[bool, str]:
    try:
        shutil.rmtree(path)
        if path.exists():
            return False, "directory still exists after delete"
        return True, str(path)
    except OSError as exc:
        return False, f"delete failed: {exc}"


def apply_finalize(
    decisions: dict[str, Any],
    pending_root: Path,
    out_root: Path,
    *,
    neg_root: Path,
    liked_root: Path | None = None,
    remove_skipped: bool = False,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    def emit(event: dict[str, Any]) -> None:
        if progress is not None:
            progress(event)

    pending_dirs = list_pending(pending_root)
    personal_root = liked_root or (pending_root.parent / "liked")

    report: dict[str, Any] = {
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "pos_root": str(out_root),
        "neg_root": str(neg_root),
        "kept": [],
        "keep_failed": [],
        "personal_copied": [],
        "personal_copy_failed": [],
        "archived_neg": [],
        "archive_failed": [],
        "deleted": [],
        "delete_failed": [],
        "left": [],
    }

    actionable = [
        d
        for d in pending_dirs
        if decision_of(decisions, d.name) in {"keep", "far", "drop"}
        or (remove_skipped and decision_of(decisions, d.name) == "skip")
    ]
    total = len(actionable)
    emit({"phase": "applying", "completed": 0, "total": total, "current": ""})

    for idx, pending_dir in enumerate(actionable, 1):
        tid = pending_dir.name
        decision = decision_of(decisions, tid)
        emit({"phase": "applying", "completed": idx - 1, "total": total, "current": tid})

        if decision == "keep":
            ok, detail = _move_flat_audio(pending_dir, out_root)
            if ok:
                report["kept"].append({"tid": tid, "path": detail})
                copied, copy_detail = _copy_for_self_use(Path(detail), personal_root, tid)
                if copied:
                    report["personal_copied"].append({"tid": tid, "path": copy_detail})
                else:
                    report["personal_copy_failed"].append({"tid": tid, "detail": copy_detail})
            else:
                report["keep_failed"].append({"tid": tid, "detail": detail})
        elif decision == "far":
            ok, detail = _move_flat_audio(pending_dir, neg_root)
            if ok:
                report["archived_neg"].append({"tid": tid, "path": detail})
            else:
                report["archive_failed"].append({"tid": tid, "detail": detail})
        elif decision == "drop" or (decision == "skip" and remove_skipped):
            ok, detail = _delete_pending(pending_dir)
            if ok:
                report["deleted"].append({"tid": tid, "decision": decision})
            else:
                report["delete_failed"].append({"tid": tid, "detail": detail})

        emit({"phase": "applying", "completed": idx, "total": total, "current": tid})

    report["left"] = sorted(path.name for path in list_pending(pending_root))
    report["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    return report
