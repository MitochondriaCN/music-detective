"""Mine cold-start background negative samples from Deezer genre charts and top tracks.

Writes flat 30-second previews ``<Artist> - <Title>.mp3`` into ``data/train/neg/``.
Blocked set comes from every audio file under ``data/<split>/pos/``: any artist or
track fingerprint present there is skipped. Existing files anywhere under ``data/``
also feed SHA-256, fingerprint, and filename dedupe so re-runs are idempotent.

Genres are sampled evenly: round-robin across Deezer genre charts, mixing chart
tracks with top tracks of artists appearing on that genre's chart, capped at
``--max-per-artist`` tracks per artist globally. Every downloaded preview is decoded
with PyAV before it is atomically written and must be at least 5 seconds long.

Usage:
    uv run python scripts/mine_negatives.py --target 400
    uv run python scripts/mine_negatives.py --target 20 --dry-run
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import os
import random
import re
import sys
import tempfile
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for extra in (ROOT, ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from sources import (  # noqa: E402
    DeezerClient,
    TrackCandidate,
    download_bytes,
    normalize_text,
    sanitize_filename,
    track_fingerprint,
)

from src.backbone import SAMPLE_RATE, decode_audio_bytes  # noqa: E402

AUDIO_SUFFIXES = frozenset({".mp3", ".m4a", ".aac", ".flac", ".wav", ".ogg", ".opus", ".wma"})
EXCLUDED_GENRE_NAMES = {"Kids"}
MIN_PREVIEW_SEC = 5.0
ARTIST_SPLIT_RE = re.compile(
    r"\s*(?:&|,|;|×|\bfeat\b\.?|\bft\b\.?|\s+x\s+|\s+vs\b\.?\s+|\s+and\s+)\s*",
    re.IGNORECASE,
)


def _clean_key(text: str) -> str:
    return normalize_text(text).replace("_", "")


def fingerprint_key(artist: str, title: str) -> str:
    return track_fingerprint(artist, title).replace("_", "")


def artist_variants(raw: str) -> set[str]:
    """Normalized artist names, including collaborator components and 'The' stripping."""
    variants: set[str] = set()
    whole = _clean_key(raw)
    if whole:
        variants.add(whole)
    for part in ARTIST_SPLIT_RE.split(raw or ""):
        norm = _clean_key(part)
        if not norm:
            continue
        variants.add(norm)
        if norm.startswith("the") and len(norm) > 3:
            variants.add(norm[3:])
    return variants


def artist_blocked(artist: str, blocked_artists: set[str]) -> bool:
    return bool(artist_variants(artist) & blocked_artists)


def api_retry(label: str, fn, *, attempts: int = 3):
    last_err: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt + 1 < attempts:
                wait = 1.5 * (attempt + 1)
                print(
                    f"  [warn] {label} attempt {attempt + 1} failed: {exc}; retry in {wait:.1f}s",
                    flush=True,
                )
                time.sleep(wait)
    assert last_err is not None
    raise last_err


@dataclass
class DatasetState:
    blocked_artists: set[str]
    blocked_artist_ids: set[int]
    blocked_fps: set[str]
    seen_fps: set[str]
    seen_hashes: set[str]
    used_names: set[str]
    neg_artist_counts: Counter[str]


def _iter_audio(directory: Path):
    for root, dirnames, filenames in os.walk(directory, followlinks=False):
        root_path = Path(root)
        dirnames[:] = sorted(d for d in dirnames if not (root_path / d).is_symlink())
        for filename in sorted(filenames):
            path = root_path / filename
            if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES:
                yield path


def _split_flat_name(path: Path) -> tuple[str, str]:
    stem = path.stem
    if " - " in stem:
        artist, title = stem.split(" - ", 1)
        return artist.strip(), title.strip()
    return "", stem.strip()


def scan_dataset(data_dir: Path, out_dir: Path) -> DatasetState:
    blocked_artists: set[str] = set()
    blocked_artist_ids: set[int] = set()
    blocked_fps: set[str] = set()
    seen_fps: set[str] = set()
    seen_hashes: set[str] = set()
    used_names: set[str] = set()
    neg_artist_counts: Counter[str] = Counter()

    out_resolved = out_dir.resolve()
    if not data_dir.is_dir():
        return DatasetState(
            blocked_artists,
            blocked_artist_ids,
            blocked_fps,
            seen_fps,
            seen_hashes,
            used_names,
            neg_artist_counts,
        )

    for split in ("train", "eval"):
        for label in ("pos", "neg"):
            root = data_dir / split / label
            if not root.is_dir():
                continue
            is_pos = label == "pos"
            for path in _iter_audio(root):
                artist, title = _split_flat_name(path)
                fp = fingerprint_key(artist, title)
                used_names.add(path.name.casefold())
                with contextlib.suppress(OSError):
                    seen_hashes.add(hashlib.sha256(path.read_bytes()).hexdigest())
                if is_pos:
                    blocked_artists.update(artist_variants(artist))
                    if fp:
                        blocked_fps.add(fp)
                elif fp:
                    seen_fps.add(fp)
                if label == "neg" and path.resolve().parent == out_resolved and artist:
                    neg_artist_counts[_clean_key(artist)] += 1
    return DatasetState(
        blocked_artists,
        blocked_artist_ids,
        blocked_fps,
        seen_fps,
        seen_hashes,
        used_names,
        neg_artist_counts,
    )


def resolve_alias_blocks(deezer: DeezerClient, state: DatasetState) -> None:
    """Resolve non-ASCII pos artist names to Deezer aliases/IDs (e.g. 米津玄師 -> Kenshi Yonezu)."""
    queries = sorted(v for v in state.blocked_artists if any(ord(ch) > 127 for ch in v))
    print(f"[aliases] resolving {len(queries)} non-ASCII pos artist names", flush=True)
    for name in queries:
        try:
            hits = deezer.search_artists(name, limit=5)
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] alias lookup failed for {name}: {exc}", flush=True)
            continue
        for aid, aname in hits[:3]:
            state.blocked_artist_ids.add(aid)
            state.blocked_artists.update(artist_variants(aname))
    print(
        f"[aliases] blocked IDs={len(state.blocked_artist_ids)} "
        f"artist variants={len(state.blocked_artists)}",
        flush=True,
    )


def candidate_eligible(
    cand: TrackCandidate,
    *,
    blocked_artists: set[str],
    blocked_artist_ids: set[int],
    blocked_fps: set[str],
    seen_fps: set[str],
) -> bool:
    fp = fingerprint_key(cand.artist, cand.title)
    if not fp or not cand.artist or not cand.title or not cand.preview_url:
        return False
    if cand.artist_id and int(cand.artist_id) in blocked_artist_ids:
        return False
    return (
        fp not in blocked_fps
        and fp not in seen_fps
        and not artist_blocked(cand.artist, blocked_artists)
    )


def build_genre_queue(
    deezer: DeezerClient,
    gid: int,
    gname: str,
    *,
    min_candidates: int,
    max_per_artist: int,
    blocked_artists: set[str],
    blocked_artist_ids: set[int],
    blocked_fps: set[str],
    seen_fps: set[str],
    rng: random.Random,
) -> deque[TrackCandidate]:
    """Collect chart tracks plus top tracks of chart artists for one genre."""
    try:
        chart = api_retry(
            f"chart {gname}",
            lambda: deezer.genre_chart_tracks(gid, limit=100, genre_name=gname),
            attempts=4,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  [warn] chart failed for {gname}: {exc}", flush=True)
        chart = []
    artist_ids: list[tuple[int, str]] = []
    known_artist_ids: set[int] = set()
    for cand in chart:
        if cand.artist_id and int(cand.artist_id) not in known_artist_ids:
            known_artist_ids.add(int(cand.artist_id))
            artist_ids.append((int(cand.artist_id), cand.artist))
    rng.shuffle(chart)
    rng.shuffle(artist_ids)

    pool_fps: set[str] = set()
    pool_artist_counts: Counter[str] = Counter()
    chart_pool: list[TrackCandidate] = []

    def take(cand: TrackCandidate, bucket: list[TrackCandidate]) -> None:
        if not candidate_eligible(
            cand,
            blocked_artists=blocked_artists,
            blocked_artist_ids=blocked_artist_ids,
            blocked_fps=blocked_fps,
            seen_fps=seen_fps,
        ):
            return
        fp = fingerprint_key(cand.artist, cand.title)
        if fp in pool_fps:
            return
        artist_key = _clean_key(cand.artist)
        if pool_artist_counts[artist_key] >= max_per_artist:
            return
        pool_fps.add(fp)
        pool_artist_counts[artist_key] += 1
        bucket.append(cand)

    for cand in chart:
        take(cand, chart_pool)

    top_pool: list[TrackCandidate] = []
    usable_artists = [
        (aid, name) for aid, name in artist_ids if not artist_blocked(name, blocked_artists)
    ]
    artists_fetched = 0
    for aid, aname in usable_artists:
        total = len(chart_pool) + len(top_pool)
        if artists_fetched >= 4 and total >= min_candidates:
            break
        if artists_fetched >= 15:
            break
        artists_fetched += 1
        try:
            top = api_retry(
                f"top tracks {aname}",
                lambda aid=aid, aname=aname: deezer.artist_top_tracks(
                    aid, limit=8, discovery=f"deezer:genre:{gname}:{aname}"
                ),
                attempts=2,
            )
        except Exception as exc:  # noqa: BLE001 - keep mining other artists
            print(f"  [warn] top tracks failed for {aname} (genre {gname}): {exc}", flush=True)
            continue
        for cand in top:
            take(cand, top_pool)

    extra_pool: list[TrackCandidate] = []
    if len(chart_pool) + len(top_pool) < min_candidates:
        try:
            playlists = api_retry(
                f"playlist search {gname}",
                lambda: deezer.search_playlists(gname, limit=6),
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] playlist search failed for {gname}: {exc}", flush=True)
            playlists = []
        for pid, ptitle in playlists:
            if len(chart_pool) + len(top_pool) + len(extra_pool) >= min_candidates:
                break
            try:
                playlist_tracks = api_retry(
                    f"playlist tracks {ptitle}",
                    lambda pid=pid, ptitle=ptitle: deezer.playlist_tracks(
                        pid, limit=100, discovery=f"deezer:genre:{gname}:playlist:{ptitle}"
                    ),
                    attempts=2,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"  [warn] playlist tracks failed for {ptitle}: {exc}", flush=True)
                continue
            for cand in playlist_tracks:
                take(cand, extra_pool)
        if len(chart_pool) + len(top_pool) + len(extra_pool) < min_candidates:
            try:
                searched = api_retry(
                    f"track search {gname}",
                    lambda: deezer.search_tracks(gname, limit=50),
                )
            except Exception as exc:  # noqa: BLE001
                print(f"  [warn] track search failed for {gname}: {exc}", flush=True)
                searched = []
            for cand in searched:
                take(cand, extra_pool)

    rng.shuffle(top_pool)
    rng.shuffle(extra_pool)
    pools = [chart_pool, top_pool, extra_pool]
    mixed: list[TrackCandidate] = []
    for idx in range(max(map(len, pools), default=0)):
        for bucket in pools:
            if idx < len(bucket):
                mixed.append(bucket[idx])
    return deque(mixed)


def _store_preview(
    cand: TrackCandidate,
    out_dir: Path,
    state: DatasetState,
    lock: threading.Lock,
) -> tuple[bool, str]:
    try:
        audio_bytes = download_bytes(cand.preview_url, timeout=12.0, retries=2)
    except Exception as exc:  # noqa: BLE001
        return False, f"download:{exc}"
    digest = hashlib.sha256(audio_bytes).hexdigest()
    with lock:
        if digest in state.seen_hashes:
            return False, "dup-hash"
    try:
        waveform = decode_audio_bytes(audio_bytes, target_sr=SAMPLE_RATE)
    except Exception as exc:  # noqa: BLE001
        return False, f"decode:{exc}"
    duration = len(waveform) / SAMPLE_RATE
    if duration < MIN_PREVIEW_SEC:
        return False, f"short:{duration:.2f}s"
    if float(np.max(np.abs(waveform))) < 1e-4:
        return False, "silent"

    base = sanitize_filename(f"{cand.artist} - {cand.title}")
    ext = cand.preview_ext or ".mp3"
    with lock:
        if digest in state.seen_hashes:
            return False, "dup-hash"
        name = f"{base}{ext}"
        if name.casefold() in state.used_names or (out_dir / name).exists():
            name = f"{base}_{cand.source_id}{ext}"
        suffix = 1
        while name.casefold() in state.used_names or (out_dir / name).exists():
            suffix += 1
            name = f"{base}_{cand.source_id}_{suffix}{ext}"
        fd, tmp_name = tempfile.mkstemp(prefix=".dl_", suffix=ext, dir=out_dir)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(audio_bytes)
            os.replace(tmp_path, out_dir / name)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        state.seen_hashes.add(digest)
        state.used_names.add(name.casefold())
    return True, name


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="Mine balanced cold-start background negatives from Deezer genres."
    )
    parser.add_argument("--target", type=int, default=400, help="Number of tracks to write.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/train/neg"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-per-artist", type=int, default=2, help="Global cap on tracks per artist."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Select metadata only, no downloads."
    )
    args = parser.parse_args(argv)

    state = scan_dataset(args.data_dir, args.out)
    print(
        f"[scan] blocked_artists={len(state.blocked_artists)} "
        f"blocked_fps={len(state.blocked_fps)} existing_hashes={len(state.seen_hashes)} "
        f"existing_neg_fps={len(state.seen_fps)}",
        flush=True,
    )

    deezer = DeezerClient(min_interval=0.2)
    resolve_alias_blocks(deezer, state)
    genres = [(gid, name) for gid, name in deezer.list_genres() if name not in EXCLUDED_GENRE_NAMES]
    if not genres:
        print("[error] no Deezer genres available", file=sys.stderr)
        return 1
    print(f"[genres] {len(genres)}: {', '.join(name for _, name in genres)}", flush=True)

    rng = random.Random(args.seed)
    base_goal = args.target // len(genres)
    remainder = args.target % len(genres)
    goals = {gid: base_goal + (1 if idx < remainder else 0) for idx, (gid, _) in enumerate(genres)}

    queues: dict[int, deque[TrackCandidate]] = {}
    for gid, name in genres:
        min_pool = max(goals[gid] + 12, 20)
        try:
            queue = build_genre_queue(
                deezer,
                gid,
                name,
                min_candidates=min_pool,
                max_per_artist=args.max_per_artist,
                blocked_artists=state.blocked_artists,
                blocked_artist_ids=state.blocked_artist_ids,
                blocked_fps=state.blocked_fps,
                seen_fps=state.seen_fps,
                rng=rng,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] failed to build genre {name}: {exc}", flush=True)
            queue = deque()
        queues[gid] = queue
        print(f"[pool] {name:<18} candidates={len(queue)}", flush=True)

    if not args.dry_run:
        args.out.mkdir(parents=True, exist_ok=True)

    lock = threading.Lock()
    written_counts: Counter[int] = Counter()
    written_artists: Counter[str] = Counter(state.neg_artist_counts)
    in_flight_artists: Counter[str] = Counter()
    exhausted: set[int] = set()
    total_written = 0
    in_flight_total = 0
    failed_reasons: Counter[str] = Counter()

    def pop_candidate_locked(gid: int) -> TrackCandidate | None:
        queue = queues[gid]
        while queue:
            cand = queue.popleft()
            if not candidate_eligible(
                cand,
                blocked_artists=state.blocked_artists,
                blocked_artist_ids=state.blocked_artist_ids,
                blocked_fps=state.blocked_fps,
                seen_fps=state.seen_fps,
            ):
                continue
            artist_key = _clean_key(cand.artist)
            if written_artists[artist_key] + in_flight_artists[artist_key] >= args.max_per_artist:
                continue
            state.seen_fps.add(fingerprint_key(cand.artist, cand.title))
            in_flight_artists[artist_key] += 1
            return cand
        return None

    def process_candidate(gid: int, cand: TrackCandidate) -> None:
        nonlocal total_written, in_flight_total
        artist_key = _clean_key(cand.artist)
        try:
            if args.dry_run:
                ok, detail = True, f"{cand.artist} - {cand.title}"
            else:
                ok, detail = _store_preview(cand, args.out, state, lock)
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, f"error:{exc}"
        with lock:
            in_flight_total -= 1
            in_flight_artists[artist_key] -= 1
            if ok:
                total_written += 1
                written_artists[artist_key] += 1
                written_counts[gid] += 1
                prefix = "pick" if args.dry_run else f"{total_written}/{args.target}"
                print(f"  [{prefix}] {detail}", flush=True)
            else:
                failed_reasons[detail.split(":", 1)[0]] += 1
                print(f"  [skip] {cand.artist} - {cand.title}: {detail}", flush=True)

    def run_genre(gid: int, goal: int | None) -> None:
        nonlocal in_flight_total
        while True:
            with lock:
                if goal is not None and written_counts[gid] >= goal:
                    return
                if total_written + in_flight_total >= args.target:
                    return
                cand = pop_candidate_locked(gid)
                if cand is None:
                    exhausted.add(gid)
                    return
                in_flight_total += 1
            process_candidate(gid, cand)

    workers = max(1, args.workers)
    with ThreadPoolExecutor(max_workers=min(workers, len(genres))) as pool:
        futures = [pool.submit(run_genre, gid, goals[gid]) for gid, _ in genres]
        for future in as_completed(futures):
            future.result()

    if total_written < args.target:
        remaining = [gid for gid, _ in genres if gid not in exhausted]
        if remaining:
            with ThreadPoolExecutor(max_workers=min(workers, len(remaining))) as pool:
                futures = [pool.submit(run_genre, gid, None) for gid in remaining]
                for future in as_completed(futures):
                    future.result()

    print("\nDistribution:")
    for gid, name in sorted(genres, key=lambda item: item[1]):
        print(f"  {name:<18} {written_counts[gid]}")
    print(f"Total: {total_written}")
    if failed_reasons:
        print(f"Skipped: {dict(failed_reasons)}")
    return 0 if total_written > 0 or args.dry_run else 1


if __name__ == "__main__":
    raise SystemExit(main())
