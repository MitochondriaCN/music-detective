"""Continuously crawl 30-second music previews and keep only high-scoring candidates.

This crawler is fully decoupled from the training pipeline: it never writes to ``data/``
or reads it unless explicitly passed via ``--seed-dir`` / ``--exclude-dir``. All crawler
state and pending candidates live under ``artifacts/crawler/``:

    artifacts/crawler/
      state.json             # priority artist queue, visited artists/radios & seed cache
      seen.txt               # evaluated track IDs and normalized fingerprints
      pending/<track_id>/
        meta.json            # title, artist, album, score, margin, URLs
        preview.mp3/.m4a     # downloaded 30-second preview audio
        cover.jpg            # optional album artwork
      crawler.log            # mirrored run log

Discovery modes (can be combined):
- ``--seed-dir data/train/pos`` (repeatable): extract seed artists from any local audio
  folder (via filename or audio tags) AND skip tracks already present there.
- ``--artists "ZUTOMAYO,Genesis,Toto"``: explore these artists and walk their Deezer
  related-artist graph + radio + deep albums guided by model scores.
- ``--genres 152,85,132,173``: probe Deezer genre charts, genre radios and artists,
  feeding every high-scoring track's artist straight into the score-guided graph.
- ``--seed-playlist /path/to/playlist.txt``: seed from a plain ``Artist - Title`` text
  file or Apple Music TSV while excluding listed tracks.
- ``--keywords "math rock,city pop"``: optional keyword track & playlist search.
- If none of the above are specified, probes all Deezer genres and expands hits.

Usage:
    uv run python scripts/music_crawler.py --seed-dir data/train/pos --threshold 0.85
    uv run python scripts/music_crawler.py --seed-dir artifacts/crawler/liked --threshold 0.85
    uv run python scripts/music_crawler.py --genres 152 --threshold 0.85
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import re
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sources import (  # noqa: E402
    DeezerClient,
    ITunesClient,
    TrackCandidate,
    download_bytes,
    parse_playlist_file,
    scan_audio_dir,
    track_fingerprint,
)

GIB = 1024**3
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
ANSI_RESET = "\x1b[0m"
OUTCOME_COLORS = {
    "high": "\x1b[1;32m",
    "low": "\x1b[90m",
    "skip": "\x1b[33m",
    "error": "\x1b[1;31m",
}


class ServerUnavailable(RuntimeError):
    """Raised when the local inference server cannot be reached or returns 5xx."""


class _ArtistQueue:
    """Deduplicated priority queue with per-root decay to avoid single-genre echo chambers.

    ``depth == 0`` entries are user seeds; ``depth >= 1`` entries are score-guided expansions
    tagged with their originating ``root_id``. Ranking subtracts a small penalty per prior
    expansion from the same root so one dense genre cluster cannot starve other styles.
    """

    ROOT_DECAY = 0.05

    def __init__(self, visited: set[int]) -> None:
        self._visited = visited
        # artist_id -> (name, depth, priority, seq, root_id)
        self._items: dict[int, tuple[str, int, float, int, int]] = {}
        self._root_pops: Counter[int] = Counter()
        self._seq = 0

    def __bool__(self) -> bool:
        return bool(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def has_seeds(self) -> bool:
        return any(depth == 0 for _, depth, _, _, _ in self._items.values())

    def push(
        self,
        artist_id: int,
        name: str,
        depth: int,
        priority: float,
        *,
        root_id: int | None = None,
    ) -> bool:
        """Insert or boost an unvisited artist. Returns True if newly added."""
        if artist_id <= 0 or artist_id in self._visited:
            return False
        rid = artist_id if root_id is None or root_id <= 0 else root_id
        existing = self._items.get(artist_id)
        if existing is not None:
            old_name, old_depth, old_prio, old_seq, old_root = existing
            new_prio = max(old_prio, priority)
            new_depth = min(old_depth, depth)
            new_root = old_root if old_depth == 0 else (rid if priority > old_prio else old_root)
            self._items[artist_id] = (old_name or name, new_depth, new_prio, old_seq, new_root)
            return False
        self._seq += 1
        self._items[artist_id] = (name, depth, priority, self._seq, rid)
        return True

    def _rank_key(self, aid: int) -> tuple[float, int, int]:
        _, depth, priority, seq, root_id = self._items[aid]
        eff_prio = priority - (self.ROOT_DECAY * self._root_pops[root_id] if depth > 0 else 0.0)
        return (eff_prio, -depth, -seq)

    def pop(self, *, prefer_seed: bool = False) -> tuple[int, str, int, float, int]:
        """Pop the next artist, optionally forcing a fresh depth-0 seed for diversity."""
        pool = (
            [aid for aid, item in self._items.items() if item[1] == 0]
            if prefer_seed
            else list(self._items)
        )
        if not pool:
            pool = list(self._items)
        best_id = max(pool, key=self._rank_key)
        name, depth, priority, _, root_id = self._items.pop(best_id)
        if depth > 0:
            self._root_pops[root_id] += 1
        return best_id, name, depth, priority, root_id

    def to_state(self) -> list[list[Any]]:
        ordered = sorted(self._items, key=self._rank_key, reverse=True)
        return [
            [
                aid,
                self._items[aid][0],
                self._items[aid][1],
                round(self._items[aid][2], 4),
                self._items[aid][4],
            ]
            for aid in ordered
        ]


class Tee:
    """Mirror stdout/stderr into a log file while stripping ANSI colors from disk."""

    def __init__(self, *streams: object) -> None:
        self.streams = streams
        self.colors = tuple(bool(getattr(stream, "isatty", lambda: False)()) for stream in streams)

    def write(self, data: str) -> int:
        for stream, color in zip(self.streams, self.colors, strict=True):
            text = data if color else ANSI_RE.sub("", data)
            try:
                stream.write(text)  # type: ignore[attr-defined]
            except Exception:
                continue
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            try:
                stream.flush()  # type: ignore[attr-defined]
            except Exception:
                continue


def health_url(server: str) -> str:
    if server.endswith("/predict"):
        return server[: -len("/predict")] + "/health"
    return server.rstrip("/") + "/health"


def wait_for_server(server: str, delay: float = 15.0) -> None:
    url = health_url(server)
    while True:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            print(f"  [server] not ready at {url}: {exc}; retry in {delay:.0f}s", flush=True)
        time.sleep(delay)


def score_audio(
    data: bytes, content_type: str, server: str, threshold: float
) -> tuple[float, float, int, float]:
    req = urllib.request.Request(
        f"{server}?threshold={threshold}",
        data=data,
        headers={"Content-Type": content_type},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        if exc.code >= 500:
            raise ServerUnavailable(f"HTTP {exc.code}") from exc
        raise ValueError(f"server rejected audio: HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ServerUnavailable(str(exc)) from exc

    return (
        float(payload["score"]),
        float(payload.get("margin", payload["score"])),
        int(payload.get("chunks", 1)),
        float(payload.get("duration_sec", 0.0)),
    )


def load_seen(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def append_seen(path: Path, keys: list[str], lock: threading.Lock) -> None:
    non_empty = [k for k in keys if k]
    if not non_empty:
        return
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            for k in non_empty:
                fh.write(k + "\n")


def load_state(path: Path) -> dict[str, Any]:
    default: dict[str, Any] = {
        "visited_artists": [],
        "artist_queue": [],
        "visited_radios": [],
        "resolved_artists": {},
        "genre_index": 0,
        "cycles": 0,
    }
    if not path.exists():
        return default
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {**default, **data}
    except (OSError, ValueError):
        pass
    return default


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def pending_usage(pending_root: Path) -> tuple[int, int]:
    """Return (track_dir_count, total_bytes) currently in pending/."""
    if not pending_root.is_dir():
        return 0, 0
    dirs = [p for p in pending_root.iterdir() if p.is_dir()]
    total_bytes = 0
    for d in dirs:
        for f in d.rglob("*"):
            if f.is_file():
                with contextlib.suppress(OSError):
                    total_bytes += f.stat().st_size
    return len(dirs), total_bytes


def parse_csv_arg(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def save_pending_track(
    pending_root: Path,
    candidate: TrackCandidate,
    audio_bytes: bytes,
    score: float,
    margin: float,
    chunks: int,
    duration_sec: float,
    *,
    fetch_cover: bool = True,
) -> Path:
    """Atomically write preview audio, optional cover art, and meta.json into pending/."""
    pending_root.mkdir(parents=True, exist_ok=True)
    target = pending_root / candidate.track_id
    if target.exists():
        return target

    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{candidate.track_id}.", dir=pending_root))
    try:
        audio_name = f"preview{candidate.preview_ext}"
        (tmp_dir / audio_name).write_bytes(audio_bytes)

        cover_name = ""
        if fetch_cover and candidate.cover_url:
            try:
                cover_data = download_bytes(candidate.cover_url, timeout=15.0, retries=2)
                cover_name = "cover.jpg"
                (tmp_dir / cover_name).write_bytes(cover_data)
            except Exception:
                cover_name = ""

        meta = {
            **candidate.to_meta(),
            "audio_file": audio_name,
            "cover_file": cover_name,
            "score": round(score, 6),
            "margin": round(margin, 6),
            "chunks": chunks,
            "preview_duration_sec": round(duration_sec, 2),
            "crawled_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        (tmp_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(tmp_dir, target)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return target


def evaluate_candidate(
    candidate: TrackCandidate,
    server: str,
    threshold: float,
    pending_root: Path,
    *,
    fetch_cover: bool = True,
) -> tuple[str, float, float]:
    """Download 30s preview, score via /predict, and save to pending/ if score >= threshold."""
    audio_bytes = download_bytes(candidate.preview_url, timeout=30.0, retries=3)
    ctype = "audio/mpeg" if candidate.preview_ext == ".mp3" else "audio/mp4"
    score, margin, chunks, duration = score_audio(audio_bytes, ctype, server, threshold)
    if score >= threshold:
        save_pending_track(
            pending_root,
            candidate,
            audio_bytes,
            score,
            margin,
            chunks,
            duration,
            fetch_cover=fetch_cover,
        )
        return "high", score, margin
    return "low", score, margin


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Crawl 30s music previews from Deezer / iTunes and keep high-scoring tracks."
    )
    parser.add_argument(
        "--server",
        default="http://127.0.0.1:8000/predict",
        help="Local music-detective /predict endpoint.",
    )
    parser.add_argument(
        "--source",
        choices=("deezer", "itunes", "both"),
        default="deezer",
        help="Preview source(s) to crawl (default: deezer).",
    )
    parser.add_argument(
        "--seed-dir",
        action="append",
        type=Path,
        default=[],
        help="Local audio folder (repeatable, e.g. data/train/pos or artifacts/crawler/liked) "
        "to seed the artist graph AND exclude owned tracks.",
    )
    parser.add_argument(
        "--exclude-dir",
        action="append",
        type=Path,
        default=[],
        help="Optional extra audio folder whose tracks should be skipped without seeding.",
    )
    parser.add_argument(
        "--seed-playlist",
        type=Path,
        default=None,
        help="Plain 'Artist - Title' text or Apple Music TSV playlist to seed AND exclude tracks.",
    )
    parser.add_argument(
        "--exclude-playlist",
        type=Path,
        default=None,
        help="Optional extra playlist whose tracks should be skipped.",
    )
    parser.add_argument(
        "--artists",
        default="",
        help="Comma-separated seed artist names to walk via related-artist graph.",
    )
    parser.add_argument(
        "--genres",
        default="",
        help="Comma-separated Deezer genre IDs (e.g. 152,85,132,173,113). Omit to auto-discover.",
    )
    parser.add_argument(
        "--keywords",
        default="",
        help="Comma-separated search keywords (optional; searches tracks and public playlists).",
    )
    parser.add_argument(
        "--countries",
        default="jp,tw,us",
        help="Comma-separated iTunes storefront country codes when using --source itunes/both.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.70,
        help="Minimum predicted score to keep a track in pending/ (default: 0.70).",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=4,
        help="Maximum BFS depth for Deezer related-artist expansion (default: 4).",
    )
    parser.add_argument(
        "--artist-tracks",
        type=int,
        default=15,
        help="Max top tracks fetched per artist (default: 15).",
    )
    parser.add_argument(
        "--deep-albums",
        type=int,
        default=3,
        help=("Max albums to scan for each artist with high-scoring tracks (0=off, default: 3)."),
    )
    parser.add_argument(
        "--no-radio",
        action="store_true",
        help="Disable Deezer artist radio and genre radio expansion.",
    )
    parser.add_argument(
        "--max-seed-artists",
        type=int,
        default=120,
        help="Max seed artists resolved from --seed-dir / --seed-playlist (0=all, default: 120).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Concurrent preview download & scoring threads (default: 3).",
    )
    parser.add_argument(
        "--max-pending-tracks",
        type=int,
        default=200,
        help="Stop once pending/ holds this many tracks (0 = unlimited, default: 200).",
    )
    parser.add_argument(
        "--max-pending-gb",
        type=float,
        default=2.0,
        help="Stop once pending/ reaches this size in GiB (0 = unlimited, default: 2.0).",
    )
    parser.add_argument(
        "--limit-tracks",
        type=int,
        default=0,
        help="Evaluate at most N tracks in this run (0 = unlimited, useful for smoke tests).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/crawler"),
        help="Crawler working directory (default: artifacts/crawler).",
    )
    parser.add_argument(
        "--no-cover",
        action="store_true",
        help="Skip downloading album cover images.",
    )
    parser.add_argument(
        "--reset-queue",
        action="store_true",
        help="Clear saved artist_queue before starting (keeps seen.txt, visited artists & cache).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_arg_parser().parse_args(argv)

    crawler_root: Path = args.out_dir
    pending_root = crawler_root / "pending"
    seen_path = crawler_root / "seen.txt"
    state_path = crawler_root / "state.json"
    log_path = crawler_root / "crawler.log"
    crawler_root.mkdir(parents=True, exist_ok=True)

    log_fh = log_path.open("a", encoding="utf-8")
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(orig_stdout, log_fh)  # type: ignore[assignment]
    sys.stderr = Tee(orig_stderr, log_fh)  # type: ignore[assignment]

    try:
        return _run_crawler(args, pending_root, seen_path, state_path)
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        log_fh.close()


def _run_crawler(
    args: argparse.Namespace,
    pending_root: Path,
    seen_path: Path,
    state_path: Path,
    *,
    deezer_client: DeezerClient | None = None,
    itunes_client: ITunesClient | None = None,
    wait_ready: bool = True,
) -> int:
    seen = load_seen(seen_path)
    seen_lock = threading.Lock()
    state = load_state(state_path)

    # Collect seed artists (with track frequency + sample title) and exclude owned tracks
    explicit_artists = parse_csv_arg(args.artists)
    artist_counts: Counter[str] = Counter()
    sample_titles: dict[str, str] = {}
    for name in explicit_artists:
        artist_counts[name] += 5

    def ingest_rows(rows: list[dict[str, str]], *, add_seeds: bool, label: str) -> None:
        local_artists = 0
        for row in rows:
            artist = (row.get("artist") or "").strip()
            title = (row.get("title") or "").strip()
            fp = track_fingerprint(artist, title)
            if fp:
                seen.add(f"fp:{fp}")
            if add_seeds and artist:
                if artist not in artist_counts:
                    local_artists += 1
                artist_counts[artist] += 1
                if title and artist not in sample_titles:
                    sample_titles[artist] = title
        print(
            f"[seed] loaded {len(rows)} tracks from {label} "
            f"(excluded from re-discovery; new_seed_artists={local_artists})",
            flush=True,
        )

    for dir_path in args.seed_dir:
        if not dir_path.is_dir():
            print(f"[error] seed directory not found: {dir_path}", flush=True)
            return 1
        ingest_rows(scan_audio_dir(dir_path), add_seeds=True, label=str(dir_path))

    for dir_path in args.exclude_dir:
        if not dir_path.is_dir():
            print(f"[error] exclude directory not found: {dir_path}", flush=True)
            return 1
        ingest_rows(scan_audio_dir(dir_path), add_seeds=False, label=str(dir_path))

    for pl_path, add_seeds in (
        (args.seed_playlist, True),
        (args.exclude_playlist, False),
    ):
        if pl_path is None:
            continue
        if not pl_path.is_file():
            print(f"[error] playlist not found: {pl_path}", flush=True)
            return 1
        ingest_rows(parse_playlist_file(pl_path), add_seeds=add_seeds, label=str(pl_path))

    ranked_seeds = artist_counts.most_common(
        args.max_seed_artists if args.max_seed_artists > 0 else None
    )
    seed_artists = [name for name, _ in ranked_seeds]

    print(
        f"[crawler] start | source={args.source} | threshold={args.threshold:.2f} | "
        f"workers={args.workers} | seen={len(seen)}",
        flush=True,
    )
    if wait_ready:
        wait_for_server(args.server)
        print(f"[server] ready at {health_url(args.server)}", flush=True)

    deezer = deezer_client or DeezerClient()
    itunes = itunes_client or ITunesClient()
    countries = parse_csv_arg(args.countries) or ["us"]
    keywords = parse_csv_arg(args.keywords)
    genres = [int(g) for g in parse_csv_arg(args.genres)]

    # Restore persistent graph state
    visited_artists: set[int] = {int(a) for a in state.get("visited_artists", [])}
    visited_radios: set[int] = {int(r) for r in state.get("visited_radios", [])}
    confirmed_hit_scores: dict[int, float] = {}
    resolved_artists: dict[str, list[Any] | None] = (
        dict(state.get("resolved_artists", {}))
        if isinstance(state.get("resolved_artists"), dict)
        else {}
    )
    artist_queue = _ArtistQueue(visited_artists)
    if args.reset_queue:
        dropped = len(state.get("artist_queue", []))
        state["artist_queue"] = []
        print(f"[crawler] cleared saved artist_queue ({dropped} queued artists)", flush=True)
    else:
        for item in state.get("artist_queue", []):
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            aid = int(item[0])
            aname = str(item[1])
            depth = int(item[2])
            prio = float(item[3]) if len(item) >= 4 else 0.0
            rid = int(item[4]) if len(item) >= 5 else aid
            artist_queue.push(aid, aname, depth, prio, root_id=rid)

    def persist_state() -> None:
        state["visited_artists"] = sorted(visited_artists)
        state["visited_radios"] = sorted(visited_radios)
        state["artist_queue"] = artist_queue.to_state()
        state["resolved_artists"] = resolved_artists
        save_state(state_path, state)

    # Resolve seed artists to Deezer artist IDs (cached across runs in state.json)
    if args.source in {"deezer", "both"} and ranked_seeds:
        uncached = sum(1 for name, _ in ranked_seeds if name not in resolved_artists)
        if uncached > 0:
            print(
                f"[seed] resolving {uncached} new seed artists on Deezer "
                f"({len(ranked_seeds) - uncached} cached)...",
                flush=True,
            )
        seed_order = list(ranked_seeds)
        if len(seed_order) > 1:
            random.shuffle(seed_order)
        newly_resolved = 0
        for name, _count in seed_order:
            if name in resolved_artists:
                cached = resolved_artists[name]
                found = (int(cached[0]), str(cached[1])) if cached else None
            else:
                found = None
                try:
                    found = deezer.search_artist(name)
                    if found is None and name in sample_titles:
                        hit = deezer.find_best_track(name, sample_titles[name])
                        if hit is not None and hit.artist_id.isdigit():
                            found = (int(hit.artist_id), hit.artist)
                except Exception as exc:
                    print(f"  [warn] artist lookup failed for '{name}': {exc}", flush=True)
                    continue
                resolved_artists[name] = [found[0], found[1]] if found else None
                newly_resolved += 1
                if newly_resolved % 20 == 0:
                    persist_state()
            if found is not None:
                # Shuffled order + uniform base priority gives all styles equal footing at depth 0
                artist_queue.push(found[0], found[1], 0, 0.50, root_id=found[0])
        if newly_resolved > 0 or args.reset_queue:
            persist_state()

    evaluated = 0
    kept = 0
    active_root_id = 0

    def reached_limit() -> bool:
        if args.limit_tracks > 0 and evaluated >= args.limit_tracks:
            print(f"[stop] reached --limit-tracks={args.limit_tracks}", flush=True)
            return True
        count, total_bytes = pending_usage(pending_root)
        if args.max_pending_tracks > 0 and count >= args.max_pending_tracks:
            print(
                f"[stop] pending reached {count} tracks (limit {args.max_pending_tracks})",
                flush=True,
            )
            return True
        if args.max_pending_gb > 0 and total_bytes >= args.max_pending_gb * GIB:
            used_gb = total_bytes / GIB
            print(
                f"[stop] pending reached {used_gb:.2f} GiB (limit {args.max_pending_gb:.2f})",
                flush=True,
            )
            return True
        return False

    def score_batch(candidates: list[TrackCandidate]) -> list[tuple[TrackCandidate, str, float]]:
        nonlocal evaluated, kept
        fresh: list[TrackCandidate] = []
        for cand in candidates:
            fp_key = f"fp:{cand.fingerprint()}" if cand.fingerprint() else ""
            if cand.track_id in seen or (fp_key and fp_key in seen):
                continue
            seen.add(cand.track_id)
            if fp_key:
                seen.add(fp_key)
            fresh.append(cand)
            if args.limit_tracks > 0 and evaluated + len(fresh) >= args.limit_tracks:
                break

        if not fresh:
            return []

        results: list[tuple[TrackCandidate, str, float]] = []
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            future_map = {
                pool.submit(
                    evaluate_candidate,
                    cand,
                    args.server,
                    args.threshold,
                    pending_root,
                    fetch_cover=not args.no_cover,
                ): cand
                for cand in fresh
            }
            for future in as_completed(future_map):
                cand = future_map[future]
                fp_key = f"fp:{cand.fingerprint()}" if cand.fingerprint() else ""
                try:
                    outcome, score, margin = future.result()
                except ServerUnavailable as exc:
                    print(f"  [error] server unavailable: {exc}; waiting...", flush=True)
                    if wait_ready:
                        wait_for_server(args.server)
                    continue
                except Exception as exc:
                    print(
                        f"  {OUTCOME_COLORS['error']}[error]{ANSI_RESET} "
                        f"{cand.artist} - {cand.title}: {exc}",
                        flush=True,
                    )
                    append_seen(seen_path, [cand.track_id], seen_lock)
                    continue

                evaluated += 1
                if outcome == "high":
                    kept += 1
                    # Score-guided feedback: any high-scoring Deezer track feeds its artist
                    # straight into the priority queue so the model steers discovery.
                    if (
                        args.source in {"deezer", "both"}
                        and cand.source == "deezer"
                        and cand.artist_id.isdigit()
                    ):
                        aid = int(cand.artist_id)
                        confirmed_hit_scores[aid] = max(confirmed_hit_scores.get(aid, 0.0), score)
                        hit_root = active_root_id or aid
                        if artist_queue.push(aid, cand.artist, 1, score, root_id=hit_root):
                            print(
                                f"  [queue] +{cand.artist} (id={aid}, priority={score:.3f})",
                                flush=True,
                            )
                append_seen(seen_path, [cand.track_id, fp_key], seen_lock)
                color = OUTCOME_COLORS.get(outcome, "")
                print(
                    f"  {color}[{outcome:>4}]{ANSI_RESET} score={score:.4f} margin={margin:+.3f} "
                    f"| {cand.artist} - {cand.title} ({cand.track_id})",
                    flush=True,
                )
                results.append((cand, outcome, score))
        return results

    def explore_artist(
        artist_id: int,
        artist_name: str,
        depth: int,
        priority: float,
        *,
        root_id: int,
        top_limit: int,
        expand_cold: bool = True,
    ) -> None:
        nonlocal active_root_id
        if artist_id in visited_artists or reached_limit():
            return
        visited_artists.add(artist_id)
        prev_root = active_root_id
        active_root_id = root_id or artist_id
        try:
            print(
                f"[source] deezer artist: {artist_name} "
                f"(id={artist_id}, depth={depth}, priority={priority:.2f})",
                flush=True,
            )
            try:
                tracks = deezer.artist_top_tracks(
                    artist_id,
                    limit=top_limit,
                    discovery=f"deezer:artist:{artist_name}",
                )
            except Exception as exc:
                print(f"  [warn] failed top tracks for {artist_name}: {exc}", flush=True)
                persist_state()
                return

            outcomes = score_batch(tracks)
            hit_scores = [score for _, outcome, score in outcomes if outcome == "high"]
            if artist_id in confirmed_hit_scores:
                hit_scores.append(confirmed_hit_scores[artist_id])

            # Deep-dive into albums and artist radio whenever this artist hits
            if hit_scores and not reached_limit():
                if args.deep_albums > 0:
                    try:
                        albums = deezer.artist_albums(artist_id, limit=max(6, args.deep_albums * 2))
                    except Exception as exc:
                        print(f"  [warn] failed albums for {artist_name}: {exc}", flush=True)
                        albums = []
                    for album_id, album_title, cover_url in albums[: args.deep_albums]:
                        if reached_limit():
                            break
                        print(
                            f"  [album] {artist_name} - {album_title} (id={album_id})",
                            flush=True,
                        )
                        try:
                            atracks = deezer.album_tracks(
                                album_id,
                                limit=25,
                                discovery=f"deezer:album:{artist_name}:{album_title}",
                                album_title=album_title,
                                cover_url=cover_url,
                            )
                        except Exception as exc:
                            print(f"  [warn] failed album {album_id}: {exc}", flush=True)
                            continue
                        for _, outcome, score in score_batch(atracks):
                            if outcome == "high":
                                hit_scores.append(score)

                if not args.no_radio and not reached_limit():
                    print(f"  [radio] artist mix: {artist_name}", flush=True)
                    try:
                        rtracks = deezer.artist_radio(
                            artist_id,
                            limit=30,
                            discovery=f"deezer:artist_radio:{artist_name}",
                        )
                        score_batch(rtracks)
                    except Exception as exc:
                        print(f"  [warn] failed radio for {artist_name}: {exc}", flush=True)

            # Expand related artists when this artist hit, or as a depth-0 seed fallback
            should_expand = depth < args.max_depth and (
                bool(hit_scores) or (expand_cold and depth == 0)
            )
            if should_expand and not reached_limit():
                try:
                    related = deezer.artist_related(artist_id, limit=10)
                except Exception:
                    related = []
                rel_prio = max(0.55, max(hit_scores) * 0.95) if hit_scores else 0.25
                for rel_id, rel_name in related:
                    artist_queue.push(rel_id, rel_name, depth + 1, rel_prio, root_id=active_root_id)
            persist_state()
        finally:
            active_root_id = prev_root

    def drain_artist_queue() -> None:
        if args.source not in {"deezer", "both"}:
            return
        expands_since_seed = 0
        while artist_queue and not reached_limit():
            # Every 2 score-guided expansions, force a jump to a fresh depth-0 seed so no
            # single genre cluster can monopolize the session.
            force_seed = expands_since_seed >= 2 and artist_queue.has_seeds()
            aid, aname, depth, prio, rid = artist_queue.pop(prefer_seed=force_seed)
            if depth == 0:
                expands_since_seed = 0
            else:
                expands_since_seed += 1
            explore_artist(
                aid,
                aname,
                depth,
                prio,
                root_id=rid,
                top_limit=args.artist_tracks,
                expand_cold=True,
            )

    # Phase 1: Optional keyword & playlist search (any hits feed artist_queue)
    if keywords and not reached_limit():
        for kw in keywords:
            if reached_limit():
                break
            print(f"[source] keyword: {kw}", flush=True)
            if args.source in {"deezer", "both"}:
                try:
                    score_batch(deezer.search_tracks(kw, limit=50))
                    for pl_id, pl_title in deezer.search_playlists(kw, limit=5):
                        if reached_limit():
                            break
                        print(f"  [playlist] {pl_title} (id={pl_id})", flush=True)
                        score_batch(
                            deezer.playlist_tracks(
                                pl_id, limit=60, discovery=f"deezer:playlist:{pl_title}"
                            )
                        )
                except Exception as exc:
                    print(f"  [warn] deezer keyword '{kw}' failed: {exc}", flush=True)
            if args.source in {"itunes", "both"} and not reached_limit():
                for country in countries:
                    if reached_limit():
                        break
                    try:
                        score_batch(itunes.search_songs(kw, country=country, limit=50))
                    except Exception as exc:
                        print(
                            f"  [warn] itunes keyword '{kw}' ({country}) failed: {exc}", flush=True
                        )

    # Phase 2: iTunes direct seed-artist lookup (great for Mandopop & indie J-Pop)
    if args.source in {"itunes", "both"} and seed_artists and not reached_limit():
        for name in seed_artists:
            if reached_limit():
                break
            print(f"[source] itunes artist: {name}", flush=True)
            for country in countries:
                if reached_limit():
                    break
                try:
                    score_batch(itunes.search_songs(name, country=country, limit=30))
                except Exception as exc:
                    print(f"  [warn] itunes artist '{name}' ({country}) failed: {exc}", flush=True)

    # Phase 3: Score-guided Deezer artist graph mining (top tracks + deep albums + radio + related)
    drain_artist_queue()

    # Phase 4: Deezer genre probes (charts + genre radios + artists), immediately expanding hits
    use_genres = bool(genres) or (not seed_artists and not keywords and args.source != "itunes")
    if args.source in {"deezer", "both"} and use_genres and not reached_limit():
        genre_list: list[tuple[int, str]]
        if genres:
            genre_list = [(gid, str(gid)) for gid in genres]
        else:
            try:
                genre_list = deezer.list_genres()
            except Exception as exc:
                print(f"  [warn] failed to fetch Deezer genres: {exc}", flush=True)
                genre_list = []

        start_idx = int(state.get("genre_index", 0)) % max(1, len(genre_list))
        for offset in range(len(genre_list)):
            if reached_limit():
                break
            idx = (start_idx + offset) % len(genre_list)
            gid, gname = genre_list[idx]
            print(f"[source] deezer genre: {gname} (id={gid})", flush=True)
            try:
                score_batch(deezer.genre_chart_tracks(gid, limit=50, genre_name=gname))
                drain_artist_queue()

                if not args.no_radio and not reached_limit():
                    for rid, rtitle in deezer.genre_radios(gid, limit=5):
                        if reached_limit():
                            break
                        if rid in visited_radios:
                            continue
                        visited_radios.add(rid)
                        print(f"  [radio] genre {gname}: {rtitle} (id={rid})", flush=True)
                        try:
                            score_batch(
                                deezer.radio_tracks(
                                    rid, limit=40, discovery=f"deezer:genre_radio:{gname}:{rtitle}"
                                )
                            )
                        except Exception as exc:
                            print(f"  [warn] radio {rid} failed: {exc}", flush=True)
                        persist_state()
                        drain_artist_queue()

                for aid, aname in deezer.genre_artists(gid, limit=40):
                    if reached_limit():
                        break
                    if aid in visited_artists:
                        continue
                    explore_artist(
                        aid,
                        aname,
                        depth=0,
                        priority=0.30,
                        root_id=aid,
                        top_limit=min(10, args.artist_tracks),
                        expand_cold=False,
                    )
                    drain_artist_queue()
            except Exception as exc:
                print(f"  [warn] genre {gid} failed: {exc}", flush=True)
            state["genre_index"] = (idx + 1) % max(1, len(genre_list))
            persist_state()

    persist_state()
    pending_count, pending_bytes = pending_usage(pending_root)
    print(
        f"[crawler] done | evaluated={evaluated} | kept={kept} | "
        f"pending={pending_count} tracks ({pending_bytes / (1024 * 1024):.1f} MiB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
