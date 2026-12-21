"""Continuously crawl 30-second music previews and keep only high-scoring candidates.

This crawler is fully decoupled from the training pipeline: it never reads or writes
``data/`` or model artifacts. All state and pending candidates live under
``artifacts/crawler/``:

    artifacts/crawler/
      state.json             # artist graph queue & visited artists
      seen.txt               # evaluated track IDs and normalized fingerprints
      pending/<track_id>/
        meta.json            # title, artist, album, score, margin, URLs
        preview.mp3/.m4a     # downloaded 30-second preview audio
        cover.jpg            # optional album artwork
      crawler.log            # mirrored run log

Discovery modes (can be combined):
- ``--seed-playlist /path/to/音乐.txt``: seed related-artist graph from an Apple Music TSV
  or ``Artist - Title`` text file (automatically skips tracks already in that playlist!).
- ``--artists "ZUTOMAYO,Genesis,Toto"``: explore these artists and walk their Deezer
  related-artist graph (prioritizing neighbors of artists that score well!).
- ``--genres 152,85,132,173``: crawl Deezer genre charts and genre artists.
- ``--keywords "city pop,math rock,game ost"``: search tracks and public playlists.
- If none of the above are specified, walks all Deezer genres automatically.

Usage:
    uv run python scripts/music_crawler.py --seed-playlist /path/to/音乐.txt
    uv run python scripts/music_crawler.py --artists "ZUTOMAYO,Genesis,Avicii" --threshold 0.70
    uv run python scripts/music_crawler.py --genres 152,85,173 --limit-tracks 20
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, deque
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
    default = {
        "visited_artists": [],
        "artist_queue": [],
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
        "--seed-playlist",
        type=Path,
        default=None,
        help="Apple Music TSV or text playlist to seed artist graph AND exclude owned tracks.",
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
        help="Comma-separated search keywords (searches tracks and public playlists).",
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
        default=3,
        help="Maximum BFS depth for Deezer related-artist expansion (default: 3).",
    )
    parser.add_argument(
        "--artist-tracks",
        type=int,
        default=15,
        help="Max top tracks fetched per artist (default: 15).",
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
) -> int:
    seen = load_seen(seen_path)
    seen_lock = threading.Lock()
    state = load_state(state_path)

    # Load excluded fingerprints from playlists so we discover NEW music
    seed_artists: list[str] = parse_csv_arg(args.artists)
    for pl_path, add_seeds in (
        (args.seed_playlist, True),
        (args.exclude_playlist, False),
    ):
        if pl_path is None:
            continue
        if not pl_path.is_file():
            print(f"[error] playlist not found: {pl_path}", flush=True)
            return 1
        rows = parse_playlist_file(pl_path)
        artist_counts: Counter[str] = Counter()
        for row in rows:
            fp = track_fingerprint(row["artist"], row["title"])
            if fp:
                seen.add(f"fp:{fp}")
            if add_seeds and row["artist"]:
                artist_counts[row["artist"]] += 1
        if add_seeds:
            # Prefer artists the user listens to most frequently
            for name, _ in artist_counts.most_common(80):
                if name not in seed_artists:
                    seed_artists.append(name)
        print(
            f"[playlist] loaded {len(rows)} tracks from {pl_path} "
            f"(excluded from re-discovery; seed_artists={len(seed_artists)})",
            flush=True,
        )

    print(
        f"[crawler] start | source={args.source} | threshold={args.threshold:.2f} | "
        f"workers={args.workers} | seen={len(seen)}",
        flush=True,
    )
    wait_for_server(args.server)
    print(f"[server] ready at {health_url(args.server)}", flush=True)

    deezer = DeezerClient()
    itunes = ITunesClient()
    countries = parse_csv_arg(args.countries) or ["us"]
    keywords = parse_csv_arg(args.keywords)
    genres = [int(g) for g in parse_csv_arg(args.genres)]

    # Build artist BFS queue from saved state + newly requested seed artists
    visited_artists: set[int] = {int(a) for a in state.get("visited_artists", [])}
    artist_queue: deque[tuple[int, str, int]] = deque(
        (int(item[0]), str(item[1]), int(item[2])) for item in state.get("artist_queue", [])
    )
    queued_artist_ids: set[int] = {item[0] for item in artist_queue}

    if args.source in {"deezer", "both"} and seed_artists:
        for name in seed_artists:
            try:
                found = deezer.search_artist(name)
            except Exception as exc:
                print(f"  [warn] artist lookup failed for '{name}': {exc}", flush=True)
                continue
            if found and found[0] not in visited_artists and found[0] not in queued_artist_ids:
                artist_queue.append((found[0], found[1], 0))
                queued_artist_ids.add(found[0])

    evaluated = 0
    kept = 0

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
                append_seen(seen_path, [cand.track_id, fp_key], seen_lock)
                color = OUTCOME_COLORS.get(outcome, "")
                print(
                    f"  {color}[{outcome:>4}]{ANSI_RESET} score={score:.4f} margin={margin:+.3f} "
                    f"| {cand.artist} - {cand.title} ({cand.track_id})",
                    flush=True,
                )
                results.append((cand, outcome, score))
        return results

    def persist_state() -> None:
        state["visited_artists"] = sorted(visited_artists)
        state["artist_queue"] = [[aid, name, depth] for aid, name, depth in artist_queue]
        save_state(state_path, state)

    # Phase 1: Keyword & playlist search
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

    # Phase 3: Deezer related-artist graph BFS (score-guided expansion!)
    if args.source in {"deezer", "both"} and artist_queue and not reached_limit():
        while artist_queue and not reached_limit():
            artist_id, artist_name, depth = artist_queue.popleft()
            if artist_id in visited_artists:
                continue
            visited_artists.add(artist_id)
            print(
                f"[source] deezer artist: {artist_name} (id={artist_id}, depth={depth})",
                flush=True,
            )
            try:
                tracks = deezer.artist_top_tracks(
                    artist_id,
                    limit=args.artist_tracks,
                    discovery=f"deezer:artist:{artist_name}",
                )
            except Exception as exc:
                print(f"  [warn] failed top tracks for {artist_name}: {exc}", flush=True)
                persist_state()
                continue

            outcomes = score_batch(tracks)
            hits = sum(1 for _, outcome, _ in outcomes if outcome == "high")

            # Expand related artists if at depth 0 (user seed) or if this artist yielded hits
            if depth < args.max_depth and (depth == 0 or hits > 0):
                try:
                    related = deezer.artist_related(artist_id, limit=15)
                except Exception:
                    related = []
                for rel_id, rel_name in related:
                    if rel_id not in visited_artists and rel_id not in queued_artist_ids:
                        if hits > 0:
                            # Prioritize neighbors of high-scoring artists at the front!
                            artist_queue.appendleft((rel_id, rel_name, depth + 1))
                        else:
                            artist_queue.append((rel_id, rel_name, depth + 1))
                        queued_artist_ids.add(rel_id)
            persist_state()

    # Phase 4: Deezer genre charts & genre artists (explicit --genres or fallback when no seeds)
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
                for aid, aname in deezer.genre_artists(gid, limit=25):
                    if reached_limit():
                        break
                    if aid in visited_artists:
                        continue
                    visited_artists.add(aid)
                    score_batch(
                        deezer.artist_top_tracks(
                            aid,
                            limit=min(10, args.artist_tracks),
                            discovery=f"deezer:genre:{gname}:{aname}",
                        )
                    )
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
