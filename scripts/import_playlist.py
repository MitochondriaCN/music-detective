"""Bootstrap a flat dataset of 30-second previews from an Apple Music TSV or text playlist.

Writes audio files directly into ``--out`` as ``<Artist> - <Title>.{mp3,m4a}`` (flat layout,
no per-artist or per-track subdirectories). Safe to interrupt and re-run: already-downloaded
tracks are skipped automatically by normalized filename fingerprint and SHA-256 hash.

Usage:
    uv run python scripts/import_playlist.py playlist.txt --out data/train/pos
    uv run python scripts/import_playlist.py playlist.txt --dry-run --limit 20
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import os
import random
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sources import (  # noqa: E402
    DeezerClient,
    ITunesClient,
    TrackCandidate,
    download_bytes,
    parse_playlist_file,
    sanitize_filename,
    track_fingerprint,
)

AUDIO_SUFFIXES = {".mp3", ".m4a", ".aac", ".flac", ".wav", ".ogg", ".opus", ".wma"}


def _existing_fingerprints_and_hashes(out_dir: Path) -> tuple[set[str], set[str]]:
    fps: set[str] = set()
    hashes: set[str] = set()
    if not out_dir.is_dir():
        return fps, hashes
    for p in out_dir.iterdir():
        if not p.is_file() or p.suffix.lower() not in AUDIO_SUFFIXES:
            continue
        stem = p.stem
        if " - " in stem:
            a, t = stem.split(" - ", 1)
            fp = track_fingerprint(a, t)
        else:
            fp = track_fingerprint("", stem)
        if fp:
            fps.add(fp)
        with contextlib.suppress(OSError):
            hashes.add(hashlib.sha256(p.read_bytes()).hexdigest())
    return fps, hashes


def _fetch_one(
    row: dict[str, str],
    out_dir: Path,
    deezer: DeezerClient,
    itunes: ITunesClient,
    countries: tuple[str, ...],
    seen_hashes: set[str],
    write_lock: threading.Lock,
    *,
    dry_run: bool,
) -> tuple[str, str]:
    title = row["title"]
    artist = row["artist"]
    album = row.get("album", "")
    try:
        duration_sec = int(row.get("duration") or 0)
    except ValueError:
        duration_sec = 0
    label = f"{artist} - {title}" if artist else title

    dz_hit: tuple[TrackCandidate, float] | None = None
    dz_err: Exception | None = None
    try:
        dz_hit = deezer.find_best_track_scored(
            artist, title, album=album, duration_sec=duration_sec
        )
    except Exception as exc:
        dz_err = exc

    best_hit = dz_hit
    it_err: Exception | None = None
    # Cross-check iTunes whenever Deezer missed or returned a less-than-certain match
    if dz_hit is None or dz_hit[1] < 11.0:
        it_hit: tuple[TrackCandidate, float] | None = None
        try:
            it_hit = itunes.find_best_track_scored(
                artist, title, album=album, duration_sec=duration_sec, countries=countries
            )
        except Exception as exc:
            it_err = exc
        if it_hit is not None and (best_hit is None or it_hit[1] > best_hit[1]):
            best_hit = it_hit

    if best_hit is None:
        if it_err is not None:
            return "error", f"{label} ({it_err})"
        if dz_err is not None:
            return "error", f"{label} ({dz_err})"
        return "miss", label
    cand, match_score = best_hit

    if dry_run:
        return (
            "match",
            f"{label} -> [{match_score:.1f}] {cand.source}:{cand.source_id} "
            f"({cand.artist} - {cand.title}, {cand.duration_sec}s)",
        )

    audio_bytes = download_bytes(cand.preview_url, timeout=30.0, retries=3)
    digest = hashlib.sha256(audio_bytes).hexdigest()

    base_name = sanitize_filename(label)
    with write_lock:
        if digest in seen_hashes:
            return "dup", f"{label} (identical audio already saved)"
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / f"{base_name}{cand.preview_ext}"
        if target.exists():
            target = out_dir / f"{base_name}_{cand.source_id}{cand.preview_ext}"
        if target.exists():
            return "exists", target.name

        fd, tmp_name = tempfile.mkstemp(prefix=".dl_", suffix=cand.preview_ext, dir=out_dir)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(audio_bytes)
            os.replace(tmp_path, target)
            seen_hashes.add(digest)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
    return "ok", target.name


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Download flat 30s audio previews matching an Apple Music TSV or text playlist."
    )
    parser.add_argument(
        "playlist", type=Path, help="Path to Apple Music exported TSV or text file."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/train/pos"),
        help="Flat output directory for downloaded audio files.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum number of playlist tracks to process (0 = all).",
    )
    parser.add_argument(
        "--min-plays",
        type=int,
        default=0,
        help="Only import tracks with at least this many plays (for Apple Music TSVs).",
    )
    parser.add_argument(
        "--shuffle", action="store_true", help="Shuffle playlist order before limit."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed when --shuffle is set.")
    parser.add_argument(
        "--countries",
        default="tw,jp,us",
        help="iTunes fallback storefront countries (comma-separated).",
    )
    parser.add_argument("--workers", type=int, default=4, help="Concurrent download workers.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only resolve matches without downloading audio files.",
    )
    args = parser.parse_args(argv)

    if not args.playlist.is_file():
        print(f"playlist file not found: {args.playlist}", file=sys.stderr)
        return 1

    rows = parse_playlist_file(args.playlist)
    existing_fp, seen_hashes = _existing_fingerprints_and_hashes(args.out)

    unique_rows: list[dict[str, str]] = []
    seen_fp: set[str] = set()
    already_present = 0
    for row in rows:
        try:
            plays = int(row.get("plays") or 0)
        except ValueError:
            plays = 0
        if plays < args.min_plays:
            continue
        fp = track_fingerprint(row["artist"], row["title"])
        if fp and fp in seen_fp:
            continue
        if fp:
            seen_fp.add(fp)
        if not args.dry_run and fp and fp in existing_fp:
            already_present += 1
            continue
        unique_rows.append(row)

    if args.shuffle:
        random.Random(args.seed).shuffle(unique_rows)
    if args.limit > 0:
        unique_rows = unique_rows[: args.limit]

    print(
        f"Importing {len(unique_rows)} tracks from '{args.playlist}' -> '{args.out}' "
        f"(already_present={already_present}, dry_run={args.dry_run})",
        flush=True,
    )

    deezer = DeezerClient(min_interval=0.15)
    itunes = ITunesClient(min_interval=3.1)
    countries = tuple(c.strip() for c in args.countries.split(",") if c.strip()) or ("us",)
    write_lock = threading.Lock()

    stats = {"ok": 0, "match": 0, "exists": 0, "dup": 0, "miss": 0, "error": 0}
    missed: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [
            pool.submit(
                _fetch_one,
                row,
                args.out,
                deezer,
                itunes,
                countries,
                seen_hashes,
                write_lock,
                dry_run=args.dry_run,
            )
            for row in unique_rows
        ]
        for idx, fut in enumerate(as_completed(futures), 1):
            try:
                status, msg = fut.result()
            except Exception as exc:
                status, msg = "error", str(exc)
            stats[status] = stats.get(status, 0) + 1
            if status in {"miss", "error"}:
                missed.append(msg)
            if (
                idx % 25 == 0
                or idx == len(unique_rows)
                or status in {"miss", "error"}
                or args.dry_run
            ):
                print(f"  [{idx}/{len(unique_rows)}] [{status:>6}] {msg}", flush=True)

    print(f"Done: {stats}", flush=True)
    if missed:
        print(f"Missed/errored ({len(missed)}):")
        for m in missed[:50]:
            print(f"  - {m}")
        if len(missed) > 50:
            print(f"  ... and {len(missed) - 50} more")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
