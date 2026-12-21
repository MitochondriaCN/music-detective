"""30-second music preview sources (Deezer & iTunes) and playlist parsing helpers."""

from __future__ import annotations

import csv
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

USER_AGENT = "music-detective/0.1 (+local-personal-tool)"
AUDIO_SUFFIXES = {".mp3", ".m4a", ".aac", ".flac", ".wav", ".ogg", ".opus", ".wma"}
_TRACK_ID_SUFFIX_RE = re.compile(r"_(?:deezer|itunes)_\d+$")

_PAREN_NOISE_RE = re.compile(
    r"[\(\[\{][^\)\]\}]*"
    r"(?:remaster|deluxe|edition|version|mix|live|mono|stereo|feat\.?|ft\.?|bonus|single|ost|ver\.?)"
    r"[^\)\]\}]*[\)\]\}]",
    re.IGNORECASE,
)
_NON_WORD_RE = re.compile(r"[^\w]+", re.UNICODE)


@dataclass(frozen=True, slots=True)
class TrackCandidate:
    """Normalized metadata for a candidate track with a 30-second audio preview."""

    track_id: str
    source: str
    source_id: str
    title: str
    artist: str
    album: str
    year: str
    genre: str
    duration_sec: int
    preview_url: str
    preview_ext: str
    cover_url: str
    page_url: str
    discovery: str = ""
    artist_id: str = ""

    def fingerprint(self) -> str:
        return track_fingerprint(self.artist, self.title)

    def to_meta(self) -> dict[str, Any]:
        return asdict(self)


def normalize_text(text: str) -> str:
    cleaned = _PAREN_NOISE_RE.sub(" ", text or "")
    cleaned = _NON_WORD_RE.sub("", cleaned.lower())
    return cleaned


def track_fingerprint(artist: str, title: str) -> str:
    """Canonical deduplication key across remasters, compilations, and sources."""
    a = normalize_text(artist)
    t = normalize_text(title)
    if not t:
        return ""
    return f"{a}::{t}"


def sanitize_filename(name: str, max_len: int = 120) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" .")
    return (cleaned or "track")[:max_len]


def _read_text_auto(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("utf-16", errors="replace")


_JUNK_VERSION_RE = re.compile(
    r"\b(karaoke|tribute|instrumental|lullaby|8-bit|8bit|music box|piano version|cover)\b"
    r"|伴奏|纯音乐|钢琴版|卡拉OK",
    re.IGNORECASE,
)
_LIVE_VERSION_RE = re.compile(r"(\blive\b|现场|演唱会|演唱會|en vivo|ライヴ)", re.IGNORECASE)


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def _text_similarity_score(want: str, got: str) -> float:
    """Return 5.0 for exact match, 2.5 for substring (or CJK char overlap >=50%), else 0.0."""
    if not want or not got:
        return 0.0
    if want == got:
        return 5.0
    if want in got or got in want:
        return 2.5
    if _has_cjk(want) and _has_cjk(got):
        overlap = len(set(want) & set(got)) / max(1, len(set(want)))
        if overlap >= 0.5:
            return 2.5
    return 0.0


def score_track_match(
    cand: TrackCandidate,
    *,
    artist: str,
    title: str,
    album: str = "",
    duration_sec: int = 0,
    rank_idx: int = 0,
) -> float:
    """Score how accurately a preview candidate matches the requested playlist track."""
    want_title = normalize_text(title)
    want_artist = normalize_text(artist)
    want_album = normalize_text(album)

    t_score = _text_similarity_score(want_title, normalize_text(cand.title))
    a_score = _text_similarity_score(want_artist, normalize_text(cand.artist))

    # Must match at least title or artist (reject completely unrelated hits)
    if t_score == 0.0 and a_score == 0.0:
        return -10.0

    score = t_score + a_score

    # Album match bonus
    if want_album and cand.album:
        ca_alb = normalize_text(cand.album)
        if want_album == ca_alb or want_album in ca_alb or ca_alb in want_album:
            score += 2.5

    # Duration match is a strong disambiguator across namesakes, edits, and covers
    if duration_sec > 0 and cand.duration_sec > 0:
        diff = abs(duration_sec - cand.duration_sec)
        if diff <= 5:
            score += 4.0
        elif diff <= 15:
            score += 2.0
        elif diff <= 30:
            score += 0.5
        elif diff > 45:
            score -= 4.0

    # Penalize karaoke/instrumental/tribute/cover/live unless explicitly requested
    want_blob = f"{artist} {title} {album}"
    cand_blob = f"{cand.artist} {cand.title} {cand.album}"
    if _JUNK_VERSION_RE.search(cand_blob) and not _JUNK_VERSION_RE.search(want_blob):
        score -= 8.0
    if _LIVE_VERSION_RE.search(cand_blob) and not _LIVE_VERSION_RE.search(want_blob):
        score -= 2.5

    # Slight preference for higher-ranked search results as tie-breaker
    score += max(0.0, 0.8 - 0.1 * rank_idx)
    return score


def parse_playlist_file(path: Path) -> list[dict[str, str]]:
    """Parse an Apple Music exported TSV (UTF-16/UTF-8) or plain 'Artist - Title' file.

    Returns a list of dicts with keys: title, artist, album, genre, year, plays.
    """
    text = _read_text_auto(path).replace("\r\n", "\n").replace("\r", "\n")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return []

    first = lines[0]
    if "\t" in first:
        reader = csv.DictReader(lines, delimiter="\t", quoting=csv.QUOTE_NONE)
        rows: list[dict[str, str]] = []
        for row in reader:
            title = (row.get("名称") or row.get("Name") or row.get("title") or "").strip()
            artist = (row.get("艺人") or row.get("Artist") or row.get("artist") or "").strip()
            if not title:
                continue
            rows.append(
                {
                    "title": title,
                    "artist": artist,
                    "album": (row.get("专辑") or row.get("Album") or "").strip(),
                    "genre": (row.get("类型") or row.get("Genre") or "").strip(),
                    "year": (row.get("年份") or row.get("Year") or "").strip(),
                    "plays": (row.get("播放次数") or row.get("Plays") or "0").strip(),
                    "duration": (row.get("时长") or row.get("Time") or "").strip(),
                }
            )
        return rows

    # Fallback: plain text lines formatted as "Artist - Title" or "Title"
    rows = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if " - " in stripped:
            artist, title = stripped.split(" - ", 1)
            rows.append(
                {
                    "title": title.strip(),
                    "artist": artist.strip(),
                    "album": "",
                    "genre": "",
                    "year": "",
                    "plays": "0",
                    "duration": "",
                }
            )
        else:
            rows.append(
                {
                    "title": stripped,
                    "artist": "",
                    "album": "",
                    "genre": "",
                    "year": "",
                    "plays": "0",
                    "duration": "",
                }
            )
    return rows


def _read_audio_tags(path: Path) -> tuple[str, str]:
    """Read (artist, title) from audio metadata via PyAV, returning ('', '') on failure."""
    try:
        import av  # local import keeps sources.py lightweight when tags aren't needed

        with av.open(str(path)) as container:
            meta = {str(k).lower(): str(v).strip() for k, v in (container.metadata or {}).items()}
        artist = meta.get("artist") or meta.get("album_artist") or meta.get("albumartist") or ""
        title = meta.get("title") or ""
        return artist.strip(), title.strip()
    except Exception:
        return "", ""


def scan_audio_dir(directory: Path) -> list[dict[str, str]]:
    """Scan a local folder of audio files into track rows with artist and title.

    Supports both flat ``Artist - Title.<ext>`` layouts (such as ``data/train/pos`` or
    ``artifacts/crawler/liked``) and arbitrary nested music folders via embedded audio tags
    or parent subdirectory names.
    """
    if not directory.is_dir():
        return []
    rows: list[dict[str, str]] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in AUDIO_SUFFIXES:
            continue
        rel_parts = path.relative_to(directory).parts
        if any(part.startswith(".") for part in rel_parts):
            continue

        stem = _TRACK_ID_SUFFIX_RE.sub("", path.stem).strip()
        artist = ""
        title = stem
        if " - " in stem:
            artist, title = (part.strip() for part in stem.split(" - ", 1))

        if not artist:
            tag_artist, tag_title = _read_audio_tags(path)
            if tag_artist:
                artist = tag_artist
            if tag_title:
                title = tag_title

        if not artist and len(rel_parts) >= 2:
            artist = rel_parts[0].strip()

        if title or artist:
            rows.append({"artist": artist, "title": title})
    return rows


def download_bytes(url: str, *, timeout: float = 30.0, retries: int = 3) -> bytes:
    """Download raw bytes (audio preview or cover image) with simple retry/backoff."""
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
                if not data:
                    raise ValueError("Empty response body.")
                return data
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in {404, 410}:
                raise
            time.sleep(1.0 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}: {last_err}")


class RateLimitError(RuntimeError):
    """Raised when an upstream API rejects requests with 403/429 rate limiting."""


class _RateLimitedHTTP:
    """Thread-safe JSON GET helper with polite per-host pacing and bounded backoff."""

    def __init__(
        self, min_interval: float = 0.2, timeout: float = 15.0, cooldown_base: float = 4.0
    ) -> None:
        self.min_interval = min_interval
        self.timeout = timeout
        self.cooldown_base = cooldown_base
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def _acquire_slot(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                if now >= self._next_allowed:
                    self._next_allowed = now + self.min_interval
                    return
                wait = self._next_allowed - now
            time.sleep(min(wait, 1.0))

    def _push_cooldown(self, seconds: float) -> None:
        with self._lock:
            self._next_allowed = max(self._next_allowed, time.monotonic() + seconds)

    def get_json(self, url: str, retries: int = 3) -> dict[str, Any]:
        last_err: Exception | None = None
        rate_limited = False
        for attempt in range(retries):
            self._acquire_slot()
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "application/json",
                    "Accept-Language": "en-US,en;q=0.9",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in {429, 403}:
                    rate_limited = True
                    backoff = self.cooldown_base * (attempt + 1)
                    self._push_cooldown(backoff)
                    continue
                if exc.code in {500, 502, 503, 504}:
                    self._push_cooldown(2.0 * (attempt + 1))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                last_err = exc
                time.sleep(1.0 * (attempt + 1))
                continue

            # Deezer signals rate-limit inside JSON body as {"error": {"code": 4, ...}}
            err = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(err, dict) and err.get("code") == 4:
                rate_limited = True
                last_err = RateLimitError(f"API quota limit: {err.get('message', '')}")
                self._push_cooldown(self.cooldown_base * (attempt + 1))
                continue
            return payload if isinstance(payload, dict) else {}

        if rate_limited:
            raise RateLimitError(f"Rate limited on {url}: {last_err}")
        raise RuntimeError(f"GET failed for {url}: {last_err}")


class DeezerClient:
    """Public Deezer API client (no auth required, 30-second MP3 previews)."""

    BASE = "https://api.deezer.com"

    def __init__(self, min_interval: float = 0.2) -> None:
        self._http = _RateLimitedHTTP(min_interval=min_interval)

    @staticmethod
    def _parse_track(
        raw: dict[str, Any],
        *,
        discovery: str = "",
        default_genre: str = "",
        default_album: str = "",
        default_cover: str = "",
    ) -> TrackCandidate | None:
        preview = str(raw.get("preview") or "").strip()
        tid = raw.get("id")
        if not preview or not tid:
            return None
        artist_obj = raw.get("artist") if isinstance(raw.get("artist"), dict) else {}
        album_obj = raw.get("album") if isinstance(raw.get("album"), dict) else {}
        cover = (
            str(album_obj.get("cover_big") or album_obj.get("cover_medium") or "")
            or default_cover
            or str(artist_obj.get("picture_big") or "")
        )
        release = str(raw.get("release_date") or "")
        year = release[:4] if len(release) >= 4 and release[:4].isdigit() else ""
        return TrackCandidate(
            track_id=f"deezer_{tid}",
            source="deezer",
            source_id=str(tid),
            title=str(raw.get("title") or "").strip(),
            artist=str(artist_obj.get("name") or "").strip(),
            album=str(album_obj.get("title") or default_album).strip(),
            year=year,
            genre=default_genre,
            duration_sec=int(raw.get("duration") or 0),
            preview_url=preview,
            preview_ext=".mp3",
            cover_url=cover,
            page_url=str(raw.get("link") or f"https://www.deezer.com/track/{tid}"),
            discovery=discovery,
            artist_id=str(artist_obj.get("id") or ""),
        )

    def list_genres(self) -> list[tuple[int, str]]:
        data = self._http.get_json(f"{self.BASE}/genre").get("data", [])
        return [
            (int(g["id"]), str(g.get("name") or ""))
            for g in data
            if isinstance(g, dict) and int(g.get("id", -1)) > 0
        ]

    def genre_chart_tracks(
        self, genre_id: int, *, limit: int = 100, genre_name: str = ""
    ) -> list[TrackCandidate]:
        url = f"{self.BASE}/chart/{genre_id}/tracks?limit={limit}"
        items = self._http.get_json(url).get("data", [])
        out: list[TrackCandidate] = []
        for raw in items:
            if isinstance(raw, dict):
                cand = self._parse_track(
                    raw, discovery=f"deezer:chart:{genre_id}", default_genre=genre_name
                )
                if cand is not None:
                    out.append(cand)
        return out

    def genre_artists(self, genre_id: int, *, limit: int = 50) -> list[tuple[int, str]]:
        url = f"{self.BASE}/genre/{genre_id}/artists?limit={limit}"
        items = self._http.get_json(url).get("data", [])
        return [
            (int(a["id"]), str(a.get("name") or ""))
            for a in items
            if isinstance(a, dict) and a.get("id")
        ]

    def search_artist(self, name: str) -> tuple[int, str] | None:
        q = urllib.parse.quote(name.strip())
        if not q:
            return None
        items = self._http.get_json(f"{self.BASE}/search/artist?q={q}&limit=3").get("data", [])
        if not items:
            return None
        target = normalize_text(name)
        for item in items:
            if isinstance(item, dict) and normalize_text(str(item.get("name", ""))) == target:
                return int(item["id"]), str(item["name"])
        first = items[0]
        return int(first["id"]), str(first.get("name") or name)

    def search_artists(self, query: str, *, limit: int = 5) -> list[tuple[int, str]]:
        """Return candidate artists (id, name) for a free-text query."""
        q = urllib.parse.quote(query.strip())
        if not q:
            return []
        items = self._http.get_json(f"{self.BASE}/search/artist?q={q}&limit={limit}").get(
            "data", []
        )
        return [
            (int(item["id"]), str(item.get("name") or ""))
            for item in items
            if isinstance(item, dict) and item.get("id")
        ]

    def artist_top_tracks(
        self, artist_id: int, *, limit: int = 25, discovery: str = ""
    ) -> list[TrackCandidate]:
        url = f"{self.BASE}/artist/{artist_id}/top?limit={limit}"
        items = self._http.get_json(url).get("data", [])
        disc = discovery or f"deezer:artist:{artist_id}"
        out: list[TrackCandidate] = []
        for raw in items:
            if isinstance(raw, dict):
                cand = self._parse_track(raw, discovery=disc)
                if cand is not None:
                    out.append(cand)
        return out

    def artist_related(self, artist_id: int, *, limit: int = 20) -> list[tuple[int, str]]:
        url = f"{self.BASE}/artist/{artist_id}/related?limit={limit}"
        items = self._http.get_json(url).get("data", [])
        return [
            (int(a["id"]), str(a.get("name") or ""))
            for a in items
            if isinstance(a, dict) and a.get("id")
        ]

    def artist_radio(
        self, artist_id: int, *, limit: int = 40, discovery: str = ""
    ) -> list[TrackCandidate]:
        url = f"{self.BASE}/artist/{artist_id}/radio?limit={limit}"
        items = self._http.get_json(url).get("data", [])
        disc = discovery or f"deezer:artist_radio:{artist_id}"
        out: list[TrackCandidate] = []
        for raw in items:
            if isinstance(raw, dict):
                cand = self._parse_track(raw, discovery=disc)
                if cand is not None:
                    out.append(cand)
        return out

    def artist_albums(self, artist_id: int, *, limit: int = 12) -> list[tuple[int, str, str]]:
        """Return deduplicated (album_id, title, cover_url) entries for an artist."""
        url = f"{self.BASE}/artist/{artist_id}/albums?limit={limit}"
        items = self._http.get_json(url).get("data", [])
        out: list[tuple[int, str, str]] = []
        seen_titles: set[str] = set()
        for item in items:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            title = str(item.get("title") or "").strip()
            norm = normalize_text(title)
            if norm and norm in seen_titles:
                continue
            if norm:
                seen_titles.add(norm)
            cover = str(item.get("cover_big") or item.get("cover_medium") or "")
            out.append((int(item["id"]), title, cover))
        return out

    def album_tracks(
        self,
        album_id: int,
        *,
        limit: int = 30,
        discovery: str = "",
        album_title: str = "",
        cover_url: str = "",
    ) -> list[TrackCandidate]:
        url = f"{self.BASE}/album/{album_id}/tracks?limit={limit}"
        items = self._http.get_json(url).get("data", [])
        disc = discovery or f"deezer:album:{album_id}"
        out: list[TrackCandidate] = []
        for raw in items:
            if isinstance(raw, dict):
                cand = self._parse_track(
                    raw,
                    discovery=disc,
                    default_album=album_title,
                    default_cover=cover_url,
                )
                if cand is not None:
                    out.append(cand)
        return out

    def genre_radios(self, genre_id: int, *, limit: int = 10) -> list[tuple[int, str]]:
        url = f"{self.BASE}/genre/{genre_id}/radios?limit={limit}"
        items = self._http.get_json(url).get("data", [])
        return [
            (int(r["id"]), str(r.get("title") or ""))
            for r in items
            if isinstance(r, dict) and r.get("id")
        ]

    def radio_tracks(
        self, radio_id: int, *, limit: int = 40, discovery: str = ""
    ) -> list[TrackCandidate]:
        url = f"{self.BASE}/radio/{radio_id}/tracks?limit={limit}"
        items = self._http.get_json(url).get("data", [])
        disc = discovery or f"deezer:radio:{radio_id}"
        out: list[TrackCandidate] = []
        for raw in items:
            if isinstance(raw, dict):
                cand = self._parse_track(raw, discovery=disc)
                if cand is not None:
                    out.append(cand)
        return out

    def search_tracks(self, query: str, *, limit: int = 50) -> list[TrackCandidate]:
        q = urllib.parse.quote(query.strip())
        if not q:
            return []
        url = f"{self.BASE}/search?q={q}&limit={limit}"
        items = self._http.get_json(url).get("data", [])
        out: list[TrackCandidate] = []
        for raw in items:
            if isinstance(raw, dict):
                cand = self._parse_track(raw, discovery=f"deezer:q:{query}")
                if cand is not None:
                    out.append(cand)
        return out

    def search_playlists(self, query: str, *, limit: int = 10) -> list[tuple[int, str]]:
        q = urllib.parse.quote(query.strip())
        if not q:
            return []
        url = f"{self.BASE}/search/playlist?q={q}&limit={limit}"
        items = self._http.get_json(url).get("data", [])
        return [
            (int(p["id"]), str(p.get("title") or ""))
            for p in items
            if isinstance(p, dict) and p.get("id")
        ]

    def playlist_tracks(
        self, playlist_id: int, *, limit: int = 100, discovery: str = ""
    ) -> list[TrackCandidate]:
        url = f"{self.BASE}/playlist/{playlist_id}/tracks?limit={limit}"
        items = self._http.get_json(url).get("data", [])
        disc = discovery or f"deezer:playlist:{playlist_id}"
        out: list[TrackCandidate] = []
        for raw in items:
            if isinstance(raw, dict):
                cand = self._parse_track(raw, discovery=disc)
                if cand is not None:
                    out.append(cand)
        return out

    def find_best_track_scored(
        self,
        artist: str,
        title: str,
        *,
        album: str = "",
        duration_sec: int = 0,
    ) -> tuple[TrackCandidate, float] | None:
        clean_title = _PAREN_NOISE_RE.sub(" ", title or "").strip() or title
        query = f"{artist} {clean_title}".strip()
        candidates = self.search_tracks(query, limit=10)
        if not candidates and clean_title != title:
            candidates = self.search_tracks(f"{artist} {title}".strip(), limit=10)
        if not candidates:
            return None
        best: tuple[float, TrackCandidate] | None = None
        for idx, cand in enumerate(candidates):
            s = score_track_match(
                cand,
                artist=artist,
                title=title,
                album=album,
                duration_sec=duration_sec,
                rank_idx=idx,
            )
            if best is None or s > best[0]:
                best = (s, cand)
        if best is not None and best[0] >= 6.0:
            return best[1], best[0]
        return None

    def find_best_track(
        self,
        artist: str,
        title: str,
        *,
        album: str = "",
        duration_sec: int = 0,
    ) -> TrackCandidate | None:
        res = self.find_best_track_scored(artist, title, album=album, duration_sec=duration_sec)
        return res[0] if res is not None else None


class ITunesClient:
    """Public iTunes / Apple Music Search API client (no auth, 30-second M4A previews)."""

    BASE = "https://itunes.apple.com"

    def __init__(self, min_interval: float = 2.6) -> None:
        # Apple iTunes Search API enforces ~20 req/min per IP; pace safely with bounded backoff.
        self._http = _RateLimitedHTTP(min_interval=min_interval, cooldown_base=8.0)

    @staticmethod
    def _parse_track(
        raw: dict[str, Any], *, discovery: str = "", country: str = "us"
    ) -> TrackCandidate | None:
        if raw.get("wrapperType") != "track" or raw.get("kind") != "song":
            return None
        preview = str(raw.get("previewUrl") or "").strip()
        tid = raw.get("trackId")
        if not preview or not tid:
            return None
        artwork = str(raw.get("artworkUrl100") or "")
        if "100x100" in artwork:
            artwork = artwork.replace("100x100", "600x600")
        release = str(raw.get("releaseDate") or "")
        year = release[:4] if len(release) >= 4 and release[:4].isdigit() else ""
        return TrackCandidate(
            track_id=f"itunes_{tid}",
            source="itunes",
            source_id=str(tid),
            title=str(raw.get("trackName") or "").strip(),
            artist=str(raw.get("artistName") or "").strip(),
            album=str(raw.get("collectionName") or "").strip(),
            year=year,
            genre=str(raw.get("primaryGenreName") or "").strip(),
            duration_sec=int(round(int(raw.get("trackTimeMillis") or 0) / 1000.0)),
            preview_url=preview,
            preview_ext=".m4a",
            cover_url=artwork,
            page_url=str(raw.get("trackViewUrl") or ""),
            discovery=discovery or f"itunes:{country}",
            artist_id=str(raw.get("artistId") or ""),
        )

    def search_songs(
        self, term: str, *, country: str = "us", limit: int = 50
    ) -> list[TrackCandidate]:
        params = urllib.parse.urlencode(
            {"term": term.strip(), "entity": "song", "country": country, "limit": limit}
        )
        results = self._http.get_json(f"{self.BASE}/search?{params}").get("results", [])
        out: list[TrackCandidate] = []
        for raw in results:
            if isinstance(raw, dict):
                cand = self._parse_track(raw, discovery=f"itunes:{country}:{term}", country=country)
                if cand is not None:
                    out.append(cand)
        return out

    def lookup_artist_songs(
        self, artist_id: str | int, *, country: str = "us", limit: int = 50
    ) -> list[TrackCandidate]:
        params = urllib.parse.urlencode(
            {"id": str(artist_id), "entity": "song", "country": country, "limit": limit}
        )
        results = self._http.get_json(f"{self.BASE}/lookup?{params}").get("results", [])
        out: list[TrackCandidate] = []
        for raw in results:
            if isinstance(raw, dict):
                cand = self._parse_track(
                    raw, discovery=f"itunes:{country}:artist:{artist_id}", country=country
                )
                if cand is not None:
                    out.append(cand)
        return out

    def find_best_track_scored(
        self,
        artist: str,
        title: str,
        *,
        album: str = "",
        duration_sec: int = 0,
        countries: tuple[str, ...] = ("tw", "jp", "us"),
    ) -> tuple[TrackCandidate, float] | None:
        clean_title = _PAREN_NOISE_RE.sub(" ", title or "").strip() or title
        query = f"{artist} {clean_title}".strip()
        best_overall: tuple[float, TrackCandidate] | None = None
        for country in countries:
            candidates = self.search_songs(query, country=country, limit=8)
            for idx, cand in enumerate(candidates):
                s = score_track_match(
                    cand,
                    artist=artist,
                    title=title,
                    album=album,
                    duration_sec=duration_sec,
                    rank_idx=idx,
                )
                if best_overall is None or s > best_overall[0]:
                    best_overall = (s, cand)
            # Stop immediately once a storefront yields a valid match (saves rate-limit quota)
            if best_overall is not None and best_overall[0] >= 6.0:
                return best_overall[1], best_overall[0]
        return None

    def find_best_track(
        self,
        artist: str,
        title: str,
        *,
        album: str = "",
        duration_sec: int = 0,
        countries: tuple[str, ...] = ("tw", "jp", "us"),
    ) -> TrackCandidate | None:
        res = self.find_best_track_scored(
            artist,
            title,
            album=album,
            duration_sec=duration_sec,
            countries=countries,
        )
        return res[0] if res is not None else None
