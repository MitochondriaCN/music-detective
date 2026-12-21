"""Local web server for listening to and reviewing pending crawler tracks."""

from __future__ import annotations

import json
import mimetypes
import re
import threading
import urllib.parse
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .finalize import apply_finalize, plan_finalize
from .store import counts_for, load_items, load_state, save_state

UI_DIR = Path(__file__).resolve().parent / "ui"
DECISIONS = {"keep", "far", "drop", "skip", "none"}
RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


def idle_job() -> dict[str, Any]:
    return {
        "running": False,
        "phase": "idle",
        "completed": 0,
        "total": 0,
        "current": "",
        "started_at": None,
        "finished_at": None,
        "result": None,
        "error": None,
    }


def _guess_media_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".mp3":
        return "audio/mpeg"
    if ext in {".m4a", ".aac"}:
        return "audio/mp4"
    if ext == ".flac":
        return "audio/flac"
    if ext == ".wav":
        return "audio/wav"
    if ext == ".ogg":
        return "audio/ogg"
    if ext == ".opus":
        return "audio/opus"
    return mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def send_file_with_range(
    handler: BaseHTTPRequestHandler, file_path: Path, cache_control: str = "no-store"
) -> None:
    """Serve an audio/media file with HTTP Byte Range support for smooth browser seeking."""
    try:
        payload = file_path.read_bytes()
    except OSError:
        handler.send_error(HTTPStatus.NOT_FOUND)
        return

    total = len(payload)
    content_type = _guess_media_type(file_path)
    range_header = handler.headers.get("Range")
    if range_header:
        match = RANGE_RE.match(range_header.strip())
        if match:
            start_s, end_s = match.groups()
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else total - 1
            if start >= total or end < start:
                handler.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                handler.send_header("Content-Range", f"bytes */{total}")
                handler.end_headers()
                return
            end = min(end, total - 1)
            chunk = payload[start : end + 1]
            handler.send_response(HTTPStatus.PARTIAL_CONTENT)
            handler.send_header("Content-Type", content_type)
            handler.send_header("Accept-Ranges", "bytes")
            handler.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            handler.send_header("Content-Length", str(len(chunk)))
            handler.send_header("Cache-Control", cache_control)
            handler.end_headers()
            handler.wfile.write(chunk)
            return

    handler.send_response(HTTPStatus.OK)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Accept-Ranges", "bytes")
    handler.send_header("Content-Length", str(total))
    handler.send_header("Cache-Control", cache_control)
    handler.end_headers()
    handler.wfile.write(payload)


class ReviewServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        pending_root: Path,
        state_path: Path,
        out_root: Path,
        neg_root: Path,
    ) -> None:
        super().__init__(address, ReviewHandler)
        self.pending_root = pending_root.resolve()
        self.state_path = state_path
        self.out_root = out_root
        self.neg_root = neg_root
        self.items = load_items(self.pending_root)
        self.by_id = {item["tid"]: item for item in self.items}
        self.state = load_state(state_path)
        self.lock = threading.Lock()
        self.job_lock = threading.Lock()
        self.job = idle_job()

    def refresh_items(self) -> None:
        self.items = load_items(self.pending_root)
        self.by_id = {item["tid"]: item for item in self.items}

    def run_finalize(self, remove_skipped: bool) -> None:
        try:
            with self.lock:
                decisions = dict(self.state["decisions"])

            def progress(event: dict[str, Any]) -> None:
                with self.job_lock:
                    self.job.update(event)

            report = apply_finalize(
                decisions,
                self.pending_root,
                self.out_root,
                neg_root=self.neg_root,
                remove_skipped=remove_skipped,
                progress=progress,
            )
            with self.lock:
                self.refresh_items()
            with self.job_lock:
                self.job.update(
                    {
                        "running": False,
                        "phase": "done",
                        "current": "",
                        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
                        "result": report,
                        "error": None,
                    }
                )
        except Exception as exc:
            try:
                with self.lock:
                    self.refresh_items()
            except Exception:
                pass
            with self.job_lock:
                self.job.update(
                    {
                        "running": False,
                        "phase": "error",
                        "current": "",
                        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
                        "result": None,
                        "error": str(exc),
                    }
                )


class ReviewHandler(BaseHTTPRequestHandler):
    server: ReviewServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def send_bytes(self, payload: bytes, content_type: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_ui(self, name: str, content_type: str) -> None:
        try:
            payload = (UI_DIR / name).read_bytes()
        except OSError:
            self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, f"missing UI asset: {name}")
            return
        self.send_bytes(payload, content_type)

    def _resolve_pending_file(self, tid: str, filename: str, field: str) -> Path | None:
        item = self.server.by_id.get(tid)
        if item is None or not filename or item.get(field) != filename:
            return None
        file_path = self.server.pending_root / tid / filename
        try:
            resolved = file_path.resolve()
            resolved.relative_to(self.server.pending_root)
        except (OSError, ValueError):
            return None
        return resolved if resolved.is_file() else None

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path in {"/", "/index.html"}:
            self.send_ui("index.html", "text/html; charset=utf-8")
            return
        if path == "/style.css":
            self.send_ui("style.css", "text/css; charset=utf-8")
            return
        if path == "/app.js":
            self.send_ui("app.js", "text/javascript; charset=utf-8")
            return
        if path == "/api/items":
            with self.server.lock:
                self.server.refresh_items()
                decisions = dict(self.server.state["decisions"])
                snapshot = list(self.server.items)
            items = []
            for item in snapshot:
                record = decisions.get(item["tid"])
                decision = record.get("decision") if isinstance(record, dict) else None
                items.append({**item, "decision": decision})
            self.send_json({"items": items, "counts": counts_for(snapshot, decisions)})
            return
        if path == "/api/finalize":
            with self.server.lock:
                decisions = dict(self.server.state["decisions"])
            self.send_json(
                plan_finalize(
                    decisions,
                    self.server.pending_root,
                    self.server.out_root,
                    self.server.neg_root,
                )
            )
            return
        if path == "/api/finalize/status":
            with self.server.job_lock:
                job = dict(self.server.job)
            self.send_json(job)
            return
        if path.startswith("/audio/"):
            parts = path.split("/", 3)
            if len(parts) != 4:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            tid = urllib.parse.unquote(parts[2])
            filename = urllib.parse.unquote(parts[3])
            target = self._resolve_pending_file(tid, filename, "audio_file")
            if target is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            send_file_with_range(self, target)
            return
        if path.startswith("/cover/"):
            parts = path.split("/", 3)
            if len(parts) != 4:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            tid = urllib.parse.unquote(parts[2])
            filename = urllib.parse.unquote(parts[3])
            target = self._resolve_pending_file(tid, filename, "cover_file")
            if target is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            send_file_with_range(self, target, cache_control="public, max-age=3600")
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, TypeError):
            self.send_json({"error": "invalid JSON"}, HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/decision":
            tid = payload.get("tid")
            decision = payload.get("decision")
            if not isinstance(tid, str) or decision not in DECISIONS:
                self.send_json({"error": "invalid decision"}, HTTPStatus.BAD_REQUEST)
                return
            with self.server.job_lock:
                if self.server.job["running"]:
                    self.send_json({"error": "finalize is running"}, HTTPStatus.CONFLICT)
                    return
                with self.server.lock:
                    item = self.server.by_id.get(tid)
                    if item is None:
                        self.send_json({"error": "unknown track"}, HTTPStatus.NOT_FOUND)
                        return
                    if decision == "none":
                        self.server.state["decisions"].pop(tid, None)
                    else:
                        self.server.state["decisions"][tid] = {
                            "decision": decision,
                            "title": item["title"],
                            "artist": item["artist"],
                            "score": item["score"],
                            "margin": item["margin"],
                            "decided_at": datetime.now(UTC).isoformat(timespec="seconds"),
                        }
                    save_state(self.server.state_path, self.server.state)
                    counts = counts_for(self.server.items, self.server.state["decisions"])
            self.send_json({"decision": decision, "counts": counts})
            return

        if path == "/api/finalize":
            remove_skipped = bool(payload.get("remove_skipped", False))
            with self.server.job_lock:
                if self.server.job["running"]:
                    self.send_json({"error": "finalize already running"}, HTTPStatus.CONFLICT)
                    return
                self.server.job = {
                    **idle_job(),
                    "running": True,
                    "phase": "starting",
                    "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
                }
            thread = threading.Thread(
                target=self.server.run_finalize, args=(remove_skipped,), daemon=True
            )
            thread.start()
            self.send_json({"started": True})
            return

        self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys
    import webbrowser

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="Lightweight local review UI for listening to pending 30s music previews."
    )
    parser.add_argument("--pending", type=Path, default=Path("artifacts/crawler/pending"))
    parser.add_argument("--state", type=Path, default=Path("artifacts/review/review.json"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/train/pos"),
        help="Training pos directory for kept tracks.",
    )
    parser.add_argument(
        "--neg",
        type=Path,
        default=Path("data/train/neg"),
        help="Training neg directory for tracks marked far-off.",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the review page in a browser.")
    args = parser.parse_args(argv)

    args.pending.mkdir(parents=True, exist_ok=True)
    server = ReviewServer(
        (args.host, args.port),
        args.pending.resolve(),
        args.state,
        args.out,
        args.neg,
    )
    open_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    url = f"http://{open_host}:{args.port}/"
    print(f"loaded {len(server.items)} pending tracks from {args.pending}", flush=True)
    print(f"review: {url}", flush=True)
    print(f"state:  {args.state}", flush=True)
    print(f"pos:    {args.out}", flush=True)
    print(f"neg:    {args.neg}", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nreview stopped.", flush=True)
    finally:
        server.server_close()
    return 0
