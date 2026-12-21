"""Local web server for browsing, playing, and editing dataset audio tracks."""

from __future__ import annotations

import json
import sys
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from scripts.review.server import send_file_with_range

from .ops import DatasetError, delete_track, list_tracks, move_track, resolve_track_path

UI_DIR = Path(__file__).resolve().parent / "ui"


class BrowseServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], data_dir: Path) -> None:
        super().__init__(address, BrowseHandler)
        self.data_dir = data_dir.resolve()
        self.lock = threading.Lock()


class BrowseHandler(BaseHTTPRequestHandler):
    server: BrowseServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def send_bytes(self, payload: bytes, content_type: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_json_body(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise DatasetError("无效的请求体长度", 400) from exc
        if length <= 0 or length > 2 * 1024 * 1024:
            raise DatasetError("请求体为空或过大", 400)
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise DatasetError("无效的 JSON 请求体", 400) from exc
        if not isinstance(data, dict):
            raise DatasetError("请求体必须为 JSON 对象", 400)
        return data

    def send_ui(self, name: str, content_type: str) -> None:
        try:
            payload = (UI_DIR / name).read_bytes()
        except OSError:
            self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, f"missing UI asset: {name}")
            return
        self.send_bytes(payload, content_type)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)
        if path in {"/", "/index.html"}:
            self.send_ui("index.html", "text/html; charset=utf-8")
            return
        if path == "/style.css":
            self.send_ui("style.css", "text/css; charset=utf-8")
            return
        if path == "/app.js":
            self.send_ui("app.js", "text/javascript; charset=utf-8")
            return
        if path == "/api/tracks":
            with self.server.lock:
                items, counts = list_tracks(self.server.data_dir)
            self.send_json({"items": items, "counts": counts})
            return
        if path == "/api/audio":
            split = query.get("split", [""])[0]
            label = query.get("label", [""])[0]
            rel_file = query.get("file", [""])[0]
            try:
                target = resolve_track_path(self.server.data_dir, split, label, rel_file)
            except DatasetError:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            send_file_with_range(self, target, cache_control="public, max-age=3600")
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        try:
            body = self.read_json_body()
            with self.server.lock:
                if path == "/api/track/delete":
                    result = delete_track(
                        self.server.data_dir,
                        str(body.get("split", "")),
                        str(body.get("label", "")),
                        str(body.get("file", "")),
                    )
                elif path == "/api/track/move":
                    result = move_track(
                        self.server.data_dir,
                        str(body.get("split", "")),
                        str(body.get("from_label", "")),
                        str(body.get("file", "")),
                        str(body.get("to_label", "")),
                    )
                else:
                    self.send_json({"error": "未知接口"}, status=HTTPStatus.NOT_FOUND)
                    return
        except DatasetError as exc:
            self.send_json({"error": exc.message}, status=exc.status)
            return
        except OSError as exc:
            self.send_json(
                {"error": f"文件操作失败: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return
        self.send_json(result)


def main(argv: list[str] | None = None) -> int:
    import argparse
    import webbrowser

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="Local web UI for browsing, playing, and editing dataset audio tracks."
    )
    parser.add_argument("--data", type=Path, default=Path("data"), help="Dataset root directory.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address.")
    parser.add_argument("--port", type=int, default=8766, help="Bind port.")
    parser.add_argument("--open", action="store_true", help="Open the page in a browser.")
    args = parser.parse_args(argv)

    if not args.data.is_dir():
        print(f"dataset root not found: {args.data}", file=sys.stderr)
        return 1

    server = BrowseServer((args.host, args.port), args.data)
    open_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    url = f"http://{open_host}:{args.port}/"
    print(f"dataset: {args.data}", flush=True)
    print(f"browse:  {url}", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbrowse stopped.", flush=True)
    finally:
        server.server_close()
    return 0
