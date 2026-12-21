#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

ACTION="${1:-start}"
PORT="${2:-8000}"

show_health() {
  curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/health" 2>/dev/null
}

case "$ACTION" in
  status)
    if health="$(show_health)"; then
      echo "Running: http://127.0.0.1:${PORT}  ${health}"
    else
      echo "Stopped (port ${PORT} not responding)"
      exit 1
    fi
    ;;
  stop)
    pid="$(lsof -tiTCP:${PORT} -sTCP:LISTEN 2>/dev/null | head -n 1 || true)"
    if [[ -z "$pid" ]]; then
      echo "Already stopped"
      exit 0
    fi
    kill "$pid"
    sleep 0.8
    echo "Stopped (PID ${pid})"
    ;;
  restart)
    "$0" stop "$PORT" || true
    exec "$0" start "$PORT"
    ;;
  start)
    if show_health >/dev/null; then
      "$0" status "$PORT"
      exit 0
    fi
    echo "Starting music-detective server on http://127.0.0.1:${PORT} (Ctrl+C to stop) ..."
    exec uv run python -m src.server --host 127.0.0.1 --port "$PORT"
    ;;
  *)
    echo "Usage: $0 [start|stop|restart|status] [port]" >&2
    exit 2
    ;;
esac
