#!/usr/bin/env bash
# One command to play: builds the frontend if missing or stale, starts the server, opens the browser.
# Usage: scripts/play.sh [--port 8765] [--no-open]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PORT=8765
OPEN=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --no-open) OPEN=0; shift ;;
    *) echo "unknown arg $1"; exit 2 ;;
  esac
done
PY="${PYTHON:-$ROOT/.venv-rl/bin/python}"
[[ -x "$PY" ]] || { echo "Python venv not found at $PY (set PYTHON=...)"; exit 1; }
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

stale=0
if [[ ! -f web/dist/index.html ]]; then
  stale=1
elif [[ -n "$(find web/src web/index.html web/package.json web/vite.config.ts -newer web/dist/index.html -print -quit)" ]]; then
  stale=1
fi
if [[ $stale == 1 ]]; then
  command -v npm >/dev/null || { echo "npm not found; install Node.js (or use Docker, see README)"; exit 1; }
  echo "Building frontend..."
  (cd web && { [[ -d node_modules ]] || npm install --no-audit --no-fund; } && npm run build)
fi
[[ -f checkpoints/ppo_FINAL.pt ]] || echo "WARNING: checkpoints/ppo_FINAL.pt missing; L2 opponents will fail (bots still work)."

# Voices (Spec VA8): on by default since the VA8 default decision rerun of 2026-12-15 (docs/voice.md, "VA8 status"),
# where kokoro-sidecar passed the latency and prefetch gates with every MLX process capped. They need the TTS packages
# (requirements-tts.txt); without them, or with CATAN_TTS=off scripts/play.sh, the chat is text-only.
export CATAN_TTS="${CATAN_TTS:-off}"  # TTS is off by default (2026-12-16); opt in with CATAN_TTS=kokoro-sidecar scripts/play.sh

URL="http://127.0.0.1:$PORT/"
echo "Catanthropic holo table: $URL   (Ctrl-C to stop)"
if [[ $OPEN == 1 ]]; then
  ( for _ in $(seq 1 50); do
      curl -sf "${URL}api/meta" >/dev/null 2>&1 && { open "$URL" 2>/dev/null || xdg-open "$URL" 2>/dev/null || true; break; }
      sleep 0.2
    done ) &
fi
exec "$PY" -m catan_rl.web.app --port "$PORT"
