#!/usr/bin/env bash
set -euo pipefail

STUDIO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PM_ROOT="$(cd "$STUDIO_DIR/../../.." && pwd)"
WF_VENV_PY="${WAYFARING_VENV_PY:-$PM_ROOT/../../wayfaring/06_intelligence/coherence_lattice/.venv/bin/python}"
PM_VENV_PY="$PM_ROOT/.venv/bin/python"

if [[ -x "$WF_VENV_PY" ]]; then
  PY="$WF_VENV_PY"
else
  PY="$PM_VENV_PY"
fi

export DYLD_LIBRARY_PATH="/opt/homebrew/lib:${DYLD_LIBRARY_PATH:-}"
export PYTHONPATH="$PM_ROOT:${PYTHONPATH:-}"

PORT="${1:-8765}"
echo "Launching Muse Dynamic Calibration Studio with $PY on http://127.0.0.1:${PORT}/"
exec "$PY" "$STUDIO_DIR/server.py" --host 127.0.0.1 --port "$PORT"
