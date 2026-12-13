#!/usr/bin/env python3
"""
Minimalist Zero-Dependency Local HTTP + SSE Server for Muse Studio (Phase 4).

Default mode runs the calm Phase 4 Closed-Loop "Reading-as-Writing" Studio backed by
`UnifiedZeroNNBrainPrior` (`unified_zero_nn_brain_prior_v1.npz`) on `http://127.0.0.1:8765/`.
Pass `--legacy` to launch the legacy paginated calibration studio unchanged.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

_STUDIO_DIR = Path(__file__).resolve().parent
if str(_STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(_STUDIO_DIR))

from phase4_diffusion_engine import Phase4DiffusionEngine  # noqa: E402

STATIC_INDEX = _STUDIO_DIR / "static" / "index.html"
ENGINE: Optional[Phase4DiffusionEngine] = None


class Phase4Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, obj: Dict[str, Any], status: int = 200) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            return {}

    def do_GET(self) -> None:
        eng = ENGINE
        if eng is None:
            self._send_json({"ok": False, "error": "Engine not initialized"}, status=503)
            return
        path = self.path.split("?", 1)[0]

        if path in ("/", "/index.html"):
            html = STATIC_INDEX.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html)
            return

        if path == "/api/state":
            self._send_json(eng.get_snapshot())
            return

        if path == "/api/sessions":
            self._send_json(eng.multisession)
            return

        if path == "/api/stream":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            try:
                while True:
                    payload = f"data: {json.dumps(eng.get_snapshot())}\n\n".encode("utf-8")
                    self.wfile.write(payload)
                    self.wfile.flush()
                    time.sleep(0.125)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        self._send_json({"ok": False, "error": f"Not found: {path}"}, status=404)

    def do_POST(self) -> None:
        eng = ENGINE
        if eng is None:
            self._send_json({"ok": False, "error": "Engine not initialized"}, status=503)
            return
        path = self.path.split("?", 1)[0]
        data = self._read_json()
        try:
            if path == "/api/connect":
                res = eng.connect(
                    mode=str(data.get("mode", "live_lsl")),
                    auto_launch_muselsl=bool(data.get("auto_launch_muselsl", True)),
                )
                self._send_json(res)
            elif path == "/api/disconnect":
                eng.disconnect()
                self._send_json({"ok": True})
            elif path == "/api/mode":
                mode = str(data.get("mode", "connect"))
                if mode in ("connect", "calibrate", "write"):
                    with eng._lock:
                        eng.studio_mode = mode
                        if mode != "write":
                            eng.write_active = False
                        if mode != "calibrate":
                            eng.cal_active = False
                    self._send_json({"ok": True, "studio_mode": mode})
                else:
                    self._send_json({"ok": False, "error": f"Invalid mode: {mode}"}, status=400)
            elif path == "/api/calibrate/start":
                res = eng.start_contrast_calibration(
                    style=str(data.get("style", "story_beats")),
                    n_per_class=int(data.get("n_per_class", 12)),
                )
                self._send_json(res)
            elif path == "/api/calibrate/stop":
                self._send_json(eng.stop_contrast_calibration())
            elif path == "/api/write/start":
                self._send_json(eng.start_writing())
            elif path == "/api/write/pause":
                self._send_json(eng.pause_writing())
            elif path == "/api/write/reset":
                self._send_json(eng.reset_writing())
            elif path == "/api/write/undo":
                self._send_json(eng.undo_last_word())
            elif path in ("/api/write/next_clause", "/api/write/lock_word"):
                self._send_json(eng.force_next_clause())
            elif path == "/api/write/config":
                res = eng.configure_write(
                    adapter_id=data.get("adapter_id"),
                    protocol=data.get("protocol"),
                    target_theme=data.get("target_theme"),
                )
                self._send_json(res)
            else:
                self._send_json({"ok": False, "error": f"Unknown endpoint: {path}"}, status=404)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=500)


def main() -> None:
    global ENGINE
    ap = argparse.ArgumentParser(description="Muse Studio — Minimalist Phase 4 Reading-as-Writing")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--legacy", action="store_true", help="Serve preserved legacy paginated calibration UI at /legacy")
    args = ap.parse_args()

    if args.legacy:
        global STATIC_INDEX
        STATIC_INDEX = _STUDIO_DIR / "static" / "index_legacy.html"
        print("[MuseStudio] Legacy UI mode enabled (static/index_legacy.html).", flush=True)

    print("[MuseStudio] Loading 102.8 KB prebuilt 4-modality Zero-NN Brain Prior...", flush=True)
    ENGINE = Phase4DiffusionEngine()
    server = ThreadingHTTPServer((args.host, args.port), Phase4Handler)
    server.daemon_threads = True

    def _shutdown(sig: int, _frame: Any) -> None:
        print("\n[MuseStudio] Shutting down cleanly...", flush=True)
        if ENGINE is not None:
            ENGINE.shutdown()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print(f"[MuseStudio] Ready at http://{args.host}:{args.port}/ (Zero-NN Brain Prior · Phase 4)", flush=True)
    try:
        server.serve_forever()
    finally:
        if ENGINE is not None:
            ENGINE.shutdown()


if __name__ == "__main__":
    main()
