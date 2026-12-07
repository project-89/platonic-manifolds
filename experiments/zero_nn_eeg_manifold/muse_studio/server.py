"""
Zero-Dependency Local HTTP + SSE Server for the Muse Dynamic Calibration Studio.

Runs cleanly with stdlib `ThreadingHTTPServer` on `http://127.0.0.1:8765/`.
Pushes 8 Hz live telemetry (Muse health, 4-ch oscilloscope waveforms, TouchID ring lock state,
reading page state, and live CC_dirJW_50K + Living Mind CLR readout) over Server-Sent Events (`/api/stream`).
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
from typing import Any, Dict

_STUDIO_DIR = Path(__file__).resolve().parent
if str(_STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(_STUDIO_DIR))

from muse_engine import MuseStudioEngine  # noqa: E402
from goc_live_metrics import compute_engine_goc_snapshot  # noqa: E402

STATIC_INDEX = _STUDIO_DIR / "static" / "index.html"
ENGINE: MuseStudioEngine | None = None


class StudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-poll logs; keep startup & errors clean
        return

    def _send_json(self, obj: Dict[str, Any], status: int = 200) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        body = self.rfile.read(length)
        try:
            return json.loads(body.decode("utf-8"))
        except Exception:
            return {}

    def do_GET(self) -> None:
        assert ENGINE is not None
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
            self._send_json(ENGINE.get_snapshot())
            return

        if path == "/api/goc_metrics":
            self._send_json(compute_engine_goc_snapshot(ENGINE))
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
                    snap = ENGINE.get_snapshot()
                    payload = f"data: {json.dumps(snap)}\n\n".encode("utf-8")
                    self.wfile.write(payload)
                    self.wfile.flush()
                    time.sleep(0.125)  # 8 Hz silky-smooth telemetry + oscilloscope
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        self._send_json({"ok": False, "error": f"Not found: {path}"}, status=404)

    def do_POST(self) -> None:
        assert ENGINE is not None
        path = self.path.split("?", 1)[0]
        data = self._read_json_body()
        try:
            if path == "/api/connect":
                res = ENGINE.connect(
                    mode=str(data.get("mode", "live_lsl")),
                    auto_launch_muselsl=bool(data.get("auto_launch_muselsl", True)),
                    replay_speed=float(data.get("replay_speed", 1.0)),
                )
                self._send_json(res)
            elif path == "/api/disconnect":
                ENGINE.disconnect()
                self._send_json({"ok": True})
            elif path == "/api/reset":
                res = ENGINE.reset_calibration(mode=str(data.get("calib_mode", "story")))
                self._send_json(res)
            elif path == "/api/load_text":
                res = ENGINE.load_custom_text(
                    raw_text=str(data.get("text", "")),
                    title=str(data.get("title", "Custom Reading Passage")),
                )
                self._send_json(res)
            elif path == "/api/start_rest":
                res = ENGINE.start_rest_calibration(duration_sec=float(data.get("duration_sec", 12.0)))
                self._send_json(res)
            elif path == "/api/finish_rest":
                res = ENGINE.finish_rest_calibration()
                self._send_json(res)
            elif path == "/api/start_calibration":
                res = ENGINE.start_calibration_reading()
                self._send_json(res)
            elif path == "/api/next_page":
                res = ENGINE.complete_current_page(skip=bool(data.get("skip", False)))
                self._send_json(res)
            elif path == "/api/warm_start":
                res = ENGINE.warm_start_from_canonical()
                self._send_json(res)
            elif path == "/api/load_saved":
                res = ENGINE.load_last_saved_session()
                self._send_json(res)
            elif path == "/api/blind_start":
                res = ENGINE.start_blind_test(
                    n_choices=int(data.get("n_choices", 2)),
                    secret_mode=bool(data.get("secret_mode", False)),
                    focus_sec=float(data.get("focus_sec", 6.0)),
                    reset_score=bool(data.get("reset_score", False)),
                    allow_unlocked_exploratory=bool(data.get("allow_unlocked_exploratory", False)),
                )
                self._send_json(res)
            elif path == "/api/blind_commit":
                res = ENGINE.commit_secret_thought(commitment_hash=str(data.get("commitment_hash", "")))
                self._send_json(res)
            elif path == "/api/blind_focus":
                res = ENGINE.begin_blind_focus()
                self._send_json(res)
            elif path == "/api/blind_next":
                res = ENGINE.next_blind_trial()
                self._send_json(res)
            elif path == "/api/blind_confirm":
                res = ENGINE.confirm_secret_thought(
                    actual_sector_id=str(data.get("sector_id", "")),
                    salt=data.get("salt"),
                )
                self._send_json(res)
            elif path == "/api/start_live":
                res = ENGINE.start_live_decode()
                self._send_json(res)
            elif path == "/api/toggle_clr":
                res = ENGINE.toggle_clr(enabled=bool(data.get("enabled", True)))
                self._send_json(res)
            elif path == "/api/save_session":
                res = ENGINE.save_session()
                self._send_json(res)
            else:
                self._send_json({"ok": False, "error": f"Unknown endpoint: {path}"}, status=404)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=500)


def main() -> None:
    global ENGINE
    ap = argparse.ArgumentParser(description="Coherence Lattice Muse Dynamic Calibration Studio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    print("[MuseStudio] Loading pure-physics 50,257-word CC_dirJW_50K oscillator atlas...")
    ENGINE = MuseStudioEngine()
    server = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    server.daemon_threads = True

    def _shutdown(sig: int, _frame: Any) -> None:
        print("\n[MuseStudio] Shutting down cleanly...")
        if ENGINE is not None:
            ENGINE.disconnect()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print(f"[MuseStudio] Ready at http://{args.host}:{args.port}/ (Zero NNs · Pure Coherence Physics)")
    try:
        server.serve_forever()
    finally:
        if ENGINE is not None:
            ENGINE.disconnect()


if __name__ == "__main__":
    main()
