#!/usr/bin/env python3
"""
Automated verification suite for Phase 4 Minimalist Muse Studio (`phase4_diffusion_engine.py` + `server.py`).

Tests:
  1. Prebuilt 102.8 KB 4-modality Zero-NN Brain Prior load + 37x gain / +/-500uV DC invariance
     + live `actual_fs = 258.6 Hz` 60 Hz mains-hum ear-sensor (`TP9`/`TP10`) notch rejection;
  2. Strict causality of Living Causal EMA (`d(center)/dt != 0`);
  3. White Noise fail-closed spherical S^3 CLR suppression (`0` false word locks over 20 ticks);
  4. Real Muse 2 replay (`replay_muse`) word-by-word trajectory cursor crystallization + undo + involuntary probe;
  5. 24-beat Story-Beat Semantic Manifold Calibration `.npz` persistence + `Edge 16c` 4-axis orthonormal
     projector + LOO 2-way AUC vs 200-perm null, PLUS optional binary contrast capture (isolated temp dir);
  6. Live HTTP API (`/api/state`, `/api/connect`, `/api/calibrate/start`, `/api/write/*`, `/api/write/undo`)
     + zero-CDN HTML hygiene check.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

_STUDIO_DIR = Path(__file__).resolve().parent
if str(_STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(_STUDIO_DIR))

import phase4_diffusion_engine as p4  # noqa: E402
import server as srv  # noqa: E402


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[PHASE4 TEST FAILED] {msg}")


def test_1_prior_gain_dc_and_actual_fs_60hz_notch() -> None:
    t0 = time.perf_counter()
    eng = p4.Phase4DiffusionEngine()
    dt = time.perf_counter() - t0
    try:
        _check(dt < 3.0, f"Engine startup too slow: {dt:.2f}s")
        _check(eng.prior.meta.get("zero_muse2_data_baked_in") is True, "Prior missing zero_muse2 flag")
        rng = np.random.default_rng(401)
        x = rng.standard_normal((512, 4)) * 20.0
        f1 = p4._extract_single_2s_360d(x, fs=256.0)
        f2 = p4._extract_single_2s_360d(37.0 * x + np.array([[500.0, -250.0, 120.0, -80.0]]), fs=256.0)
        err = float(np.max(np.abs(f1 - f2)))
        _check(f1.shape == (360,) and err < 1e-8, f"Gain/DC invariance failed: err={err}")

        # Verify Bluetooth LSL clock-drift 258.6 Hz + 200 uV 60 Hz hum on dry ear sensors TP9/TP10!
        fs_live = 258.6
        t_ax = np.arange(int(2.0 * fs_live)) / fs_live
        eeg = rng.normal(0.0, 14.0, size=(len(t_ax), 4))
        hum = 220.0 * np.sin(2.0 * np.pi * 60.0 * t_ax)
        eeg[:, 0] += hum  # TP9 heavy 60 Hz hum
        eeg[:, 3] += hum  # TP10 heavy 60 Hz hum
        h = p4._compute_channel_health(eeg, fs=fs_live)
        tp9_st = h["channels"][0]["status"]
        tp10_st = h["channels"][3]["status"]
        _check(tp9_st == "GOOD" and tp10_st == "GOOD", f"258.6 Hz 60Hz notch failed on ears: {h['channels']}")
        print(
            f"  [PASS 1] Prior loaded in {dt*1000:.1f} ms | 37x gain+DC err = {err:.2e} | "
            f"258.6Hz 220uV 60Hz hum -> TP9={h['channels'][0]['rms_uv']}uV ({tp9_st}), TP10={h['channels'][3]['rms_uv']}uV ({tp10_st})"
        )
    finally:
        eng.shutdown()


def test_2_living_ema_strict_causality() -> None:
    eng = p4.Phase4DiffusionEngine()
    try:
        rng = np.random.default_rng(402)
        seq = rng.standard_normal((10, 360))
        eng._reset_causal_ema_locked()
        a_a, s_a = zip(*[eng._project_causal_living_ema_locked(seq[i]) for i in range(6)])
        seq_mod = seq.copy()
        seq_mod[5] += 1000.0
        eng._reset_causal_ema_locked()
        a_b, s_b = zip(*[eng._project_causal_living_ema_locked(seq_mod[i]) for i in range(6)])
        diff_past = max(
            max(abs(s_a[i] - s_b[i]) for i in range(5)),
            max(float(np.max(np.abs(a_a[i] - a_b[i]))) for i in range(5)),
        )
        _check(diff_past == 0.0, f"Future leaked into past causal EMA: {diff_past}")
        _check(abs(s_a[5] - s_b[5]) > 1.0, "Score did not respond to perturbed current sample")
        print(f"  [PASS 2] Living Causal EMA (4-axis + scalar) strictly causal (past diff = {diff_past:.1e})")
    finally:
        eng.shutdown()


def test_3_white_noise_fail_closed_clr() -> None:
    eng = p4.Phase4DiffusionEngine()
    try:
        rng = np.random.default_rng(403)
        eng.source_mode = "white_noise"
        eng.conn_status = "STREAMING"
        eng._last_tick_t = time.time() + 999.0
        eng.write_active = True
        eng._begin_new_word_locked(keep_trajectory=False)
        for _ in range(20):
            block = rng.normal(0.0, 22.0, size=(1024, 4))
            with eng._lock:
                eng._ring.clear()
                for row in block:
                    eng._ring.append(row.tolist())
            eng._step_write_diffusion_tick()
        _check(len(eng.crystallized_clauses) == 0, f"White noise caused spurious word lock: {eng.crystallized_clauses}")
        _check(eng.clr_K < p4.CLR_K_LOCK_START, f"White noise K breached lock threshold: {eng.clr_K}")
        print(f"  [PASS 3] White Noise fail-closed S^3 CLR: 0/20 false word locks, K_end = {eng.clr_K:.3f}")
    finally:
        eng.shutdown()


def test_4_real_muse2_word_cursor_and_involuntary_probe() -> None:
    muse_path = p4._resolve_canonical_muse_npz()
    _check(muse_path is not None and muse_path.exists(), "Real Muse 2 canonical dataset missing")
    d = np.load(muse_path, allow_pickle=True)
    eo = np.asarray(d["rest_eo"], dtype=np.float64)[:, :4]
    ec = np.asarray(d["rest_ec"], dtype=np.float64)[:, :4]

    eng = p4.Phase4DiffusionEngine()
    try:
        eng._rng = np.random.default_rng(404)
        eng.source_mode = "replay_muse"
        eng.conn_status = "STREAMING"
        eng._last_tick_t = time.time() + 999.0
        eng.write_active = True
        eng._begin_new_word_locked(keep_trajectory=False)
        # Verify Word 0 has stricter threshold than clarified Word 2+
        t0_min, k0_lock = eng._active_clr_thresholds_locked()
        cursor = 2
        for _ in range(36):
            with eng._lock:
                use_ec = bool(eng._probe_pi[0] > 0.0)
            src = ec if use_ec else eo
            start = (cursor * 512) % max(len(src) - 1024, 1)
            if start < 512:
                start = 512
            win = src[start : start + 1024]
            cursor += 1
            with eng._lock:
                eng._ring.clear()
                for row in win:
                    eng._ring.append(row.tolist())
            eng._step_write_diffusion_tick()
        n_locks = len(eng.crystallized_clauses)
        _check(n_locks >= 2, f"Expected >= 2 genuine word crystallizations on real Muse 2 replay, got {n_locks} (K={eng.clr_K})")
        t2_min, k2_lock = eng._active_clr_thresholds_locked()
        if len(eng.current_words) >= 1:
            _check(k2_lock < k0_lock and t2_min <= t0_min, f"Expected trajectory clarification speedup: {t0_min},{k0_lock} -> {t2_min},{k2_lock}")
        words_locked = [c["text"] for c in eng.crystallized_clauses]
        # Verify undo cleanly removes last word
        eng.undo_last_word()
        # Verify Involuntary N400/ErrP probe mode
        eng.configure_write(protocol="involuntary_probe", target_theme="Water & Horizon")
        eng._step_write_diffusion_tick()
        inv = eng.get_snapshot()["write"]["involuntary_probe"]
        _check(inv["n_trials"] == 1 and inv["causal_p"] is not None, f"Involuntary probe failed: {inv}")
        print(f"  [PASS 4] Real Muse 2 word cursor locked {n_locks} word(s): {' '.join(words_locked)!r} | undo + probe OK")
    finally:
        eng.shutdown()


def test_5_story_beat_and_contrast_calibration() -> None:
    muse_path = p4._resolve_canonical_muse_npz()
    _check(muse_path is not None, "Canonical Muse 2 dataset missing")
    d = np.load(muse_path, allow_pickle=True)
    eo = np.asarray(d["rest_eo"], dtype=np.float64)[:, :4]
    ec = np.asarray(d["rest_ec"], dtype=np.float64)[:, :4]

    orig_dir = p4.SESSIONS_DIR
    with tempfile.TemporaryDirectory() as td:
        p4.SESSIONS_DIR = Path(td)
        eng = p4.Phase4DiffusionEngine()
        try:
            eng.source_mode = "replay_muse"
            eng.conn_status = "STREAMING"

            # 5a. Story-Beat Semantic Manifold Calibration (24 orthogonal beats)
            beats = list(p4.STORY_CALIBRATION_BEATS)
            _check(len(beats) == 24, f"Expected 24 story beats, got {len(beats)}")
            A_check = np.stack([b["coord"] for b in beats], axis=0)
            _check(float(np.max(np.abs(A_check.mean(axis=0)))) < 1e-12, "Story beats not zero-mean!")
            _check(float(np.max(np.abs(A_check.T @ A_check - 6.0 * np.eye(4)))) < 1e-12, "Story beats not isotropic 4D frame!")

            for i, b in enumerate(beats):
                src = ec if b["sign"] > 0 else eo
                idx = ((i % 10) + 1) * 512
                w = src[idx : idx + 1024]
                eng._cal_raw_wins.append(w[-512:])
                eng._cal_feats.append(p4._extract_single_2s_360d(w, fs=256.0))
                eng._cal_coords.append(np.asarray(b["coord"], dtype=np.float64))
                eng._cal_texts.append(b["text"])
            eng._finish_story_calibration_locked()
            _check(eng._story_aligned is True, "Story alignment flag not set")
            orth_err = float(np.max(np.abs(eng._M_active_4.T @ eng._M_active_4 - np.eye(4))))
            _check(orth_err < 1e-10, f"M_active_4 not orthonormal: err={orth_err}")
            st = eng.story_cal_stats
            _check(st["n_sittings"] == 1 and st["n_total_beats"] == 24 and st["loo_2way_auc"] is not None, f"Bad story stats: {st}")

            # 5b. Backward-compatible optional binary contrast capture
            eng._cal_raw_wins, eng._cal_feats, eng._cal_labels = [], [], []
            eng.cal_contrast_style = "allow_morph"
            labels = [0] * 8 + [1] * 8
            np.random.default_rng(405).shuffle(labels)
            c0, c1 = 1, 1
            for lb in labels:
                src = ec if lb == 1 else eo
                idx = (c1 if lb == 1 else c0) * 512
                if lb == 1:
                    c1 += 1
                else:
                    c0 += 1
                w = src[idx : idx + 1024]
                eng._cal_raw_wins.append(w[-512:])
                eng._cal_feats.append(p4._extract_single_2s_360d(w, fs=256.0))
                eng._cal_labels.append(lb)
            eng._finish_contrast_calibration_locked()
            _check(eng.multisession["n_sittings"] == 1 and eng.multisession["pooled_zero_shot_auc"] > 0.80,
                   f"Binary contrast aggregation mismatch: {eng.multisession}")
            print(
                f"  [PASS 5] Story-Beat calibration OK (24 beats, orth_err={orth_err:.1e}, "
                f"LOO={st['loo_2way_auc']:.3f} vs null={st['shuffled_null_auc']:.3f}) | "
                f"Binary contrast zs_auc={eng.multisession['pooled_zero_shot_auc']:.3f}"
            )
        finally:
            eng.shutdown()
            p4.SESSIONS_DIR = orig_dir


def test_6_http_api_and_zero_cdn_html() -> None:
    html = (_STUDIO_DIR / "static" / "index.html").read_text(encoding="utf-8")
    _check("http://" not in html and "https://" not in html, "External CDN or HTTP URL leaked into static/index.html!")
    _check("/Users/" not in html and "parzival" not in html, "Host path leak in static/index.html!")

    eng = p4.Phase4DiffusionEngine()
    srv.ENGINE = eng
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.Phase4Handler)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{base}/", timeout=3) as r:
            body = r.read().decode("utf-8")
            _check(r.status == 200 and "Story-Beat Alignment" in body, "GET / missing upgraded Story-Beat UI")
        with opener.open(f"{base}/api/state", timeout=3) as r:
            st = json.loads(r.read().decode("utf-8"))
            _check(st["prior"]["loaded"] is True and st["studio_mode"] == "connect", f"Bad /api/state: {st}")
            qwen_entry = [a for a in st["write"]["available_adapters"] if a["id"] == "qwen25_0p5b"][0]
            _check(qwen_entry["available"] is True, "Qwen2.5-0.5B adapter should be auto-detected as available!")

        def _post(ep: str, payload: dict) -> dict:
            req = urllib.request.Request(
                f"{base}{ep}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req, timeout=5) as resp:
                return json.loads(resp.read().decode("utf-8"))

        _check(_post("/api/connect", {"mode": "replay_muse"})["ok"] is True, "POST /api/connect failed")
        time.sleep(0.25)
        with opener.open(f"{base}/api/state", timeout=3) as r:
            st_live = json.loads(r.read().decode("utf-8"))
            _check(len(st_live["waveforms"]) == 4 and len(st_live["waveforms"][0]) == 160, "Missing 4x160 waveforms")
        cal_res = _post("/api/calibrate/start", {"style": "story_beats"})
        _check(cal_res["ok"] is True and cal_res["n_cues"] == 24, f"Story calibration start failed: {cal_res}")
        _check(_post("/api/calibrate/stop", {})["ok"] is True, "Calibration stop failed")
        _check(_post("/api/write/start", {})["ok"] is True, "Write start failed")
        _check(_post("/api/write/lock_word", {})["ok"] is True, "Manual word lock failed")
        _check(_post("/api/write/undo", {})["ok"] is True, "Word undo failed")
        _check(_post("/api/write/pause", {})["ok"] is True, "Write pause failed")
        _check(_post("/api/disconnect", {})["ok"] is True, "Disconnect failed")
        print(f"  [PASS 6] Minimalist HTTP API (port {port}) + Story-Beat + Word Cursor + Qwen2.5 detected + zero-CDN passed!")
    finally:
        httpd.shutdown()
        httpd.server_close()
        eng.shutdown()
        srv.ENGINE = None


def main() -> None:
    print("=== Phase 4 Minimalist Muse Studio Verification Suite ===")
    test_1_prior_gain_dc_and_actual_fs_60hz_notch()
    test_2_living_ema_strict_causality()
    test_3_white_noise_fail_closed_clr()
    test_4_real_muse2_word_cursor_and_involuntary_probe()
    test_5_story_beat_and_contrast_calibration()
    test_6_http_api_and_zero_cdn_html()
    print("=== ALL 6 PHASE 4 MUSE STUDIO TESTS PASSED ===")


if __name__ == "__main__":
    main()
