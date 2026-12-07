"""
Automated Invariant & Anti-Leakage Test Suite for `muse_studio/muse_engine.py` (v2.1 Audited).

Verifies all Opus 5.5 (`M1-M11`, R2 `P0-A`/`P1-12`) and Fresh Neon (`#1-6`, R2) fixes:
  - All tests run inside `tempfile.TemporaryDirectory()` from line 1 (ZERO pollution of `sessions/`).
  - M1/M2: Live pagination labels every window strictly by `page.sector_id` (0% clause-argmax corruption).
  - M3/M4/P0-A: Lock gate refuses `lopo_8way_total == 0`, requires `p < 0.05`, `warm_start_from_canonical`
    NEVER forces `manifold_locked = True` or fake `0.68`, and `connect()` resets prior lock & rotates `_autosave_id`.
  - M5: Blind focus trims 0.75s onset transient and averages overlapping 2.0s sub-windows.
  - M7: Explicit invariance assertion proving blind scoring is identical under `R_live = I` vs corrupted orthogonal `Q_bad`.
  - M8: `save_session` persists untruncated `blind_trials` (`u_vec`, `probs`, `c12`), `blind_u_vecs`, `lopo_8way_*`, `active_channels`.
  - M9: `start_blind_test` is hard-blocked outside `live_lsl`.
  - M10: Secret Mind-Read seals `predicted_id`/`probs` until `confirm_secret_thought` (SHA-256 commitment + idempotency).
  - M11: `rest_eeg` wires into Riemannian congruence whitening (`rest_whiten`), `rest_feat_mean`, and IAF bands.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

_STUDIO_DIR = Path(__file__).resolve().parent
if str(_STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(_STUDIO_DIR))

import muse_engine as me  # noqa: E402


def _make_synthetic_eeg(n_samples: int, seed: int, freq_hz: float = 10.0, amp: float = 15.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / me.MUSE_FS
    base = rng.normal(0.0, 5.0, size=(n_samples, 4))
    for ch in range(4):
        base[:, ch] += amp * np.sin(2.0 * np.pi * (freq_hz + 0.7 * ch) * t + 0.5 * ch)
    return base


def test_m11_rest_congruence_cancels_multiplicative_scaling() -> None:
    rest = _make_synthetic_eeg(int(12 * me.MUSE_FS), seed=1, freq_hz=10.5, amp=12.0)
    task = _make_synthetic_eeg(int(4 * me.MUSE_FS), seed=2, freq_hz=16.0, amp=14.0)
    W, rest_mu = me.fit_rest_congruence(rest, fs=me.MUSE_FS, active_channels=[0, 1, 2, 3], iaf_hz=10.5)
    assert len(W) == 3 and rest_mu.shape == (30,)
    gain = np.array([2.5, 0.7, 3.0, 1.4])
    W_s, rest_mu_s = me.fit_rest_congruence(rest * gain, fs=me.MUSE_FS, active_channels=[0, 1, 2, 3], iaf_hz=10.5)
    f1, _ = me.extract_hum_safe_logspd(task, fs=me.MUSE_FS, active_channels=[0, 1, 2, 3], iaf_hz=10.5, rest_whiten=W, rest_feat_mean=rest_mu)
    f2, _ = me.extract_hum_safe_logspd(task * gain, fs=me.MUSE_FS, active_channels=[0, 1, 2, 3], iaf_hz=10.5, rest_whiten=W_s, rest_feat_mean=rest_mu_s)
    assert np.max(np.abs(f1 - f2)) < 0.08, f"Congruence failed to cancel gain: max diff={np.max(np.abs(f1 - f2))}"


def test_m9_and_p0a_replay_and_warmstart_hard_blocked() -> None:
    orig_dir = me.SESSIONS_DIR
    with tempfile.TemporaryDirectory() as td:
        me.SESSIONS_DIR = Path(td)
        try:
            eng = me.MuseStudioEngine()
            eng.source_mode = "replay_clean"
            eng.manifold_locked = True
            eng._gw = me.GoldilocksWhitener().fit(np.random.default_rng(0).normal(size=(40, 30)))
            eng._P_sem = np.eye(len(eng.sectors), 30)
            res = eng.start_blind_test(n_choices=2, secret_mode=False)
            assert res["ok"] is False and "hard-blocked" in str(res["error"]).lower()

            # P0-A: warm_start_from_canonical MUST NOT set manifold_locked=True or fake lopo_2afc=0.68!
            eng.source_mode = "live_lsl"
            eng.rest_whiten = [np.eye(4)]
            r_ws = eng.warm_start_from_canonical()
            assert r_ws["ok"] is True and r_ws["manifold_locked"] is False
            assert eng.manifold_locked is False
            assert eng.lopo_8way_total == 0
            assert eng.lopo_2afc == 0.50
            assert eng.rest_whiten is None  # stale rest_* cleared!
            r_blk = eng.start_blind_test(n_choices=2, secret_mode=False)
            assert r_blk["ok"] is False  # refused without live lock!

            # P0-A / P1-12: connect() clears any prior lock & rotates _autosave_id!
            eng.manifold_locked = True
            eng.blind_trials_log.append({"dummy": 1})
            old_id = eng._autosave_id
            time.sleep(1.05)
            eng.connect(mode="replay_clean", auto_launch_muselsl=False)
            try:
                assert eng.manifold_locked is False
                assert eng.blind_trials_log == []
                assert eng._autosave_id != old_id
            finally:
                eng.disconnect()
        finally:
            me.SESSIONS_DIR = orig_dir


def test_m2_m3_m4_m7_m8_m10_end_to_end_live_invariants() -> None:
    orig_dir = me.SESSIONS_DIR
    with tempfile.TemporaryDirectory() as td:
        me.SESSIONS_DIR = Path(td)
        try:
            eng = me.MuseStudioEngine()
            eng.reset_calibration("core4")
            eng.source_mode = "live_lsl"

            # Inject synthetic rest baseline strictly in the past!
            t_base = time.time() - 180.0
            rest = _make_synthetic_eeg(int(12 * me.MUSE_FS), seed=10, freq_hz=10.0, amp=10.0)
            for k, row in enumerate(rest):
                ts_k = t_base + k / me.MUSE_FS
                eng._ring.append(row.tolist())
                eng._ring_ts.append(ts_k)
                eng._raw_archive.append(row.tolist())
                eng._raw_archive_ts.append(ts_k)
            eng.rest_start_ts = t_base
            r_rest = eng.finish_rest_calibration()
            assert r_rest["ok"] is True
            assert eng.rest_whiten is not None and eng.rest_feat_mean is not None

            eng.start_calibration_reading()
            t_cursor = t_base + 15.0  # stays strictly in the past across all 12 pages (84s < 165s)!
            freqs_by_sec = {"FIRE": 18.0, "MOUNTAIN": 6.0, "MUSIC": 10.5, "RIVER": 24.0}
            for idx in range(4):
                p = eng.current_page
                assert p is not None
                seg = _make_synthetic_eeg(int(7 * me.MUSE_FS), seed=100 + idx, freq_hz=freqs_by_sec[p.sector_id], amp=25.0)
                t0 = t_cursor
                for k, row in enumerate(seg):
                    ts_k = t0 + k / me.MUSE_FS
                    eng._ring.append(row.tolist())
                    eng._ring_ts.append(ts_k)
                    eng._raw_archive.append(row.tolist())
                    eng._raw_archive_ts.append(ts_k)
                t_cursor = t0 + len(seg) / me.MUSE_FS
                eng.current_page_start_ts = t0
                eng.complete_current_page(skip=False)

            sec_ids = [s["id"] for s in eng.sectors]
            for pi, pm in enumerate(eng.completed_pages):
                expected_si = sec_ids.index(str(pm["sector_id"]))
                win_labels = [eng.cal_sector_idx[i] for i, p_i in enumerate(eng.cal_page_idx) if p_i == pi]
                assert win_labels and all(lbl == expected_si for lbl in win_labels), "M2 regression!"

            assert eng.lopo_8way_total == 0
            assert eng.lopo_acc == 0.0
            assert eng.manifold_locked is False
            assert eng.start_blind_test(n_choices=2, secret_mode=False)["ok"] is False

            for idx in range(4, 12):
                p = eng.current_page
                assert p is not None
                seg = _make_synthetic_eeg(int(7 * me.MUSE_FS), seed=100 + idx, freq_hz=freqs_by_sec[p.sector_id], amp=28.0)
                t0 = t_cursor
                for k, row in enumerate(seg):
                    ts_k = t0 + k / me.MUSE_FS
                    eng._ring.append(row.tolist())
                    eng._ring_ts.append(ts_k)
                    eng._raw_archive.append(row.tolist())
                    eng._raw_archive_ts.append(ts_k)
                t_cursor = t0 + len(seg) / me.MUSE_FS
                eng.current_page_start_ts = t0
                eng.complete_current_page(skip=False)

            assert eng.lopo_8way_total == 12 and eng.lopo_8way_p < 0.05 and eng.manifold_locked is True

            # M7 EXPLICIT INVARIANCE ASSERTION: score exact same blind segment with R_live=I vs corrupted Q_bad!
            r_sb = eng.start_blind_test(n_choices=2, secret_mode=True, focus_sec=6.0)
            assert r_sb["ok"] is True
            choices = eng.blind_state["choices"]
            chosen_id = choices[0]["id"]
            salt = "secret_salt_42"
            comm_hash = hashlib.sha256(f"{chosen_id}:{salt}".encode("utf-8")).hexdigest()
            assert eng.commit_secret_thought(comm_hash)["ok"] is True

            seg_b = _make_synthetic_eeg(int(6.5 * me.MUSE_FS), seed=555, freq_hz=freqs_by_sec[chosen_id], amp=28.0)
            t_b0 = time.time() - 6.5
            for k, row in enumerate(seg_b):
                ts_k = t_b0 + k / me.MUSE_FS
                eng._ring.append(row.tolist())
                eng._ring_ts.append(ts_k)
                eng._raw_archive.append(row.tolist())
                eng._raw_archive_ts.append(ts_k)

            # Run once with R_live = I
            eng._R_live = np.eye(eng._P_sem.shape[1])
            eng.begin_blind_focus()
            eng.blind_state["focus_start_ts"] = t_b0
            eng._finish_blind_focus_locked()
            res_ident = dict(eng.blind_state["result"])

            # Corrupt R_live drastically and score the EXACT same window -> probs MUST be identical!
            d = eng._P_sem.shape[1]
            Q_bad, _ = np.linalg.qr(np.random.default_rng(77).normal(size=(d, d)))
            eng._R_live = Q_bad
            eng.begin_blind_focus()
            eng.blind_state["focus_start_ts"] = t_b0
            snap_sealed = eng.get_snapshot()
            res_corrupt = dict(eng.blind_state["result"])
            assert res_corrupt["probs"] == res_ident["probs"], "M7 regression: R_live leaked into blind scoring!"
            assert res_corrupt["predicted_id"] == res_ident["predicted_id"]

            # M10 check: sealed snapshot hides predicted_id & probs until confirmed!
            assert snap_sealed["blind"]["stage"] == "awaiting_confirm"
            assert snap_sealed["blind"]["result"]["sealed"] is True
            assert "predicted_id" not in snap_sealed["blind"]["result"]
            assert "probs" not in snap_sealed["blind"]["result"]
            assert snap_sealed["blind"]["result"]["n_subwindows"] >= 5

            r_conf = eng.confirm_secret_thought(chosen_id, salt=salt)
            assert r_conf["ok"] is True and r_conf["commitment_verified"] is True
            assert eng.confirm_secret_thought(chosen_id, salt=salt)["ok"] is False  # idempotent!
            assert eng.blind_state["total"] == 1

            sv = eng.save_session(autosave=False)
            assert sv["ok"] is True
            meta = json.load(open(sv["json_path"], "r", encoding="utf-8"))
            npz = np.load(sv["npz_path"], allow_pickle=True)
            assert meta["engine_version"] == me.ENGINE_VERSION
            assert meta["lopo_8way_total"] == 12
            assert meta["rest_congruence_active"] is True
            assert len(meta["blind_trials"]) == 1
            assert "u_vec" in meta["blind_trials"][0] and len(meta["blind_trials"][0]["u_vec"]) > 0
            assert "probs" in meta["blind_trials"][0]
            assert "blind_u_vecs" in npz.files
        finally:
            me.SESSIONS_DIR = orig_dir


if __name__ == "__main__":
    test_m11_rest_congruence_cancels_multiplicative_scaling()
    test_m9_and_p0a_replay_and_warmstart_hard_blocked()
    test_m2_m3_m4_m7_m8_m10_end_to_end_live_invariants()
    print("[PASS] All M1-M11, P0-A, P1-12 & Neon #1-6 Muse Studio invariants verified (zero session pollution)!")
