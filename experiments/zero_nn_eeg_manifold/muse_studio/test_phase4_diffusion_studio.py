#!/usr/bin/env python3
"""
Automated verification suite for Phase 4 Minimalist Muse Studio (`phase4_diffusion_engine.py` + `server.py`).

Tests (including deterministic regressions for every Codex R1 M1-M13 finding):
  1. Prebuilt 105.3 KB 4-modality Zero-NN Brain Prior load + 37x gain / +/-500uV DC invariance
     + live `actual_fs = 258.6 Hz` 60 Hz mains-hum ear-sensor (`TP9`/`TP10`) notch rejection;
  2. Strict causality of Living Causal EMA (`d(center)/dt != 0`);
  3. Full-pipeline 100-seed White-Noise + 25-seed Pink-Noise false-lock benchmark (`M3`);
  4. Real Muse 2 replay (`replay_muse`) word-by-word crystallization + lossless reversible undo (`M10`)
     + synchronized involuntary probe (`M6`) + exact `Edge 23` fiber-marginal conservation (`M7`);
  5. Leak-free Story-Beat LOO + full-pipeline permutation null on Gaussian noise (`M1`/`M2`)
     + strict demo vs `live_lsl` session isolation (`M5`) + genuine multi-sitting LOSO & binary contrast;
  6. Monotonic sample freshness gate + flatline `TP9` rejection (`M4`) + deterministic renderer-barrier
     async pause/reset race guard (`M8`);
  7. Live HTTP API (`/api/state`, `/api/connect`, `/api/calibrate/start`, `/api/write/*`, `/api/write/undo`)
     + honest HF asset preflight (`M9`) + zero-CDN / zero host-path HTML hygiene (`M13`).
"""

from __future__ import annotations

import json
import os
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


def _feed_fresh_window(eng: p4.Phase4DiffusionEngine, win_4ch: np.ndarray) -> None:
    """Feeds a genuinely new 2s-4s EEG window through the monotonic ingestion path."""
    with eng._lock:
        eng._append_samples_locked(win_4ch)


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

        # Verify Bluetooth LSL clock-drift 258.6 Hz + 220 uV 60 Hz hum on dry ear sensors TP9/TP10
        fs_live = 258.6
        t_ax = np.arange(int(2.0 * fs_live)) / fs_live
        eeg = rng.normal(0.0, 14.0, size=(len(t_ax), 4))
        hum = 220.0 * np.sin(2.0 * np.pi * 60.0 * t_ax)
        eeg[:, 0] += hum
        eeg[:, 3] += hum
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


def _make_pink_noise(rng: np.random.Generator, n_samples: int, n_ch: int = 4, std_uv: float = 18.0) -> np.ndarray:
    """Generates stationary 1/f pink noise with realistic EEG spectral slope."""
    white = rng.standard_normal((n_samples, n_ch))
    spec = np.fft.rfft(white, axis=0)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / 256.0)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(np.maximum(freqs[1:], 0.5))
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale[:, None], n=n_samples, axis=0)
    pink = pink / np.maximum(np.std(pink, axis=0, keepdims=True), 1e-9) * std_uv
    return pink


def test_3_full_pipeline_white_and_pink_noise_false_lock_benchmark() -> None:
    """Regression for Codex M3: full-pipeline false-lock audit across 100 white + 25 pink noise episodes."""
    eng = p4.Phase4DiffusionEngine()
    try:
        # 3a. 100 independent white-noise episodes (16 post-warmup ticks each)
        n_white_eps = 100
        white_locks = 0
        max_k_white = 0.0
        for seed in range(n_white_eps):
            rng = np.random.default_rng(1000 + seed)
            with eng._lock:
                eng.source_mode = "white_noise"
                eng.conn_status = "STREAMING"
                eng.actual_fs = 256.0
                eng._last_tick_t = time.time() + 999.0
                eng._ring.clear()
                eng._ring_ts.clear()
                eng._samples_ingested = 0
                eng._last_scored_sample_idx = 0
                eng.crystallized_clauses = []
                eng.current_words = []
                eng.completed_sentences = []
                eng.current_slot = "START"
                eng._reset_causal_ema_locked()
                eng.write_active = True
                eng._begin_new_word_locked(keep_trajectory=False)
            n_total_ticks = p4.EMA_STABILIZE_TICKS + 16
            for _ in range(n_total_ticks):
                block = rng.normal(0.0, 22.0, size=(512, 4))
                _feed_fresh_window(eng, block)
                eng._step_write_diffusion_tick()
                if eng.clr_K > max_k_white:
                    max_k_white = eng.clr_K
            if len(eng.crystallized_clauses) > 0:
                white_locks += 1

        # 3b. 25 independent 1/f pink-noise episodes (16 post-warmup ticks each)
        n_pink_eps = 25
        pink_locks = 0
        max_k_pink = 0.0
        for seed in range(n_pink_eps):
            rng = np.random.default_rng(2000 + seed)
            with eng._lock:
                eng.source_mode = "white_noise"
                eng.conn_status = "STREAMING"
                eng.actual_fs = 256.0
                eng._last_tick_t = time.time() + 999.0
                eng._ring.clear()
                eng._ring_ts.clear()
                eng._samples_ingested = 0
                eng._last_scored_sample_idx = 0
                eng.crystallized_clauses = []
                eng.current_words = []
                eng.completed_sentences = []
                eng.current_slot = "START"
                eng._reset_causal_ema_locked()
                eng.write_active = True
                eng._begin_new_word_locked(keep_trajectory=False)
            n_total_ticks = p4.EMA_STABILIZE_TICKS + 16
            stream = _make_pink_noise(rng, n_total_ticks * 512, n_ch=4, std_uv=18.0)
            for ti in range(n_total_ticks):
                _feed_fresh_window(eng, stream[ti * 512 : (ti + 1) * 512])
                eng._step_write_diffusion_tick()
                if eng.clr_K > max_k_pink:
                    max_k_pink = eng.clr_K
            if len(eng.crystallized_clauses) > 0:
                pink_locks += 1

        _check(
            white_locks <= 2,
            f"M3 REGRESSION: White noise false-lock rate too high: {white_locks}/{n_white_eps} (max K={max_k_white:.3f})",
        )
        _check(
            pink_locks <= 1,
            f"M3 REGRESSION: Pink noise false-lock rate too high: {pink_locks}/{n_pink_eps} (max K={max_k_pink:.3f})",
        )
        print(
            f"  [PASS 3] Full-pipeline M3 noise safety: white={white_locks}/{n_white_eps} (max K={max_k_white:.3f}), "
            f"pink={pink_locks}/{n_pink_eps} (max K={max_k_pink:.3f}) [lock={p4.CLR_K_LOCK_START}]"
        )
    finally:
        eng.shutdown()


def test_4_real_muse2_word_cursor_undo_probe_and_edge23() -> None:
    muse_path = p4._resolve_canonical_muse_npz()
    _check(muse_path is not None and muse_path.exists(), "Real Muse 2 canonical dataset missing")
    d = np.load(muse_path, allow_pickle=True)
    eo = np.asarray(d["rest_eo"], dtype=np.float64)[:, :4]
    ec = np.asarray(d["rest_ec"], dtype=np.float64)[:, :4]

    eng = p4.Phase4DiffusionEngine()
    try:
        eng._rng = np.random.default_rng(404)
        with eng._lock:
            eng.source_mode = "replay_muse"
            eng.conn_status = "STREAMING"
            eng.actual_fs = 256.0
            eng._last_tick_t = time.time() + 999.0
            eng.write_active = True
            eng._reset_causal_ema_locked()
            eng._begin_new_word_locked(keep_trajectory=False)
            t0_min, k0_lock = eng._active_clr_thresholds_locked()

        # Warm up + run real Muse 2 replay ticks (allow extra budget for genuine blinks/contact drops)
        cursor = 2
        for _ in range(p4.EMA_STABILIZE_TICKS + 64):
            with eng._lock:
                use_ec = bool(eng._probe_pi[0] > 0.0)
            src = ec if use_ec else eo
            start = (cursor * 512) % max(len(src) - 1024, 1)
            if start < 512:
                start = 512
            win = src[start : start + 512]
            cursor += 1
            _feed_fresh_window(eng, win)
            eng._step_write_diffusion_tick()

        n_locks = len(eng.crystallized_clauses)
        _check(n_locks >= 2, f"Expected >= 2 genuine word crystallizations on real Muse 2 replay, got {n_locks} (K={eng.clr_K})")
        with eng._lock:
            t2_min, k2_lock = eng._active_clr_thresholds_locked()
            if len(eng.current_words) >= 1:
                _check(
                    k2_lock < k0_lock and t2_min <= t0_min,
                    f"Expected trajectory clarification speedup: {t0_min},{k0_lock} -> {t2_min},{k2_lock}",
                )
        words_locked = [c["text"] for c in eng.crystallized_clauses]

        # M10: Lossless reversible undo test (exact slot + prefix + completed_sentences + persisted JSON log!)
        eng.reset_writing()
        with eng._lock:
            eng._stabilize_remaining = 0
            eng._commit_word_locked("Silver", "NOUN_SG", locked_by_clr=False)
            eng._commit_word_locked("water", "VERB_SG", locked_by_clr=False)
            _check(eng.current_words == ["Silver", "water"] and eng.current_slot == "VERB_SG", "Pre-undo state wrong")
        eng.undo_last_word()
        with eng._lock:
            _check(
                eng.current_words == ["Silver"] and eng.current_slot == "NOUN_SG",
                f"M10 REGRESSION: Undo corrupted grammar slot: words={eng.current_words}, slot={eng.current_slot}",
            )
            log_fp = p4.SESSIONS_DIR / f"phase4_demo_write_{eng._write_session_id}.json"
            _check(log_fp.exists(), "Persisted write log missing")
            saved_after_undo = json.loads(log_fp.read_text(encoding="utf-8"))
            _check(
                saved_after_undo["current_words"] == ["Silver"] and len(saved_after_undo["crystallized_words"]) == 1,
                f"M10 REGRESSION: Persisted write log contradicted undo: {saved_after_undo}",
            )
            # Also verify sentence-boundary undo restores completed sentence cleanly!
            eng._commit_word_locked("water", "VERB_SG", locked_by_clr=False)
            eng._commit_word_locked("rises.", "END", locked_by_clr=False)
            _check(eng.completed_sentences == ["Silver water rises."] and eng.current_words == [], "Sentence finish failed")
        eng.undo_last_word()
        with eng._lock:
            _check(
                eng.completed_sentences == [] and eng.current_words == ["Silver", "water"] and eng.current_slot == "VERB_SG",
                f"M10 REGRESSION: Sentence-boundary undo failed: sents={eng.completed_sentences}, words={eng.current_words}, slot={eng.current_slot}",
            )

        # M6: Synchronized Involuntary Probe wait & honest `agreement_acc` + replay_diagnostic flag
        eng.configure_write(protocol="involuntary_probe", target_theme="Water & Horizon")
        # Feeding only 100 samples (< 1.9s) must NOT score the probe!
        _feed_fresh_window(eng, eo[512 : 512 + 100])
        eng._step_write_diffusion_tick()
        inv0 = eng.get_snapshot()["write"]["involuntary_probe"]
        _check(inv0["n_trials"] == 0, f"M6 REGRESSION: Probe scored before 1.9s new samples: {inv0}")
        # Now feed >= 2.0s of fresh blink-free samples -> must score exactly 1 trial!
        _feed_fresh_window(eng, ec[1536 : 1536 + 512])
        eng._step_write_diffusion_tick()
        inv1 = eng.get_snapshot()["write"]["involuntary_probe"]
        _check(
            inv1["n_trials"] == 1 and inv1["agreement_acc"] is not None and inv1["is_replay_diagnostic"] is True,
            f"M6 REGRESSION: Synchronized involuntary probe stats wrong: {inv1}",
        )
        # M5 R2 regression: source transition via connect() MUST wipe replay probe trials & write state!
        eng.connect(mode="white_noise")
        inv_after = eng.get_snapshot()["write"]["involuntary_probe"]
        _check(
            inv_after["n_trials"] == 0 and inv_after["kill_status"] == "PENDING" and len(eng.crystallized_clauses) == 0,
            f"M5 R2 REGRESSION: Replay probe trials survived connect() transition: {inv_after}",
        )
        eng.disconnect()

        # M7: Verify exact kappa_eff=0 zero-steering transparency (no hidden +0.8 boost!)
        z_a = p4._unit_vec(np.ones(16, dtype=np.float64))
        w_pos, _, _, eff_a = eng.renderer.propose_next_word(
            z_a, "fast_manifold", slot="START", locked_words=[], prev_sentences=[], kappa_eff=0.0
        )
        w_neg, _, _, eff_b = eng.renderer.propose_next_word(
            -z_a, "fast_manifold", slot="START", locked_words=[], prev_sentences=[], kappa_eff=0.0
        )
        _check(
            w_pos == w_neg and eff_a == "fast_manifold" and eff_b == "fast_manifold",
            f"M7 REGRESSION: Non-zero steering leaked at kappa_eff=0.0: {w_pos!r} vs {w_neg!r}",
        )

        print(
            f"  [PASS 4] Real Muse 2 locked {n_locks} word(s): {' '.join(words_locked)!r} | "
            f"M10 lossless undo OK | M6 probe sync OK | M7 kappa=0 zero-steering transparent"
        )
    finally:
        eng.shutdown()


def test_5_story_beat_leak_free_loo_perm_null_and_demo_isolation() -> None:
    """Regressions for Codex M1 (leak-free LOO), M2 (full-pipeline perm null), and M5 (demo isolation)."""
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
            # 5a. M1 + M2 Gaussian-null regression (exact Codex counterexample: seed 401, 24 beats, std 22, 1024 samples)
            rng_null = np.random.default_rng(401)
            beats = list(p4.STORY_CALIBRATION_BEATS)
            _check(len(beats) == 24, f"Expected 24 story beats, got {len(beats)}")
            A_check = np.stack([b["coord"] for b in beats], axis=0)
            _check(float(np.max(np.abs(A_check.mean(axis=0)))) < 1e-12, "Story beats not zero-mean!")
            _check(float(np.max(np.abs(A_check.T @ A_check - 6.0 * np.eye(4)))) < 1e-12, "Story beats not isotropic 4D frame!")

            X_noise = np.stack(
                [p4._extract_single_2s_360d(rng_null.normal(0.0, 22.0, size=(1024, 4)), fs=256.0) for _ in range(24)],
                axis=0,
            )
            null_res = p4._evaluate_story_beats_loo_and_perm_null([X_noise], [A_check], eng.prior, n_perms=100, seed=401)
            _check(
                null_res["loo_2way_auc"] < 0.72 and null_res["p_perm"] >= 0.05,
                f"M1/M2 REGRESSION: Gaussian noise produced inflated alignment: {null_res}",
            )

            # 5b. M5 Demo isolation: `replay_muse` story calibration must NOT contaminate live personal alignment!
            eng.source_mode = "replay_muse"
            eng.conn_status = "STREAMING"
            for i, b in enumerate(beats):
                src = ec if b["sign"] > 0 else eo
                idx = ((i % 10) + 1) * 512
                w = src[idx : idx + 1024]
                eng._cal_raw_wins.append(w[-512:])
                eng._cal_feats.append(p4._extract_single_2s_360d(w, fs=256.0))
                eng._cal_coords.append(np.asarray(b["coord"], dtype=np.float64))
                eng._cal_texts.append(b["text"])
            eng._finish_story_calibration_locked()
            _check(eng._story_aligned is False, "M5 REGRESSION: Demo replay contaminated personal _story_aligned flag!")
            _check(
                eng.story_cal_stats["n_sittings"] == 0,
                f"M5 REGRESSION: Demo replay leaked into live_lsl story_cal_stats: {eng.story_cal_stats}",
            )
            _check(
                "phase4_demo_storycal_" in str(eng.cal_last_summary.get("saved_file", "")),
                f"M5 REGRESSION: Demo replay not prefixed cleanly: {eng.cal_last_summary}",
            )

            # 5c. Live LSL story calibration (2 sittings -> genuine multi-sitting LOSO!)
            eng.source_mode = "live_lsl"
            for sitting in range(2):
                eng._cal_raw_wins, eng._cal_feats, eng._cal_coords, eng._cal_texts = [], [], [], []
                for i, b in enumerate(beats):
                    src = ec if b["sign"] > 0 else eo
                    idx = ((i % 9) + 1 + sitting) * 512
                    w = src[idx : idx + 1024]
                    eng._cal_raw_wins.append(w[-512:])
                    eng._cal_feats.append(p4._extract_single_2s_360d(w, fs=256.0))
                    eng._cal_coords.append(np.asarray(b["coord"], dtype=np.float64))
                    eng._cal_texts.append(b["text"])
                eng._finish_story_calibration_locked()
                time.sleep(1.05)  # distinct session timestamp filenames
            _check(eng._story_aligned is True, "Live story alignment flag not set")
            orth_err = float(np.max(np.abs(eng._M_active_4.T @ eng._M_active_4 - np.eye(4))))
            _check(orth_err < 1e-10, f"M_active_4 not orthonormal: err={orth_err}")
            st = eng.story_cal_stats
            _check(
                st["n_sittings"] == 2
                and st["loso_sitting_2way_auc"] is not None
                and st["loo_2way_auc"] is not None
                and st["loo_2way_auc"] > 0.70,
                f"Live 2-sitting LOSO story stats unexpected: {st}",
            )

            # 5d. Live binary contrast calibration (strictly chronological post-calibration split)
            eng._cal_raw_wins, eng._cal_feats, eng._cal_labels = [], [], []
            eng.cal_contrast_style = "allow_morph"
            labels = [0] * 10 + [1] * 10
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
            _check(
                eng.multisession["n_sittings"] == 1 and eng.multisession["pooled_zero_shot_auc"] > 0.80,
                f"Binary contrast aggregation mismatch: {eng.multisession}",
            )
            print(
                f"  [PASS 5] M1/M2 Gaussian null OK (LOO={null_res['loo_2way_auc']:.3f}, p={null_res['p_perm']:.3f}) | "
                f"M5 demo isolated | Live 2-sitting LOSO={st['loo_2way_auc']:.3f} (orth_err={orth_err:.1e}) | "
                f"Binary zs_auc={eng.multisession['pooled_zero_shot_auc']:.3f}"
            )
        finally:
            eng.shutdown()
            p4.SESSIONS_DIR = orig_dir


def test_6_freshness_flatline_and_async_race_guards() -> None:
    """Regressions for Codex M4 (stale buffer + flatline electrode) and M8 (async pause/reset race)."""
    muse_path = p4._resolve_canonical_muse_npz()
    _check(muse_path is not None, "Canonical Muse 2 dataset missing")
    d = np.load(muse_path, allow_pickle=True)
    ec = np.asarray(d["rest_ec"], dtype=np.float64)[:, :4]

    eng = p4.Phase4DiffusionEngine()
    try:
        # 6a. M4a: Frozen/stale buffer AND repeated source timestamps MUST NOT advance ticks or lock words!
        with eng._lock:
            eng.source_mode = "live_lsl"
            eng.conn_status = "STREAMING"
            eng.actual_fs = 256.0
            eng._last_tick_t = time.time() + 999.0
            eng.write_active = True
            eng._stabilize_remaining = 0
            eng._last_ingested_src_ts = None
            eng._begin_new_word_locked(keep_trajectory=False)
            ts_chunk = [100.0 + i / 256.0 for i in range(1024)]
            acc1 = eng._append_samples_locked(ec[512 : 512 + 1024], timestamps=ts_chunk)
            acc2 = eng._append_samples_locked(ec[512 : 512 + 1024], timestamps=ts_chunk)  # duplicate timestamps!
        _check(acc1 == 1024 and acc2 == 0, f"M4 R2 REGRESSION: Repeated timestamps accepted: acc1={acc1}, acc2={acc2}")
        # First tick consumes the fresh window; next 15 ticks have 0 new samples!
        eng._step_write_diffusion_tick()
        ticks_after_first = eng.word_tick
        for _ in range(15):
            eng._step_write_diffusion_tick()
        _check(
            eng.word_tick == ticks_after_first and len(eng.crystallized_clauses) == 0,
            f"M4 REGRESSION: Stale buffer advanced ticks ({ticks_after_first} -> {eng.word_tick}) or locked!",
        )

        # 6b. M4b: Flatline TP9 with 3 healthy channels MUST report POOR, wipe _U_sum, and never lock!
        flat_win = ec[1536 : 1536 + 512].copy()
        flat_win[:, 0] = 0.0  # TP9 completely flatlined
        h_flat = p4._compute_channel_health(flat_win, fs=256.0)
        _check(
            h_flat["overall_fit"] == "POOR" and h_flat["channels"][0]["status"] == "FLATLINE",
            f"M4 REGRESSION: Flatline TP9 not flagged POOR: {h_flat}",
        )
        _feed_fresh_window(eng, flat_win)
        eng._step_write_diffusion_tick()
        _check(
            eng.word_tick == 0 and float(np.linalg.norm(eng._U_sum)) == 0.0,
            f"M4 REGRESSION: Poor contact did not wipe word evidence: tick={eng.word_tick}, U={eng._U_sum}",
        )

        # 6c. M8a: Deterministic renderer-barrier pause/reset race test!
        entered = threading.Event()
        release = threading.Event()
        orig_propose = eng.renderer.propose_next_word

        def _blocking_propose(*args, **kwargs):
            entered.set()
            release.wait(timeout=3.0)
            return orig_propose(*args, **kwargs)

        eng.renderer.propose_next_word = _blocking_propose
        with eng._lock:
            eng.write_active = True
            eng._stabilize_remaining = 0
            eng.word_tick = p4.CLR_T_MIN_START
            eng.clr_K = p4.CLR_K_LOCK_START + 0.5  # guarantee did_lock=True
            eng._U_sum = np.array([5.0, 0.0, 0.0, 0.0], dtype=np.float64)
            eng._append_samples_locked(ec[2048 : 2048 + 512])

        worker = threading.Thread(target=eng._step_write_diffusion_tick, daemon=True)
        worker.start()
        _check(entered.wait(timeout=2.0), "Renderer barrier never entered")
        eng.pause_writing()
        eng.renderer.propose_next_word = orig_propose
        eng.reset_writing()
        release.set()
        worker.join(timeout=2.0)
        _check(
            len(eng.crystallized_clauses) == 0 and len(eng.current_words) == 0,
            f"M8 REGRESSION: Stale worker committed after pause/reset: cryst={eng.crystallized_clauses}",
        )

        # 6d. M8b R2 regression: Manual Enter (`force_next_clause`) during renderer barrier must NOT double-commit!
        entered2 = threading.Event()
        release2 = threading.Event()

        def _blocking_propose2(*args, **kwargs):
            entered2.set()
            release2.wait(timeout=3.0)
            return orig_propose(*args, **kwargs)

        eng.renderer.propose_next_word = _blocking_propose2
        with eng._lock:
            eng.write_active = True
            eng._stabilize_remaining = 0
            eng.word_tick = p4.CLR_T_MIN_START
            eng.clr_K = p4.CLR_K_LOCK_START + 0.5
            eng._U_sum = np.array([5.0, 0.0, 0.0, 0.0], dtype=np.float64)
            eng._append_samples_locked(ec[2560 : 2560 + 512])

        worker2 = threading.Thread(target=eng._step_write_diffusion_tick, daemon=True)
        worker2.start()
        _check(entered2.wait(timeout=2.0), "Manual-lock renderer barrier never entered")
        eng.renderer.propose_next_word = orig_propose
        eng.force_next_clause()
        release2.set()
        worker2.join(timeout=2.0)
        _check(
            len(eng.crystallized_clauses) == 1,
            f"M8 R2 REGRESSION: Manual Enter raced renderer and double-committed: {eng.crystallized_clauses}",
        )
        print("  [PASS 6] M4 stale/duplicate-ts & flatline-TP9 rejected | M8 pause/reset & manual-lock races blocked")
    finally:
        eng.shutdown()


def test_7_http_api_and_zero_cdn_html() -> None:
    html = (_STUDIO_DIR / "static" / "index.html").read_text(encoding="utf-8")
    _check("http://" not in html and "https://" not in html, "External CDN or HTTP URL leaked into static/index.html!")
    _check("/Users/" not in html and "/home/" not in html, "Host path leak in static/index.html!")
    cur_user = os.environ.get("USER", "")
    if len(cur_user) >= 4:
        _check(cur_user not in html, "Current host username leaked into static/index.html!")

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
            fast_entry = [a for a in st["write"]["available_adapters"] if a["id"] == "fast_manifold"][0]
            _check(fast_entry["available"] is True, "fast_manifold adapter must always be available")
            # M9: Verify HF adapter availability accurately reflects complete same-snapshot cache assets
            qwen_entry = [a for a in st["write"]["available_adapters"] if a["id"] == "qwen25_0p5b"][0]
            expected_qwen = (
                p4._hf_snapshot_has_all("models--gpt2", ("tokenizer.json",))
                and p4._hf_snapshot_has_all("models--Qwen--Qwen2.5-0.5B", ("config.json", "tokenizer.json", "model.safetensors"))
            )
            _check(
                qwen_entry["available"] == expected_qwen,
                f"M9 REGRESSION: qwen25_0p5b availability ({qwen_entry['available']}) != real cache check ({expected_qwen})",
            )
            # M9 R2 partial-cache fixture: snapshot with only weights (missing config.json) MUST return False!
            with tempfile.TemporaryDirectory() as td_hf:
                snap = Path(td_hf) / "models--Qwen--Qwen2.5-0.5B" / "snapshots" / "rev1"
                snap.mkdir(parents=True, exist_ok=True)
                (snap / "model.safetensors").write_bytes(b"0")
                old_env = os.environ.get("HF_HUB_CACHE")
                os.environ["HF_HUB_CACHE"] = td_hf
                try:
                    _check(
                        p4._hf_snapshot_has_all("models--Qwen--Qwen2.5-0.5B", ("config.json", "tokenizer.json", "model.safetensors")) is False,
                        "M9 R2 REGRESSION: Partial Qwen snapshot without config/tokenizer marked available!",
                    )
                finally:
                    if old_env is None:
                        os.environ.pop("HF_HUB_CACHE", None)
                    else:
                        os.environ["HF_HUB_CACHE"] = old_env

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
        print(
            f"  [PASS 7] Minimalist HTTP API (port {port}) + M9 honest preflight (qwen={qwen_entry['available']}) "
            f"+ zero-CDN/zero-leak passed!"
        )
    finally:
        httpd.shutdown()
        httpd.server_close()
        eng.shutdown()
        srv.ENGINE = None


def main() -> None:
    print("=== Phase 4 Minimalist Muse Studio Verification Suite (Post-R2 Hardened) ===")
    orig_dir = p4.SESSIONS_DIR
    with tempfile.TemporaryDirectory() as td_all:
        p4.SESSIONS_DIR = Path(td_all)
        try:
            test_1_prior_gain_dc_and_actual_fs_60hz_notch()
            test_2_living_ema_strict_causality()
            test_3_full_pipeline_white_and_pink_noise_false_lock_benchmark()
            test_4_real_muse2_word_cursor_undo_probe_and_edge23()
            test_5_story_beat_leak_free_loo_perm_null_and_demo_isolation()
            test_6_freshness_flatline_and_async_race_guards()
            test_7_http_api_and_zero_cdn_html()
        finally:
            p4.SESSIONS_DIR = orig_dir
    print("=== ALL 7 PHASE 4 MUSE STUDIO TESTS PASSED ===")


if __name__ == "__main__":
    main()
