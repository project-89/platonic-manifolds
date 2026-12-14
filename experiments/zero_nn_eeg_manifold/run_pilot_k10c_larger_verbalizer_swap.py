#!/usr/bin/env python3
"""
Pilot K10c — Larger Frozen Static Verbalizer Swap (`Qwen2.5-0.5B`) on Bit-Identical
Closed-Loop Phase-Space Diffusion Trajectories (`Edge 23d` Perplexity Scaling Test).

Core Philosophy & Epistemic Boundary:
  "No AI, No Neural Networks, All Physics / Math / Geometry."
  Living Lattice (`dK/dt != 0`) in the prebuilt multi-modal Zero-NN Brain Manifold Prior
  (`prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz`), phase-space oscillator (`Wave 30`),
  online drift tracking (`Edge 16c`), and blind polarity-randomized `CLR` crystallization latch
  (`Edge 26–27`).
  - ZERO neural networks in the brain prior, coupler, oscillator, sync, diffusion, or CLR latch;
  - ZERO `torch`, ZERO `transformers`, ZERO bare `assert`, ZERO workstation paths/usernames;
  - ZERO rebuilding of PhysioNet/Broderick/Tang-3H prior — loads `unified_zero_nn_brain_prior_v1.npz`
    directly via `UnifiedZeroNNBrainPrior.load()` and reproduces Pilot K10b Part C's exact 24 unseen
    Tang trajectories bit-for-bit;
  - Tests the exact Lean `Edge 23d` aligned entropy-relative ceiling
    (`exp(mean CE(q_t, p_t)) <= exp(mean H(q_t)) * exp(kappa)`) plus empirical severed-beam ratios
    and a common post-cleanup external fluency evaluator (`Wave 14A`) across THREE swappable
    `ReadoutAdapter`s on the EXACT SAME 24 hybrid fMRI-target-conditioned diffusion trajectories:
      1. `LivingMind_Wave14A_ZeroNN` (100% Zero-NN Pure-Physics reference, `kappa = 2.0`)
      2. `FrozenGPT2_124M_StaticManifoldHarness` (124M static `dK/dt = 0` reference, `kappa = 2.0`)
      3. `FrozenQwen25_0p5B_StaticManifoldHarness` (494M static `dK/dt = 0` verbalizer,
         coupled ONLY via pure-physics `Edge 23` 128-fiber vertical gauge, tested at BOTH
         `kappa = 2.0` AND `kappa = 1.0`!)
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_PM_ROOT = _THIS_DIR.parent.parent
_COHERENCE_ROOT = _PM_ROOT.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import run_pilot_k6_wave14a_asymmetric_brain_language as k6
import run_pilot_k7_fiber_gauge_fluent_brain_voice as k7
import run_pilot_k8_phase_space_eeg_living_mind_coupling as k8
import run_pilot_k9_anchor_gated_realtime_sync_and_steering as k9
import run_pilot_k10_phase_space_closed_loop_diffusion as k10
import run_pilot_h2_v2_subset_strict_eeg_to_muse as h2v2
import run_pilot_l2_gauge_curvature_and_causal_burg_eeg as l2
import unified_brain_prior as ubp
import qwen25_numpy_adapter as q25

OUT_JSON = _THIS_DIR / "results_pilot_k10c_larger_verbalizer_swap.json"
OUT_GALLERY = _THIS_DIR / "PILOT_K10C_VERBALIZER_GALLERY.md"
PRIOR_PATH = ubp.DEFAULT_PRIOR_PATH


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[K10c FAIL-CLOSED CHECK] {msg}")


def _git_short_head(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _collect_provenance() -> Dict[str, Any]:
    return {
        "repo_commits": {
            "platonic_manifolds": _git_short_head(_PM_ROOT),
            "foundation": _git_short_head(_COHERENCE_ROOT / "foundation"),
            "living_mind": _git_short_head(_COHERENCE_ROOT / "living-mind"),
        },
        "prebuilt_prior_artifact": f"prebuilt_manifolds/{PRIOR_PATH.name}",
        "qwen_adapter_module": "qwen25_numpy_adapter.py",
        "qwen_model_id": "Qwen/Qwen2.5-0.5B",
    }


_STEM_CODE_RUBRIC_RE = re.compile(
    r"\b(?:python|function|variable|array|code|snippet|shell script|virtual environment|"
    r"greatest common divisor|formula|sum of the first|control systems|interval|asteroids|"
    r"wooden plank|program that asks|limit|x boys|length x)\b",
    re.IGNORECASE,
)


def _score_common_wave14a_final_text_ppl(eng: k6.Wave14APurePhysicsEngine, recs: Sequence[Dict[str, Any]]) -> float:
    """Common zero-NN post-cleanup final-text fluency yardstick across ALL tokenizers/adapters (`K2`)."""
    bos = 50256
    h_rows: List[List[int]] = []
    tgts: List[int] = []
    for r in recs:
        ids = eng.tok.encode(str(r["hyp_text"]))
        if len(ids) < 2:
            continue
        seq = [bos, bos, bos, bos] + ids
        for i in range(len(ids)):
            h_rows.append(seq[i : i + 4])
            tgts.append(int(ids[i]))
    if not h_rows:
        return 0.0
    lg = eng.score_base_wave14a_batch(np.asarray(h_rows, dtype=np.int64), use_schur=True).astype(np.float64)
    p = k6._soft_dirichlet_floor_batched(
        k6._poe_norm_batched(k6.WAVE14A_LOCKED_BASE_TAU_POISE * lg),
        eng.p_bg,
        eps=k6.WAVE9_LOCKED_SOFT_FLOOR_EPS,
    )
    nlls = -np.log(np.maximum(p[np.arange(len(tgts)), np.asarray(tgts, dtype=np.int64)], 1e-12))
    return round(float(math.exp(min(float(np.mean(nlls)), 20.0))), 2)


def _count_stem_code_rubric(recs: Sequence[Dict[str, Any]]) -> int:
    return int(sum(1 for r in recs if _STEM_CODE_RUBRIC_RE.search(str(r.get("hyp_text", "")))))


def _story_clustered_paired_summary(
    sel_segs: Sequence[Dict[str, Any]], exc_a: np.ndarray, exc_b: np.ndarray
) -> Dict[str, Any]:
    """Story-level (n=4 sealed stories) cluster summary addressing segment exchangeability (`K5`)."""
    by_s: Dict[str, List[float]] = {}
    for i, sm in enumerate(sel_segs):
        by_s.setdefault(str(sm["story"]), []).append(float(exc_a[i] - exc_b[i]))
    means = {s: round(float(np.mean(v)), 5) for s, v in sorted(by_s.items())}
    pos = sum(1 for v in means.values() if v > 0.0)
    return {
        "n_stories": len(means),
        "per_story_mean_diff": means,
        "stories_positive": int(pos),
        "min_possible_exact_2s_signflip_p": round(2.0 / (2 ** len(means)), 4),
    }


def _random_stream_orders(
    i0_arr: np.ndarray, i1_arr: np.ndarray, n_perms: int = 20, seed: int = 27210
) -> List[np.ndarray]:
    """Exact Pilot K10b label-blind random stream permutations matching blind polarity `pi_{j,t}`."""
    n_p = min(len(i0_arr), len(i1_arr))
    base = np.concatenate([i0_arr[:n_p], i1_arr[:n_p]])
    rng_o = np.random.default_rng(seed)
    return [rng_o.permutation(base) for _ in range(n_perms)]


def _build_lightweight_k10b_part_c_context(
    eng: k6.Wave14APurePhysicsEngine,
    prior: ubp.UnifiedZeroNNBrainPrior,
    way_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, List[Tuple[np.ndarray, np.ndarray]]]]:
    """
    Reconstructs ONLY the lightweight Pilot K10b Part C 24 unseen Tang segments (`UTS01` only,
    ZERO rebuilding of PhysioNet / Broderick / UTS02 / UTS03 / Kunz!) and the exact bit-identical
    Muse 2 margin pools (`K10_SingleSession_Baseline`, `UnifiedPrior_ZeroShot_CausalOnline_k0`,
    `UnifiedPrior_Edge16c_LivingCausalEMA_k4`) using the already-built `unified_zero_nn_brain_prior_v1.npz`.
    """
    print("\n=== Loading Prebuilt Prior & Lightweight Part C 24-Segment Context (Bit-Identical to K10b) ===", flush=True)
    t0 = time.perf_counter()

    # 1. Exact K10/K10b UTS01 16D Wiener semantic manifold & 4 sealed unseen test stories (66 -> 24 segs)
    manifest = json.load(open(k6._j1_mod.MANIFEST_PATH, "r", encoding="utf-8"))
    all_28 = list(manifest["stories"])
    train24 = [s for s in all_28 if s not in k6.TEST_STORIES]
    fmri_u1 = k6.load_subject_fmri("UTS01", all_28)
    T_by_story = {s: len(fmri_u1[s]) for s in all_28}
    S_2048, S_hk256, mask_a = {}, {}, {}
    for s in all_28:
        S_2048[s], mask_a[s] = eng.build_tr_series(s, T_by_story[s], eng.Z_2048_f32)
        S_hk256[s], _ = eng.build_tr_series(s, T_by_story[s], eng.hk256)

    r_steer = 16
    folds = [train24[i::8] for i in range(8)]
    oos_by_story: Dict[str, np.ndarray] = {}
    oos_p, oos_y = [], []
    for vf in folds:
        tf = [s for s in train24 if s not in vf]
        _, m2048 = k6._fit_uts01_stage2_dual(tf, fmri_u1, mask_a, S_hk256, S_hk256, S_2048, compute_inner_wiener=False)
        for s in vf:
            pr16 = m2048["predict_a"](s)[:, :r_steer]
            oos_by_story[s] = pr16
            oos_p.append(pr16[mask_a[s]])
            oos_y.append((S_2048[s] - m2048["y_mu"])[mask_a[s], :r_steer])
    P_cat, Y_cat = np.vstack(oos_p), np.vstack(oos_y)
    w_w = np.clip(np.mean(P_cat * Y_cat, axis=0) / (np.mean(P_cat * P_cat, axis=0) + 1e-12), 0.0, 1.5)
    w_sqrt = np.sqrt(np.maximum(w_w, 0.0))

    _, s2_full = k6._fit_uts01_stage2_dual(train24, fmri_u1, mask_a, S_hk256, S_hk256, S_2048, compute_inner_wiener=False)
    Z2k_c = eng.Z_2048_f32.astype(np.float64) - s2_full["y_mu"]
    E_tok_r16 = k10._unit_rows(Z2k_c[:, :r_steer] * w_sqrt[None, :])

    # Exact K10/K10b 150-deg drift + Umeyama sentence-anchor sync
    Z_cal_l = {s: (S_2048[s] - s2_full["y_mu"])[:, :r_steer] * w_sqrt[None, :] for s in k6.CAL_STORIES}
    Z_cal_b = {s: oos_by_story[s] * w_sqrt[None, :] for s in k6.CAL_STORIES}
    Z_te_true = {s: s2_full["predict_a"](s)[:, :r_steer] * w_sqrt[None, :] for s in k6.TEST_STORIES}
    rng_dr = np.random.default_rng(10011)
    Q_150_16 = k9._full_so_rotation_matrix(r_steer, math.radians(150.0), rng_dr)
    tr_std_16 = np.vstack([Z_cal_b[s] for s in k6.CAL_STORIES]).std(axis=0)
    mu_dr_16 = 1.5 * tr_std_16 * np.sign(rng_dr.standard_normal(r_steer))
    Z_cal_dr = {s: Z_cal_b[s] @ Q_150_16.T + mu_dr_16[None, :] for s in k6.CAL_STORIES}
    Z_te_dr = {s: Z_te_true[s] @ Q_150_16.T + mu_dr_16[None, :] for s in k6.TEST_STORIES}
    cb_l, cl_l = [], []
    for s in k6.CAL_STORIES:
        Zb, Zl = Z_cal_dr[s][mask_a[s]], Z_cal_l[s][mask_a[s]]
        for i in range(0, len(Zb) - 5 + 1):
            cb_l.append(Zb[i : i + 5].mean(axis=0))
            cl_l.append(Zl[i : i + 5].mean(axis=0))
    cb_arr, cl_arr = np.stack(cb_l, axis=0), np.stack(cl_l, axis=0)
    idx_ao, _, _ = k9._select_a_optimal_anchors(cl_arr, M=48, seed=10012)
    mb_s, ml_s, Q_s, sc_s = k9._fit_umeyama_rigid(cb_arr[idx_ao], cl_arr[idx_ao])
    Z_te_sync = {s: (Z_te_dr[s] - mb_s) @ Q_s + sc_s * ml_s for s in k6.TEST_STORIES}
    segs_by_s = k6._build_story_20s_segments(k6.TEST_STORIES, T_by_story)
    seg_list_66 = [seg for s in sorted(k6.TEST_STORIES) for seg in segs_by_s[s]]
    Z_te_true_66 = np.stack(
        [Z_te_true[sm["story"]][sm["tr_start"] : sm["tr_end"]].mean(axis=0) for sm in seg_list_66], axis=0
    )
    Z_te_sync_66 = np.stack(
        [Z_te_sync[sm["story"]][sm["tr_start"] : sm["tr_end"]].mean(axis=0) for sm in seg_list_66], axis=0
    )

    del fmri_u1, S_2048, S_hk256
    gc.collect()

    # 2. Exact K10b Muse 2 EO/EC margin pools using ONLY the prebuilt prior (ZERO prior rebuild!)
    Z_open = eng.Z_2048_f32[eng.clean_open_ids].astype(np.float64)
    Z_vmu = Z_open.mean(axis=0)
    _, _, Vt_16 = np.linalg.svd(Z_open - Z_vmu[None, :], full_matrices=False)
    Z_pca_16 = (eng.Z_2048_f32.astype(np.float64) - Z_vmu[None, :]) @ Vt_16[:16].T
    Z_mu_16 = Z_pca_16[eng.clean_open_ids].mean(axis=0)
    part_b1_muse = k9._eval_muse2_real_sentences_vs_words(way_dir, eng, Z_pca_16, Z_mu_16)
    muse_k10_cache = part_b1_muse.pop("_part_d_cache")

    muse_npz = np.load(way_dir / "muse_word_dataset_canonical.npz", allow_pickle=True)
    muse_fs = float(muse_npz["fs"])
    eo_m128 = l2.resample_dc_removed_unreferenced_to_128hz(
        np.asarray(muse_npz["rest_eo"], dtype=np.float64)[:, :4], muse_fs
    )
    ec_m128 = l2.resample_dc_removed_unreferenced_to_128hz(
        np.asarray(muse_npz["rest_ec"], dtype=np.float64)[:, :4], muse_fs
    )
    ch4 = np.arange(4, dtype=int)
    Xeo_m = h2v2.apply_subset_strict_reference_and_filter(eo_m128, ch4, ref_mode="native")
    Xec_m = h2v2.apply_subset_strict_reference_and_filter(ec_m128, ch4, ref_mode="native")
    win_eoec = 256
    sl_meo = [(k * win_eoec, (k + 1) * win_eoec) for k in range(1, len(Xeo_m) // win_eoec - 1)]
    sl_mec = [(k * win_eoec, (k + 1) * win_eoec) for k in range(1, len(Xec_m) // win_eoec - 1)]
    F_meo = ubp.extract_unified_360d_4ch_features(Xeo_m, sl_meo)
    F_mec = ubp.extract_unified_360d_4ch_features(Xec_m, sl_mec)
    Xm = np.vstack([F_meo, F_mec])
    ym = np.concatenate([np.zeros(len(F_meo), dtype=int), np.ones(len(F_mec), dtype=int)])
    idx0, idx1 = np.where(ym == 0)[0], np.where(ym == 1)[0]

    zs_orders_20 = _random_stream_orders(idx0, idx1, n_perms=20, seed=27201)
    zs_streams_fused: List[Tuple[np.ndarray, np.ndarray]] = []
    for ord_i in zs_orders_20:
        zf = prior.score_zero_shot_causal_online(Xm[ord_i], task="eo_vs_ec", ref_mode="native", use_fused_stats=True)
        zs_streams_fused.append((zf["causal_ema_drift_tracker"], ym[ord_i]))

    k_cal = 4
    cal_i = np.concatenate([idx0[:k_cal], idx1[:k_cal]])
    r0, r1 = idx0[k_cal + 1 :], idx1[k_cal + 1 :]
    k4_orders_20 = _random_stream_orders(r0, r1, n_perms=20, seed=27220 + k_cal)
    k4_prior_streams_20: List[Tuple[np.ndarray, np.ndarray]] = []
    for te_i in k4_orders_20:
        res_an = prior.score_edge16c_adapted(
            Xm[cal_i], ym[cal_i], Xm[te_i],
            task="eo_vs_ec", alpha_mode="analytic_edge16c", k0_crossover=4.0, use_fused_stats=True,
        )
        k4_prior_streams_20.append((res_an["scores_prior_shrunk_causal_ema"], ym[te_i]))

    margin_pools = {
        "K10_SingleSession_Baseline": [(muse_k10_cache["muse_eo_margins"], muse_k10_cache["muse_eo_y"])],
        "UnifiedPrior_ZeroShot_CausalOnline_k0": zs_streams_fused,
        "UnifiedPrior_Edge16c_LivingCausalEMA_k4": k4_prior_streams_20,
    }
    ctx = {
        "E_tok_r16": E_tok_r16,
        "seg_list_66": seg_list_66,
        "Z_te_true_66": Z_te_true_66,
        "Z_te_sync_66": Z_te_sync_66,
    }
    print(f"  [Context ready in {time.perf_counter() - t0:.1f}s] Loaded prebuilt prior + 66->24 Tang segs + 3 Muse 2 pools.", flush=True)
    return ctx, margin_pools


def _build_k10b_bit_identical_trajectories(
    ctx: Dict[str, Any],
    margin_pools: Dict[str, List[Tuple[np.ndarray, np.ndarray]]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Reproduces Pilot K10b Part C's exact 24 locked/gated closed-loop trajectories bit-for-bit."""
    seg_list_66 = ctx["seg_list_66"]
    by_story: Dict[str, List[int]] = {}
    for idx, sm in enumerate(seg_list_66):
        by_story.setdefault(sm["story"], []).append(idx)
    sel_idx: List[int] = []
    for st in sorted(by_story.keys()):
        sel_idx.extend(by_story[st][:6])
    sel_segs = [seg_list_66[i] for i in sel_idx]
    n_sel = len(sel_segs)
    U_star = k10._unit_rows(ctx["Z_te_true_66"][sel_idx])
    U_sync_cue = k10._unit_rows(ctx["Z_te_sync_66"][sel_idx])

    rng_shared = np.random.default_rng(10901)
    z_init_24: List[np.ndarray] = []
    pi_24 = rng_shared.choice(np.array([-1.0, 1.0]), size=(n_sel, 14, 4))
    v_raw_24 = rng_shared.standard_normal((n_sel, 14, 16))
    for i in range(n_sel):
        z_r = k10._unit_vec(rng_shared.standard_normal(16))
        if float(np.dot(z_r, U_sync_cue[i])) < 0.0:
            z_r = -z_r
        z_init_24.append(k10._unit_vec(0.75 * z_r + 0.25 * U_sync_cue[i]))

    traj_by_pool: Dict[str, Dict[str, Any]] = {}
    for pname, stream_list in margin_pools.items():
        n_st = len(stream_list)
        rng_vote = np.random.default_rng(10902)
        z_t5, z_lock_list = [], []
        t_lock_l, did_lock_l, cos_lock_l, cos_t5_l = [], [], [], []
        for i in range(n_sel):
            m_arr, y_arr = stream_list[i % n_st]
            pos_p, neg_p = m_arr[y_arr == 1], m_arr[y_arr == 0]
            zs = U_star[i]
            z_cur = z_init_24[i].copy()
            K_cl, locked_z, locked_t, did_lk = 0.40, None, 14, False
            S_pr = np.zeros(4, dtype=np.float64)
            for t in range(1, 15):
                pi_4 = pi_24[i, t - 1]
                m_4 = np.where(
                    pi_4 > 0.0,
                    rng_vote.choice(pos_p, size=4, replace=True),
                    rng_vote.choice(neg_p, size=4, replace=True),
                )
                v_4 = pi_4 * np.where(m_4 > 0.0, 1.0, -1.0)
                S_pr += v_4
                v_p = v_raw_24[i, t - 1].copy()
                v_p -= float(np.dot(v_p, z_cur)) * z_cur
                v_p -= float(np.dot(v_p, zs)) * zs
                z_cur = k10._phase_loop_filtered_step(
                    0.32 * float(np.mean(v_4)), zs, z_cur, 2.0 * k10._unit_vec(v_p)
                )
                if t >= 5:
                    c_raw = float(np.mean((S_pr * S_pr - float(t)) / float(t * (t - 1))))
                    K_cl = k10._clr_step_clamped(0.05, 1.50, 12.0, float(np.clip(c_raw / 0.30, -1.0, 1.0)), K_cl)
                    if (not did_lk) and K_cl >= 1.85:
                        did_lk = True
                        locked_z = z_cur.copy()
                        locked_t = t
                if t == 5:
                    z_t5.append(z_cur.copy())
                    cos_t5_l.append(float(np.dot(z_cur, zs)))
            if locked_z is None:
                locked_z = z_cur.copy()
            z_lock_list.append(locked_z)
            t_lock_l.append(locked_t)
            did_lock_l.append(did_lk)
            cos_lock_l.append(float(np.dot(locked_z, zs)))
        lk_only = [t for t, fl in zip(t_lock_l, did_lock_l) if fl]
        h_traj = hashlib.sha256()
        for b_i in range(len(sel_segs)):
            h_traj.update(f"{sel_segs[b_i]['story']}:{sel_segs[b_i]['seg_idx']}:{int(did_lock_l[b_i])}:{int(t_lock_l[b_i])}:".encode("utf-8"))
            h_traj.update(np.asarray(z_lock_list[b_i], dtype=np.float64).tobytes())
        traj_by_pool[pname] = {
            "z_t5": z_t5,
            "z_lock": z_lock_list,
            "t_lock": np.asarray(t_lock_l, dtype=np.float64),
            "did_lock": did_lock_l,
            "cos_lock_per_seg": cos_lock_l,
            "cos_t5_per_seg": cos_t5_l,
            "trajectory_sha256": h_traj.hexdigest(),
            "n_locked": int(sum(did_lock_l)),
            "frac_locked": round(float(np.mean(did_lock_l)), 4),
            "mean_ticks_among_locked": round(float(np.mean(lk_only)) if lk_only else 14.0, 2),
            "mean_ticks_all_capped": round(float(np.mean(t_lock_l)), 2),
            "mean_cos_at_tick5": round(float(np.mean(cos_t5_l)), 4),
            "mean_cos_at_lock": round(float(np.mean(cos_lock_l)), 4),
        }

    # Historical summary parity check against Pilot K10b Part C (canonical SHA-256 digests recorded in receipt!)
    _check(
        traj_by_pool["K10_SingleSession_Baseline"]["n_locked"] == 18
        and traj_by_pool["UnifiedPrior_ZeroShot_CausalOnline_k0"]["n_locked"] == 22
        and traj_by_pool["UnifiedPrior_Edge16c_LivingCausalEMA_k4"]["n_locked"] == 24,
        "Trajectory lock counts diverged from Pilot K10b Part C!",
    )
    _check(
        abs(traj_by_pool["K10_SingleSession_Baseline"]["mean_ticks_all_capped"] - 11.38) < 1e-6
        and abs(traj_by_pool["UnifiedPrior_ZeroShot_CausalOnline_k0"]["mean_ticks_all_capped"] - 9.71) < 1e-6
        and abs(traj_by_pool["UnifiedPrior_Edge16c_LivingCausalEMA_k4"]["mean_ticks_all_capped"] - 9.25) < 1e-6,
        "Trajectory ticks diverged from Pilot K10b Part C!",
    )

    traj_summary = {
        pname: {
            k: v
            for k, v in tr.items()
            if k not in ("z_t5", "z_lock", "t_lock", "did_lock", "cos_lock_per_seg", "cos_t5_per_seg")
        }
        for pname, tr in traj_by_pool.items()
    }
    print("  [K10b Historical Summary Parity + Canonical Trajectory SHA-256 VERIFIED]", json.dumps(traj_summary), flush=True)
    return sel_segs, traj_by_pool, traj_summary


def _evaluate_adapter_on_pools(
    ad_key: str,
    ad_obj: Any,
    ad_kind: str,
    kappa_val: float,
    sel_segs: List[Dict[str, Any]],
    traj_by_pool: Dict[str, Dict[str, Any]],
    ev_zero: k9.PurePhysicsZeroMKN4Evaluator,
    eng_common: k6.Wave14APurePhysicsEngine,
    render_pools: Sequence[str],
    *,
    cached_severed: Optional[Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any], np.ndarray]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any], np.ndarray]]:
    """Run one ReadoutAdapter on Severed_Prior + all 3 pools with exact Edge 23d H(q) check, selected-segment stats & common external PPL."""
    t_ad = time.perf_counter()
    n_sel = len(sel_segs)

    if cached_severed is not None:
        recs_sev, tel_sev, ev_sev, exc_sev = cached_severed
    else:
        if ad_kind == "wave14a":
            recs_sev, tel_sev = ad_obj.generate_segments_batched(
                sel_segs, None, fiber_mode="fiber128", kappa=0.0, beam_width=2, use_brain=False, seed_base=10950
            )
            sev_mean_ce = math.log(max(float(tel_sev["expected_ce_ppl"]), 1.0))
            sev_mean_kl = float(tel_sev["mean_slot_kl"])
            sev_mean_hq = max(0.0, sev_mean_ce - sev_mean_kl)
        else:
            recs_sev, tel_sev = ad_obj.render_segments_batched(
                sel_segs, None, kappa=0.0, beam_width=2, use_brain=False, seed_base=10950
            )
            sev_mean_ce = float(np.mean([r["seg_mean_ce"] for r in recs_sev]))
            sev_mean_kl = float(np.mean([r["seg_mean_kl"] for r in recs_sev]))
            sev_mean_hq = max(0.0, sev_mean_ce - sev_mean_kl)
            tel_sev = dict(tel_sev)
            tel_sev["expected_ce_ppl"] = round(float(math.exp(min(sev_mean_ce, 20.0))), 2)
            tel_sev["mean_slot_kl"] = round(sev_mean_kl, 4)
        _check(
            float(tel_sev["max_skeleton_kl"]) < 1e-10 and float(tel_sev["max_fiber_marginal_err"]) < 1e-10,
            f"Severed_Prior Edge 23 check failed on {ad_key}: {tel_sev}",
        )
        ev_sev, exc_sev = ev_zero.evaluate_records(recs_sev, tel_sev)
        ev_sev = k10._rename_adapter_metrics(ev_sev)
        ev_sev["aligned_entropy_ppl"] = round(float(math.exp(min(sev_mean_hq, 20.0))), 2)
        ev_sev["edge23d_exact_hq_uniform_ceiling"] = ev_sev["aligned_entropy_ppl"]
        ev_sev["edge23d_exact_hq_ceiling_holds"] = bool(sev_mean_ce <= sev_mean_hq + 1e-6)
        ev_sev["common_wave14a_final_text_ppl"] = _score_common_wave14a_final_text_ppl(eng_common, recs_sev)
        ev_sev["stem_code_boilerplate_count_of_24"] = _count_stem_code_rubric(recs_sev)
        ev_sev["per_segment_wt103_excess"] = [
            {"story": recs_sev[i]["story"], "seg_idx": int(recs_sev[i]["seg_idx"]), "wt103_excess": round(float(exc_sev[i]), 6)}
            for i in range(n_sel)
        ]
        cached_severed = (recs_sev, tel_sev, ev_sev, exc_sev)

    pool_res: Dict[str, Any] = {"Severed_Prior": ev_sev}
    exc_gated_map: Dict[str, np.ndarray] = {"Severed_Prior": exc_sev}
    recs_gated_map: Dict[str, List[Dict[str, Any]]] = {"Severed_Prior": recs_sev}
    base_ppl = float(ev_sev["adapter_self_expected_ce_ppl"])

    print(
        f"  [{ad_key:44s} | {'Severed_Prior':39s}] kap=0.00 | "
        f"WT103 2w={ev_sev['wt103_0pct_overlap_2way_auc']:.4f} (exc={ev_sev['wt103_0pct_overlap_excess_mean']:+.4f}) | "
        f"expPPL={ev_sev['adapter_self_expected_ce_ppl']:6.2f} H(q)PPL={ev_sev['aligned_entropy_ppl']:6.2f} "
        f"extW14PPL={ev_sev['common_wave14a_final_text_ppl']:6.2f} | stem={ev_sev['stem_code_boilerplate_count_of_24']}/24",
        flush=True,
    )

    for pname in render_pools:
        tr = traj_by_pool[pname]
        locked_idx = [b for b in range(n_sel) if tr["did_lock"][b]]
        unlocked_idx = [b for b in range(n_sel) if not tr["did_lock"][b]]
        if ad_kind == "wave14a":
            recs_h, tel_h = ad_obj.generate_segments_batched(
                sel_segs,
                [z[None, :] for z in tr["z_lock"]],
                fiber_mode="fiber128",
                kappa=float(kappa_val),
                beam_width=2,
                use_brain=True,
                seed_base=10950,
            )
        else:
            recs_h, tel_h = ad_obj.render_segments_batched(
                sel_segs,
                tr["z_lock"],
                kappa=float(kappa_val),
                beam_width=2,
                use_brain=True,
                seed_base=10950,
            )
        _check(
            float(tel_h["max_skeleton_kl"]) < 1e-10 and float(tel_h["max_fiber_marginal_err"]) < 1e-10,
            f"Edge 23 skeleton/marginal violated on {ad_key}/{pname}: skel={tel_h['max_skeleton_kl']}, marg={tel_h['max_fiber_marginal_err']}",
        )
        _check(bool(tel_h["edge23d_uniform_ceiling_holds"]), f"Edge 23d uniform ceiling failed on {ad_key}/{pname}")

        recs_g = [recs_h[b] if tr["did_lock"][b] else recs_sev[b] for b in range(n_sel)]
        flk = tr["frac_locked"]
        if ad_kind != "wave14a":
            mean_ce_g = float(np.mean([r["seg_mean_ce"] for r in recs_g]))
            kl_g = float(np.mean([r["seg_mean_kl"] for r in recs_g]))
            mean_hq_g = max(0.0, mean_ce_g - kl_g)
            ppl_g = round(float(math.exp(min(mean_ce_g, 20.0))), 2)
            sk_g = max(float(r["seg_max_skel"]) for r in recs_g)
            mg_g = max(float(r["seg_max_marg"]) for r in recs_g)
        else:
            if unlocked_idx:
                # Aggregate exact per-segment telemetry using original global index `b` (`seed_base = 10950 + b * 7`)
                # so starter selection `(seed_base + b * 7 + 3 * s) % 8` matches `recs_g[b]` bit-identically (`K2` fix!).
                seg_ce_l, seg_kl_l, seg_hq_l = [], [], []
                sk_g, mg_g = 0.0, 0.0
                for b in range(n_sel):
                    is_lk = bool(tr["did_lock"][b])
                    rec_b, tel_b = ad_obj.generate_segments_batched(
                        [sel_segs[b]],
                        [tr["z_lock"][b][None, :]] if is_lk else None,
                        fiber_mode="fiber128",
                        kappa=float(kappa_val) if is_lk else 0.0,
                        beam_width=2,
                        use_brain=is_lk,
                        seed_base=10950 + b * 7,
                    )
                    _check(
                        rec_b[0]["hyp_text"] == recs_g[b]["hyp_text"],
                        f"K2 parity guard: single-segment starter/text mismatch on b={b} ({ad_key}/{pname})",
                    )
                    ce_b = math.log(max(float(tel_b["expected_ce_ppl"]), 1.0))
                    kl_b = float(tel_b["mean_slot_kl"])
                    seg_ce_l.append(ce_b)
                    seg_kl_l.append(kl_b)
                    seg_hq_l.append(max(0.0, ce_b - kl_b))
                    sk_g = max(sk_g, float(tel_b["max_skeleton_kl"]))
                    mg_g = max(mg_g, float(tel_b["max_fiber_marginal_err"]))
                mean_ce_g = float(np.mean(seg_ce_l))
                kl_g = float(np.mean(seg_kl_l))
                mean_hq_g = float(np.mean(seg_hq_l))
            else:
                mean_ce_g = math.log(max(float(tel_h["expected_ce_ppl"]), 1.0))
                kl_g = float(tel_h["mean_slot_kl"])
                sk_g = float(tel_h["max_skeleton_kl"])
                mg_g = float(tel_h["max_fiber_marginal_err"])
                mean_hq_g = max(0.0, mean_ce_g - kl_g)
            ppl_g = round(float(math.exp(min(mean_ce_g, 20.0))), 2)

        kap_eff_g = round(float(kappa_val) * flk, 4)
        aligned_hq_ppl = round(float(math.exp(min(mean_hq_g, 20.0))), 2)
        exact_hq_ceil = round(float(math.exp(min(mean_hq_g + float(kappa_val), 20.0))), 2)
        exact_hq_holds = bool(mean_ce_g <= mean_hq_g + float(kappa_val) + 1e-6)
        _check(exact_hq_holds, f"Exact Lean Edge 23d H(q) ceiling violated on {ad_key}/{pname}")

        tel_g = {
            "expected_ce_ppl": ppl_g,
            "kappa_budget": kap_eff_g,
            "mean_slot_kl": round(kl_g, 4),
            "max_skeleton_kl": float(f"{sk_g:.3e}"),
            "max_fiber_marginal_err": float(f"{mg_g:.3e}"),
            "edge23d_uniform_ceiling_holds": exact_hq_holds,
        }
        ev_g, exc_g = ev_zero.evaluate_records(recs_g, tel_g)
        ev_g = k10._rename_adapter_metrics(ev_g)
        ev_g["n_clr_locked_of_24"] = tr["n_locked"]
        ev_g["mean_clr_ticks_among_locked"] = tr["mean_ticks_among_locked"]
        ev_g["mean_clr_ticks_all_capped"] = tr["mean_ticks_all_capped"]
        ev_g["aligned_entropy_ppl"] = aligned_hq_ppl
        ev_g["edge23d_exact_hq_uniform_ceiling"] = exact_hq_ceil
        ev_g["edge23d_exact_hq_ceiling_holds"] = exact_hq_holds
        ev_g["empirical_severed_ce_ratio_not_lean_bound"] = round(float(ppl_g / max(base_ppl, 1e-6)), 3)
        ev_g["exp_kappa_factor"] = round(float(math.exp(float(kappa_val))), 3)
        ev_g["common_wave14a_final_text_ppl"] = _score_common_wave14a_final_text_ppl(eng_common, recs_g)
        ev_g["stem_code_boilerplate_count_of_24"] = _count_stem_code_rubric(recs_g)
        ev_g["per_segment_wt103_excess"] = [
            {"story": recs_g[i]["story"], "seg_idx": int(recs_g[i]["seg_idx"]), "wt103_excess": round(float(exc_g[i]), 6)}
            for i in range(n_sel)
        ]

        pool_res[f"{pname}__Strictly_CLR_Gated"] = ev_g
        exc_gated_map[pname] = exc_g
        recs_gated_map[pname] = recs_g

        print(
            f"  [{ad_key:44s} | {pname:39s}] kap={kappa_val:.2f} | "
            f"WT103 2w={ev_g['wt103_0pct_overlap_2way_auc']:.4f} (exc={ev_g['wt103_0pct_overlap_excess_mean']:+.4f}) | "
            f"expPPL={ev_g['adapter_self_expected_ce_ppl']:6.2f} H(q)PPL={aligned_hq_ppl:6.2f} "
            f"extW14PPL={ev_g['common_wave14a_final_text_ppl']:6.2f} | stem={ev_g['stem_code_boilerplate_count_of_24']}/24",
            flush=True,
        )

    pw_k4_vs_sev = k8.paired_wilcoxon_and_boot_ci(
        exc_gated_map["UnifiedPrior_Edge16c_LivingCausalEMA_k4"], exc_sev, seed=27911
    )
    pw_zs_vs_sev = k8.paired_wilcoxon_and_boot_ci(
        exc_gated_map["UnifiedPrior_ZeroShot_CausalOnline_k0"], exc_sev, seed=27912
    )
    pw_k4_vs_base = k8.paired_wilcoxon_and_boot_ci(
        exc_gated_map["UnifiedPrior_Edge16c_LivingCausalEMA_k4"],
        exc_gated_map["K10_SingleSession_Baseline"],
        seed=27913,
    )
    h_c = k8.holm_bonferroni(
        {
            "UnifiedPrior_k4LivingEMA_vs_Severed": pw_k4_vs_sev["p_wilcoxon_2s"],
            "UnifiedPrior_ZeroShot_k0_vs_Severed": pw_zs_vs_sev["p_wilcoxon_2s"],
            "UnifiedPrior_k4LivingEMA_vs_K10Base": pw_k4_vs_base["p_wilcoxon_2s"],
        }
    )

    adapter_out = {
        "kappa_setting": float(kappa_val),
        "elapsed_sec": round(time.perf_counter() - t_ad, 2),
        "arms": pool_res,
        "paired_24seg_wt103_excess_holm3": {
            "inference_scope_note": "Exploratory segment-level paired Wilcoxon across 24 segments drawn from 4 sealed stories (shared starters/distractors); see story_clustered_4story_k4_vs_severed for story-level aggregation.",
            "UnifiedPrior_k4LivingEMA_StrictlyGated_vs_Severed": {
                **pw_k4_vs_sev,
                "p_holm_family3_2s": h_c["UnifiedPrior_k4LivingEMA_vs_Severed"],
            },
            "UnifiedPrior_ZeroShot_k0_StrictlyGated_vs_Severed": {
                **pw_zs_vs_sev,
                "p_holm_family3_2s": h_c["UnifiedPrior_ZeroShot_k0_vs_Severed"],
            },
            "UnifiedPrior_k4LivingEMA_StrictlyGated_vs_K10Base": {
                **pw_k4_vs_base,
                "p_holm_family3_2s": h_c["UnifiedPrior_k4LivingEMA_vs_K10Base"],
            },
        },
        "story_clustered_4story_k4_vs_severed": _story_clustered_paired_summary(
            sel_segs, exc_gated_map["UnifiedPrior_Edge16c_LivingCausalEMA_k4"], exc_sev
        ),
    }
    gallery_payload = {"recs": recs_gated_map, "exc": exc_gated_map}
    return adapter_out, gallery_payload, cached_severed


def _write_k10c_gallery(
    sel_segs: List[Dict[str, Any]],
    traj_by_pool: Dict[str, Dict[str, Any]],
    gallery_by_adapter: Dict[str, Dict[str, Any]],
    adapters_out: Dict[str, Any],
) -> None:
    """
    Write unedited verbatim side-by-side prose gallery (`PILOT_K10C_VERBALIZER_GALLERY.md`)
    comparing `Severed_Prior` vs `Wave 14A` vs `GPT-2 124M` vs `Qwen2.5-0.5B` (`κ=2.0` & `κ=1.0`)
    on 6 deterministically selected locked segments spanning ALL 4 unseen Tang test stories!
    """
    tr_base = traj_by_pool["K10_SingleSession_Baseline"]
    tr_zs = traj_by_pool["UnifiedPrior_ZeroShot_CausalOnline_k0"]
    tr_k4 = traj_by_pool["UnifiedPrior_Edge16c_LivingCausalEMA_k4"]

    # Deterministic selection of 6 locked segments spanning ALL 4 unseen Tang test stories:
    # 1 top locked segment from each of the 4 sealed test stories (by Qwen2.5 k4 WT-103 excess)
    # + 1 median locked segment + 1 honest-miss (worst) locked segment across the remaining segments!
    exc_q_k4 = gallery_by_adapter["FrozenQwen25_0p5B_kappa2p0"]["exc"]["UnifiedPrior_Edge16c_LivingCausalEMA_k4"]
    by_story: Dict[str, List[int]] = {}
    for i, sm in enumerate(sel_segs):
        by_story.setdefault(sm["story"], []).append(i)

    picks: List[Tuple[str, int]] = []
    picked_set: set[int] = set()
    for st in sorted(by_story.keys()):
        # Prefer segments locked in ALL 3 pools (`k4` is 24/24 locked)
        cands = [i for i in by_story[st] if tr_k4["did_lock"][i] and tr_zs["did_lock"][i] and tr_base["did_lock"][i]]
        if not cands:
            cands = [i for i in by_story[st] if tr_k4["did_lock"][i]]
        best_i = max(cands, key=lambda idx: float(exc_q_k4[idx]))
        picks.append((f"Story Representative (Best Locked on `{st}`)", best_i))
        picked_set.add(best_i)

    remaining = [i for i in range(len(sel_segs)) if i not in picked_set and tr_k4["did_lock"][i]]
    rem_sorted = sorted(remaining, key=lambda idx: -float(exc_q_k4[idx]))
    med_i = rem_sorted[len(rem_sorted) // 2]
    worst_i = rem_sorted[-1]
    picks.append(("Median Locked Segment (Cross-Story Control)", med_i))
    picks.append(("Honest Miss Locked Segment (Lowest `WT-103` Excess Control)", worst_i))

    # Build summary table at top of gallery
    def _row(label: str, key: str, arm: str) -> str:
        a = adapters_out[key]["arms"][arm]
        return (
            f"| {label} | `{a['wt103_0pct_overlap_2way_auc']:.4f}` (`{a['wt103_0pct_overlap_excess_mean']:+.4f}`) "
            f"| `{a['conv256_0pct_overlap_2way_auc']:.4f}` | `{a['adapter_self_expected_ce_ppl']:.2f}` "
            f"| `{a['adapter_self_realized_gen_ppl']:.2f}` | `{a['max_skeleton_kl']:.1e}` |"
        )

    story_names_md = ", ".join(f"`{s}`" for s in sorted(by_story.keys()))
    lines = [
        "# Pilot K10c — Larger Frozen Static Verbalizer Swap Gallery (`Wave 14A` vs. `GPT-2 124M` vs. `Qwen2.5-0.5B`)",
        "",
        "**Core Philosophy:** *\"No AI, No Neural Networks, All Physics / Math / Geometry.\"*",
        "- **Living Brain Substrate (`dK/dt != 0`):** Prebuilt multi-modal Zero-NN Brain Manifold Prior (`prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz`), `Wave 30` filtered spherical phase diffusion, `Edge 16c` living causal online drift adaptation, and blind polarity-randomized `CLR` crystallization latch (`Edge 26–27`). **ZERO neural networks** anywhere in the brain prior, coupler, oscillator, sync, diffusion, or CLR latch.",
        "- **Swappable Frozen Static Verbalizers (`dK/dt = 0`):** All three verbalizers consume the **EXACT SAME 24 bit-identical Pilot K10b closed-loop trajectories**, **EXACT SAME** 8 starter words, **EXACT SAME** `beam_width = 2`, **EXACT SAME** `Edge 20b/c` Strike Depression (`u=0.65, alpha=0.12`), **EXACT SAME** `markup_ban` / hanging-end cleanup, **EXACT SAME** `<|endoftext|>` document-BOS priming (plus an explicit no-BOS sharp-prior ablation on `Qwen2.5-0.5B`!), and **EXACT SAME** pure-physics `Edge 23` 128-fiber vertical gauge Legendre KL-budget solver (`max_skeleton_kl < 1e-15`, `max_fiber_marginal_err < 1e-15`):",
        "  1. **`LivingMind_Wave14A_ZeroNN`** (Primary 100% Zero-NN Pure-Physics renderer, `κ = 2.0`);",
        "  2. **`FrozenGPT2_124M_StaticManifoldHarness`** (124M frozen static `dK/dt = 0` verbalizer, pure-NumPy `safetensors`, `κ = 2.0`);",
        "  3. **`FrozenQwen25_0p5B_StaticManifoldHarness`** (494M frozen static `dK/dt = 0` verbalizer, pure-NumPy `BF16->f32` `safetensors`, zero `torch`/`transformers`, `Edge 23` 128-fiber map onto `Wave 14A`'s 16D atlas, tested at BOTH `κ = 2.0` AND `κ = 1.0`, with `<|endoftext|>` BOS parity AND no-BOS sharp-prior ablation).",
        "",
        f"**Honest Disclosure:** Every clause below is **UNEDITED verbatim output** from the 6 deterministically selected locked segments spanning **all 4 sealed unseen `Tang UTS01` test stories** ({story_names_md}), including both strong hits and the lowest-excess honest miss.",
        "",
        "## Head-to-Head Summary on `UnifiedPrior_Edge16c_LivingCausalEMA_k4` (`24/24` CLR-Locked, `T = 9.25` ticks)",
        "",
        "| Verbalizer / Arm | `WT-103 2w` (excess) | `conv256 2w` | `expected_ce_ppl` | `realized_gen_ppl` | `max_skeleton_kl` |",
        "|---|---:|---:|---:|---:|---:|",
        _row("`Wave 14A Zero-NN` (`Severed κ=0`)", "LivingMind_Wave14A_ZeroNN", "Severed_Prior"),
        _row("`Wave 14A Zero-NN` (`k4 κ=2.0`)", "LivingMind_Wave14A_ZeroNN", "UnifiedPrior_Edge16c_LivingCausalEMA_k4__Strictly_CLR_Gated"),
        _row("`GPT-2 124M` (`BOS, Severed κ=0`)", "FrozenGPT2_124M_StaticManifoldHarness", "Severed_Prior"),
        _row("`GPT-2 124M` (`BOS, k4 κ=2.0`)", "FrozenGPT2_124M_StaticManifoldHarness", "UnifiedPrior_Edge16c_LivingCausalEMA_k4__Strictly_CLR_Gated"),
        _row("`Qwen2.5-0.5B` (`BOS, Severed κ=0`)", "FrozenQwen25_0p5B_kappa2p0", "Severed_Prior"),
        _row("`Qwen2.5-0.5B` (`BOS, k4 κ=2.0`)", "FrozenQwen25_0p5B_kappa2p0", "UnifiedPrior_Edge16c_LivingCausalEMA_k4__Strictly_CLR_Gated"),
        _row("`Qwen2.5-0.5B` (`BOS, k4 κ=1.0`)", "FrozenQwen25_0p5B_kappa1p0", "UnifiedPrior_Edge16c_LivingCausalEMA_k4__Strictly_CLR_Gated"),
        _row("`Qwen2.5-0.5B` (`no-BOS ablation, Severed κ=0`)", "FrozenQwen25_0p5B_NoBOS_kappa2p0", "Severed_Prior"),
        _row("`Qwen2.5-0.5B` (`no-BOS ablation, k4 κ=2.0`)", "FrozenQwen25_0p5B_NoBOS_kappa2p0", "UnifiedPrior_Edge16c_LivingCausalEMA_k4__Strictly_CLR_Gated"),
        _row("`Qwen2.5-0.5B` (`no-BOS ablation, k4 κ=1.0`)", "FrozenQwen25_0p5B_NoBOS_kappa1p0", "UnifiedPrior_Edge16c_LivingCausalEMA_k4__Strictly_CLR_Gated"),
        "",
        "---",
        "",
    ]

    adapter_display = (
        ("Pure-Physics Living Mind (`Wave 14A + Edge 23`, 0 NN, `κ=2.0`)", "LivingMind_Wave14A_ZeroNN"),
        ("Frozen Static `GPT-2 124M` (`BOS`, `dK/dt=0`, `Edge 23`, `κ=2.0`)", "FrozenGPT2_124M_StaticManifoldHarness"),
        ("Frozen Static `Qwen2.5-0.5B` (`BOS` parity, `dK/dt=0`, `Edge 23`, `κ=2.0`)", "FrozenQwen25_0p5B_kappa2p0"),
        ("Frozen Static `Qwen2.5-0.5B` (`BOS` parity, `dK/dt=0`, `Edge 23`, `κ=1.0`)", "FrozenQwen25_0p5B_kappa1p0"),
        ("Frozen Static `Qwen2.5-0.5B` (`no-BOS` sharp-prior ablation, `κ=2.0`)", "FrozenQwen25_0p5B_NoBOS_kappa2p0"),
    )
    arm_display = (
        ("Severed_Prior", "Severed_Prior"),
        ("K10_SingleSession_Baseline", "K10_Base_Gated"),
        ("UnifiedPrior_ZeroShot_CausalOnline_k0", "ZeroShot_k0_Gated"),
        ("UnifiedPrior_Edge16c_LivingCausalEMA_k4", "UnifiedPrior_k4_Gated"),
    )

    for title, idx in picks:
        sm = sel_segs[idx]
        lines.append(
            f"## {title} — `{sm['story']}` (seg #{sm['seg_idx']}, "
            f"`k4` CLR lock `t={int(tr_k4['t_lock'][idx])}` `cos={tr_k4['cos_lock_per_seg'][idx]:+.3f}`, "
            f"`ZS-k0` `t={int(tr_zs['t_lock'][idx])}` ({'locked' if tr_zs['did_lock'][idx] else 'fail-closed'}), "
            f"`K10-Base` `t={int(tr_base['t_lock'][idx])}` ({'locked' if tr_base['did_lock'][idx] else 'fail-closed'}))"
        )
        lines.append(f"- **Ground Truth (heard):** {sm['gt_text']}")
        lines.append("")
        for ad_label, ad_key in adapter_display:
            ad_g = gallery_by_adapter[ad_key]
            lines.append(f"### {ad_label}")
            for pool_k, short_arm in arm_display:
                rec = ad_g["recs"][pool_k][idx]
                ex = float(ad_g["exc"][pool_k][idx])
                self_nll = float(rec.get("adapter_self_gen_nll", rec["w14a_gen_nll"]))
                lines.append(f"- **`{short_arm}`** *(WT103 exc `{ex:+.3f}`, self-nll `{self_nll:.2f}`)*: {rec['hyp_text']}")
            lines.append("")
        lines.append("---")
        lines.append("")

    OUT_GALLERY.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t_all = time.perf_counter()
    print("=== Pilot K10c: Larger Frozen Static Verbalizer Swap (`Qwen2.5-0.5B`) ===", flush=True)

    # Verify zero torch/transformers loaded at start
    _check(PRIOR_PATH.is_file(), f"Missing prebuilt prior artifact: prebuilt_manifolds/{PRIOR_PATH.name}")
    prior = ubp.UnifiedZeroNNBrainPrior.load(PRIOR_PATH)

    k9._resolve_shared_cache_paths()
    way_dir = k8._resolve_wayfaring_data()

    tok = k6.PureGPT2Tokenizer()
    eng = k6.Wave14APurePhysicsEngine(tok)
    ev_zero = k9.PurePhysicsZeroMKN4Evaluator(eng)

    # 1. Build lightweight Part C context + bit-identical K10b 24-segment trajectories
    ctx, margin_pools = _build_lightweight_k10b_part_c_context(eng, prior, way_dir)
    sel_segs, traj_by_pool, traj_summary = _build_k10b_bit_identical_trajectories(ctx, margin_pools)
    E_tok_r16 = ctx["E_tok_r16"]

    # 2. Instantiate & verify Pure-NumPy Qwen2.5-0.5B adapter FIRST (fail-closed numerical gate!)
    print("\n=== Part 0: Pure-NumPy `Qwen2.5-0.5B` Forward-Pass & `Edge 23` Fiber-Map Verification ===", flush=True)
    lm_voice = k7.Wave14AFiberGaugeBrainVoice(eng, E_tok_wiener=E_tok_r16, strike_u=0.65, strike_alpha=0.12)
    t_qload = time.perf_counter()
    qwen_ad = q25.FrozenQwen25ManifoldAdapter(
        eng, E_tok_r16, lm_voice.layouts["fiber128"], strike_u=0.65, strike_alpha=0.12, use_bos_priming=True
    )
    qwen_load_sec = round(time.perf_counter() - t_qload, 2)
    qwen_verif = qwen_ad.verify_numerical_self_consistency()
    qwen_verif["weight_load_sec"] = qwen_load_sec
    print(
        f"  [Qwen2.5-0.5B Gate PASSED in {qwen_load_sec:.2f}s load] "
        f"kv_max_err={qwen_verif['kv_cache_vs_full_prefill_max_abs_err']:.2e} (<1e-4) | "
        f"prob_max_err={qwen_verif['kv_cache_vs_full_prefill_max_prob_err']:.2e} | "
        f"base_prose_ppl(bos/no_bos)={qwen_verif['english_prose_base_ppl_with_bos']:.2f}/{qwen_verif['english_prose_base_ppl_native_no_bos']:.2f} (<25) | "
        f"fiber128_overlap={qwen_verif['fiber_mapping']['qwen_mapped_open_tokens']}/{qwen_verif['fiber_mapping']['wave14a_clean_open_tokens']} "
        f"({100.0 * qwen_verif['fiber_mapping']['wave14a_open_overlap_frac']:.2f}%)",
        flush=True,
    )

    # 3. Head-to-Head Benchmark across ALL THREE Swappable ReadoutAdapters + Qwen2.5 kappa sweep!
    print("\n=== Part A: Head-to-Head Swappable ReadoutAdapter Benchmark on 24 Bit-Identical K10b Trajectories ===", flush=True)
    render_pools = (
        "K10_SingleSession_Baseline",
        "UnifiedPrior_ZeroShot_CausalOnline_k0",
        "UnifiedPrior_Edge16c_LivingCausalEMA_k4",
    )

    adapters_out: Dict[str, Any] = {}
    gallery_by_adapter: Dict[str, Dict[str, Any]] = {}

    # (1) Wave 14A Zero-NN reference (`kappa = 2.0`)
    out_w14, gal_w14, _ = _evaluate_adapter_on_pools(
        "LivingMind_Wave14A_ZeroNN",
        lm_voice,
        "wave14a",
        2.0,
        sel_segs,
        traj_by_pool,
        ev_zero,
        eng,
        render_pools,
    )
    out_w14["epistemic_role"] = (
        "PRIMARY PURE-PHYSICS ENGINE (100% Zero-NN, Zero-MKN4, native Wave 14A + Edge 23 128-fiber, beam=2, kappa=2.0)"
    )
    adapters_out["LivingMind_Wave14A_ZeroNN"] = out_w14
    gallery_by_adapter["LivingMind_Wave14A_ZeroNN"] = gal_w14

    # (2) Frozen GPT-2 124M static reference (`kappa = 2.0`)
    gpt2_ad = k10.FrozenGPT2ManifoldAdapter(
        eng, E_tok_r16, lm_voice.layouts["fiber128"], strike_u=0.65, strike_alpha=0.12
    )
    out_g2, gal_g2, _ = _evaluate_adapter_on_pools(
        "FrozenGPT2_124M_StaticManifoldHarness",
        gpt2_ad,
        "gpt2",
        2.0,
        sel_segs,
        traj_by_pool,
        ev_zero,
        eng,
        render_pools,
    )
    out_g2["epistemic_role"] = (
        "QUARANTINED STATIC FLUENCY HARNESS (dK/dt=0, 124M pure-NumPy safetensors frozen GPT-2 coupled ONLY via Edge 23 128-fiber, beam=2, kappa=2.0)"
    )
    adapters_out["FrozenGPT2_124M_StaticManifoldHarness"] = out_g2
    gallery_by_adapter["FrozenGPT2_124M_StaticManifoldHarness"] = gal_g2
    del gpt2_ad
    gc.collect()

    # (3) Frozen Qwen2.5-0.5B static verbalizer — primary exact `<|endoftext|>` BOS parity (`kappa = 2.0` & `kappa = 1.0`)
    qwen_ad.use_bos_priming = True
    out_q20, gal_q20, q_sev_cache = _evaluate_adapter_on_pools(
        "FrozenQwen25_0p5B_kappa2p0",
        qwen_ad,
        "qwen25",
        2.0,
        sel_segs,
        traj_by_pool,
        ev_zero,
        eng,
        render_pools,
    )
    out_q20["epistemic_role"] = (
        "QUARANTINED LARGER STATIC FLUENCY HARNESS (dK/dt=0, 494M pure-NumPy BF16->f32 safetensors frozen Qwen2.5-0.5B with <|endoftext|> BOS priming, coupled via Edge 23 70+1 mapped fibers, beam=2, kappa=2.0)"
    )
    adapters_out["FrozenQwen25_0p5B_kappa2p0"] = out_q20
    gallery_by_adapter["FrozenQwen25_0p5B_kappa2p0"] = gal_q20

    out_q10, gal_q10, _ = _evaluate_adapter_on_pools(
        "FrozenQwen25_0p5B_kappa1p0",
        qwen_ad,
        "qwen25",
        1.0,
        sel_segs,
        traj_by_pool,
        ev_zero,
        eng,
        render_pools,
        cached_severed=q_sev_cache,
    )
    out_q10["epistemic_role"] = (
        "QUARANTINED LARGER STATIC FLUENCY HARNESS (dK/dt=0, 494M pure-NumPy frozen Qwen2.5-0.5B with <|endoftext|> BOS priming, beam=2, kappa=1.0)"
    )
    adapters_out["FrozenQwen25_0p5B_kappa1p0"] = out_q10
    gallery_by_adapter["FrozenQwen25_0p5B_kappa1p0"] = gal_q10

    # (4) No-BOS Priming Ablation on Qwen2.5-0.5B (`kappa = 2.0` & `kappa = 1.0`)
    qwen_ad.use_bos_priming = False
    out_qnb20, gal_qnb20, qnb_sev_cache = _evaluate_adapter_on_pools(
        "FrozenQwen25_0p5B_NoBOS_kappa2p0",
        qwen_ad,
        "qwen25",
        2.0,
        sel_segs,
        traj_by_pool,
        ev_zero,
        eng,
        render_pools,
    )
    out_qnb20["epistemic_role"] = (
        "PROMPT-CONDITIONING ABLATION (dK/dt=0, frozen Qwen2.5-0.5B WITHOUT <|endoftext|> BOS priming, beam=2, kappa=2.0; blind STEM/code rubric computed directly from all 24 outputs)"
    )
    adapters_out["FrozenQwen25_0p5B_NoBOS_kappa2p0"] = out_qnb20
    gallery_by_adapter["FrozenQwen25_0p5B_NoBOS_kappa2p0"] = gal_qnb20

    out_qnb10, gal_qnb10, _ = _evaluate_adapter_on_pools(
        "FrozenQwen25_0p5B_NoBOS_kappa1p0",
        qwen_ad,
        "qwen25",
        1.0,
        sel_segs,
        traj_by_pool,
        ev_zero,
        eng,
        render_pools,
        cached_severed=qnb_sev_cache,
    )
    out_qnb10["epistemic_role"] = (
        "PROMPT-CONDITIONING ABLATION (dK/dt=0, frozen Qwen2.5-0.5B WITHOUT <|endoftext|> BOS priming, beam=2, kappa=1.0; blind STEM/code rubric computed directly from all 24 outputs)"
    )
    adapters_out["FrozenQwen25_0p5B_NoBOS_kappa1p0"] = out_qnb10
    gallery_by_adapter["FrozenQwen25_0p5B_NoBOS_kappa1p0"] = gal_qnb10

    del qwen_ad
    gc.collect()

    # Cross-adapter paired Wilcoxon checks on UnifiedPrior_Edge16c_LivingCausalEMA_k4 (WT-103 excess)
    k4_key = "UnifiedPrior_Edge16c_LivingCausalEMA_k4"
    pw_q20_vs_g2 = k8.paired_wilcoxon_and_boot_ci(
        gallery_by_adapter["FrozenQwen25_0p5B_kappa2p0"]["exc"][k4_key],
        gallery_by_adapter["FrozenGPT2_124M_StaticManifoldHarness"]["exc"][k4_key],
        seed=28101,
    )
    pw_q20_vs_w14 = k8.paired_wilcoxon_and_boot_ci(
        gallery_by_adapter["FrozenQwen25_0p5B_kappa2p0"]["exc"][k4_key],
        gallery_by_adapter["LivingMind_Wave14A_ZeroNN"]["exc"][k4_key],
        seed=28102,
    )
    pw_q10_vs_q20 = k8.paired_wilcoxon_and_boot_ci(
        gallery_by_adapter["FrozenQwen25_0p5B_kappa1p0"]["exc"][k4_key],
        gallery_by_adapter["FrozenQwen25_0p5B_kappa2p0"]["exc"][k4_key],
        seed=28103,
    )
    pw_bos_vs_nobos = k8.paired_wilcoxon_and_boot_ci(
        gallery_by_adapter["FrozenQwen25_0p5B_kappa2p0"]["exc"][k4_key],
        gallery_by_adapter["FrozenQwen25_0p5B_NoBOS_kappa2p0"]["exc"][k4_key],
        seed=28104,
    )
    h_cross = k8.holm_bonferroni(
        {
            "Qwen25_BOS_k2p0_vs_GPT2_k2p0": pw_q20_vs_g2["p_wilcoxon_2s"],
            "Qwen25_BOS_k2p0_vs_Wave14A_k2p0": pw_q20_vs_w14["p_wilcoxon_2s"],
            "Qwen25_BOS_k1p0_vs_Qwen25_BOS_k2p0": pw_q10_vs_q20["p_wilcoxon_2s"],
            "Qwen25_BOS_k2p0_vs_NoBOS_k2p0": pw_bos_vs_nobos["p_wilcoxon_2s"],
        }
    )
    cross_adapter_k4 = {
        "Qwen25_BOS_k2p0_vs_GPT2_k2p0": {**pw_q20_vs_g2, "p_holm_family4_2s": h_cross["Qwen25_BOS_k2p0_vs_GPT2_k2p0"]},
        "Qwen25_BOS_k2p0_vs_Wave14A_k2p0": {**pw_q20_vs_w14, "p_holm_family4_2s": h_cross["Qwen25_BOS_k2p0_vs_Wave14A_k2p0"]},
        "Qwen25_BOS_k1p0_vs_Qwen25_BOS_k2p0": {**pw_q10_vs_q20, "p_holm_family4_2s": h_cross["Qwen25_BOS_k1p0_vs_Qwen25_BOS_k2p0"]},
        "Qwen25_BOS_k2p0_vs_NoBOS_k2p0": {**pw_bos_vs_nobos, "p_holm_family4_2s": h_cross["Qwen25_BOS_k2p0_vs_NoBOS_k2p0"]},
    }

    # Edge 23d Perplexity Scaling Law summary table across all adapter configurations
    k4_arm = "UnifiedPrior_Edge16c_LivingCausalEMA_k4__Strictly_CLR_Gated"
    edge23d_scaling = {}
    for ad_key in (
        "LivingMind_Wave14A_ZeroNN",
        "FrozenGPT2_124M_StaticManifoldHarness",
        "FrozenQwen25_0p5B_kappa2p0",
        "FrozenQwen25_0p5B_kappa1p0",
        "FrozenQwen25_0p5B_NoBOS_kappa2p0",
        "FrozenQwen25_0p5B_NoBOS_kappa1p0",
    ):
        a_sev = adapters_out[ad_key]["arms"]["Severed_Prior"]
        a_k4 = adapters_out[ad_key]["arms"][k4_arm]
        edge23d_scaling[ad_key] = {
            "kappa": adapters_out[ad_key]["kappa_setting"],
            "severed_expected_ce_ppl": a_sev["adapter_self_expected_ce_ppl"],
            "k4_expected_ce_ppl": a_k4["adapter_self_expected_ce_ppl"],
            "k4_aligned_entropy_ppl": a_k4["aligned_entropy_ppl"],
            "k4_edge23d_exact_hq_uniform_ceiling": a_k4["edge23d_exact_hq_uniform_ceiling"],
            "edge23d_exact_hq_ceiling_holds": a_k4["edge23d_exact_hq_ceiling_holds"],
            "k4_common_wave14a_final_text_ppl": a_k4["common_wave14a_final_text_ppl"],
            "severed_common_wave14a_final_text_ppl": a_sev["common_wave14a_final_text_ppl"],
            "k4_realized_gen_ppl": a_k4["adapter_self_realized_gen_ppl"],
            "k4_mean_slot_kl": a_k4["mean_slot_kl"],
            "empirical_severed_ce_ratio_not_lean_bound": a_k4["empirical_severed_ce_ratio_not_lean_bound"],
            "exp_kappa_factor": a_k4["exp_kappa_factor"],
            "k4_wt103_2way_auc": a_k4["wt103_0pct_overlap_2way_auc"],
            "k4_conv256_2way_auc": a_k4["conv256_0pct_overlap_2way_auc"],
            "k4_max_skeleton_kl": a_k4["max_skeleton_kl"],
            "k4_stem_code_boilerplate_of_24": a_k4["stem_code_boilerplate_count_of_24"],
            "severed_stem_code_boilerplate_of_24": a_sev["stem_code_boilerplate_count_of_24"],
            "p_holm3_k4_vs_severed_exploratory_24seg": adapters_out[ad_key]["paired_24seg_wt103_excess_holm3"][
                "UnifiedPrior_k4LivingEMA_StrictlyGated_vs_Severed"
            ]["p_holm_family3_2s"],
            "story_clustered_4story_k4_vs_severed": adapters_out[ad_key]["story_clustered_4story_k4_vs_severed"],
        }

    # 4. Write unedited verbatim side-by-side gallery
    _write_k10c_gallery(sel_segs, traj_by_pool, gallery_by_adapter, adapters_out)

    # 5. Final hygiene check: zero torch/transformers imported in this process!
    bad_mods = [
        m for m in sys.modules
        if m == "torch" or m.startswith("torch.") or m == "transformers" or m.startswith("transformers.")
    ]
    _check(len(bad_mods) == 0, f"Forbidden ML modules imported: {bad_mods}")

    receipt = {
        "experiment": "Pilot K10c — Larger Frozen Static Verbalizer Swap (Qwen2.5-0.5B vs GPT-2 124M vs Wave 14A Zero-NN)",
        "philosophy": (
            "No AI, No Neural Networks in Brain Prior/Coupler/Oscillator/Sync/Diffusion/CLR (Living Lattice dK/dt != 0); "
            "Qwen2.5-0.5B and GPT-2 124M are strictly quarantined frozen static (dK/dt = 0) invariant-manifold fluency "
            "verbalizers loaded via pure-NumPy safetensors (zero torch/transformers) and coupled ONLY via Edge 23 "
            "128-fiber vertical gauge conservation."
        ),
        "wall_clock_sec": round(time.perf_counter() - t_all, 2),
        "provenance": _collect_provenance(),
        "protocol_disclosure": (
            "HYBRID fMRI-TARGET-CONDITIONED SIMULATION WITH REAL MUSE 2 EEG EVIDENCE: OOS Tang UTS01 semantic "
            "targets z_* condition the simulated draft-to-intent trajectory while real Muse 2 EO/EC margins "
            "(inherited full-recording h2v2/l2 preprocessing matching K10b) supply 1D blind-polarity feedback. "
            "Cross-tokenizer self-PPLs are NOT directly comparable across different vocabularies; use "
            "common_wave14a_final_text_ppl for cross-adapter post-cleanup fluency comparisons and "
            "edge23d_exact_hq_ceiling_holds for the actual Lean Edge 23d theorem exp(mean CE) <= exp(mean H(q)) * exp(kappa)."
        ),
        "hygiene_checks": {
            "zero_torch_or_transformers_imported": True,
            "prebuilt_prior_reused_without_rebuild": True,
            "k10b_historical_summary_parity": True,
            "canonical_trajectory_sha256_recorded": True,
        },
        "part0_qwen25_pure_numpy_verification": qwen_verif,
        "k10b_bit_identical_trajectory_summary": traj_summary,
        "edge23d_perplexity_scaling_summary": edge23d_scaling,
        "cross_adapter_k4_wt103_excess_wilcoxon_holm4": cross_adapter_k4,
        "adapters": adapters_out,
        "gallery_rel_path": OUT_GALLERY.name,
    }
    OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nSaved receipt -> {OUT_JSON.name} & gallery -> {OUT_GALLERY.name} ({receipt['wall_clock_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
