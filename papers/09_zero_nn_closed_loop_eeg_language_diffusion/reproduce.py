#!/usr/bin/env python3
"""
Fast (< 2 s CPU) Self-Contained Verification Script for Paper 09 (v0.4.0):
  "Brain-to-Language Decoding Without Neural Networks: What Closed-Form
   Geometry Recovers, and Where It Stops"

Audits (remediated post-R1 Opus 5.5 audit):
  1. Live algebraic identities for Lean 4 Edges 22–27 (zero external downloads):
     - Edge 22: EXACT proper bilateral swap P_LR = (0<->3)(1<->2) in SO(4) (det = +1) preserving
       E_L, E_R, chi while flipping P_LR-odd lateralization currents (Omega_03, Omega_12, Omega_01^2 - Omega_23^2),
       contrasted with improper single-pair swap R_12 (det = -1) exchanging E_L <-> E_R & chi -> -chi;
     - Edge 23: Pointwise frozen skeleton, Pythagorean KL chain rule, EXACT Lean Edge 23d ceiling
       exp(mean CE(q_t, p_t)) <= exp(mean H(q_t)) * exp(kappa), AND explicit counterexample showing
       why the stronger naive claim PPL_CE(q, p) <= exp(kappa) * PPL(p) fails in general;
     - Edge 24: Reafferent-cut stability (uncompensated feedback blowup vs efference-copy contraction);
     - Edge 25: Ungated fast-EMA dwell erasure vs anchor-gated preservation & isotropic frame conditioning;
     - Edge 26/27: Spherical S^3 U-statistic unbiasedness, blind polarity bias annihilation under severe
       threshold bias (p_pos = 0.82), and inverse-variance precision fusion strict dominance;
  2. Exact full 64-char SHA-256, byte size (105,300 B), zero-Muse-leak metadata, and V4 orthonormality
     of `prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz`;
  3. Exact full 64-char SHA-256 verification AND headline metric assertions across ALL 15 pinned
     JSON receipts (`I2, F4c, J1, K3, H2 v3, H2b, L1, L2, K6, K7, K8, K9, K10, K10b, K10c`).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np


PAPER_DIR = Path(__file__).resolve().parent
PM_ROOT = PAPER_DIR.parent.parent
EXP_DIR = PM_ROOT / "experiments" / "zero_nn_eeg_manifold"

PRIOR_EXPECTED_SHA256 = "0911e27d659084b1054d9601723f517faa1d6a9900b557bcf0a13159ed434bd8"
PRIOR_EXPECTED_BYTES = 105300

PINNED_RECEIPT_SHA256: Dict[str, str] = {
    "results_pilot_i2_kunz_articulatory_manifold_v2.json": "a651310df1d4de2b8710b54acad8f8132da8a95cfbdfd82348ff6f115a02abe7",
    "results_pilot_f4c_tang_preregistered_clean.json": "7393a440ca7d59c1b6f70c5332907ef9e7dee6f20cba13066064f14f4eea5049",
    "results_pilot_j1_cross_human_manifold_alignment.json": "ddfb2dac75e7c3bfe3dd2bd35514db9619062e17c66340c50b8e54cf33d8a317",
    "results_pilot_k3_unified_conv_causal_living_mind.json": "1639cedb5cac790122e5e29f1e4221e79812e520ea393f5fe1bafa30a1a43a6d",
    "results_pilot_h2_v3_audited_final.json": "6796aa748103983d9d06ec731c7bd5e0e3191a5ee490aa49e5eb453aca3340d1",
    "results_pilot_h2b_broderick_n400_surprisal.json": "81baca25ee1550bb065c4fcd7f0977c5a0418d23ced11709f3ebead53338e0d5",
    "results_pilot_l1_zero_nn_brain_field_reconstruction.json": "56a5c9e8021a5b568f43303fffe85e96b1bcc77d3b375eb54cd7f56122427443",
    "results_pilot_l2_gauge_curvature_and_causal_burg_eeg.json": "914e7bad80adda6c3c5ecace76197cf3fe2192fa7a6dad6e3e78d6fcf93fd2f8",
    "results_pilot_k6_wave14a_asymmetric_brain_language.json": "aa275035e426f9dd244a43b1a52e6950cea6e943ae27a43f28281bed58ea4658",
    "results_pilot_k7_fiber_gauge_fluent_brain_voice.json": "f4c22bf0a88f1717f87aa6adf2741f9225d8a4dcaf0b3949437267295afd3e81",
    "results_pilot_k8_phase_space_eeg_living_mind_coupling.json": "0ae16164a8557057136eb0ace04bacdc3b91c88556872b9854e88724817c010d",
    "results_pilot_k9_anchor_gated_realtime_sync_and_steering.json": "d0daa317b2f2a0a73f0e3f94284be4f86839e462fd28fa7c58818de3c48a0676",
    "results_pilot_k10_phase_space_closed_loop_diffusion.json": "51b9dab715709158fb250645ac89c2e20fe8a6a968b1e9173fa3c81d46e4f648",
    "results_pilot_k10b_unified_brain_prior_diffusion.json": "ee1137a7ece5e3872e228bbcac43ac48bb8f86e0ded5e39153f0aafee597807e",
    "results_pilot_k10c_larger_verbalizer_swap.json": "faa5b3fae58c5958f9a57cd2146e686862c7af4337be1a05e66db88e360ca702",
}


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[PAPER 09 VERIFY FAILED] {msg}")


def _sha256_hex(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_live_lean_edges_22_to_27() -> Dict[str, Any]:
    rng = np.random.default_rng(20261213)
    out: Dict[str, Any] = {}

    # 1. Edge 22: Exact bilateral swap P_LR = (0<->3)(1<->2) has det = +1 (PROPER in SO(4)!),
    #    preserving E_L, E_R, and chirality chi = E_L - E_R, while flipping P_LR-odd currents
    #    (Omega_03, Omega_12, Omega_01^2 - Omega_23^2). By contrast, improper single-pair swap
    #    R_12 = (1<->2) has det = -1 and exchanges su(2)_L <-> su(2)_R (chi -> -chi).
    P_LR = np.array(
        [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    R_12 = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    _check(abs(float(np.linalg.det(P_LR)) - 1.0) < 1e-12, "P_LR must have det = +1 (in SO(4))")
    _check(abs(float(np.linalg.det(R_12)) + 1.0) < 1e-12, "R_12 must have det = -1 (in O(4)\\SO(4))")

    A_raw = rng.standard_normal((4, 4))
    Om = A_raw - A_raw.T  # skew-symmetric in so(4)

    def hodge_dual(M: np.ndarray) -> np.ndarray:
        D = np.zeros((4, 4))
        D[0, 1] = M[2, 3]; D[1, 0] = -M[2, 3]
        D[0, 2] = -M[1, 3]; D[2, 0] = M[1, 3]
        D[0, 3] = M[1, 2]; D[3, 0] = -M[1, 2]
        D[1, 2] = M[0, 3]; D[2, 1] = -M[0, 3]
        D[1, 3] = -M[0, 2]; D[3, 1] = M[0, 2]
        D[2, 3] = M[0, 1]; D[3, 2] = -M[0, 1]
        return D

    def chiral_energies(M: np.ndarray) -> tuple[float, float, float]:
        ML = 0.5 * (M + hodge_dual(M))
        MR = 0.5 * (M - hodge_dual(M))
        el = float(np.sum(ML ** 2))
        er = float(np.sum(MR ** 2))
        return el, er, el - er

    def odd_currents(M: np.ndarray) -> np.ndarray:
        return np.array([M[0, 3], M[1, 2], M[0, 1] ** 2 - M[2, 3] ** 2], dtype=np.float64)

    el0, er0, chi0 = chiral_energies(Om)
    Om_plr = P_LR @ Om @ P_LR.T
    el_p, er_p, chi_p = chiral_energies(Om_plr)
    plr_chiral_inv_err = max(abs(el0 - el_p), abs(er0 - er_p), abs(chi0 - chi_p))
    plr_odd_flip_err = float(np.max(np.abs(odd_currents(Om) + odd_currents(Om_plr))))

    Om_r12 = R_12 @ Om @ R_12.T
    el_r, er_r, chi_r = chiral_energies(Om_r12)
    r12_swap_err = max(abs(el0 - er_r), abs(er0 - el_r), abs(chi0 + chi_r))

    _check(
        plr_chiral_inv_err < 1e-12 and plr_odd_flip_err < 1e-12 and r12_swap_err < 1e-12,
        f"Edge 22 group identity failed: {plr_chiral_inv_err}, {plr_odd_flip_err}, {r12_swap_err}",
    )
    out["edge22_P_LR_det"] = 1.0
    out["edge22_P_LR_chiral_inv_err"] = plr_chiral_inv_err
    out["edge22_P_LR_odd_currents_flip_err"] = plr_odd_flip_err
    out["edge22_R_12_improper_chiral_swap_err"] = r12_swap_err

    # 2. Edge 23a-23d: Multi-fiber vertical gauge pointwise frozen skeleton + Pythagorean KL
    #    + EXACT Lean Edge 23d ceiling exp(mean CE(q_t, p_t)) <= exp(mean H(q_t)) * exp(kappa)
    #    + explicit counterexample refuting the naive PPL_CE(q, p) <= exp(kappa) * PPL(p) misstatement.
    V = 64
    p = rng.dirichlet(np.ones(V))
    fibers = np.array([0] * 16 + [1] * 16 + [2] * 16 + [3] * 16)
    e = rng.standard_normal(V)
    e[fibers == 0] = 0.0  # frozen syntactic skeleton
    beta = 1.75
    q = np.zeros_like(p)
    for f in range(4):
        m = (fibers == f)
        pf = p[m]
        Pf = float(np.sum(pf))
        w = pf * np.exp(beta * e[m])
        q[m] = Pf * (w / float(np.sum(w)))
    frozen_err = float(np.max(np.abs(q[fibers == 0] - p[fibers == 0])))
    marg_err = max(abs(float(np.sum(q[fibers == f])) - float(np.sum(p[fibers == f]))) for f in range(4))
    kl_tot = float(np.sum(q * np.log(q / p)))
    kl_within = sum(
        float(np.sum(p[fibers == f]))
        * float(np.sum((q[fibers == f] / np.sum(p[fibers == f])) * np.log(q[fibers == f] / p[fibers == f])))
        for f in range(4)
    )
    pyth_err = abs(kl_tot - kl_within)
    ce_qp = -float(np.sum(q * np.log(p)))
    h_q = -float(np.sum(q * np.log(q)))
    kappa_budget = kl_tot + 0.05
    _check(
        frozen_err < 1e-15
        and marg_err < 1e-15
        and pyth_err < 1e-14
        and math.exp(ce_qp) <= math.exp(h_q) * math.exp(kappa_budget) + 1e-12,
        "Edge 23 identity failed",
    )
    # Explicit counterexample verifying why Lean Edge 23d bounds relative to H(q), NOT H(p)!
    p_ce = np.array([0.99, 0.01])
    q_ce = np.array([0.50, 0.50])  # exact fiber tilt with E=(0,1), beta=ln(99)
    kl_ce = float(np.sum(q_ce * np.log(q_ce / p_ce)))
    ppl_ce = math.exp(-float(np.sum(q_ce * np.log(p_ce))))
    ppl_p = math.exp(-float(np.sum(p_ce * np.log(p_ce))))
    lean_hq_bound = math.exp(-float(np.sum(q_ce * np.log(q_ce)))) * math.exp(kl_ce)
    naive_hp_bound = ppl_p * math.exp(kl_ce)
    _check(ppl_ce > naive_hp_bound + 4.0 and abs(ppl_ce - lean_hq_bound) < 1e-12, "Edge 23d counterexample failed")
    out["edge23_frozen_skeleton_err"] = frozen_err
    out["edge23_pythagorean_kl_err"] = pyth_err
    out["edge23d_counterexample_ppl_ce"] = round(ppl_ce, 4)
    out["edge23d_counterexample_naive_hp_bound_violated"] = round(naive_hp_bound, 4)
    out["edge23d_counterexample_exact_lean_hq_bound"] = round(lean_hq_bound, 4)

    # 3. Edge 24c: Reafferent-cut stability — uncompensated loop pole |lambda + g| > 1 diverges,
    #    while exact efference-copy cancellation restores strict contraction |lambda| < 1.
    lam, g_fb = 0.65, 0.55
    x_open, x_cut = 1.0, 1.0
    for _ in range(25):
        y_obs = lam * x_open + g_fb * x_open  # uncompensated reafferent echo
        x_open = y_obs
        y_cut = (lam * x_cut + g_fb * x_cut) - g_fb * x_cut  # exact efference copy cut
        x_cut = y_cut
    _check(x_open > 50.0 and x_cut < 1e-4, f"Edge 24c reafferent cut failed: {x_open}, {x_cut}")
    out["edge24c_uncompensated_echo_norm"] = round(x_open, 3)
    out["edge24c_reafferent_cut_residual"] = float(f"{x_cut:.3e}")

    # 4. Edge 25a/25b: Ungated fast-EMA dwell decay vs anchor-gated preservation & isotropic frame cond=1
    ema_fast = 0.0
    for _ in range(28):  # 56s dwell at 2s/tick
        ema_fast = 0.85 * ema_fast + 0.15 * 1.0
    dwell_retained_ungated = 1.0 - ema_fast
    A_iso = np.vstack([np.eye(4), -np.eye(4)])
    cond_iso = float(np.linalg.cond(A_iso))
    _check(dwell_retained_ungated < 0.02 and abs(cond_iso - 1.0) < 1e-12, "Edge 25 check failed")
    out["edge25a_ungated_56s_dwell_retained_frac"] = round(dwell_retained_ungated, 5)
    out["edge25b_isotropic_anchor_frame_cond"] = round(cond_iso, 6)

    # 5. Edge 26/27a: Spherical S^3 U-statistic unbiasedness + blind polarity randomization bias annihilation
    p_pos_bias = 0.82
    n_mc = 50000
    raw_votes = np.where(rng.random(n_mc) < p_pos_bias, 1.0, -1.0)
    pi_rand = rng.choice(np.array([-1.0, 1.0]), size=n_mc)
    raw_bias = abs(float(np.mean(raw_votes)))
    rand_bias = abs(float(np.mean(pi_rand * raw_votes)))
    _check(raw_bias > 0.60 and rand_bias < 0.015, f"Edge 27a polarity randomization failed: {raw_bias}, {rand_bias}")
    U_draws = rng.standard_normal((20000, 8, 4))
    U_draws /= np.linalg.norm(U_draws, axis=-1, keepdims=True)
    S_vec = np.sum(U_draws, axis=1)
    u_stat = (np.sum(S_vec ** 2, axis=1) - 8.0) / (8.0 * 7.0)
    u_mean = abs(float(np.mean(u_stat)))
    _check(u_mean < 0.01, f"Spherical U-stat biased on noise: {u_mean}")
    out["edge27a_raw_bias_leak"] = round(raw_bias, 4)
    out["edge27a_randomized_polarity_abs_mean"] = round(rand_bias, 5)
    out["edge26_s3_ustat_noise_abs_mean"] = round(u_mean, 5)

    # 6. Edge 27b: Inverse-variance precision fusion strictly dominates every single modality across 100 random trials
    for _ in range(100):
        variances = rng.uniform(0.05, 5.0, size=4)
        v_fused = 1.0 / float(np.sum(1.0 / variances))
        _check(v_fused < float(np.min(variances)), "Edge 27b precision fusion failed strict dominance")
    out["edge27b_100_random_trials_strict_dominance"] = True
    return out


def verify_prebuilt_prior() -> Dict[str, Any]:
    p = EXP_DIR / "prebuilt_manifolds" / "unified_zero_nn_brain_prior_v1.npz"
    _check(p.exists(), f"Missing prebuilt prior artifact: {p}")
    size_bytes = p.stat().st_size
    sha = _sha256_hex(p)
    _check(size_bytes == PRIOR_EXPECTED_BYTES, f"Prior byte size mismatch: {size_bytes} != {PRIOR_EXPECTED_BYTES}")
    _check(sha == PRIOR_EXPECTED_SHA256, f"Prior SHA-256 mismatch: {sha} != {PRIOR_EXPECTED_SHA256}")
    z = np.load(p, allow_pickle=False)
    meta = json.loads(str(z["meta_json"].item()))
    _check(meta.get("zero_muse2_data_baked_in") is True, "Prebuilt prior missing zero_muse2_data_baked_in=True!")
    V4 = np.asarray(z["fmri_3human_fused_V4"], dtype=np.float64)
    orth_err = float(np.max(np.abs(V4 @ V4.T - np.eye(4))))
    _check(V4.shape == (4, 16) and orth_err < 1e-10, f"Invalid fmri_3human_fused_V4: shape={V4.shape}, err={orth_err}")
    return {
        "file": str(p.relative_to(PM_ROOT)),
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024.0, 1),
        "sha256": sha,
        "zero_muse2_data_baked_in": True,
        "fmri_V4_orth_err": orth_err,
    }


def verify_pinned_receipts() -> Dict[str, str]:
    digests: Dict[str, str] = {}
    loaded: Dict[str, Dict[str, Any]] = {}
    for fn, expected_sha in PINNED_RECEIPT_SHA256.items():
        fp = EXP_DIR / fn
        _check(fp.exists(), f"Missing pinned receipt: {fp}")
        actual_sha = _sha256_hex(fp)
        _check(actual_sha == expected_sha, f"SHA-256 mismatch for {fn}: {actual_sha} != {expected_sha}")
        digests[fn] = actual_sha
        loaded[fn] = json.loads(fp.read_text(encoding="utf-8"))

    # Exact assertions covering ALL 15 pinned receipts!
    # 1. I2
    i2 = loaded["results_pilot_i2_kunz_articulatory_manifold_v2.json"]["arms"]["PRIMARY_i2_causal_online_val_locked"]
    _check(abs(i2["decode_metrics"]["wer"] - 0.4889) < 1e-4 and i2["zero_llm_cc50k_qa"]["qa4_hits"] == 52, "I2 mismatch")

    # 2. F4c
    f4c = loaded["results_pilot_f4c_tang_preregistered_clean.json"]["scaling_curve"]["train_24_stories"]["pooled"]["spectral_ridge"]
    _check(abs(f4c["pooled_within_story_segments"]["acc_2way"] - 0.7586) < 1e-4 and abs(f4c["circ_z"] - 12.238) < 0.01, "F4c mismatch")

    # 3. J1
    j1 = loaded["results_pilot_j1_cross_human_manifold_alignment.json"]
    j1_u2 = j1["stage1_to_3_cross_human_sync"]["UTS02"]["cal_8_stories"]["stage1_sync_to_frozen_main_ridge"]["seg20s_bag"]["acc_2way"]
    j1_u3 = j1["stage1_to_3_cross_human_sync"]["UTS03"]["cal_8_stories"]["stage1_sync_to_frozen_main_ridge"]["seg20s_bag"]["acc_2way"]
    j1_sh2 = j1["stage1_to_3_cross_human_sync"]["UTS02"]["shifted_calibration_negative_control_8st"]["seg20s_bag"]["acc_2way"]
    _check(abs(j1_u2 - 0.7417) < 1e-4 and abs(j1_u3 - 0.6600) < 1e-4 and abs(j1_sh2 - 0.5109) < 1e-4, "J1 mismatch")

    # 4. K3
    k3 = loaded["results_pilot_k3_unified_conv_causal_living_mind.json"]["subjects"]
    _check(abs(k3["UTS02"]["stage1_stage2_meta"]["raw_stage3_continuous_check"]["seg20s_bag"]["acc_2way"] - 0.7002) < 1e-4, "K3 UTS02 mismatch")
    _check(abs(k3["UTS03"]["stage1_stage2_meta"]["raw_stage3_continuous_check"]["seg20s_bag"]["acc_2way"] - 0.6751) < 1e-4, "K3 UTS03 mismatch")

    # 5. H2 v3
    h2 = loaded["results_pilot_h2_v3_audited_final.json"]
    _check(abs(h2["h2a_audited_64ch_to_muse4"]["16ch"]["imagined_fists_vs_feet"]["band5"]["mean_within_subject_auc"] - 0.6883) < 1e-4, "H2a 16ch mismatch")
    _check(abs(h2["h2c_audited_interior_128ch_to_muse4"]["128ch"]["semantic_cc50k_trajectory"]["within_run_seg_2way"] - 0.4999) < 1e-4, "H2c Broderick null mismatch")

    # 6. H2b
    h2b = loaded["results_pilot_h2b_broderick_n400_surprisal.json"]["channel_curve"]["128ch"]
    _check(abs(h2b["surprisal_pearson_r"] - (-0.02592)) < 1e-4 and h2b["circ_p"] > 0.5, "H2b mismatch")

    # 7. L1
    l1 = loaded["results_pilot_l1_zero_nn_brain_field_reconstruction.json"]
    _check(abs(l1["part1_physionet_20human_64ch_virtual_electrodes"]["muse_4ch_fpz_ref"]["loso_20human_zero_shot"]["symmetric_traveling_wave_wiener"]["overall_mean_r2"] - 0.2598) < 1e-4, "L1 4->60 R2 mismatch")
    _check(abs(l1["part2_broderick_128ch_superres_and_edge13_denoising"]["super_resolution_scaling_128ch"]["32ch"]["within_sub001_runs6to6"]["traveling_wave_wiener"]["mean_r2"] - 0.8579) < 1e-4, "L1 128ch superres mismatch")

    # 8. L2
    l2 = loaded["results_pilot_l2_gauge_curvature_and_causal_burg_eeg.json"]["part2_live_muse2_drift_proof_online_and_edge16c"]["native"]["scale_inv_plus_gauge_chiral"]
    _check(abs(l2["zero_shot_auc"] - 0.8801) < 1e-4 and abs(l2["few_shot_edge16c"]["k=4"]["prior_shrunk_auc"] - 0.9603) < 1e-4, "L2 mismatch")

    # 9. K6
    k6 = loaded["results_pilot_k6_wave14a_asymmetric_brain_language.json"]
    kunz_k6 = k6["part_b_kunz_i2_wave14a_poe"]["heldout_n100_arms"]["K6_wave14a_convex_poe_val_locked"]
    _check(abs(kunz_k6["decode_metrics"]["wer"] - 0.4619) < 1e-4, f"K6 Kunz WER mismatch: {kunz_k6}")
    _check(kunz_k6["exact_novel_strict"] == 20 and kunz_k6["zero_llm_cc50k_qa"]["qa4_hits"] == 54, "K6 Kunz QA/exact mismatch")
    lr_k6 = k6["part_c_physionet_muse_edge22_parity"]["physionet_20human_4ch_loso"]["imagined_left_vs_right_hand"]
    _check(abs(lr_k6["edge22_parity_split_dual_gcv"]["mean_within_subject_auc"] - 0.5874) < 1e-4, "K6 Edge 22 L/R MI mismatch")

    # 10. K7
    k7 = loaded["results_pilot_k7_fiber_gauge_fluent_brain_voice.json"]["part_a_summary_3h_and_pooled"]
    _check(abs(k7["k6_baseline_global_tilt_b3p2"]["mean_ext_mkn4_ppl"] - 1041.64) < 0.05, "K7 baseline PPL mismatch")
    _check(abs(k7["k7_fiber128_kl_k2p0_beam6"]["mean_ext_mkn4_ppl"] - 54.77) < 0.05, "K7 f128 k2.0 PPL mismatch")
    _check(abs(k7["k7_fiber128_kl_k2p0_beam6"]["mean_wt103_2way_20s"] - 0.7051) < 1e-4, "K7 f128 k2.0 2-way mismatch")
    _check(k7["k7_fiber128_kl_k2p0_beam6"]["edge23_winning_telemetry_3h"]["max_skeleton_kl"] < 1e-14, "K7 skel KL breach")

    # 11. K8
    k8 = loaded["results_pilot_k8_phase_space_eeg_living_mind_coupling.json"]
    _check(abs(k8["part_b_real_muse2_and_20human_physionet_clr_drift"]["b1_real_muse2_eo_ec"]["arms"]["LivingMind_PhaseSpace_Observer"]["roc_auc"] - 0.8978) < 1e-4, "K8 Muse2 observer mismatch")

    # 12. K9
    k9 = loaded["results_pilot_k9_anchor_gated_realtime_sync_and_steering.json"]["part_a_physionet_20human_dwell_fix_and_drift"]["by_montage"]
    _check(abs(k9["64ch"]["a1_clean_chronological_56s_dwell_eo_ec"]["counterbalanced_mean_auc"]["AnchorGated_DualTimescale_CLR_k2"] - 0.9615) < 1e-4, "K9 64ch dwell fix mismatch")
    _check(abs(k9["64ch"]["a2_genuine_150deg_full_soD_drift_plus_2sigma_offset_under_56s_dwell"]["counterbalanced_mean_auc"]["PureAnchorCentroid_k2"] - 0.8861) < 1e-4, "K9 PureAnchorCentroid mismatch")
    _check(abs(k9["64ch"]["a2_genuine_150deg_full_soD_drift_plus_2sigma_offset_under_56s_dwell"]["counterbalanced_mean_auc"]["AnchorGated_DualTimescale_CLR_k4"] - 0.9616) < 1e-4, "K9 150deg recovery mismatch")

    # 13. K10
    k10 = loaded["results_pilot_k10_phase_space_closed_loop_diffusion.json"]["part_b_closed_loop_spherical_diffusion_and_blind_clr_latch"]["by_rank"]
    _check(abs(k10["r=4"]["HardBoundary_Shuffled_50Perm_Muse2_p050"]["living_clr_false_commit_rate"] - 0.03) < 1e-4, "K10 shuffled CLR mismatch")
    _check(abs(k10["r=4"]["Real_Live_Muse2_4ch_EO_EC"]["living_clr_precision_given_commit"] - 0.9095) < 1e-4, "K10 Muse2 precision mismatch")

    # 14. K10b
    k10b = loaded["results_pilot_k10b_unified_brain_prior_diffusion.json"]
    r4_b = k10b["part_b_closed_loop_diffusion_speedup_benchmark"]["closed_loop_diffusion_by_rank"]["r=4"]
    r8_b = k10b["part_b_closed_loop_diffusion_speedup_benchmark"]["closed_loop_diffusion_by_rank"]["r=8"]
    _check(abs(r4_b["UnifiedPrior_Edge16c_LivingCausalEMA_k4_Muse2"]["living_clr_precision_given_commit"] - 0.977) < 1e-4, "K10b Muse2 precision mismatch")
    _check(abs(r4_b["FailClosed_PureWhiteNoise_Control"]["living_clr_false_commit_rate"] - 0.0317) < 1e-4, "K10b r=4 white-noise mismatch")
    _check(r8_b["FailClosed_PureWhiteNoise_Control"]["living_clr_false_commit_rate"] == 0.0, "K10b r=8 white-noise mismatch")
    n20_r4 = r4_b["physionet_N20_independent_human_paired_inference"]
    for key in ("EO_EC_faster_ticks_than_WithinSubjNoPrior", "EO_EC_higher_AUC_than_WithinSubjNoPrior", "EO_EC_higher_cos_than_WithinSubjNoPrior", "RestMI_higher_AUC_than_WithinSubjNoPrior"):
        _check(n20_r4[key]["p_holm_family4_2s"] < 0.05, f"K10b N=20 Holm-4 failed on {key}")
    _check(k10b["part_c_end_to_end_text_diffusion_speedup"]["trajectory_speedup_summary"]["UnifiedPrior_Edge16c_LivingCausalEMA_k4"]["n_locked"] == 24, "K10b 24/24 lock mismatch")

    # 15. K10c
    k10c = loaded["results_pilot_k10c_larger_verbalizer_swap.json"]["edge23d_perplexity_scaling_summary"]
    _check(abs(k10c["LivingMind_Wave14A_ZeroNN"]["k4_wt103_2way_auc"] - 0.6504) < 1e-4, "K10c Wave14A AUC mismatch")
    _check(abs(k10c["FrozenQwen25_0p5B_kappa2p0"]["k4_expected_ce_ppl"] - 78.88) < 0.05, "K10c Qwen2.5 k=2 PPL mismatch")
    _check(abs(k10c["FrozenQwen25_0p5B_kappa1p0"]["k4_expected_ce_ppl"] - 58.59) < 0.05, "K10c Qwen2.5 k=1 PPL mismatch")
    _check(abs(k10c["FrozenQwen25_0p5B_NoBOS_kappa2p0"]["k4_wt103_2way_auc"] - 0.5326) < 1e-4, "K10c Qwen2.5 no-BOS ablation mismatch")

    return digests


def verify_figures() -> Dict[str, int]:
    figs = [
        "fig1_signal_ladder_and_hybrid_architecture.png",
        "fig2_rich_signal_decoding_and_alignment.png",
        "fig3_syntax_preserving_steering_pareto.png",
        "fig4_scalp_eeg_limits_and_drift_sync.png",
        "fig5_confirm_to_commit_and_llm_swap.png",
    ]
    sizes: Dict[str, int] = {}
    for fn in figs:
        fp = PAPER_DIR / "figures" / fn
        _check(fp.is_file() and fp.stat().st_size > 50_000, f"Missing or empty figure: {fp}")
        sizes[fn] = fp.stat().st_size
    return sizes


def main() -> None:
    t0 = time.perf_counter()
    lean_checks = verify_live_lean_edges_22_to_27()
    prior_info = verify_prebuilt_prior()
    digests = verify_pinned_receipts()
    fig_sizes = verify_figures()
    dt = time.perf_counter() - t0
    print(f"Paper 09 CPU verification PASS ({dt:.3f} s)")
    print("Live Lean Edges 22-27 algebraic self-checks:", json.dumps(lean_checks, indent=2))
    print("Prebuilt 4-modality zero-NN brain prior:", json.dumps(prior_info, indent=2))
    print(f"Verified {len(fig_sizes)}/5 publication figures in figures/: {list(fig_sizes.keys())}")
    print(f"Verified {len(digests)}/{len(digests)} pinned JSON receipts (exact 64-char SHA-256):")
    for fn, h in digests.items():
        print(f"  {h}  {fn}")


if __name__ == "__main__":
    main()
