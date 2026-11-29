#!/usr/bin/env python3
"""
1-Command CPU Reproducibility Verifier for Paper 3 (v1.0.2):
  "Dynamics on the Platonic Sphere: Frozen-Bath Online Insertion,
   Causal Sherman-Morrison Precision Updates, and Zero-NN Active Anchor Selection"

Runs in < 3 seconds on any laptop CPU (pure NumPy + SciPy, zero GPU, zero NNs).
Verifies all dynamical mathematical invariants live via `zero_nn v0.4.0` AND audits
pinned 12-hex SHA-256 prefixes and exact headline numerical values across all 5 frozen
dynamics JSON artifacts archived in `../../results/` (pass `--allow-missing-artifacts`
only when running standalone outside a full repository checkout).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import numpy as np

# Resolve `zero_nn` via relative repository layout (zero hardcoded machine paths)
HERE = Path(__file__).resolve().parent
CANDIDATES = [
    HERE.parents[1],  # platonic-manifolds root
    HERE.parents[2] if len(HERE.parents) > 2 else HERE,
]
for cand in CANDIDATES:
    if (cand / "zero_nn").is_dir():
        sys.path.insert(0, str(cand))
        break

import zero_nn
from zero_nn import (
    LivingPlatonicManifold,
    build_sym_knn_coupling,
    causal_nematic_lohe_rollout,
    causal_prefix_nematic_force,
    causal_sherman_morrison_resolvent_force,
    causal_sherman_morrison_rollout,
    participation_ratio,
    ratio_margin_score,
    row_l2_normalize,
    scale_invariant_sep_ratio,
    select_max_surprise_subset,
)


def _tangent_project(Z: np.ndarray, G: np.ndarray) -> np.ndarray:
    return G - np.sum(Z * G, axis=1, keepdims=True) * Z


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _auroc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    wins = np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])
    return float(wins / (len(pos) * len(neg)))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify Paper 3 (v1.0.2) dynamical invariants and 5 frozen dynamics JSONs."
    )
    parser.add_argument(
        "--allow-missing-artifacts",
        action="store_true",
        help="Skip Step [5] JSON assertions when running outside a full repository checkout.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("=" * 78)
    print(f"PAPER 3 (v1.0.2) — DYNAMICS ON THE PLATONIC SPHERE VERIFIER (zero_nn v{zero_nn.__version__})")
    print("=" * 78)

    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # [1] Sherman-Morrison Precision, Multi-Probe Loewner Contraction & Det-Lemma Telescoping
    # ------------------------------------------------------------------
    T_seq, D_seq = 48, 24
    eps_0 = 2.5
    Z_seq = row_l2_normalize(rng.standard_normal((T_seq, D_seq)))
    V_probes = row_l2_normalize(rng.standard_normal((8, D_seq)))

    P = np.eye(D_seq, dtype=np.float64) / eps_0
    S_running = eps_0 * np.eye(D_seq, dtype=np.float64)
    max_apply_err = 0.0
    max_loewner_err = 0.0
    gains_manual = np.empty(T_seq, dtype=np.float64)
    for t in range(T_seq):
        zt = Z_seq[t]
        u = P @ zt
        q = float(np.dot(zt, u))
        assert q >= -1e-15 and (1.0 + q) >= 1.0
        gains_manual[t] = float(np.log1p(q))

        q_before = np.sum((V_probes @ P) * V_probes, axis=1)
        P_next = P - np.outer(u, u) / (1.0 + q)
        P_next = 0.5 * (P_next + P_next.T)
        S_running = S_running + np.outer(zt, zt)

        # Theorem 1.4: posterior P_{t+1} z_t == u_t / (1 + q_t) verified against dense S_{t+1}^{-1}
        P_dense_next = np.linalg.inv(S_running)
        max_apply_err = max(max_apply_err, float(np.linalg.norm(P_dense_next @ zt - u / (1.0 + q))))

        # Theorem 1.5: Exact Loewner contraction verified against dense inverse S_{t+1}^{-1}
        q_after_dense = np.sum((V_probes @ P_dense_next) * V_probes, axis=1)
        expected_after = q_before - ((V_probes @ u) ** 2) / (1.0 + q)
        max_loewner_err = max(max_loewner_err, float(np.max(np.abs(q_after_dense - expected_after))))
        assert np.all((q_after_dense >= -1e-14) & (q_after_dense <= q_before + 1e-14))
        P = P_next

    S_T = eps_0 * np.eye(D_seq, dtype=np.float64) + Z_seq.T @ Z_seq
    inv_fro_err = float(np.linalg.norm(S_T @ P - np.eye(D_seq), ord="fro"))
    sign, logdet_direct = np.linalg.slogdet(S_T)
    assert sign > 0
    _, gains_lib = causal_sherman_morrison_resolvent_force(Z_seq, gamma_eff=8.0, eps_0=eps_0, mode="huber")
    det_lemma_err = abs(float(logdet_direct) - (D_seq * float(np.log(eps_0)) + float(np.sum(gains_lib))))
    gains_match_err = float(np.max(np.abs(gains_lib - gains_manual)))

    print("\n[1] Sherman-Morrison Precision, Loewner Contraction & Matrix Determinant Lemma:")
    print(
        f"    ||S_T P_T - I||_F={inv_fro_err:.2e} | ||P_{{t+1}} z_t - u_t/(1+q_t)||={max_apply_err:.2e} | "
        f"Loewner(8-probe) err={max_loewner_err:.2e}"
    )
    print(f"    Det-Lemma telescoping err={det_lemma_err:.2e} | lib-vs-manual gains err={gains_match_err:.2e}")
    assert inv_fro_err < 1e-12
    assert max_apply_err < 1e-13
    assert max_loewner_err < 1e-13
    assert det_lemma_err < 1e-12
    assert gains_match_err < 1e-13

    # ------------------------------------------------------------------
    # [2] Live Library Force Verification: Resolvent <-> Huber-Nematic Tangent Duality & Limit
    # ------------------------------------------------------------------
    gamma_test = 8.0
    max_lib_duality_err = 0.0
    for eps_chk in (0.5, 20.0, 240.0):
        F_lib, _ = causal_sherman_morrison_resolvent_force(Z_seq, gamma_eff=gamma_test, eps_0=eps_chk, mode="huber")
        F_lib_tan = _tangent_project(Z_seq, F_lib)
        G_prefix = np.zeros((D_seq, D_seq), dtype=np.float64)
        for t in range(T_seq):
            zt = Z_seq[t]
            G_prefix = G_prefix + np.outer(zt, zt)
            P_inc = np.linalg.inv(G_prefix + eps_chk * np.eye(D_seq))
            huber_vec = -(gamma_test / float(t + 1)) * eps_chk * (G_prefix @ (P_inc @ zt))
            expected_tan = _tangent_project(zt[None, :], huber_vec[None, :])[0]
            max_lib_duality_err = max(max_lib_duality_err, float(np.linalg.norm(F_lib_tan[t] - expected_tan)))

    # Direct library-to-library large-ridge convergence: huber SM (eps=1e6) -> causal_prefix_nematic_force
    eps_large = 1.0e6
    F_hub_large, _ = causal_sherman_morrison_resolvent_force(Z_seq, gamma_eff=gamma_test, eps_0=eps_large, mode="huber")
    F_nem_ref = causal_prefix_nematic_force(Z_seq, gamma_nem=gamma_test)
    lib_limit_err = float(
        np.max(np.linalg.norm(_tangent_project(Z_seq, F_hub_large) - _tangent_project(Z_seq, F_nem_ref), axis=1))
    )

    print("\n[2] Live Library Resolvent <-> Huber-Nematic Tangent Duality & Large-Ridge Limit:")
    print(
        f"    Library Huber tangent duality max err (eps in {{0.5,20,240}})={max_lib_duality_err:.2e} | "
        f"eps=1e6 vs causal_prefix_nematic_force={lib_limit_err:.2e}"
    )
    assert max_lib_duality_err < 1e-10
    assert lib_limit_err < 1e-4

    # ------------------------------------------------------------------
    # [3] Gate 0 Strict Causality (FP64 & FP32) & Depth Anti-Collapse Stabilization
    # ------------------------------------------------------------------
    Z_seq2 = Z_seq.copy()
    cut = T_seq // 2
    Z_seq2[cut:] = row_l2_normalize(rng.standard_normal((T_seq - cut, D_seq)))

    A = np.tril(np.ones((T_seq, T_seq), dtype=np.float64))
    A /= A.sum(axis=1, keepdims=True)

    leaks: Dict[str, float] = {}
    for dtype_name, dt_np in (("fp64", np.float64), ("fp32", np.float32)):
        z1 = Z_seq.astype(dt_np)
        z2 = Z_seq2.astype(dt_np)
        a_dt = A.astype(dt_np)

        fn1 = causal_prefix_nematic_force(z1, gamma_nem=8.0)
        fn2 = causal_prefix_nematic_force(z2, gamma_nem=8.0)
        leaks[f"nem_{dtype_name}"] = float(np.max(np.abs(fn1[:cut] - fn2[:cut])))

        for mode in ("burg", "huber"):
            r1, _ = causal_sherman_morrison_rollout(
                z1, a_dt, gamma_eff=8.0, eps_0=60.0 if mode == "huber" else 0.5, steps=8, mode=mode
            )
            r2, _ = causal_sherman_morrison_rollout(
                z2, a_dt, gamma_eff=8.0, eps_0=60.0 if mode == "huber" else 0.5, steps=8, mode=mode
            )
            leaks[f"{mode}_{dtype_name}"] = float(np.max(np.abs(r1[:cut] - r2[:cut])))

    pr_g0 = participation_ratio(causal_nematic_lohe_rollout(Z_seq, A, gamma_nem=0.0, steps=20))
    pr_nem = participation_ratio(causal_nematic_lohe_rollout(Z_seq, A, gamma_nem=8.0, steps=20))
    Z_hub, _ = causal_sherman_morrison_rollout(Z_seq, A, gamma_eff=8.0, eps_0=60.0, steps=20, mode="huber")
    pr_hub = participation_ratio(Z_hub)

    max_leak = max(leaks.values())
    print("\n[3] Gate 0 Strict Causality (FP64 & FP32) & Depth-20 Anti-Collapse:")
    print(f"    Max future leakage (nem/burg/huber x FP64/FP32)={max_leak:.1e}")
    print(f"    Depth-20 PR: gamma=0 -> {pr_g0:.2f} | running-sum nem -> {pr_nem:.2f} | huber SM -> {pr_hub:.2f}")
    assert max_leak == 0.0
    assert pr_nem > 3.0 * pr_g0 and pr_hub > 3.0 * pr_g0

    # ------------------------------------------------------------------
    # [4] LivingPlatonicManifold: Zero Drift, OOD Sep, D-Optimal Coverage & Scale Invariance
    # ------------------------------------------------------------------
    # 4a. Zero anchor drift & zero batch-composition inter-query drift across all 3 streaming modes
    n_anc, n_q, dim_m = 64, 20, 16
    centers = row_l2_normalize(rng.standard_normal((4, dim_m)))
    lbls = np.arange(n_anc + n_q) % 4
    X = row_l2_normalize(centers[lbls] + 0.35 * rng.standard_normal((n_anc + n_q, dim_m)))
    K_all = np.exp(-np.sum((X[:, None, :] - X[:n_anc][None, :, :]) ** 2, axis=2) / 0.5)
    Kt_tt, Kt_at = build_sym_knn_coupling(K_all, n_train=n_anc, knn_k=12)
    K_q = Kt_at[n_anc:]
    K_q_pert = K_q.copy()
    K_q_pert[0] = rng.uniform(0.0, 1.0, size=n_anc)

    eng = LivingPlatonicManifold(dim=dim_m, geometry="tikhonov_resolvent", eps0=1.0, delta=0.5, eta=0.05)
    eng.fit_anchors(Kt_tt, already_normalized=True)
    Z_anc_orig = eng.Z_anchors.copy()

    max_anc_drift = 0.0
    max_iq_drift = 0.0
    for mode in ("frozen_resolvent", "frozen_burg_ode", "frozen_nematic_ode"):
        eng.reset_surprise_state()
        res1 = eng.ingest_batch(K_q, mode=mode, update_surprise_state=True)
        inv_chk = eng.verify_precision_invariants(res1.embeddings)
        assert inv_chk["logdet_abs_error"] < 1e-12 and inv_chk["inverse_fro_error"] < 1e-12
        eng.reset_surprise_state()
        res2 = eng.ingest_batch(K_q_pert, mode=mode, update_surprise_state=False)
        max_anc_drift = max(max_anc_drift, float(np.max(np.abs(eng.Z_anchors - Z_anc_orig))))
        max_iq_drift = max(max_iq_drift, float(np.max(np.abs(res1.embeddings[1:] - res2.embeddings[1:]))))

    # 4b. Clean orthogonal-subspace OOD separation routed directly through `LivingPlatonicManifold.score_surprise`
    # Compare queries drawn from the leading 4 singular directions of the fitted atlas vs. its trailing 4 directions
    V_top = np.linalg.svd(eng.Z_anchors, full_matrices=True)[2]  # (16, 16) right singular vectors
    Z_id_te = row_l2_normalize(rng.standard_normal((30, 4)) @ V_top[:4])
    Z_ood_te = row_l2_normalize(rng.standard_normal((30, 4)) @ V_top[-4:])
    s_id = np.asarray(eng.score_surprise(Z_id_te, use_initial_precision=True), dtype=np.float64)
    s_ood = np.asarray(eng.score_surprise(Z_ood_te, use_initial_precision=True), dtype=np.float64)
    syn_ood_auroc = _auroc_binary(np.concatenate([s_id, s_ood]), np.array([0] * 30 + [1] * 30))

    # 4c. D-optimal cluster coverage via select_max_surprise_subset + exact dense log-det check
    K_cl, D_cl = 8, 16
    basis_cl = np.eye(D_cl)[:K_cl]
    sizes = [30, 30, 30, 20, 4, 4, 3, 3]
    pts, c_ids = [], []
    for cid, sz in enumerate(sizes):
        pts.append(row_l2_normalize(basis_cl[cid] + 0.08 * rng.standard_normal((sz, D_cl))))
        c_ids.extend([cid] * sz)
    Z_cl = np.vstack(pts)
    c_ids_arr = np.array(c_ids)
    sel_sm = select_max_surprise_subset(Z_cl, k=K_cl, eps0=1.0)
    _, ld_sm_dense = np.linalg.slogdet(np.eye(D_cl) + Z_cl[sel_sm.indices].T @ Z_cl[sel_sm.indices])
    sel_ld_err = abs(sel_sm.final_logdet - float(ld_sm_dense))
    sm_clusters = len(set(c_ids_arr[sel_sm.indices].tolist()))
    rand_covs, rand_lds = [], []
    for _ in range(30):
        idx_r = rng.choice(len(Z_cl), size=K_cl, replace=False)
        rand_covs.append(len(set(c_ids_arr[idx_r].tolist())))
        _, ld_r = np.linalg.slogdet(np.eye(D_cl) + Z_cl[idx_r].T @ Z_cl[idx_r])
        rand_lds.append(float(ld_r))

    # 4d. Positive scale invariance of ratio_margin_score & scale_invariant_sep_ratio
    z_q = rng.standard_normal(16)
    C_mu = rng.standard_normal((5, 16))
    radii = rng.uniform(0.2, 1.5, size=5)
    r_cos_1 = ratio_margin_score(z_q, C_mu, metric="cosine", class_radii=radii)
    r_cos_2 = ratio_margin_score(7.3 * z_q, 0.19 * C_mu, metric="cosine", class_radii=0.19 * radii)
    r_dst_1 = ratio_margin_score(z_q, C_mu, metric="distance", class_radii=radii)
    r_dst_2 = ratio_margin_score(7.3 * z_q, 7.3 * C_mu, metric="distance", class_radii=7.3 * radii)
    sep_err = abs(
        scale_invariant_sep_ratio(1.8, 0.4, 0.7) - scale_invariant_sep_ratio(7.3 * 1.8, 7.3 * 0.4, 7.3 * 0.7)
    )
    scale_err = max(abs(r_cos_1.ratio - r_cos_2.ratio), abs(r_dst_1.ratio - r_dst_2.ratio), sep_err)

    print("\n[4] LivingPlatonicManifold Streaming, OOD Separation, D-Optimal Coverage & Probing:")
    print(
        f"    Anchor drift={max_anc_drift:.1e} | Inter-query drift={max_iq_drift:.1e} | "
        f"score_surprise OOD AUROC={syn_ood_auroc:.4f}"
    )
    print(
        f"    D-optimal k=8 coverage={sm_clusters}/8 (logdet={sel_sm.final_logdet:.3f}, err={sel_ld_err:.2e}) vs. "
        f"random={np.mean(rand_covs):.2f}/8 (logdet={np.mean(rand_lds):.3f}) | scale err={scale_err:.2e}"
    )
    assert max_anc_drift == 0.0 and max_iq_drift == 0.0
    assert syn_ood_auroc > 0.99
    assert sel_ld_err < 1e-12
    assert sm_clusters == K_cl and sm_clusters > float(np.mean(rand_covs)) + 2.0
    assert sel_sm.final_logdet > float(np.mean(rand_lds)) + 0.5 and sel_sm.final_logdet > float(np.max(rand_lds))
    assert scale_err < 1e-14

    # ------------------------------------------------------------------
    # [5] Pinned 12-Hex SHA-256 & Exact Headline Audit of All 5 Frozen Dynamics JSONs
    # ------------------------------------------------------------------
    res_dir = HERE.parents[1] / "results"
    artifact_checks: Dict[str, Tuple[str, str, Callable[[Dict[str, Any]], bool]]] = {
        "results_online_insertion_bench.json": (
            "79205b0545f8",
            "anchor_drift == 0.0, nystrom_ms == 0.0215, lohe_T20_ms == 0.6019, speedup == 1626.6x",
            lambda d: d["world_graph_e6_v4"]["anchor_drift_online"] == 0.0
            and abs(d["world_graph_e6_v4"]["nystrom_online"]["ms_per_entity"] - 0.0215) < 1e-9
            and abs(d["world_graph_e6_v4"]["lohe_frozen_bath_curve"]["T=20"]["ms_per_entity"] - 0.6019) < 1e-9
            and abs(d["world_graph_e6_v4"]["vs_transductive_full_recompute_oracle"]["speedup_T20_vs_recompute"] - 1626.6) < 1e-9,
        ),
        "results_adiabatic_ablation_5seed.json": (
            "4cd166071c86",
            "fresh_eigh == 0.0222, +7.55 pp (p<=0.0009), burg_drift == -0.95 pp (p=0.0336), nem_auto == 0.5793",
            lambda d: abs(d["summary"]["fresh_eigh_signfixed"]["top10_mean"] - 0.0222) < 1e-9
            and abs(d["summary"]["ctrl_frozen_res_t0_fresh_rows"]["top10_mean"] - 0.5724) < 1e-9
            and abs(d["summary"]["burg_a1_adiabatic"]["top10_mean"] - 0.5692) < 1e-9
            and abs(d["summary"]["nematic_auto_adiabatic"]["top10_mean"] - 0.5793) < 1e-9
            and abs(d["object_cluster_tests_holm9"]["ctrl_frozen_res_fresh_vs_stale"]["diff_pp"] - 7.55) < 1e-9
            and d["object_cluster_tests_holm9"]["ctrl_frozen_res_fresh_vs_stale"]["p_holm_2s"] <= 0.0009 + 1e-9
            and abs(d["object_cluster_tests_holm9"]["burg_tracked_vs_ctrl_frozen_burg_fresh"]["diff_pp"] - (-0.95)) < 1e-9
            and abs(d["object_cluster_tests_holm9"]["burg_tracked_vs_ctrl_frozen_burg_fresh"]["p_holm_2s"] - 0.033594) < 1e-5,
        ),
        "results_adiabatic_gauge_tracking_5llm.json": (
            "bc09c8ff5860",
            "Regime B FrozStale == 0.5965, BurgODE == 0.5673, FreshSign == 0.0536",
            lambda d: abs(d["regime_B_view_homotopy"]["summary_mean_after_t0"]["frozen_res_stale_top10"] - 0.5965) < 1e-9
            and abs(d["regime_B_view_homotopy"]["summary_mean_after_t0"]["burg_adiabatic_top10"] - 0.5673) < 1e-9
            and abs(d["regime_B_view_homotopy"]["summary_mean_after_t0"]["fresh_eigh_signfixed_top10"] - 0.0536) < 1e-9,
        ),
        "results_causal_sherman_morrison_burg.json": (
            "7af7fae56cfc",
            "Gate0 4/4 == 0.0, m48 nem_run_g8 @S32 == 0.8181, speed ratios 1.33x/1.15x/1.19x, huber_e240 == 0.8056, burg_e0.5 == 0.0125",
            lambda d: all(
                d["invariants"]["gate0_causality_max_abs_diff"][dt][md] == 0.0
                for dt in ("fp64", "fp32")
                for md in ("burg", "huber")
            )
            and abs(d["mqar_m16_D32_S32"]["causal_nem_run_g=8.0"]["sec"] - 1.2) < 1e-9
            and abs(d["mqar_m32_D64_S32"]["causal_nem_run_g=8.0"]["sec"] - 3.41) < 1e-9
            and abs(d["mqar_m48_D128_S32"]["causal_nem_run_g=8.0"]["sec"] - 7.71) < 1e-9
            and abs(
                float(np.median([d["mqar_m16_D32_S32"][f"huber_sm_g=8.0_e={e}"]["sec"] for e in (20, 40, 80, 120, 240)]))
                / d["mqar_m16_D32_S32"]["causal_nem_run_g=8.0"]["sec"]
                - (1.60 / 1.20)
            ) < 1e-9
            and abs(
                float(np.median([d["mqar_m32_D64_S32"][f"huber_sm_g=8.0_e={e}"]["sec"] for e in (20, 40, 80, 120, 240)]))
                / d["mqar_m32_D64_S32"]["causal_nem_run_g=8.0"]["sec"]
                - (3.93 / 3.41)
            ) < 1e-9
            and abs(
                float(np.median([d["mqar_m48_D128_S32"][f"huber_sm_g=8.0_e={e}"]["sec"] for e in (20, 40, 80, 120, 240)]))
                / d["mqar_m48_D128_S32"]["causal_nem_run_g=8.0"]["sec"]
                - (9.14 / 7.71)
            ) < 1e-9
            and abs(d["mqar_m48_D128_S32"]["causal_nem_run_g=8.0"]["acc_S32"] - 0.8181) < 1e-9
            and abs(d["mqar_m48_D128_S32"]["huber_sm_g=8.0_e=240"]["acc_S32"] - 0.8056) < 1e-9
            and abs(d["mqar_m48_D128_S32"]["causal_burg_a=1.0_e0.5"]["acc_S32"] - 0.0125) < 1e-9,
        ),
        "results_living_manifold_surprise_5llm.json": (
            "a084d56668e8",
            "gate 0.1562 ms, B1 N=64/128 SM (rho=0.9597/0.8881, 4/4 N=128 p<=0.0032), A1 0.6181/0.4446, A3 0.7780",
            lambda d: abs(d["engine_gate_and_throughput"]["throughput_median_of_5"]["frozen_resolvent_batch_ms_per_item"]["median_ms_per_item"] - 0.1562) < 1e-9
            and abs(d["experiment_b_active_anchors"]["protocol_b1_unpaired_pca64"]["64"]["max_surprise_sm_eps1"]["top10_mean"] - 0.2882) < 1e-9
            and abs(d["experiment_b_active_anchors"]["budget_metadata"]["64"]["b1_logdet_top10_spearman_rho"] - 0.9597) < 1e-9
            and abs(d["experiment_b_active_anchors"]["budget_metadata"]["128"]["b1_logdet_top10_spearman_rho"] - 0.8881) < 1e-9
            and abs(d["experiment_b_active_anchors"]["protocol_b1_unpaired_pca64"]["128"]["max_surprise_sm_eps1"]["top10_mean"] - 0.3634) < 1e-9
            and all(
                d["experiment_b_active_anchors"]["object_cluster_tests_b1_primary_holm20"][ck]["p_holm_20"] <= 0.0032 + 1e-9
                for ck in (
                    "N128_sm_eps1_vs_random",
                    "N128_sm_eps1_vs_lev_sampling_zp64",
                    "N128_sm_eps1_vs_kmeanspp_zp64",
                    "N128_sm_eps1_vs_fps",
                )
            )
            and abs(d["experiment_a_surprise"]["a1_5llm_lodo"]["macro_auroc"]["sm_static_eps1"] - 0.6181) < 1e-9
            and abs(d["experiment_a_surprise"]["a1_5llm_lodo"]["macro_auroc"]["sm_online_eps1_perm150_mean"] - 0.4446) < 1e-9
            and abs(d["experiment_a3_ratio_probing"]["ratio_margin_correctness_auroc"] - 0.7780) < 1e-9,
        ),
    }

    print("\n[5] Pinned 12-Hex SHA-256 & Exact Headline Audit of All 5 Frozen Dynamics JSONs:")
    verified = 0
    for fname, (sha_prefix, desc, check_fn) in artifact_checks.items():
        p = res_dir / fname
        if not p.exists():
            if args.allow_missing_artifacts:
                print(f"    [SKIP] {fname} (not present; --allow-missing-artifacts)")
                continue
            raise FileNotFoundError(f"Required frozen dynamics artifact missing: {p}")
        digest = _sha256_file(p)
        assert digest.startswith(sha_prefix), f"SHA-256 mismatch for {fname}: expected {sha_prefix}.., got {digest[:12]}.."
        data = json.loads(p.read_text(encoding="utf-8"))
        assert check_fn(data), f"Headline assertion failed for {fname}: {desc}"
        verified += 1
        print(f"    [PASS] {fname} (sha256:{digest[:12]}..) — {desc}")
    if not args.allow_missing_artifacts:
        assert verified == len(artifact_checks)

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 78)
    print(f"ALL 4 DYNAMICAL INVARIANTS + {verified}/{len(artifact_checks)} FROZEN JSON AUDITS PASSED IN {elapsed:.2f}s!")
    print("=" * 78)


if __name__ == "__main__":
    main()
