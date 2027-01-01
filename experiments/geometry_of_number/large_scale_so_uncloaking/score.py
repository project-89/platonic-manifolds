"""Pre-registered exact statistical scoring & invariant verification for Experiment R-J22."""
from __future__ import annotations

import itertools
import math
from typing import Any
import numpy as np

from .worlds import CONF_SEED_HI, CONF_SEED_LO, DERIVED_SEED_SCHEME, DEV_SEED_HI, DEV_SEED_LO


# ==============================================================================
# 1. Exact Non-Parametric Tests & Holm-Bonferroni Step-Down Adjustment
# ==============================================================================

def exact_paired_sign_flip_p(diffs: list[float] | np.ndarray) -> float:
    """Exact 1-sided paired sign-flip permutation p-value (complete 2^n enumeration for n <= 16).

    Tests H1: E[diff] > 0. Takes `obs` directly from the all-+1 row of `signs @ d` with a relative
    tolerance `1e-12 * max(sum(|d|), 1.0)` so floating-point rounding never yields impossible p = 0.
    """
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    if n == 0:
        return 1.0
    if n > 16:
        raise ValueError(f"Complete enumeration supports n <= 16, got {n}")
    scale = float(np.sum(np.abs(d)))
    if scale <= 1e-15:
        return 1.0
    rel_tol = 1e-12 * max(scale, 1.0)
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
    sums = signs @ d
    obs = float(sums[-1])
    ge = int(np.sum(sums >= obs - rel_tol))
    return float(ge / (1 << n))


def exact_sign_test_p(n_wins: int, n_total: int) -> float:
    """Exact 1-sided binomial sign test P(Bin(n_total, 0.5) >= n_wins)."""
    if n_total <= 0:
        return 1.0
    tail = sum(math.comb(n_total, k) for k in range(n_wins, n_total + 1))
    return float(tail / (2 ** n_total))


def exact_two_sample_perm_less_p(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> float:
    """Exact 1-sided two-sample permutation test on means for H1: mean(x) < mean(y)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    nx, ny = len(xa), len(ya)
    if nx == 0 or ny == 0:
        return 1.0
    pooled = np.concatenate([xa, ya])
    rel_tol = 1e-12 * max(float(np.sum(np.abs(pooled))), 1.0)
    obs = float(np.sum(pooled[:nx]))
    total = 0
    le = 0
    for idxs in itertools.combinations(range(nx + ny), nx):
        total += 1
        if float(np.sum(pooled[list(idxs)])) <= obs + rel_tol:
            le += 1
    return float(le / total)


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    """Exact step-down Holm-Bonferroni adjusted p-values (monotone non-decreasing, capped at 1.0)."""
    items = sorted(p_map.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    out: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, (m - idx) * float(p))
        running_max = max(running_max, adj)
        out[k] = running_max
    return out


# ==============================================================================
# 2. Gate & Invariant Evaluation (Strictly Recomputed from Raw Per-World Rows)
# ==============================================================================

def _by_subgate(rows: list[dict[str, Any]], subgate: str) -> list[dict[str, Any]]:
    return sorted([r for r in rows if r["subgate"] == subgate], key=lambda r: r["name"])


def _all_finite(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float, np.number)):
        return bool(np.isfinite(float(obj)))
    if isinstance(obj, dict):
        return all(_all_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_all_finite(v) for v in obj)
    return True


def _mean(vals: list[float]) -> float:
    return float(np.mean(vals)) if vals else 0.0


def _med(vals: list[float]) -> float:
    return float(np.median(vals)) if vals else 0.0


def evaluate_all(
    rows: list[dict[str, Any]],
    mode: str,
    provenance: dict[str, Any],
    npz_parity_ok: bool,
) -> dict[str, Any]:
    """Evaluate all 4 pre-registered gates (36 checks) and 5 structural invariants from raw rows.

    Smoke and confirm use identical quantitative statistics and thresholds; items that cannot be
    evaluated in smoke (`g2_scale_8k_flagship_sharding_rescue`, Holm p-value thresholds, and the
    56-world pooled sign-test p-value threshold) are explicitly recorded in `not_evaluated_in_smoke`
    rather than marked True.
    """
    is_conf = mode == "confirm"
    alpha_h = 0.05

    # ==========================================================================
    # Gate 1 — Foundations, Lean Verification, C++ Parity, RK2 & Geometry (8 checks)
    # ==========================================================================
    g1_rows = _by_subgate(rows, "foundations")
    if len(g1_rows) != 1:
        raise RuntimeError(f"Expected 1 gate1 foundations row, got {len(g1_rows)}")
    g1 = g1_rows[0]["metrics"]
    g1_checks: dict[str, bool | None] = {
        "g1_gauss_cf_and_kstar": bool(g1["cf_max_err"] <= 1e-14 and g1["kstar_res"] <= 1e-13),
        "g1_thm1_spectral_occlusion_and_local_lock": bool(
            abs(g1["thm1_e_a"] - 128.0) <= 1e-11
            and g1["thm1_e_b"] <= 1e-11
            and g1["thm1_n_comp"] == 2
            and g1["thm1_lock_err"] <= 1e-13
        ),
        "g1_thm2_haar_variance_and_bbp": bool(
            g1["thm2_var_c8_rel_err"] <= 0.06
            and g1["thm2_var_c16_rel_err"] <= 0.06
            and g1["thm2_bbp_err"] <= 1e-15
        ),
        "g1_thm3_dia111_girth6_and_cleavage": bool(
            g1["dia111_n3"] == 0
            and g1["dia111_n4"] == 0
            and g1["dia111_tr_a5"] == 0
            and g1["dia111_is_bipartite"]
            and g1["dia111_d_bulk"] == 4
            and g1["dia111_d_rim"] == 3
            and g1["dia111_ghom_rel_err"] <= 1e-12
            and g1["thm3_h111_val"] > 0.0
            and g1["thm3_h100_val"] < 0.0
            and g1["thm3_hess_err"] <= 1e-7
        ),
        "g1_thm4_post_pulse_rk2_ascent": bool(
            g1["rk2_mono_violations"] == 0
            and g1["rk2_bal_err"] <= 1e-5
            and g1["rk2_max_orth_err"] <= 1e-12
            and g1["rk2_order_ratio"] <= 0.25
        ),
        "g1_cpp_kernel_parity_and_chunk_invariance": bool(
            g1["cpp_vs_naive_u_err"] <= 1e-13
            and g1["cpp_vs_naive_k_err"] <= 1e-13
            and g1["cpp_chunk_u_diff"] == 0.0
            and g1["cpp_chunk_k_diff"] == 0.0
        ),
        "g1_prod_vs_rk2_short_horizon": bool(
            g1["prod_vs_rk2_k_err"] <= 1e-2 and g1["prod_vs_rk2_u_err"] <= 5e-2
        ),
        "g1_thm5_surface_area_and_3d_ghom": bool(
            g1["thm5_surf_ok"] and g1["ghom3_rel_err"] <= 1e-12
        ),
    }

    # ==========================================================================
    # Gate 2 — Multiscale Spectral Occlusion & Large-Scale 3D Sharding Ladder (10 checks)
    # ==========================================================================
    r_hc = _by_subgate(rows, "g2_hetero_clean")
    r_hn = _by_subgate(rows, "g2_hetero_noisy")
    r_hi = _by_subgate(rows, "g2_intact_hetero")
    r_ex = _by_subgate(rows, "g2_pure_expander_1k")
    r_1k = _by_subgate(rows, "g2_scale_1k_3d")
    r_4k = _by_subgate(rows, "g2_scale_4k_3d")
    r_8k = _by_subgate(rows, "g2_scale_8k_3d")

    g2_p_raw = {
        "p_het_clean_vs_p128_manB": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_manB_f1"] - r["metrics"]["proj128_manB_f1"] for r in r_hc]
        ),
        "p_het_clean_vs_p256_all": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_all_f1"] - r["metrics"]["projbest256_all_f1"] for r in r_hc]
        ),
        "p_het_clean_vs_p256_manB": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_manB_f1"] - r["metrics"]["projbest256_manB_f1"] for r in r_hc]
        ),
        "p_het_clean_vs_tri_manB": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_manB_f1"] - r["metrics"]["tri_manB_f1"] for r in r_hc]
        ),
        "p_het_noisy_vs_p128_manB": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_manB_f1"] - r["metrics"]["proj128_manB_f1"] for r in r_hn]
        ),
        "p_het_noisy_vs_p256_all": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_all_f1"] - r["metrics"]["projbest256_all_f1"] for r in r_hn]
        ),
        "p_het_noisy_vs_p256_manB": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_manB_f1"] - r["metrics"]["projbest256_manB_f1"] for r in r_hn]
        ),
        "p_scale1k_pulse_vs_np_f1": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_f1"] - r["metrics"]["nopulse_f1"] for r in r_1k]
        ),
        "p_scale1k_pulse_vs_np_det": exact_paired_sign_flip_p(
            [r["metrics"]["nopulse_n_detached_cluster_verts"] - r["metrics"]["pulse_n_detached_cluster_verts"] for r in r_1k]
        ),
        "p_scale1k_pulse_vs_p32_f1": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_f1"] - r["metrics"]["proj32_f1"] for r in r_1k]
        ),
        "p_het_seam_vs_intact_g": exact_two_sample_perm_less_p(
            [r["metrics"]["pulse_all_mean_rim_g"] for r in r_hc],
            [r["metrics"]["pulse_all_mean_rim_g"] for r in r_hi],
        ),
    }
    g2_p_holm = holm_bonferroni(g2_p_raw)

    n_hc = len(r_hc)
    n_hn = len(r_hn)
    n_1k = len(r_1k)

    hc_all_f1 = [r["metrics"]["pulse_all_f1"] for r in r_hc]
    hc_manA_f1 = [r["metrics"]["pulse_manA_f1"] for r in r_hc]
    hc_manB_f1 = [r["metrics"]["pulse_manB_f1"] for r in r_hc]
    hc_max_g = [r["metrics"]["pulse_all_max_rim_g"] for r in r_hc]
    hc_mean_g = [r["metrics"]["pulse_all_mean_rim_g"] for r in r_hc]
    hc_4of4_rim = sum(1 for r in r_hc if r["metrics"]["pulse_n_cracks_uncloaked_1e2"] == 4)
    hc_p128_all = [r["metrics"]["proj128_all_f1"] for r in r_hc]
    hc_p128_manB = [r["metrics"]["proj128_manB_f1"] for r in r_hc]
    hc_p256_all = [r["metrics"]["projbest256_all_f1"] for r in r_hc]
    hc_p256_manB = [r["metrics"]["projbest256_manB_f1"] for r in r_hc]
    hc_tri_manB_auc = [r["metrics"]["tri_manB_auroc"] for r in r_hc]

    hn_all_f1 = [r["metrics"]["pulse_all_f1"] for r in r_hn]
    hn_manB_f1 = [r["metrics"]["pulse_manB_f1"] for r in r_hn]
    hn_max_g = [r["metrics"]["pulse_all_max_rim_g"] for r in r_hn]
    hn_mean_g = [r["metrics"]["pulse_all_mean_rim_g"] for r in r_hn]
    hn_4of4_rim = sum(1 for r in r_hn if r["metrics"]["pulse_n_cracks_uncloaked_1e2"] == 4)
    hn_p128_all = [r["metrics"]["proj128_all_f1"] for r in r_hn]
    hn_p128_manB = [r["metrics"]["proj128_manB_f1"] for r in r_hn]
    hn_p256_all = [r["metrics"]["projbest256_all_f1"] for r in r_hn]
    hn_p256_manB = [r["metrics"]["projbest256_manB_f1"] for r in r_hn]
    hn_tri_manB_auc = [r["metrics"]["tri_manB_auroc"] for r in r_hn]

    s1k_pf1 = [r["metrics"]["pulse_f1"] for r in r_1k]
    s1k_pauc = [r["metrics"]["pulse_auroc"] for r in r_1k]
    s1k_pig = [r["metrics"]["pulse_int_g"] for r in r_1k]
    s1k_pdet = [r["metrics"]["pulse_n_detached_cluster_verts"] for r in r_1k]
    s1k_pms = [r["metrics"]["pulse_n_multisite_shards"] for r in r_1k]
    s1k_npf1 = [r["metrics"]["nopulse_f1"] for r in r_1k]
    s1k_npdet = [r["metrics"]["nopulse_n_detached_cluster_verts"] for r in r_1k]
    s1k_npms = [r["metrics"]["nopulse_n_multisite_shards"] for r in r_1k]
    s1k_p32 = [r["metrics"]["proj32_f1"] for r in r_1k]
    s1k_p128 = [r["metrics"]["proj128_f1"] for r in r_1k]
    s1k_tri_auc = [r["metrics"]["tri_auroc"] for r in r_1k]

    s4k_med_ig = _med([r["metrics"]["pulse_int_g"] for r in r_4k])
    s4k_med_rg = _med([r["metrics"]["pulse_rim_g"] for r in r_4k])
    g2_4k_ok = bool(len(r_4k) >= 1) and all(
        r["metrics"]["nopulse_n_multisite_shards"] >= 5
        and r["metrics"]["nopulse_n_detached_cluster_verts"] >= 100
        and r["metrics"]["pulse_f1"] >= 0.990
        and r["metrics"]["pulse_n_multisite_shards"] * 10 <= r["metrics"]["nopulse_n_multisite_shards"]
        and r["metrics"]["pulse_max_detached_cluster_size"] <= 4
        and r["metrics"]["pulse_n_detached_cluster_verts"] * 10 <= r["metrics"]["nopulse_n_detached_cluster_verts"]
        and r["metrics"]["pulse_f1"] > r["metrics"]["nopulse_f1"]
        and r["metrics"]["pulse_f1"] > r["metrics"]["proj32_f1"]
        and r["metrics"]["pulse_f1"] > r["metrics"]["proj64_f1"]
        for r in r_4k
    ) and (s4k_med_ig <= 0.10 and (s4k_med_ig <= s4k_med_rg or s4k_med_ig <= 1e-3))

    g2_8k_ok: bool | None
    if len(r_8k) == 0 and not is_conf:
        g2_8k_ok = None
    else:
        g2_8k_ok = bool(len(r_8k) == 1) and all(
            r["metrics"]["nopulse_n_multisite_shards"] >= 5
            and r["metrics"]["nopulse_n_detached_cluster_verts"] >= 100
            and r["metrics"]["pulse_f1"] >= 0.990
            and r["metrics"]["pulse_n_multisite_shards"] * 10 <= r["metrics"]["nopulse_n_multisite_shards"]
            and r["metrics"]["pulse_max_detached_cluster_size"] <= 4
            and r["metrics"]["pulse_n_detached_cluster_verts"] * 10 <= r["metrics"]["nopulse_n_detached_cluster_verts"]
            and r["metrics"]["pulse_f1"] > r["metrics"]["nopulse_f1"]
            and r["metrics"]["pulse_int_g"] <= 0.10
            and (r["metrics"]["pulse_int_g"] <= r["metrics"]["pulse_rim_g"] or r["metrics"]["pulse_int_g"] <= 1e-3)
            for r in r_8k
        )

    g2_checks: dict[str, bool | None] = {
        "g2_hetero_clean_recovery_and_uncloaking": bool(
            _mean(hc_all_f1) >= 0.995
            and _mean(hc_manA_f1) >= 0.995
            and _mean(hc_manB_f1) >= 0.995
            and _med(hc_mean_g) <= 1e-3
            and _med(hc_max_g) <= 1e-2
            and (hc_4of4_rim / max(n_hc, 1)) >= 0.875
        ),
        "g2_hetero_clean_spectral_occlusion_and_beats_proj256_and_tri": bool(
            _mean(hc_p128_all) <= 0.78
            and _mean(hc_p128_manB) <= 0.60
            and _mean(hc_tri_manB_auc) <= 0.56
            and (_mean(hc_all_f1) - _mean(hc_p128_all)) >= 0.20
            and (_mean(hc_manB_f1) - _mean(hc_p128_manB)) >= 0.35
            and (_mean(hc_all_f1) - _mean(hc_p256_all)) >= 0.015
            and (_mean(hc_manB_f1) - _mean(hc_p256_manB)) >= 0.03
            and all(
                r["metrics"]["pulse_all_f1"] > r["metrics"]["projbest256_all_f1"]
                and r["metrics"]["pulse_manB_f1"] > r["metrics"]["projbest256_manB_f1"]
                and r["metrics"]["pulse_manB_f1"] > r["metrics"]["tri_manB_f1"]
                for r in r_hc
            )
            and (not is_conf or (
                g2_p_holm["p_het_clean_vs_p128_manB"] < alpha_h
                and g2_p_holm["p_het_clean_vs_p256_all"] < alpha_h
                and g2_p_holm["p_het_clean_vs_p256_manB"] < alpha_h
                and g2_p_holm["p_het_clean_vs_tri_manB"] < alpha_h
            ))
        ),
        "g2_hetero_noisy_recovery_and_uncloaking": bool(
            _mean(hn_all_f1) >= 0.990
            and _mean(hn_manB_f1) >= 0.990
            and _med(hn_mean_g) <= 1e-3
            and _med(hn_max_g) <= 1e-2
            and (hn_4of4_rim / max(n_hn, 1)) >= 0.875
        ),
        "g2_hetero_noisy_spectral_occlusion_and_beats_proj256_and_tri": bool(
            _mean(hn_p128_all) <= 0.78
            and _mean(hn_p128_manB) <= 0.60
            and _mean(hn_tri_manB_auc) <= 0.56
            and (_mean(hn_all_f1) - _mean(hn_p128_all)) >= 0.20
            and (_mean(hn_manB_f1) - _mean(hn_p128_manB)) >= 0.35
            and (_mean(hn_all_f1) - _mean(hn_p256_all)) >= 0.015
            and (_mean(hn_manB_f1) - _mean(hn_p256_manB)) >= 0.03
            and all(
                r["metrics"]["pulse_all_f1"] > r["metrics"]["projbest256_all_f1"]
                and r["metrics"]["pulse_manB_f1"] > r["metrics"]["projbest256_manB_f1"]
                and r["metrics"]["pulse_manB_f1"] > r["metrics"]["tri_manB_f1"]
                for r in r_hn
            )
            and (not is_conf or (
                g2_p_holm["p_het_noisy_vs_p128_manB"] < alpha_h
                and g2_p_holm["p_het_noisy_vs_p256_all"] < alpha_h
                and g2_p_holm["p_het_noisy_vs_p256_manB"] < alpha_h
            ))
        ),
        "g2_hetero_intact_and_expander_controls": bool(
            min(r["metrics"]["pulse_all_min_rim_g"] for r in r_hi) >= 0.85
            and _mean([r["metrics"]["pulse_all_f1"] for r in r_hi]) >= 0.995
            and max(r["metrics"]["pulse_active_triangles"] for r in r_ex) == 0
            and (not is_conf or g2_p_holm["p_het_seam_vs_intact_g"] < alpha_h)
        ),
        "g2_scale_1k_pulse_recovery_and_uncloaking": bool(
            _mean(s1k_pf1) >= 0.990
            and _mean(s1k_pauc) >= 0.995
            and _med(s1k_pig) <= 1e-3
            and (sum(1 for v in s1k_pig if v <= 1e-3) / max(n_1k, 1)) >= 0.875
        ),
        "g2_scale_1k_causal_shard_rescue": bool(
            _mean(s1k_pf1) > _mean(s1k_npf1)
            and sum(s1k_npdet) > 0
            and sum(s1k_pdet) <= 0.25 * sum(s1k_npdet)
            and sum(s1k_pms) < sum(s1k_npms)
            and (not is_conf or (
                g2_p_holm["p_scale1k_pulse_vs_np_f1"] < alpha_h
                and g2_p_holm["p_scale1k_pulse_vs_np_det"] < alpha_h
            ))
        ),
        "g2_scale_1k_beats_proj32_and_tri": bool(
            _mean(s1k_tri_auc) <= 0.56
            and all(r["metrics"]["pulse_f1"] > r["metrics"]["proj32_f1"] for r in r_1k)
            and (_mean(s1k_pf1) - _mean(s1k_p32)) >= 0.03
            and _mean(s1k_pf1) > _mean(s1k_p128)
            and (not is_conf or g2_p_holm["p_scale1k_pulse_vs_p32_f1"] < alpha_h)
        ),
        "g2_scale_4k_sharding_rescue_and_leaf_shield": g2_4k_ok,
        "g2_scale_8k_flagship_sharding_rescue": g2_8k_ok,
    }

    # ==========================================================================
    # Gate 3 — Cracking 3D 4x-5x via SO(D) Linear dc/D Scaling + R-J21 T2 Decay (9 checks)
    # ==========================================================================
    r_4xc = _by_subgate(rows, "g3_3d_4x_clean")
    r_4xn = _by_subgate(rows, "g3_3d_4x_noisy")
    r_5xc = _by_subgate(rows, "g3_3d_5x_clean")
    r_t4x = _by_subgate(rows, "g3_t2_decay_4x")
    r_t3d = _by_subgate(rows, "g3_t2_decay_3d2x")

    g3_p_raw = {
        "p_3d4x_clean_d16_vs_d8_f1": exact_paired_sign_flip_p(
            [r["metrics"]["dhi_pulse_f1"] - r["metrics"]["dlo_pulse_f1"] for r in r_4xc]
        ),
        "p_3d4x_clean_d16_vs_projbest_f1": exact_paired_sign_flip_p(
            [r["metrics"]["dhi_pulse_f1"] - r["metrics"]["projbest_f1"] for r in r_4xc]
        ),
        "p_3d4x_noisy_d16_vs_projbest_f1": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_f1"] - r["metrics"]["projbest_f1"] for r in r_4xn]
        ),
        "p_3d5x_clean_d20_vs_d12_f1": exact_paired_sign_flip_p(
            [r["metrics"]["dhi_pulse_f1"] - r["metrics"]["dlo_pulse_f1"] for r in r_5xc]
        ),
        "p_3d5x_clean_d20_vs_projbest_f1": exact_paired_sign_flip_p(
            [r["metrics"]["dhi_pulse_f1"] - r["metrics"]["projbest_f1"] for r in r_5xc]
        ),
        "p_t2_4x_360_vs_180_g": exact_paired_sign_flip_p(
            [r["metrics"]["pulse180_rim_g"] - r["metrics"]["pulse360_rim_g"] for r in r_t4x]
        ),
        "p_t2_3d2x_360_vs_180_g": exact_paired_sign_flip_p(
            [r["metrics"]["pulse180_rim_g"] - r["metrics"]["pulse360_rim_g"] for r in r_t3d]
        ),
    }
    g3_p_holm = holm_bonferroni(g3_p_raw)

    n_4xc = len(r_4xc)
    n_4xn = len(r_4xn)
    n_5xc = len(r_5xc)
    g3_checks: dict[str, bool | None] = {
        "g3_3d_4x_clean_d8_collapse_vs_d16_rescue": bool(
            _mean([r["metrics"]["dlo_pulse_f1"] for r in r_4xc]) <= 0.70
            and _mean([r["metrics"]["dhi_pulse_f1"] for r in r_4xc]) >= 0.995
            and _mean([r["metrics"]["dhi_pulse_auroc"] for r in r_4xc]) >= 0.998
            and _med([r["metrics"]["dhi_pulse_rim_g"] for r in r_4xc]) <= 1e-3
            and (sum(1 for r in r_4xc if r["metrics"]["dhi_pulse_rim_g"] <= 1e-3) / max(n_4xc, 1)) >= 0.875
            and all(r["metrics"]["dhi_pulse_f1"] > r["metrics"]["dlo_pulse_f1"] for r in r_4xc)
            and (not is_conf or g3_p_holm["p_3d4x_clean_d16_vs_d8_f1"] < alpha_h)
        ),
        "g3_3d_4x_clean_d16_beats_projbest_and_tri": bool(
            _mean([r["metrics"]["tri_auroc"] for r in r_4xc]) <= 0.56
            and (_mean([r["metrics"]["dhi_pulse_f1"] for r in r_4xc]) - _mean([r["metrics"]["projbest_f1"] for r in r_4xc])) >= 0.04
            and all(r["metrics"]["dhi_pulse_f1"] > r["metrics"]["projbest_f1"] for r in r_4xc)
            and (not is_conf or g3_p_holm["p_3d4x_clean_d16_vs_projbest_f1"] < alpha_h)
        ),
        "g3_3d_4x_noisy_d16_recovery": bool(
            _mean([r["metrics"]["pulse_f1"] for r in r_4xn]) >= 0.960
            and _mean([r["metrics"]["pulse_auroc"] for r in r_4xn]) >= 0.985
            and _med([r["metrics"]["pulse_n_multisite_shards"] for r in r_4xn]) == 0.0
        ),
        "g3_3d_4x_noisy_d16_beats_projbest_and_tri": bool(
            _mean([r["metrics"]["tri_auroc"] for r in r_4xn]) <= 0.56
            and (_mean([r["metrics"]["pulse_f1"] for r in r_4xn]) - _mean([r["metrics"]["projbest_f1"] for r in r_4xn])) >= 0.05
            and (sum(1 for r in r_4xn if r["metrics"]["pulse_f1"] > r["metrics"]["projbest_f1"]) / max(n_4xn, 1)) >= 0.875
            and (not is_conf or g3_p_holm["p_3d4x_noisy_d16_vs_projbest_f1"] < alpha_h)
        ),
        "g3_3d_5x_clean_d20_cracks_5x_vs_d12": bool(
            _mean([r["metrics"]["dlo_pulse_f1"] for r in r_5xc]) <= 0.85
            and _mean([r["metrics"]["dhi_pulse_f1"] for r in r_5xc]) >= 0.970
            and _mean([r["metrics"]["dhi_pulse_auroc"] for r in r_5xc]) >= 0.985
            and _med([r["metrics"]["dhi_pulse_n_multisite_shards"] for r in r_5xc]) == 0.0
            and all(r["metrics"]["dhi_pulse_f1"] > r["metrics"]["dlo_pulse_f1"] for r in r_5xc)
            and (not is_conf or g3_p_holm["p_3d5x_clean_d20_vs_d12_f1"] < alpha_h)
        ),
        "g3_3d_5x_clean_d20_beats_projbest_and_tri": bool(
            _mean([r["metrics"]["tri_auroc"] for r in r_5xc]) <= 0.56
            and (_mean([r["metrics"]["dhi_pulse_f1"] for r in r_5xc]) - _mean([r["metrics"]["projbest_f1"] for r in r_5xc])) >= 0.06
            and (sum(1 for r in r_5xc if r["metrics"]["dhi_pulse_f1"] > r["metrics"]["projbest_f1"]) / max(n_5xc, 1)) >= 0.875
            and (not is_conf or g3_p_holm["p_3d5x_clean_d20_vs_projbest_f1"] < alpha_h)
        ),
        "g3_t2_decay_4x_exponential_tail": bool(
            all(r["metrics"]["pulse360_rim_g"] < r["metrics"]["pulse180_rim_g"] for r in r_t4x)
            and _med([r["metrics"]["pulse360_rim_g"] for r in r_t4x]) <= 1e-7
            and _med([r["metrics"]["pulse360_rim_g"] / max(r["metrics"]["pulse180_rim_g"], 1e-30) for r in r_t4x]) <= 1e-2
            and (not is_conf or g3_p_holm["p_t2_4x_360_vs_180_g"] < alpha_h)
        ),
        "g3_t2_decay_3d2x_exponential_tail": bool(
            all(r["metrics"]["pulse360_rim_g"] < r["metrics"]["pulse180_rim_g"] for r in r_t3d)
            and _med([r["metrics"]["pulse360_rim_g"] for r in r_t3d]) <= 1e-7
            and _med([r["metrics"]["pulse360_rim_g"] / max(r["metrics"]["pulse180_rim_g"], 1e-30) for r in r_t3d]) <= 1e-2
            and (not is_conf or g3_p_holm["p_t2_3d2x_360_vs_180_g"] < alpha_h)
        ),
        "g3_rj21_followup_nopulse_noninferior": bool(
            sum(1 for r in r_t4x if r["metrics"]["pulse180_rim_g"] <= 1e-3) >= sum(1 for r in r_t4x if r["metrics"]["nopulse_rim_g"] <= 1e-3)
            and sum(r["metrics"]["pulse180_n_detached_cluster_verts"] for r in r_t4x) <= sum(r["metrics"]["nopulse_n_detached_cluster_verts"] for r in r_t4x)
            and sum(1 for r in r_t3d if r["metrics"]["pulse180_rim_g"] <= 1e-3) >= sum(1 for r in r_t3d if r["metrics"]["nopulse_rim_g"] <= 1e-3)
            and sum(r["metrics"]["pulse180_n_detached_cluster_verts"] for r in r_t3d) <= sum(r["metrics"]["nopulse_n_detached_cluster_verts"] for r in r_t3d)
        ),
    }

    # ==========================================================================
    # Gate 4 — Girth-6 3D (111)-Diamond (n3=n4=n5=0), (100) Cleavage, Heavy dc=6 & Fine-dt (9 checks)
    # ==========================================================================
    r_dc = _by_subgate(rows, "g4_dia111_clean")
    r_dn = _by_subgate(rows, "g4_dia111_noisy")
    r_di = _by_subgate(rows, "g4_dia111_intact")
    r_dh = _by_subgate(rows, "g4_dia111_heavy")
    r_d100 = _by_subgate(rows, "g4_dia100_cleavage")
    r_dt = _by_subgate(rows, "g4_dt_fine_audit")

    g4_p_raw = {
        "p_dia111_clean_vs_sq4_f1": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_f1"] - r["metrics"]["sq4_f1"] for r in r_dc]
        ),
        "p_dia111_clean_vs_projbest_f1": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_f1"] - r["metrics"]["projbest_f1"] for r in r_dc]
        ),
        "p_dia111_noisy_vs_sq4_f1": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_f1"] - r["metrics"]["sq4_f1"] for r in r_dn]
        ),
        "p_dia111_noisy_vs_projbest_f1": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_f1"] - r["metrics"]["projbest_f1"] for r in r_dn]
        ),
        "p_dia111_seam_vs_intact_g": exact_two_sample_perm_less_p(
            [r["metrics"]["pulse_rim_g"] for r in r_dc],
            [r["metrics"]["pulse_rim_g"] for r in r_di],
        ),
        "p_dia111_heavy_d20_vs_d12_f1": exact_paired_sign_flip_p(
            [r["metrics"]["dhi_pulse_f1"] - r["metrics"]["dlo_pulse_f1"] for r in r_dh]
        ),
        "p_dia111_heavy_d20_vs_projbest_f1": exact_paired_sign_flip_p(
            [r["metrics"]["dhi_pulse_f1"] - r["metrics"]["projbest_f1"] for r in r_dh]
        ),
        "p_dia111_vs_dia100_seam_k": exact_two_sample_perm_less_p(
            [r["metrics"]["pulse_seam_k_mean"] for r in r_dc],
            [r["metrics"]["pulse_seam_k_mean"] for r in r_d100],
        ),
    }
    g4_p_holm = holm_bonferroni(g4_p_raw)

    n_dc = len(r_dc)
    n_dn = len(r_dn)
    by_name = {r["name"]: r for r in rows}
    dt_coarse_f1 = [by_name[r["params"]["paired_with"]]["metrics"]["dhi_pulse_f1"] for r in r_dt]
    dt_fine_f1 = [r["metrics"]["pulse_f1"] for r in r_dt]
    dt_fine_g = [r["metrics"]["pulse_rim_g"] for r in r_dt]

    # Pooled 56 primary recovery seam worlds vs projbest256 = max_{r in {32,64,128,256}} F1(proj_r)
    pooled_pairs: list[tuple[float, float, float]] = []
    for r in r_hc + r_hn:
        pooled_pairs.append((r["metrics"]["pulse_all_f1"], r["metrics"]["projbest256_all_f1"], r["metrics"]["pulse_seam_k_mean"]))
    for r in r_4xc + r_5xc:
        pooled_pairs.append((r["metrics"]["dhi_pulse_f1"], r["metrics"]["projbest_f1"], r["metrics"]["dhi_pulse_seam_k_mean"]))
    for r in r_4xn + r_dc + r_dn:
        pooled_pairs.append((r["metrics"]["pulse_f1"], r["metrics"]["projbest_f1"], r["metrics"]["pulse_seam_k_mean"]))
    pooled_n = len(pooled_pairs)
    pooled_wins = sum(1 for lf, sf, _ in pooled_pairs if lf > sf)
    pooled_sign_p = exact_sign_test_p(pooled_wins, pooled_n)
    pooled_seam_ks = [sk for _, _, sk in pooled_pairs]
    pooled_med_seam_k = _med(pooled_seam_ks)
    pooled_mean_seam_k = _mean(pooled_seam_ks)
    pooled_max_seam_k = max(pooled_seam_ks)

    g4_checks: dict[str, bool | None] = {
        "g4_dia111_clean_both_holonomies_blind": bool(
            _mean([r["metrics"]["tri_auroc"] for r in r_dc]) <= 0.56
            and _mean([r["metrics"]["sq4_auroc"] for r in r_dc]) <= 0.56
        ),
        "g4_dia111_clean_recovery_uncloaking_and_beats_projbest_and_sq4": bool(
            _mean([r["metrics"]["pulse_f1"] for r in r_dc]) >= 0.990
            and _mean([r["metrics"]["pulse_auroc"] for r in r_dc]) >= 0.995
            and _med([r["metrics"]["pulse_rim_g"] for r in r_dc]) <= 1e-3
            and (sum(1 for r in r_dc if r["metrics"]["pulse_rim_g"] <= 1e-3) / max(n_dc, 1)) >= 0.875
            and (_mean([r["metrics"]["pulse_f1"] for r in r_dc]) - _mean([r["metrics"]["projbest_f1"] for r in r_dc])) >= 0.015
            and all(
                r["metrics"]["pulse_f1"] > r["metrics"]["sq4_f1"]
                and r["metrics"]["pulse_f1"] > r["metrics"]["tri_f1"]
                and r["metrics"]["pulse_f1"] > r["metrics"]["projbest_f1"]
                for r in r_dc
            )
            and (not is_conf or (
                g4_p_holm["p_dia111_clean_vs_sq4_f1"] < alpha_h
                and g4_p_holm["p_dia111_clean_vs_projbest_f1"] < alpha_h
            ))
        ),
        "g4_dia111_noisy_both_holonomies_blind": bool(
            _mean([r["metrics"]["tri_auroc"] for r in r_dn]) <= 0.56
            and _mean([r["metrics"]["sq4_auroc"] for r in r_dn]) <= 0.56
        ),
        "g4_dia111_noisy_recovery_uncloaking_and_beats_projbest_and_sq4": bool(
            _mean([r["metrics"]["pulse_f1"] for r in r_dn]) >= 0.980
            and _mean([r["metrics"]["pulse_auroc"] for r in r_dn]) >= 0.990
            and _med([r["metrics"]["pulse_n_multisite_shards"] for r in r_dn]) == 0.0
            and _mean([r["metrics"]["pulse_rim_g"] for r in r_dn]) <= 0.25
            and (sum(1 for r in r_dn if r["metrics"]["pulse_rim_g"] <= 1e-2) / max(n_dn, 1)) >= 0.50
            and (_mean([r["metrics"]["pulse_f1"] for r in r_dn]) - _mean([r["metrics"]["projbest_f1"] for r in r_dn])) >= 0.03
            and all(
                r["metrics"]["pulse_f1"] > r["metrics"]["sq4_f1"]
                and r["metrics"]["pulse_f1"] > r["metrics"]["projbest_f1"]
                for r in r_dn
            )
            and (not is_conf or (
                g4_p_holm["p_dia111_noisy_vs_sq4_f1"] < alpha_h
                and g4_p_holm["p_dia111_noisy_vs_projbest_f1"] < alpha_h
            ))
        ),
        "g4_dia111_intact_stays_conducting": bool(
            min(r["metrics"]["pulse_rim_g"] for r in r_di) >= 0.85
            and _mean([r["metrics"]["pulse_f1"] for r in r_di]) >= 0.990
            and (not is_conf or g4_p_holm["p_dia111_seam_vs_intact_g"] < alpha_h)
        ),
        "g4_dia111_heavy_honest_d12_breakdown_vs_d20_lift": bool(
            _mean([r["metrics"]["dlo_pulse_f1"] for r in r_dh]) <= 0.82
            and _mean([r["metrics"]["dhi_pulse_f1"] for r in r_dh]) >= 0.950
            and (_mean([r["metrics"]["dhi_pulse_f1"] for r in r_dh]) - _mean([r["metrics"]["dlo_pulse_f1"] for r in r_dh])) >= 0.15
            and (_mean([r["metrics"]["dhi_pulse_f1"] for r in r_dh]) - _mean([r["metrics"]["projbest_f1"] for r in r_dh])) >= 0.08
            and all(
                r["metrics"]["dhi_pulse_f1"] > r["metrics"]["dlo_pulse_f1"]
                and r["metrics"]["dhi_pulse_f1"] > r["metrics"]["projbest_f1"]
                and r["metrics"]["dhi_pulse_f1"] > r["metrics"]["sq4_f1"]
                for r in r_dh
            )
            and (not is_conf or (
                g4_p_holm["p_dia111_heavy_d20_vs_d12_f1"] < alpha_h
                and g4_p_holm["p_dia111_heavy_d20_vs_projbest_f1"] < alpha_h
            ))
        ),
        "g4_dia100_cleavage_trap_contrast": bool(
            min(r["metrics"]["pulse_seam_k_mean"] for r in r_d100) >= 0.02
            and _mean([r["metrics"]["pulse_f1"] for r in r_d100]) <= 0.988
            and min(r["metrics"]["pulse_n_detached_cluster_verts"] for r in r_d100) >= 3
            and (not is_conf or g4_p_holm["p_dia111_vs_dia100_seam_k"] < alpha_h)
        ),
        "g4_dt_fine_audit_3d4x_stability": bool(
            _mean(dt_fine_f1) >= 0.995
            and _med(dt_fine_g) <= 1e-3
            and abs(_mean(dt_coarse_f1) - _mean(dt_fine_f1)) <= 0.01
        ),
        "g4_pooled_primary_recovery_beats_projbest256_and_zero_seam_healing": bool(
            pooled_med_seam_k <= 1e-3
            and pooled_mean_seam_k <= 0.015
            and (pooled_wins / max(pooled_n, 1)) >= 0.94
            and (not is_conf or pooled_sign_p < 1e-12)
        ),
    }

    # ==========================================================================
    # Five Structural Invariants (ALL Must Pass)
    # ==========================================================================
    lo, hi = (CONF_SEED_LO, CONF_SEED_HI) if is_conf else (DEV_SEED_LO, DEV_SEED_HI)
    split_disjoint = (DEV_SEED_HI < CONF_SEED_LO)
    seeds_in_range = all(lo <= int(r["seed"]) <= hi for r in rows)
    pairs_unique = len({(r["subgate"], int(r["seed"])) for r in rows}) == len(rows)
    derived_ok = all(r.get("derived_seed_scheme") == DERIVED_SEED_SCHEME for r in rows)
    inv1 = bool(split_disjoint and seeds_in_range and pairs_unique and derived_ok)

    bounds_ok = True
    for r in rows:
        if not _all_finite(r["metrics"]):
            bounds_ok = False
            break
        for k, v in r["metrics"].items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if (k.endswith("_f1") or k.endswith("_auroc")) and not (0.0 <= float(v) <= 1.0):
                    bounds_ok = False
                if (k.endswith("_rim_g") or k.endswith("_int_g") or k.endswith("_min_k_rel")) and float(v) < 0.0:
                    bounds_ok = False
                if k.endswith("_orth_err") and float(v) > 1e-10:
                    bounds_ok = False
    inv2 = bool(bounds_ok)

    sha_ok = isinstance(provenance.get("pre_run_bundle_sha256"), str) and len(provenance["pre_run_bundle_sha256"]) == 64
    inv3 = bool(
        sha_ok
        and provenance.get("lean_verified", False)
        and (provenance.get("git_bundle_clean", False) if is_conf else True)
    )
    expected_n = 112 if is_conf else 29
    inv4 = bool(len(rows) == expected_n)
    inv5 = bool(npz_parity_ok)

    invariants = {
        "inv1_seed_split_disjoint": inv1,
        "inv2_all_finite_and_bounded": inv2,
        "inv3_clean_git_and_bundle_digest": inv3,
        "inv4_exact_per_world_count": inv4,
        "inv5_raw_npz_parity": inv5,
    }

    checks: dict[str, bool | None] = {**g1_checks, **g2_checks, **g3_checks, **g4_checks}

    def _gate_ok(chk_map: dict[str, bool | None]) -> bool:
        if is_conf:
            return all(v is True for v in chk_map.values())
        return all(v is True for v in chk_map.values() if v is not None)

    gate_pass = {
        "gate1": _gate_ok(g1_checks),
        "gate2": _gate_ok(g2_checks),
        "gate3": _gate_ok(g3_checks),
        "gate4": _gate_ok(g4_checks),
    }
    overall_pass = all(gate_pass.values()) and all(invariants.values())
    not_evaluated_in_smoke = [] if is_conf else [
        "g2_scale_8k_flagship_sharding_rescue",
        "gate2_holm_p_thresholds",
        "gate3_holm_p_thresholds",
        "gate4_holm_p_thresholds",
        "gate4_pooled_sign_p_threshold",
    ]

    # Transparent arm-by-arm summary statistics for direct audit & plotting (ALL baselines included!)
    arm_summaries = {
        "g2_hetero_clean": {
            "n": len(r_hc),
            "pulse_all_f1_mean": _mean(hc_all_f1),
            "pulse_manA_f1_mean": _mean(hc_manA_f1),
            "pulse_manB_f1_mean": _mean(hc_manB_f1),
            "pulse_max_rim_g_median": _med(hc_max_g),
            "pulse_4of4_cracks_rim": hc_4of4_rim,
            "tri_all_f1_mean": _mean([r["metrics"]["tri_all_f1"] for r in r_hc]),
            "tri_manB_f1_mean": _mean([r["metrics"]["tri_manB_f1"] for r in r_hc]),
            "tri_manB_auroc_mean": _mean(hc_tri_manB_auc),
            "sq4_all_f1_mean": _mean([r["metrics"]["sq4_all_f1"] for r in r_hc]),
            "sq4_manB_f1_mean": _mean([r["metrics"]["sq4_manB_f1"] for r in r_hc]),
            "proj32_all_f1_mean": _mean([r["metrics"]["proj32_all_f1"] for r in r_hc]),
            "proj32_manB_f1_mean": _mean([r["metrics"]["proj32_manB_f1"] for r in r_hc]),
            "proj64_all_f1_mean": _mean([r["metrics"]["proj64_all_f1"] for r in r_hc]),
            "proj64_manB_f1_mean": _mean([r["metrics"]["proj64_manB_f1"] for r in r_hc]),
            "proj128_all_f1_mean": _mean(hc_p128_all),
            "proj128_manB_f1_mean": _mean(hc_p128_manB),
            "proj256_all_f1_mean": _mean([r["metrics"]["proj256_all_f1"] for r in r_hc]),
            "proj256_manB_f1_mean": _mean([r["metrics"]["proj256_manB_f1"] for r in r_hc]),
            "proj384_all_f1_mean": _mean([r["metrics"]["proj384_all_f1"] for r in r_hc]),
            "proj384_manB_f1_mean": _mean([r["metrics"]["proj384_manB_f1"] for r in r_hc]),
            "proj512_all_f1_mean": _mean([r["metrics"]["proj512_all_f1"] for r in r_hc]),
            "proj512_manB_f1_mean": _mean([r["metrics"]["proj512_manB_f1"] for r in r_hc]),
        },
        "g2_hetero_noisy": {
            "n": len(r_hn),
            "pulse_all_f1_mean": _mean(hn_all_f1),
            "pulse_manA_f1_mean": _mean([r["metrics"]["pulse_manA_f1"] for r in r_hn]),
            "pulse_manB_f1_mean": _mean(hn_manB_f1),
            "pulse_max_rim_g_median": _med(hn_max_g),
            "pulse_4of4_cracks_rim": hn_4of4_rim,
            "tri_manB_auroc_mean": _mean(hn_tri_manB_auc),
            "sq4_all_f1_mean": _mean([r["metrics"]["sq4_all_f1"] for r in r_hn]),
            "sq4_manB_f1_mean": _mean([r["metrics"]["sq4_manB_f1"] for r in r_hn]),
            "proj128_all_f1_mean": _mean(hn_p128_all),
            "proj128_manB_f1_mean": _mean(hn_p128_manB),
            "proj256_all_f1_mean": _mean([r["metrics"]["proj256_all_f1"] for r in r_hn]),
            "proj256_manB_f1_mean": _mean([r["metrics"]["proj256_manB_f1"] for r in r_hn]),
            "proj384_all_f1_mean": _mean([r["metrics"]["proj384_all_f1"] for r in r_hn]),
            "proj384_manB_f1_mean": _mean([r["metrics"]["proj384_manB_f1"] for r in r_hn]),
            "proj512_all_f1_mean": _mean([r["metrics"]["proj512_all_f1"] for r in r_hn]),
            "proj512_manB_f1_mean": _mean([r["metrics"]["proj512_manB_f1"] for r in r_hn]),
        },
        "g2_scale_1k_3d": {
            "n": len(r_1k),
            "pulse_f1_mean": _mean(s1k_pf1),
            "nopulse_f1_mean": _mean(s1k_npf1),
            "pulse_det_total": int(sum(s1k_pdet)),
            "nopulse_det_total": int(sum(s1k_npdet)),
            "pulse_multisite_total": int(sum(s1k_pms)),
            "nopulse_multisite_total": int(sum(s1k_npms)),
            "pulse_rim_g_median": _med([r["metrics"]["pulse_rim_g"] for r in r_1k]),
            "pulse_int_g_median": _med(s1k_pig),
            "sq4_f1_mean": _mean([r["metrics"]["sq4_f1"] for r in r_1k]),
            "proj32_f1_mean": _mean(s1k_p32),
            "proj64_f1_mean": _mean([r["metrics"]["proj64_f1"] for r in r_1k]),
            "proj128_f1_mean": _mean(s1k_p128),
            "proj256_f1_mean": _mean([r["metrics"]["proj256_f1"] for r in r_1k]),
        },
        "g2_scale_4k_3d": {
            "n": len(r_4k),
            "pulse_f1_mean": _mean([r["metrics"]["pulse_f1"] for r in r_4k]),
            "nopulse_f1_mean": _mean([r["metrics"]["nopulse_f1"] for r in r_4k]),
            "pulse_det_total": int(sum(r["metrics"]["pulse_n_detached_cluster_verts"] for r in r_4k)),
            "nopulse_det_total": int(sum(r["metrics"]["nopulse_n_detached_cluster_verts"] for r in r_4k)),
            "pulse_multisite_total": int(sum(r["metrics"]["pulse_n_multisite_shards"] for r in r_4k)),
            "nopulse_multisite_total": int(sum(r["metrics"]["nopulse_n_multisite_shards"] for r in r_4k)),
            "pulse_rim_g_median": s4k_med_rg,
            "pulse_int_g_median": s4k_med_ig,
            "sq4_f1_mean": _mean([r["metrics"]["sq4_f1"] for r in r_4k]),
            "proj32_f1_mean": _mean([r["metrics"]["proj32_f1"] for r in r_4k]),
            "proj64_f1_mean": _mean([r["metrics"]["proj64_f1"] for r in r_4k]),
            "proj128_f1_mean": _mean([r["metrics"]["proj128_f1"] for r in r_4k]),
            "proj256_f1_mean": _mean([r["metrics"]["proj256_f1"] for r in r_4k]) if r_4k and "proj256_f1" in r_4k[0]["metrics"] else None,
        },
        "g2_scale_8k_3d": {
            "n": len(r_8k),
            "pulse_f1": r_8k[0]["metrics"]["pulse_f1"] if r_8k else None,
            "nopulse_f1": r_8k[0]["metrics"]["nopulse_f1"] if r_8k else None,
            "pulse_det": r_8k[0]["metrics"]["pulse_n_detached_cluster_verts"] if r_8k else None,
            "nopulse_det": r_8k[0]["metrics"]["nopulse_n_detached_cluster_verts"] if r_8k else None,
            "pulse_multisite": r_8k[0]["metrics"]["pulse_n_multisite_shards"] if r_8k else None,
            "nopulse_multisite": r_8k[0]["metrics"]["nopulse_n_multisite_shards"] if r_8k else None,
            "pulse_rim_g": r_8k[0]["metrics"]["pulse_rim_g"] if r_8k else None,
            "pulse_int_g": r_8k[0]["metrics"]["pulse_int_g"] if r_8k else None,
            "sq4_f1": r_8k[0]["metrics"]["sq4_f1"] if r_8k else None,
            "spectral_skipped_65k": True,
        },
        "g3_3d_4x_clean": {
            "n": len(r_4xc),
            "d8_f1_mean": _mean([r["metrics"]["dlo_pulse_f1"] for r in r_4xc]),
            "d16_pulse_f1_mean": _mean([r["metrics"]["dhi_pulse_f1"] for r in r_4xc]),
            "d16_nopulse_f1_mean": _mean([r["metrics"]["dhi_nopulse_f1"] for r in r_4xc]),
            "d16_rim_g_median": _med([r["metrics"]["dhi_pulse_rim_g"] for r in r_4xc]),
            "d16_int_g_median": _med([r["metrics"]["dhi_pulse_int_g"] for r in r_4xc]),
            "sq4_f1_mean": _mean([r["metrics"]["sq4_f1"] for r in r_4xc]),
            "proj32_f1_mean": _mean([r["metrics"]["proj32_f1"] for r in r_4xc]),
            "proj64_f1_mean": _mean([r["metrics"]["proj64_f1"] for r in r_4xc]),
            "proj128_f1_mean": _mean([r["metrics"]["proj128_f1"] for r in r_4xc]),
            "proj256_f1_mean": _mean([r["metrics"]["proj256_f1"] for r in r_4xc]),
            "projbest_f1_mean": _mean([r["metrics"]["projbest_f1"] for r in r_4xc]),
        },
        "g3_3d_4x_noisy": {
            "n": len(r_4xn),
            "d16_f1_mean": _mean([r["metrics"]["pulse_f1"] for r in r_4xn]),
            "d16_auroc_mean": _mean([r["metrics"]["pulse_auroc"] for r in r_4xn]),
            "d16_multisite_median": _med([r["metrics"]["pulse_n_multisite_shards"] for r in r_4xn]),
            "d16_rim_g_median": _med([r["metrics"]["pulse_rim_g"] for r in r_4xn]),
            "d16_int_g_median": _med([r["metrics"]["pulse_int_g"] for r in r_4xn]),
            "sq4_f1_mean": _mean([r["metrics"]["sq4_f1"] for r in r_4xn]),
            "proj128_f1_mean": _mean([r["metrics"]["proj128_f1"] for r in r_4xn]),
            "proj256_f1_mean": _mean([r["metrics"]["proj256_f1"] for r in r_4xn]),
            "projbest_f1_mean": _mean([r["metrics"]["projbest_f1"] for r in r_4xn]),
        },
        "g3_3d_5x_clean": {
            "n": len(r_5xc),
            "d12_f1_mean": _mean([r["metrics"]["dlo_pulse_f1"] for r in r_5xc]),
            "d20_f1_mean": _mean([r["metrics"]["dhi_pulse_f1"] for r in r_5xc]),
            "d20_auroc_mean": _mean([r["metrics"]["dhi_pulse_auroc"] for r in r_5xc]),
            "d20_multisite_median": _med([r["metrics"]["dhi_pulse_n_multisite_shards"] for r in r_5xc]),
            "d20_rim_g_median": _med([r["metrics"]["dhi_pulse_rim_g"] for r in r_5xc]),
            "d20_int_g_median": _med([r["metrics"]["dhi_pulse_int_g"] for r in r_5xc]),
            "sq4_f1_mean": _mean([r["metrics"]["sq4_f1"] for r in r_5xc]),
            "proj128_f1_mean": _mean([r["metrics"]["proj128_f1"] for r in r_5xc]),
            "proj256_f1_mean": _mean([r["metrics"]["proj256_f1"] for r in r_5xc]),
            "projbest_f1_mean": _mean([r["metrics"]["projbest_f1"] for r in r_5xc]),
        },
        "g3_t2_decay": {
            "n_4x": len(r_t4x),
            "4x_rim_g_180_median": _med([r["metrics"]["pulse180_rim_g"] for r in r_t4x]),
            "4x_rim_g_360_median": _med([r["metrics"]["pulse360_rim_g"] for r in r_t4x]),
            "4x_nopulse_rim_g_median": _med([r["metrics"]["nopulse_rim_g"] for r in r_t4x]),
            "n_3d2x": len(r_t3d),
            "3d2x_rim_g_180_median": _med([r["metrics"]["pulse180_rim_g"] for r in r_t3d]),
            "3d2x_rim_g_360_median": _med([r["metrics"]["pulse360_rim_g"] for r in r_t3d]),
            "3d2x_nopulse_rim_g_median": _med([r["metrics"]["nopulse_rim_g"] for r in r_t3d]),
        },
        "g4_dia111_clean": {
            "n": len(r_dc),
            "pulse_f1_mean": _mean([r["metrics"]["pulse_f1"] for r in r_dc]),
            "nopulse_f1_mean": _mean([r["metrics"]["nopulse_f1"] for r in r_dc]),
            "pulse_rim_g_median": _med([r["metrics"]["pulse_rim_g"] for r in r_dc]),
            "tri_auroc_mean": _mean([r["metrics"]["tri_auroc"] for r in r_dc]),
            "sq4_auroc_mean": _mean([r["metrics"]["sq4_auroc"] for r in r_dc]),
            "hex6_f1_mean": _mean([r["metrics"]["hex6_f1"] for r in r_dc]),
            "proj32_f1_mean": _mean([r["metrics"]["proj32_f1"] for r in r_dc]),
            "proj64_f1_mean": _mean([r["metrics"]["proj64_f1"] for r in r_dc]),
            "proj128_f1_mean": _mean([r["metrics"]["proj128_f1"] for r in r_dc]),
            "proj256_f1_mean": _mean([r["metrics"]["proj256_f1"] for r in r_dc]),
            "projbest_f1_mean": _mean([r["metrics"]["projbest_f1"] for r in r_dc]),
        },
        "g4_dia111_noisy": {
            "n": len(r_dn),
            "pulse_f1_mean": _mean([r["metrics"]["pulse_f1"] for r in r_dn]),
            "pulse_rim_g_mean": _mean([r["metrics"]["pulse_rim_g"] for r in r_dn]),
            "pulse_rim_g_median": _med([r["metrics"]["pulse_rim_g"] for r in r_dn]),
            "pulse_int_g_median": _med([r["metrics"]["pulse_int_g"] for r in r_dn]),
            "tri_auroc_mean": _mean([r["metrics"]["tri_auroc"] for r in r_dn]),
            "sq4_auroc_mean": _mean([r["metrics"]["sq4_auroc"] for r in r_dn]),
            "hex6_f1_mean": _mean([r["metrics"]["hex6_f1"] for r in r_dn]),
            "proj32_f1_mean": _mean([r["metrics"]["proj32_f1"] for r in r_dn]),
            "proj64_f1_mean": _mean([r["metrics"]["proj64_f1"] for r in r_dn]),
            "proj128_f1_mean": _mean([r["metrics"]["proj128_f1"] for r in r_dn]),
            "proj256_f1_mean": _mean([r["metrics"]["proj256_f1"] for r in r_dn]),
            "projbest_f1_mean": _mean([r["metrics"]["projbest_f1"] for r in r_dn]),
        },
        "g4_dia111_heavy": {
            "n": len(r_dh),
            "d12_f1_mean": _mean([r["metrics"]["dlo_pulse_f1"] for r in r_dh]),
            "d20_f1_mean": _mean([r["metrics"]["dhi_pulse_f1"] for r in r_dh]),
            "d20_rim_g_median": _med([r["metrics"]["dhi_pulse_rim_g"] for r in r_dh]),
            "d20_int_g_median": _med([r["metrics"]["dhi_pulse_int_g"] for r in r_dh]),
            "hex6_f1_mean": _mean([r["metrics"]["hex6_f1"] for r in r_dh]),
            "proj128_f1_mean": _mean([r["metrics"]["proj128_f1"] for r in r_dh]),
            "proj256_f1_mean": _mean([r["metrics"]["proj256_f1"] for r in r_dh]),
            "projbest_f1_mean": _mean([r["metrics"]["projbest_f1"] for r in r_dh]),
        },
        "g4_dia100_cleavage": {
            "n": len(r_d100),
            "pulse_f1_mean": _mean([r["metrics"]["pulse_f1"] for r in r_d100]),
            "pulse_seam_k_median": _med([r["metrics"]["pulse_seam_k_mean"] for r in r_d100]),
            "pulse_rim_g_median": _med([r["metrics"]["pulse_rim_g"] for r in r_d100]),
            "pulse_det_total": int(sum(r["metrics"]["pulse_n_detached_cluster_verts"] for r in r_d100)),
        },
        "g4_pooled_vs_projbest256": {
            "wins": pooled_wins,
            "total": pooled_n,
            "sign_test_p": pooled_sign_p,
            "median_seam_k_mean": pooled_med_seam_k,
            "mean_seam_k_mean": pooled_mean_seam_k,
            "max_seam_k_mean": pooled_max_seam_k,
        },
    }

    return {
        "experiment": "R-J22",
        "name": "large_scale_so_uncloaking",
        "mode": mode,
        "overall_verdict": "PASS" if overall_pass else "FAIL",
        "gate_pass": gate_pass,
        "checks": checks,
        "not_evaluated_in_smoke": not_evaluated_in_smoke,
        "invariants": invariants,
        "n_worlds": len(rows),
        "p_values": {
            "gate2_raw": g2_p_raw,
            "gate2_holm": g2_p_holm,
            "gate3_raw": g3_p_raw,
            "gate3_holm": g3_p_holm,
            "gate4_raw": g4_p_raw,
            "gate4_holm": g4_p_holm,
            "gate4_pooled_sign_p": pooled_sign_p,
        },
        "arm_summaries": arm_summaries,
        "provenance": provenance,
    }
