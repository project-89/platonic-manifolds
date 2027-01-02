"""Pre-registered exact statistical scoring & invariant verification for Experiment R-J23."""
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

    Tests H1: E[diff] > 0. Takes `obs` from the all-+1 row of `signs @ d` with a relative
    tolerance `1e-12 * max(sum(|d|), 1.0)` so floating-point rounding never yields p = 0.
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


def exact_sign_test_p(n_wins: int, n_nontied: int) -> float:
    """Exact 1-sided binomial sign test P(Bin(n_nontied, 0.5) >= n_wins)."""
    if n_nontied <= 0:
        return 1.0
    tail = sum(math.comb(n_nontied, k) for k in range(n_wins, n_nontied + 1))
    return float(tail / (2 ** n_nontied))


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
# 2. Helpers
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


def _med(vals: list[float]) -> float:
    return float(np.median(vals)) if vals else 0.0


def _mean(vals: list[float]) -> float:
    return float(np.mean(vals)) if vals else 0.0


def _min(vals: list[float]) -> float:
    return float(np.min(vals)) if vals else 0.0


def _max(vals: list[float]) -> float:
    return float(np.max(vals)) if vals else 0.0


# ==============================================================================
# 3. Pre-Registered Gate & Invariant Evaluation (Strictly Recomputed from Raw Rows)
# ==============================================================================

def evaluate_all(
    rows: list[dict[str, Any]],
    mode: str,
    provenance: dict[str, Any],
    npz_parity_ok: bool,
) -> dict[str, Any]:
    """Evaluate all 4 pre-registered gates (32 checks) and 5 structural invariants from raw rows.

    Smoke and confirm use identical quantitative statistics and thresholds; checks that require
    confirm-sized ensembles (`g2_scale_8k_multiworld_rim_uncloaking` and Holm p-value thresholds)
    are explicitly set to `None` and recorded in `not_evaluated_in_smoke`.
    """
    is_conf = mode == "confirm"
    alpha_h = 0.05

    # ==========================================================================
    # Gate 1 — Foundations, Lean 4 Companion, C++ Parity & Hard Noisy Fine-dt Audit (8 checks)
    # ==========================================================================
    g1_rows = _by_subgate(rows, "foundations")
    if len(g1_rows) != 1:
        raise RuntimeError(f"Expected 1 gate1 foundations row, got {len(g1_rows)}")
    g1 = g1_rows[0]["metrics"]
    r_dt_dia = _by_subgate(rows, "g1_dt_fine_dia111_noisy")
    r_dt_3dhn = _by_subgate(rows, "g1_dt_fine_3d_high_noise")

    g1_checks: dict[str, bool | None] = {
        "g1_gauss_cf_and_kstar": bool(
            g1["cf_max_err"] <= 1e-14
            and g1["kstar5_res"] <= 1e-13
            and g1["kstar7_res"] <= 1e-13
        ),
        "g1_thm1_reset_pendant_instability": bool(
            g1["thm1_h_reset_dia111"] > 0.0
            and g1["thm1_h_floor_dia111"] < 0.0
            and g1["thm1_h_reset_3d"] > 0.0
            and g1["thm1_hess_err"] <= 1e-7
        ),
        "g1_thm2_girth8_symplectic_and_dia111": bool(
            g1["w4_n"] == 170
            and g1["w4_m"] == 425
            and g1["w4_girth"] == 8
            and g1["w4_n3"] == 0
            and g1["w4_n4"] == 0
            and g1["w4_tr_a5"] == 0
            and g1["w4_is_bipartite"]
            and g1["w5_n"] == 312
            and g1["w5_m"] == 936
            and g1["w5_girth"] == 8
            and g1["w5_n3"] == 0
            and g1["w5_n4"] == 0
            and g1["w5_tr_a5"] == 0
            and g1["w5_is_bipartite"]
            and g1["dia111_girth"] == 6
            and g1["dia111_n3"] == 0
            and g1["dia111_n4"] == 0
            and g1["dia111_tr_a5"] == 0
            and g1["dia111_is_bipartite"]
        ),
        "g1_thm3_quenched_holonomy_and_clr_cutoff": bool(
            g1["thm3_q1"] > g1["thm3_q4"] > g1["thm3_q6"] > 0.0
            and abs(g1["thm3_q4"] - g1["thm3_q1"] ** 4) <= 0.025
            and abs(g1["thm3_q6"] - g1["thm3_q1"] ** 6) <= 0.025
            and g1["thm3_drift_r5_068"] < 0.0
            and g1["thm3_drift_r7_068"] > 0.0
        ),
        "g1_thm4_dead_bond_and_post_reset_rk2": bool(
            g1["rk2_mono_violations"] == 0
            and g1["rk2_bal_err"] <= 1e-5
            and g1["rk2_max_orth_err"] <= 1e-12
            and g1["rk2_order_ratio"] <= 0.28
            and g1["dead_bond_amp_ratio"] <= math.exp(5.4) + 1e-9
        ),
        "g1_cpp_kernel_and_hex6_parity": bool(
            g1["cpp_vs_naive_u_err"] <= 1e-13
            and g1["cpp_vs_naive_k_err"] <= 1e-13
            and g1["cpp_chunk_u_diff"] == 0.0
            and g1["cpp_chunk_k_diff"] == 0.0
            and g1["hex6_vs_ref_err"] <= 1e-13
            and g1["hex6_chunk_diff"] == 0.0
        ),
        "g1_dt_fine_dia111_noisy": bool(
            len(r_dt_dia) > 0
            and all(
                r["metrics"]["prod_rim_g"] <= 1e-3
                and r["metrics"]["fine_rim_g"] <= 1e-3
                and abs(r["metrics"]["prod_f1"] - r["metrics"]["fine_f1"]) <= 0.02
                and abs(r["metrics"]["prod_rim_g"] - r["metrics"]["fine_rim_g"]) <= 1e-3
                for r in r_dt_dia
            )
        ),
        "g1_dt_fine_3d_high_noise": bool(
            len(r_dt_3dhn) > 0
            and _med([r["metrics"]["prod_int_g"] for r in r_dt_3dhn]) <= 1e-2
            and _med([r["metrics"]["fine_int_g"] for r in r_dt_3dhn]) <= 1e-2
            and sum(1 for r in r_dt_3dhn if r["metrics"]["prod_int_g"] <= 1e-2) / len(r_dt_3dhn) >= 0.75
            and sum(1 for r in r_dt_3dhn if r["metrics"]["fine_int_g"] <= 1e-2) / len(r_dt_3dhn) >= 0.75
            and all(
                abs(r["metrics"]["prod_f1"] - r["metrics"]["fine_f1"]) <= 0.02
                and abs(r["metrics"]["prod_ksig_med"] - r["metrics"]["fine_ksig_med"]) <= 0.05
                for r in r_dt_3dhn
            )
        ),
    }

    # ==========================================================================
    # Gate 2 — Zero-Knob Rim-Stabilized Uncloaking & Macro-Scale 4k / 8k (8 checks, m = 4)
    # ==========================================================================
    r_3d4x = _by_subgate(rows, "g2_3d_4x_noisy")
    r_dian = _by_subgate(rows, "g2_dia111_noisy")
    r_diah = _by_subgate(rows, "g2_dia111_heavy")
    r_4k = _by_subgate(rows, "g2_scale_4k_3d")
    r_8k = _by_subgate(rows, "g2_scale_8k_3d")

    pooled_g2 = r_3d4x + r_dian + r_diah + r_4k
    det_wins = sum(
        1 for r in pooled_g2
        if r["metrics"]["reset_n_detached_cluster_verts"] < r["metrics"]["floor_n_detached_cluster_verts"]
    )
    det_losses = sum(
        1 for r in pooled_g2
        if r["metrics"]["reset_n_detached_cluster_verts"] > r["metrics"]["floor_n_detached_cluster_verts"]
    )
    f1_wins = sum(
        1 for r in pooled_g2
        if r["metrics"]["reset_f1"] > r["metrics"]["floor_f1"] + 1e-12
    )
    f1_losses = sum(
        1 for r in pooled_g2
        if r["metrics"]["floor_f1"] > r["metrics"]["reset_f1"] + 1e-12
    )
    tot_reset_det = sum(int(r["metrics"]["reset_n_detached_cluster_verts"]) for r in pooled_g2)
    tot_floor_det = sum(int(r["metrics"]["floor_n_detached_cluster_verts"]) for r in pooled_g2)

    g2_p_raw = {
        "p_dia111_heavy_vs_nopulse_f1": exact_paired_sign_flip_p(
            [r["metrics"]["reset_f1"] - r["metrics"]["nopulse_f1"] for r in r_diah]
        ),
        "p_dia111_heavy_vs_nopulse_rim": exact_paired_sign_flip_p(
            [r["metrics"]["nopulse_rim_g"] - r["metrics"]["reset_rim_g"] for r in r_diah]
        ),
        "p_pooled_reset_vs_floor_det": exact_sign_test_p(det_wins, det_wins + det_losses),
        "p_pooled_reset_vs_floor_f1": exact_sign_test_p(f1_wins, f1_wins + f1_losses),
    }
    g2_p_holm = holm_bonferroni(g2_p_raw)

    diah_frag_frac = (
        sum(
            1 for r in r_diah
            if r["metrics"]["nopulse_n_multisite_shards"] >= 1 or r["metrics"]["nopulse_rim_g"] > 1e-2
        ) / max(len(r_diah), 1)
    )
    diah_dark_frac = (
        sum(
            1 for r in r_diah
            if r["metrics"]["reset_rim_g"] <= 1e-3 and r["metrics"]["reset_int_g"] <= 1e-3
        ) / max(len(r_diah), 1)
    )

    g2_checks: dict[str, bool | None] = {
        "g2_3d_4x_noisy_rim_uncloaking": bool(
            len(r_3d4x) > 0
            and all(r["metrics"]["reset_rim_g"] <= 1e-3 and r["metrics"]["reset_int_g"] <= 1e-3 for r in r_3d4x)
            and _med([r["metrics"]["reset_f1"] for r in r_3d4x]) >= 0.998
            and _med([r["metrics"]["reset_fixed_f1"] for r in r_3d4x]) >= 0.995
            and max(r["metrics"]["reset_n_multisite_shards"] for r in r_3d4x) == 0
        ),
        "g2_dia111_noisy_rim_uncloaking": bool(
            len(r_dian) > 0
            and all(r["metrics"]["reset_rim_g"] <= 1e-3 and r["metrics"]["reset_int_g"] <= 1e-3 for r in r_dian)
            and _med([r["metrics"]["reset_f1"] for r in r_dian]) >= 0.998
            and _med([r["metrics"]["reset_fixed_f1"] for r in r_dian]) >= 0.995
            and max(r["metrics"]["reset_n_multisite_shards"] for r in r_dian) == 0
        ),
        "g2_dia111_heavy_nopulse_fragments": bool(len(r_diah) > 0 and diah_frag_frac >= 0.75),
        "g2_dia111_heavy_reset_rescue": bool(
            len(r_diah) > 0
            and diah_dark_frac >= 0.875
            and _med([r["metrics"]["reset_f1"] for r in r_diah]) >= 0.998
            and _med([r["metrics"]["reset_fixed_f1"] for r in r_diah]) >= 0.995
            and max(r["metrics"]["reset_n_multisite_shards"] for r in r_diah) == 0
        ),
        "g2_scale_4k_rim_uncloaking": bool(
            len(r_4k) > 0
            and all(
                r["metrics"]["reset_rim_g"] <= 1e-3
                and r["metrics"]["reset_int_g"] <= 1e-3
                and r["metrics"]["reset_f1"] >= 0.998
                and r["metrics"]["reset_fixed_f1"] >= 0.985
                and r["metrics"]["reset_n_multisite_shards"] == 0
                and r["metrics"]["reset_n_detached_cluster_verts"] < r["metrics"]["floor_n_detached_cluster_verts"]
                for r in r_4k
            )
        ),
        "g2_scale_8k_multiworld_rim_uncloaking": (
            bool(
                len(r_8k) == 3
                and all(
                    r["metrics"]["reset_rim_g"] <= 1e-3
                    and r["metrics"]["reset_int_g"] <= 1e-3
                    and r["metrics"]["reset_f1"] >= 0.998
                    and r["metrics"]["reset_fixed_f1"] >= 0.985
                    and r["metrics"]["reset_n_multisite_shards"] == 0
                    for r in r_8k
                )
            )
            if is_conf else None
        ),
        "g2_holm_dia111_heavy_causal_rescue": (
            bool(
                g2_p_holm["p_dia111_heavy_vs_nopulse_f1"] < alpha_h
                and g2_p_holm["p_dia111_heavy_vs_nopulse_rim"] < alpha_h
            )
            if is_conf else None
        ),
        "g2_holm_pooled_reset_beats_rj22_floor": (
            bool(
                g2_p_holm["p_pooled_reset_vs_floor_det"] < alpha_h
                and g2_p_holm["p_pooled_reset_vs_floor_f1"] < alpha_h
                and tot_reset_det < tot_floor_det
            )
            if is_conf else None
        ),
    }

    # ==========================================================================
    # Gate 3 — Girth-8 Symplectic Total Cycle Collapse & Quenched High-Noise (8 checks, m = 10)
    # ==========================================================================
    r_w4c = _by_subgate(rows, "g3_girth8_w4_cracked")
    r_w4i = _by_subgate(rows, "g3_girth8_w4_intact")
    r_w5i = _by_subgate(rows, "g3_girth8_w5_intact")
    r_3dhn = _by_subgate(rows, "g3_3d_high_noise")

    g3_p_raw = {
        "p_w4_vs_tri3": exact_paired_sign_flip_p([r["metrics"]["reset_f1"] - r["metrics"]["tri3_f1"] for r in r_w4c]),
        "p_w4_vs_sq4": exact_paired_sign_flip_p([r["metrics"]["reset_f1"] - r["metrics"]["sq4_f1"] for r in r_w4c]),
        "p_w4_vs_hex6": exact_paired_sign_flip_p([r["metrics"]["reset_f1"] - r["metrics"]["hex6_f1"] for r in r_w4c]),
        "p_w4_vs_spec": exact_paired_sign_flip_p([r["metrics"]["reset_f1"] - r["metrics"]["spec_best_f1"] for r in r_w4c]),
        "p_w5_vs_tri3": exact_paired_sign_flip_p([r["metrics"]["reset_f1"] - r["metrics"]["tri3_f1"] for r in r_w5i]),
        "p_w5_vs_sq4": exact_paired_sign_flip_p([r["metrics"]["reset_f1"] - r["metrics"]["sq4_f1"] for r in r_w5i]),
        "p_w5_vs_hex6": exact_paired_sign_flip_p([r["metrics"]["reset_f1"] - r["metrics"]["hex6_f1"] for r in r_w5i]),
        "p_w5_vs_spec": exact_paired_sign_flip_p([r["metrics"]["reset_f1"] - r["metrics"]["spec_best_f1"] for r in r_w5i]),
        "p_3dhn_vs_sq4": exact_paired_sign_flip_p([r["metrics"]["r7_f1"] - r["metrics"]["sq4_f1"] for r in r_3dhn]),
        "p_3dhn_vs_spec": exact_paired_sign_flip_p([r["metrics"]["r7_f1"] - r["metrics"]["spec_best_f1"] for r in r_3dhn]),
    }
    g3_p_holm = holm_bonferroni(g3_p_raw)

    g3_checks: dict[str, bool | None] = {
        "g3_girth8_w4_cracked_uncloaking": bool(
            len(r_w4c) > 0
            and all(
                r["metrics"]["reset_seam_g"] <= 1e-3
                and r["metrics"]["sig_girth"] == 8
                and r["metrics"]["reset_n_multisite_shards"] == 0
                for r in r_w4c
            )
            and _med([r["metrics"]["reset_f1"] for r in r_w4c]) >= 0.995
            and _med([r["metrics"]["reset_fixed_f1"] for r in r_w4c]) >= 0.990
        ),
        "g3_girth8_w4_intact_control": bool(
            len(r_w4i) > 0
            and all(r["metrics"]["reset_seam_g"] >= 0.70 for r in r_w4i)
            and _med([r["metrics"]["reset_f1"] for r in r_w4i]) >= 0.995
        ),
        "g3_girth8_w4_all_cycles_blind": bool(
            len(r_w4c) > 0
            and _med([r["metrics"]["tri3_auroc"] for r in r_w4c]) <= 0.58
            and _med([r["metrics"]["sq4_auroc"] for r in r_w4c]) <= 0.58
            and _med([r["metrics"]["hex6_auroc"] for r in r_w4c]) <= 0.58
            and (_med([r["metrics"]["reset_f1"] for r in r_w4c]) - _med([r["metrics"]["spec_best_f1"] for r in r_w4c])) >= 0.05
        ),
        "g3_girth8_w5_intact_recovery": bool(
            len(r_w5i) > 0
            and all(
                r["metrics"]["sig_girth"] == 8
                and r["metrics"]["reset_kclut_max"] <= 1e-3
                for r in r_w5i
            )
            and _med([r["metrics"]["reset_f1"] for r in r_w5i]) >= 0.995
            and _med([r["metrics"]["reset_fixed_f1"] for r in r_w5i]) >= 0.990
            and _med([r["metrics"]["reset_ksig_med"] for r in r_w5i]) >= 0.85
        ),
        "g3_girth8_w5_all_cycles_blind": bool(
            len(r_w5i) > 0
            and _med([r["metrics"]["tri3_auroc"] for r in r_w5i]) <= 0.58
            and _med([r["metrics"]["sq4_auroc"] for r in r_w5i]) <= 0.58
            and _med([r["metrics"]["hex6_auroc"] for r in r_w5i]) <= 0.58
            and all(r["metrics"]["reset_f1"] > r["metrics"]["spec_best_f1"] for r in r_w5i)
            and (_med([r["metrics"]["reset_f1"] for r in r_w5i]) - _med([r["metrics"]["spec_best_f1"] for r in r_w5i])) >= 0.008
        ),
        "g3_3d_high_noise_r7_beats_r5_and_baselines": bool(
            len(r_3dhn) > 0
            and _med([r["metrics"]["r7_int_g"] for r in r_3dhn]) <= 5e-3
            and sum(1 for r in r_3dhn if r["metrics"]["r7_int_g"] <= 1e-2) / len(r_3dhn) >= 0.875
            and all(
                r["metrics"]["r7_fixed_f1"] > r["metrics"]["r5_fixed_f1"]
                and r["metrics"]["r7_ksig_med"] > r["metrics"]["r5_ksig_med"]
                and r["metrics"]["r7_f1"] > r["metrics"]["sq4_f1"]
                and r["metrics"]["r7_f1"] > r["metrics"]["spec_best_f1"]
                for r in r_3dhn
            )
            and _med([r["metrics"]["r7_f1"] for r in r_3dhn]) >= 0.995
            and _med([r["metrics"]["r7_fixed_f1"] for r in r_3dhn]) >= 0.94
            and _med([r["metrics"]["r7_ksig_med"] for r in r_3dhn]) >= 0.65
            and _med([r["metrics"]["r5_ksig_med"] for r in r_3dhn]) <= 0.30
            and _med([r["metrics"]["r5_fixed_f1"] for r in r_3dhn]) <= 0.75
        ),
        "g3_holm_girth8_beats_all_baselines": (
            bool(all(g3_p_holm[k] < alpha_h for k in (
                "p_w4_vs_tri3", "p_w4_vs_sq4", "p_w4_vs_hex6", "p_w4_vs_spec",
                "p_w5_vs_tri3", "p_w5_vs_sq4", "p_w5_vs_hex6", "p_w5_vs_spec",
            )))
            if is_conf else None
        ),
        "g3_holm_3d_high_noise_beats_sq4_and_proj": (
            bool(
                g3_p_holm["p_3dhn_vs_sq4"] < alpha_h
                and g3_p_holm["p_3dhn_vs_spec"] < alpha_h
            )
            if is_conf else None
        ),
    }

    # ==========================================================================
    # Gate 4 — Dynamic Non-Stationary Topology Tracking (8 checks, m = 6)
    # ==========================================================================
    r_ns8 = _by_subgate(rows, "g4_nonstationary_3d_d8")
    r_ns16 = _by_subgate(rows, "g4_nonstationary_3d_d16")
    r_stat = _by_subgate(rows, "g4_stationary_control")

    g4_p_raw = {
        "p_d8_reset_vs_nopulse_ga": exact_paired_sign_flip_p(
            [r["metrics"]["ep2_reset_ga"] - r["metrics"]["ep2_nopulse_ga"] for r in r_ns8]
        ),
        "p_d8_reset_vs_nopulse_f1": exact_paired_sign_flip_p(
            [r["metrics"]["ep2_reset_f1"] - r["metrics"]["ep2_nopulse_f1"] for r in r_ns8]
        ),
        "p_d8_reset_vs_frozen_gb": exact_paired_sign_flip_p(
            [r["metrics"]["ep1_gb"] - r["metrics"]["ep2_reset_gb"] for r in r_ns8]
        ),
        "p_d16_reset_vs_nopulse_ga": exact_paired_sign_flip_p(
            [r["metrics"]["ep2_reset_ga"] - r["metrics"]["ep2_nopulse_ga"] for r in r_ns16]
        ),
        "p_d16_reset_vs_nopulse_f1": exact_paired_sign_flip_p(
            [r["metrics"]["ep2_reset_f1"] - r["metrics"]["ep2_nopulse_f1"] for r in r_ns16]
        ),
        "p_d16_reset_vs_frozen_gb": exact_paired_sign_flip_p(
            [r["metrics"]["ep1_gb"] - r["metrics"]["ep2_reset_gb"] for r in r_ns16]
        ),
    }
    g4_p_holm = holm_bonferroni(g4_p_raw)

    def _check_ns_ep1(grp: list[dict[str, Any]]) -> bool:
        return bool(
            len(grp) > 0
            and _med([r["metrics"]["ep1_ga"] for r in grp]) <= 1e-3
            and sum(1 for r in grp if r["metrics"]["ep1_ga"] <= 1e-2) / len(grp) >= 0.875
            and _max([r["metrics"]["ep1_kA_mean"] for r in grp]) <= 1e-3
            and _min([r["metrics"]["ep1_gb"] for r in grp]) >= 0.80
        )

    def _check_ns_ep2(grp: list[dict[str, Any]]) -> bool:
        return bool(
            len(grp) > 0
            and _max([r["metrics"]["ep2_nopulse_kA_mean"] for r in grp]) <= 1e-3
            and _med([r["metrics"]["ep2_nopulse_ga"] for r in grp]) <= 1e-3
            and sum(1 for r in grp if r["metrics"]["ep2_nopulse_ga"] <= 1e-2) / len(grp) >= 0.875
            and _min([r["metrics"]["ep1_gb"] for r in grp]) >= 0.80
            and _min([r["metrics"]["ep2_reset_ga"] for r in grp]) >= 0.80
            and _min([r["metrics"]["ep2_reset_kA_mean"] for r in grp]) >= 0.80
            and _med([r["metrics"]["ep2_reset_gb"] for r in grp]) <= 1e-3
            and sum(1 for r in grp if r["metrics"]["ep2_reset_gb"] <= 1e-2) / len(grp) >= 0.875
            and _max([r["metrics"]["ep2_reset_kB_mean"] for r in grp]) <= 1e-3
            and _min([r["metrics"]["ep2_reset_f1"] for r in grp]) >= 0.995
            and _min([r["metrics"]["ep2_reset_fixed_f1"] for r in grp]) >= 0.990
        )

    g4_checks: dict[str, bool | None] = {
        "g4_d8_epoch1_uncloaking": _check_ns_ep1(r_ns8),
        "g4_d8_epoch2_dead_bond_trap_and_reset_tracking": _check_ns_ep2(r_ns8),
        "g4_d16_epoch1_uncloaking": _check_ns_ep1(r_ns16),
        "g4_d16_epoch2_dead_bond_trap_and_reset_tracking": _check_ns_ep2(r_ns16),
        "g4_stationary_control_no_false_healing": bool(
            len(r_stat) > 0
            and _max([r["metrics"]["ep2_reset_kA_mean"] for r in r_stat]) <= 1e-3
            and _med([r["metrics"]["ep2_reset_ga"] for r in r_stat]) <= 1e-3
            and sum(1 for r in r_stat if r["metrics"]["ep2_reset_ga"] <= 1e-2) / len(r_stat) >= 0.75
            and _min([r["metrics"]["ep2_reset_gb"] for r in r_stat]) >= 0.80
            and _min([r["metrics"]["ep2_reset_f1"] for r in r_stat]) >= 0.995
        ),
        "g4_holm_d8_dynamic_tracking": (
            bool(all(g4_p_holm[k] < alpha_h for k in (
                "p_d8_reset_vs_nopulse_ga", "p_d8_reset_vs_nopulse_f1", "p_d8_reset_vs_frozen_gb",
            )))
            if is_conf else None
        ),
        "g4_holm_d16_dynamic_tracking": (
            bool(all(g4_p_holm[k] < alpha_h for k in (
                "p_d16_reset_vs_nopulse_ga", "p_d16_reset_vs_nopulse_f1", "p_d16_reset_vs_frozen_gb",
            )))
            if is_conf else None
        ),
        "g4_epoch2_f1_dominance_over_static": bool(
            len(r_ns8) > 0
            and len(r_ns16) > 0
            and all(
                r["metrics"]["ep2_reset_f1"] > r["metrics"]["ep2_nopulse_f1"]
                and r["metrics"]["ep2_reset_f1"] > r["metrics"]["ep2_frozen_f1"]
                for r in (r_ns8 + r_ns16)
            )
        ),
    }

    # ==========================================================================
    # 5 Structural Invariants
    # ==========================================================================
    lo, hi = (CONF_SEED_LO, CONF_SEED_HI) if is_conf else (DEV_SEED_LO, DEV_SEED_HI)
    seeds = [int(r["seed"]) for r in rows]
    inv1 = bool(
        len(seeds) == len(set(seeds))
        and all(lo <= s <= hi for s in seeds)
        and all(r.get("derived_seed_scheme") == DERIVED_SEED_SCHEME for r in rows)
    )

    orth_vals: list[float] = []
    df_vals: list[float] = []
    for r in rows:
        for k, v in r["metrics"].items():
            if k.endswith("_orth_err") and isinstance(v, (int, float)):
                orth_vals.append(float(v))
            if k.endswith("_dF_stage2") and isinstance(v, (int, float)):
                df_vals.append(float(v))

    inv2 = bool(_all_finite(rows) and (not orth_vals or max(orth_vals) <= 1e-11))
    inv3 = bool(len(df_vals) > 0 and min(df_vals) >= -1e-9)
    inv4 = bool(
        provenance.get("lean_verified", False)
        and (provenance.get("git_bundle_clean", False) if is_conf else True)
    )
    inv5 = bool(npz_parity_ok)

    invariants = {
        "inv1_seed_split_and_uniqueness": inv1,
        "inv2_orthogonality_and_finiteness": inv2,
        "inv3_post_reset_free_capital_ascent": inv3,
        "inv4_git_and_lean_provenance": inv4,
        "inv5_raw_npz_parity": inv5,
    }

    checks: dict[str, bool | None] = {}
    checks.update(g1_checks)
    checks.update(g2_checks)
    checks.update(g3_checks)
    checks.update(g4_checks)

    not_eval = sorted([k for k, v in checks.items() if v is None])

    def _gate_ok(d: dict[str, bool | None]) -> bool:
        return all(v is True for v in d.values() if v is not None)

    gate_pass = {
        "gate1": _gate_ok(g1_checks),
        "gate2": _gate_ok(g2_checks),
        "gate3": _gate_ok(g3_checks),
        "gate4": _gate_ok(g4_checks),
    }
    overall_ok = all(gate_pass.values()) and all(invariants.values())

    # Compact per-arm summaries (always including every baseline computed on that arm!)
    arm_summaries: dict[str, dict[str, Any]] = {}
    for sg in sorted(set(r["subgate"] for r in rows)):
        grp = _by_subgate(rows, sg)
        if sg == "foundations":
            arm_summaries[sg] = dict(grp[0]["metrics"])
            continue
        keys = sorted(
            k for k, v in grp[0]["metrics"].items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        )
        s_arm: dict[str, Any] = {"n": len(grp)}
        for k in keys:
            vals = [float(r["metrics"][k]) for r in grp]
            s_arm[f"{k}_med"] = _med(vals)
            s_arm[f"{k}_min"] = _min(vals)
            s_arm[f"{k}_max"] = _max(vals)
        arm_summaries[sg] = s_arm
    arm_summaries["g2_pooled_reset_vs_floor"] = {
        "n_pairs": len(pooled_g2),
        "det_wins": det_wins,
        "det_losses": det_losses,
        "f1_wins": f1_wins,
        "f1_losses": f1_losses,
        "tot_reset_det": tot_reset_det,
        "tot_floor_det": tot_floor_det,
    }

    return {
        "experiment": "R-J23",
        "name": "dynamic_so_uncloaking",
        "mode": mode,
        "n_worlds": len(rows),
        "overall_verdict": "PASS" if overall_ok else "FAIL",
        "gate_pass": gate_pass,
        "checks": checks,
        "not_evaluated_in_smoke": not_eval,
        "invariants": invariants,
        "p_values": {
            "gate2_raw": g2_p_raw,
            "gate2_holm": g2_p_holm,
            "gate3_raw": g3_p_raw,
            "gate3_holm": g3_p_holm,
            "gate4_raw": g4_p_raw,
            "gate4_holm": g4_p_holm,
        },
        "arm_summaries": arm_summaries,
        "provenance": provenance,
    }
