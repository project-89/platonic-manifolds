"""Pre-registered exact statistical scoring & invariant verification for Experiment R-J21."""
from __future__ import annotations

import itertools
import math
from typing import Any
import numpy as np

from .worlds import CONF_SEED_HI, CONF_SEED_LO, DEV_SEED_HI, DEV_SEED_LO


# ==============================================================================
# 1. Exact Non-Parametric Tests & Holm-Bonferroni Step-Down Adjustment
# ==============================================================================

def exact_paired_sign_flip_p(diffs: list[float] | np.ndarray) -> float:
    """Exact 1-sided paired sign-flip permutation p-value (complete 2^n enumeration for n <= 16).

    Tests H1: E[diff] > 0. Takes `obs` directly from the all-+1 row of `signs @ d` with a relative
    tolerance `1e-12 * sum(|d|)` so floating-point rounding can never produce an impossible p = 0.
    Exact zeros stay 0 under both +1 and -1 flips (no tie-dropping bias).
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
    obs = float(sums[-1])  # Exact all-(+1) row of signs @ d
    ge = int(np.sum(sums >= obs - rel_tol))
    return float(ge / (1 << n))


def exact_sign_test_p(n_wins: int, n_total: int) -> float:
    """Exact 1-sided binomial sign test P(Bin(n_total, 0.5) >= n_wins)."""
    if n_total <= 0:
        return 1.0
    tail = sum(math.comb(n_total, k) for k in range(n_wins, n_total + 1))
    return float(tail / (2 ** n_total))


def exact_mcnemar_greater_p(n_10: int, n_01: int) -> float:
    """Exact 1-sided paired McNemar binomial test on discordant pairs (H1: p_10 > p_01)."""
    n_disc = n_10 + n_01
    if n_disc <= 0:
        return 1.0
    return exact_sign_test_p(n_10, n_disc)


def exact_two_sample_perm_less_p(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> float:
    """Exact 1-sided two-sample permutation test on means for H1: mean(x) < mean(y)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    nx, ny = len(xa), len(ya)
    if nx == 0 or ny == 0:
        return 1.0
    pooled = np.concatenate([xa, ya])
    rel_tol = 1e-12 * max(float(np.sum(np.abs(pooled))), 1.0)
    obs = float(np.sum(pooled[list(range(nx))]))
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


def evaluate_all(
    rows: list[dict[str, Any]],
    mode: str,
    provenance: dict[str, Any],
    npz_parity_ok: bool,
) -> dict[str, Any]:
    """Evaluate all 4 pre-registered gates (34 checks) and 5 structural invariants from raw rows."""
    is_conf = mode == "confirm"
    alpha_h = 0.05

    # ---- Gate 1 (8 checks) ----
    g1_rows = _by_subgate(rows, "foundations")
    if len(g1_rows) != 1:
        raise RuntimeError(f"Expected 1 gate1 foundations row, got {len(g1_rows)}")
    g1 = g1_rows[0]["metrics"]
    g1_checks = {
        "g1_gauss_cf_and_kstar": bool(g1["cf_max_err"] <= 1e-14 and g1["kstar_res"] <= 1e-13),
        "g1_thm1_thm2_antipodal_hessian": bool(
            g1["thm1_hess_err"] <= 1e-7
            and g1["thm1_hess_val"] < 0.0
            and g1["thm2_hess_err"] <= 1e-7
            and g1["thm2_hess_val"] > 0.0
        ),
        "g1_thm2_quartic_window_numeric": bool(g1["thm2_quartic_ok"]),
        "g1_thm3_post_pulse_rk2_ascent": bool(
            g1["rk2_mono_violations"] == 0
            and g1["rk2_bal_err"] <= 1e-5
            and g1["rk2_max_orth_err"] <= 1e-12
            and g1["rk2_order_ratio"] <= 0.25
        ),
        "g1_prod_kernel_vs_naive_exact": bool(
            g1["prod_kernel_max_u_err"] <= 1e-13
            and g1["prod_kernel_max_k_err"] <= 1e-13
            and g1["prod_kernel_g_err"] <= 1e-13
        ),
        "g1_prod_vs_rk2_short_horizon": bool(
            g1["prod_vs_rk2_k_err"] <= 1e-2 and g1["prod_vs_rk2_u_err"] <= 5e-2
        ),
        "g1_thm4_3d_bipartite_geometry": bool(
            g1["cubic_buried_triangles"] == 0
            and g1["cubic_d_bulk"] == 6
            and g1["cubic_d_rim"] == 5
            and g1["cubic_ghom_rel_err"] <= 1e-12
        ),
        "g1_thm5_noise_averaging_and_cubing": bool(
            abs(g1["noise_var_ratio"] - (1.0 / 24.0)) / (1.0 / 24.0) <= 0.05
            and g1["cubing_id_err"] <= 1e-15
        ),
    }

    # ---- Gate 2 (12 checks) ----
    r4x = _by_subgate(rows, "g2_4x")
    r5x = _by_subgate(rows, "g2_5x")
    r6x = _by_subgate(rows, "g2_6x")
    rnull = _by_subgate(rows, "g2_pure_expander")
    rint = _by_subgate(rows, "g2_intact_4x")

    # Paired McNemar discordant counts on 4x uncloaking (pulse <= 1e-3 vs const_floor <= 1e-3)
    mcn_10 = sum(
        1 for r in r4x
        if r["metrics"]["pulse_rim_g"] <= 1e-3 and r["metrics"]["const_floor_rim_g"] > 1e-3
    )
    mcn_01 = sum(
        1 for r in r4x
        if r["metrics"]["pulse_rim_g"] > 1e-3 and r["metrics"]["const_floor_rim_g"] <= 1e-3
    )

    # Raw p-values for Gate 2 inferential family (10 exact tests)
    g2_p_raw = {
        "p_4x_floor_vs_pulse_perm": exact_paired_sign_flip_p(
            [r["metrics"]["const_floor_rim_g"] - r["metrics"]["pulse_rim_g"] for r in r4x]
        ),
        "p_4x_floor_vs_pulse_mcnemar": exact_mcnemar_greater_p(mcn_10, mcn_01),
        "p_4x_pulse_vs_proj32_f1": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_f1"] - r["metrics"]["proj32_f1"] for r in r4x]
        ),
        "p_5x_pulse_vs_nopulse_f1": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_f1"] - r["metrics"]["slow_nopulse_f1"] for r in r5x]
        ),
        "p_5x_pulse_vs_proj32_f1": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_f1"] - r["metrics"]["proj32_f1"] for r in r5x]
        ),
        "p_5x_pulse_vs_proj32_auc": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_auroc"] - r["metrics"]["proj32_auroc"] for r in r5x]
        ),
        "p_6x_pulse_vs_nopulse_f1": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_f1"] - r["metrics"]["slow_nopulse_f1"] for r in r6x]
        ),
        "p_6x_pulse_vs_proj32_f1": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_f1"] - r["metrics"]["proj32_f1"] for r in r6x]
        ),
        "p_6x_pulse_vs_proj32_auc": exact_paired_sign_flip_p(
            [r["metrics"]["pulse_auroc"] - r["metrics"]["proj32_auroc"] for r in r6x]
        ),
        "p_4x_seam_vs_intact_g": exact_two_sample_perm_less_p(
            [r["metrics"]["pulse_rim_g"] for r in r4x],
            [r["metrics"]["pulse_rim_g"] for r in rint],
        ),
    }
    g2_p_holm = holm_bonferroni(g2_p_raw)

    p4_f1 = [r["metrics"]["pulse_f1"] for r in r4x]
    p4_auc = [r["metrics"]["pulse_auroc"] for r in r4x]
    p4_g = [r["metrics"]["pulse_rim_g"] for r in r4x]
    p4_clu = [r["metrics"]["pulse_n_detached_clusters"] for r in r4x]
    cf4_g = [r["metrics"]["const_floor_rim_g"] for r in r4x]
    leg4_g = [r["metrics"]["legacy_rim_g"] for r in r4x]
    leg4_clu = [r["metrics"]["legacy_n_detached_clusters"] for r in r4x]
    sp4_f1 = [r["metrics"]["proj32_f1"] for r in r4x]

    p5_f1 = [r["metrics"]["pulse_f1"] for r in r5x]
    p5_auc = [r["metrics"]["pulse_auroc"] for r in r5x]
    p5_g = [r["metrics"]["pulse_rim_g"] for r in r5x]
    p5_cverts = [r["metrics"]["pulse_n_detached_cluster_verts"] for r in r5x]
    np5_f1 = [r["metrics"]["slow_nopulse_f1"] for r in r5x]
    np5_g = [r["metrics"]["slow_nopulse_rim_g"] for r in r5x]
    np5_ig = [r["metrics"]["slow_nopulse_int_g"] for r in r5x]
    np5_cverts = [r["metrics"]["slow_nopulse_n_detached_cluster_verts"] for r in r5x]
    fwt5_g = [r["metrics"]["fwt_rim_g"] for r in r5x]
    sp5_f1 = [r["metrics"]["proj32_f1"] for r in r5x]
    sp5_auc = [r["metrics"]["proj32_auroc"] for r in r5x]

    p6_f1 = [r["metrics"]["pulse_f1"] for r in r6x]
    p6_auc = [r["metrics"]["pulse_auroc"] for r in r6x]
    p6_g = [r["metrics"]["pulse_rim_g"] for r in r6x]
    p6_ig = [r["metrics"]["pulse_int_g"] for r in r6x]
    p6_cverts = [r["metrics"]["pulse_n_detached_cluster_verts"] for r in r6x]
    np6_f1 = [r["metrics"]["slow_nopulse_f1"] for r in r6x]
    np6_cverts = [r["metrics"]["slow_nopulse_n_detached_cluster_verts"] for r in r6x]
    fwt6_g = [r["metrics"]["fwt_rim_g"] for r in r6x]
    fwt6_ig = [r["metrics"]["fwt_int_g"] for r in r6x]
    sp6_f1 = [r["metrics"]["proj32_f1"] for r in r6x]
    sp6_auc = [r["metrics"]["proj32_auroc"] for r in r6x]

    # Non-vacuous Theorem 6 interior-port leaf shield across all 5x + 6x {pulse, slow_nopulse} runs:
    # (a) Across ALL leaking-rim runs (rim_g > 1e-3, including bulk-fractured 6x slow_nopulse worlds),
    #     interior ports still reduce mean leakage by >= 2x;
    # (b) On the exact Theorem 6 subset where interior ports stay attached (n_int_port_detached == 0),
    #     leaf shielding suppresses conductance to <= 1e-3 and <= 0.05 * median rim_g.
    leaking_all: list[tuple[float, float, int]] = []
    for r in (r5x + r6x):
        m = r["metrics"]
        for arm in ("pulse", "slow_nopulse"):
            rg = float(m[f"{arm}_rim_g"])
            if rg > 1e-3:
                leaking_all.append((rg, float(m[f"{arm}_int_g"]), int(m[f"{arm}_n_int_port_detached"])))
    leaking_rim_only = [t for t in leaking_all if t[2] == 0]
    leak_all_rim_mean = float(np.mean([t[0] for t in leaking_all])) if leaking_all else 0.0
    leak_all_int_mean = float(np.mean([t[1] for t in leaking_all])) if leaking_all else 0.0
    leak_ro_rim_med = float(np.median([t[0] for t in leaking_rim_only])) if leaking_rim_only else 0.0
    leak_ro_int_med = float(np.median([t[1] for t in leaking_rim_only])) if leaking_rim_only else 0.0
    leak_ro_int_max = float(np.max([t[1] for t in leaking_rim_only])) if leaking_rim_only else 0.0

    null_tri = [r["metrics"]["pulse_active_triangles"] for r in rnull]
    int4_g = [r["metrics"]["pulse_rim_g"] for r in rint]
    int4_f1 = [r["metrics"]["pulse_f1"] for r in rint]

    n4, n5, n6 = len(r4x), len(r5x), len(r6x)
    g2_checks = {
        "g2_4x_pulse_recovery_and_uncloaking": bool(
            float(np.mean(p4_f1)) >= 0.995
            and float(np.mean(p4_auc)) >= 0.998
            and float(np.median(p4_g)) <= 1e-3
            and sum(1 for x in p4_g if x <= 1e-3) >= (7 if is_conf else n4)
            and float(np.mean(p4_clu)) <= 0.5
        ),
        "g2_4x_constant_floor_no_go": bool(
            float(np.min(cf4_g)) >= 10.0
            and sum(1 for x in cf4_g if x <= 1e-3) == 0
            and sum(1 for a, b in zip(p4_g, cf4_g) if a < b) == n4
            and (not is_conf or (
                g2_p_holm["p_4x_floor_vs_pulse_perm"] < alpha_h
                and g2_p_holm["p_4x_floor_vs_pulse_mcnemar"] < alpha_h
            ))
        ),
        "g2_4x_pulse_beats_legacy_and_proj32": bool(
            float(np.mean(p4_f1) - np.mean(sp4_f1)) >= 0.015
            and sum(1 for a, b in zip(p4_f1, sp4_f1) if a > b) == n4
            and sum(1 for x in p4_g if x <= 1e-3) >= sum(1 for x in leg4_g if x <= 1e-3)
            and (float(np.mean(p4_g)) <= float(np.mean(leg4_g)) or max(float(np.mean(p4_g)), float(np.mean(leg4_g))) <= 1e-3)
            and sum(p4_clu) <= sum(leg4_clu)
            and (not is_conf or g2_p_holm["p_4x_pulse_vs_proj32_f1"] < alpha_h)
        ),
        "g2_5x_pulse_recovery_and_uncloaking": bool(
            float(np.mean(p5_f1)) >= 0.990
            and float(np.mean(p5_auc)) >= 0.995
            and float(np.median(p5_g)) <= 1e-3
            and sum(1 for x in p5_g if x <= 1e-3) >= (8 if is_conf else n5)
            and float(np.mean(p5_g)) <= 0.05 * float(np.mean(fwt5_g))
        ),
        "g2_5x_causal_pulse_vs_slow_nopulse": bool(
            sum(1 for x in p5_g if x <= 1e-3) >= sum(1 for x in np5_g if x <= 1e-3)
            and (float(np.mean(p5_g)) <= float(np.mean(np5_g)) or max(float(np.mean(p5_g)), float(np.mean(np5_g))) <= 1e-3)
            and (sum(np5_cverts) == 0 or sum(p5_cverts) <= 0.5 * sum(np5_cverts))
            and (not is_conf or g2_p_holm["p_5x_pulse_vs_nopulse_f1"] < alpha_h)
        ),
        "g2_5x_6x_interior_port_leaf_shield_on_leaking_rim": bool(
            len(leaking_all) >= 1
            and leak_all_int_mean <= 0.5 * leak_all_rim_mean
            and len(leaking_rim_only) >= 1
            and leak_ro_int_med <= 1e-3
            and leak_ro_int_med <= 0.05 * leak_ro_rim_med
        ),
        "g2_5x_pulse_beats_proj32_f1_and_auc": bool(
            float(np.mean(p5_f1) - np.mean(sp5_f1)) >= 0.04
            and sum(1 for a, b in zip(p5_f1, sp5_f1) if a > b) == n5
            and sum(1 for a, b in zip(p5_auc, sp5_auc) if a > b) >= (9 if is_conf else n5)
            and (not is_conf or (g2_p_holm["p_5x_pulse_vs_proj32_f1"] < alpha_h and g2_p_holm["p_5x_pulse_vs_proj32_auc"] < alpha_h))
        ),
        "g2_6x_pulse_recovery_and_beats_nopulse": bool(
            float(np.mean(p6_f1)) >= 0.975
            and float(np.mean(p6_auc)) >= 0.990
            and float(np.mean(p6_f1) - np.mean(np6_f1)) >= 0.02
            and sum(1 for a, b in zip(p6_f1, np6_f1) if a > b) == n6
            and (sum(np6_cverts) == 0 or sum(p6_cverts) <= 0.6 * sum(np6_cverts))
            and (not is_conf or g2_p_holm["p_6x_pulse_vs_nopulse_f1"] < alpha_h)
        ),
        "g2_6x_pulse_beats_proj32": bool(
            float(np.mean(p6_f1) - np.mean(sp6_f1)) >= 0.07
            and sum(1 for a, b in zip(p6_f1, sp6_f1) if a > b) == n6
            and sum(1 for a, b in zip(p6_auc, sp6_auc) if a > b) == n6
            and (not is_conf or (g2_p_holm["p_6x_pulse_vs_proj32_f1"] < alpha_h and g2_p_holm["p_6x_pulse_vs_proj32_auc"] < alpha_h))
        ),
        "g2_6x_interior_uncloaking_vs_fwt": bool(
            float(np.median(p6_ig)) <= 1e-3
            and float(np.median(p6_ig)) <= 1e-4 * float(np.median(fwt6_ig))
        ),
        "g2_pure_expander_pulse_zero_active_triangles": bool(max(null_tri) == 0),
        "g2_intact_4x_pulse_stays_conducting": bool(
            float(np.min(int4_g)) >= 0.85
            and float(np.mean(int4_f1)) >= 0.995
            and (not is_conf or g2_p_holm["p_4x_seam_vs_intact_g"] < alpha_h)
        ),
    }

    # ---- Gate 3 (8 checks) ----
    r3c = _by_subgate(rows, "g3_3d_clean")
    r3n = _by_subgate(rows, "g3_3d_noisy")
    r3i = _by_subgate(rows, "g3_3d_intact")

    g3_p_raw = {
        "p_3dc_vs_tri_f1": exact_paired_sign_flip_p([r["metrics"]["pulse_f1"] - r["metrics"]["tri_f1"] for r in r3c]),
        "p_3dc_vs_proj32_f1": exact_paired_sign_flip_p([r["metrics"]["pulse_f1"] - r["metrics"]["proj32_f1"] for r in r3c]),
        "p_3dc_vs_proj32_auc": exact_paired_sign_flip_p([r["metrics"]["pulse_auroc"] - r["metrics"]["proj32_auroc"] for r in r3c]),
        "p_3dn_vs_tri_f1": exact_paired_sign_flip_p([r["metrics"]["pulse_f1"] - r["metrics"]["tri_f1"] for r in r3n]),
        "p_3dn_vs_proj32_f1": exact_paired_sign_flip_p([r["metrics"]["pulse_f1"] - r["metrics"]["proj32_f1"] for r in r3n]),
        "p_3dn_vs_proj32_auc": exact_paired_sign_flip_p([r["metrics"]["pulse_auroc"] - r["metrics"]["proj32_auroc"] for r in r3n]),
        "p_3d_seam_vs_intact_g": exact_two_sample_perm_less_p(
            [r["metrics"]["pulse_rim_g"] for r in r3c],
            [r["metrics"]["pulse_rim_g"] for r in r3i],
        ),
    }
    g3_p_holm = holm_bonferroni(g3_p_raw)

    c3_f1 = [r["metrics"]["pulse_f1"] for r in r3c]
    c3_auc = [r["metrics"]["pulse_auroc"] for r in r3c]
    c3_g = [r["metrics"]["pulse_rim_g"] for r in r3c]
    c3_fwt = [r["metrics"]["fwt_rim_g"] for r in r3c]
    c3_tf1 = [r["metrics"]["tri_f1"] for r in r3c]
    c3_tauc = [r["metrics"]["tri_auroc"] for r in r3c]
    c3_sf1 = [r["metrics"]["proj32_f1"] for r in r3c]
    c3_sauc = [r["metrics"]["proj32_auroc"] for r in r3c]

    n3_f1 = [r["metrics"]["pulse_f1"] for r in r3n]
    n3_auc = [r["metrics"]["pulse_auroc"] for r in r3n]
    n3_g = [r["metrics"]["pulse_rim_g"] for r in r3n]
    n3_fwt = [r["metrics"]["fwt_rim_g"] for r in r3n]
    n3_tf1 = [r["metrics"]["tri_f1"] for r in r3n]
    n3_tauc = [r["metrics"]["tri_auroc"] for r in r3n]
    n3_sf1 = [r["metrics"]["proj32_f1"] for r in r3n]
    n3_sauc = [r["metrics"]["proj32_auroc"] for r in r3n]

    i3_g = [r["metrics"]["pulse_rim_g"] for r in r3i]
    i3_f1 = [r["metrics"]["pulse_f1"] for r in r3i]
    clu3_all = [r["metrics"]["pulse_n_detached_clusters"] for r in (r3c + r3n)]

    g3_checks = {
        "g3_3d_clean_triangle_blindness": bool(float(np.mean(c3_tauc)) <= 0.56 and float(np.mean(c3_tf1)) <= 0.55),
        "g3_3d_clean_pulse_recovery_and_uncloaking": bool(
            float(np.mean(c3_f1)) >= 0.990
            and float(np.mean(c3_auc)) >= 0.995
            and float(np.median(c3_g)) <= 1e-3
            and float(np.max(c3_g)) <= 5e-3
            and float(np.mean(c3_g)) <= 1e-3 * float(np.mean(c3_fwt))
        ),
        "g3_3d_clean_pulse_beats_triangle_and_proj32": bool(
            sum(1 for a, b in zip(c3_f1, c3_tf1) if a > b) == len(r3c)
            and sum(1 for a, b in zip(c3_auc, c3_tauc) if a > b) == len(r3c)
            and sum(1 for a, b in zip(c3_f1, c3_sf1) if a > b) == len(r3c)
            and sum(1 for a, b in zip(c3_auc, c3_sauc) if a > b) == len(r3c)
            and float(np.mean(c3_f1) - np.mean(c3_sf1)) >= 0.06
            and (not is_conf or (
                g3_p_holm["p_3dc_vs_tri_f1"] < alpha_h
                and g3_p_holm["p_3dc_vs_proj32_f1"] < alpha_h
                and g3_p_holm["p_3dc_vs_proj32_auc"] < alpha_h
            ))
        ),
        "g3_3d_noisy_triangle_blindness": bool(float(np.mean(n3_tauc)) <= 0.56 and float(np.mean(n3_tf1)) <= 0.55),
        "g3_3d_noisy_pulse_recovery_and_uncloaking": bool(
            float(np.mean(n3_f1)) >= 0.985
            and float(np.mean(n3_auc)) >= 0.995
            and float(np.median(n3_g)) <= 1e-3
            and float(np.max(n3_g)) <= 1e-2
            and float(np.mean(n3_g)) <= 1e-3 * float(np.mean(n3_fwt))
        ),
        "g3_3d_noisy_pulse_beats_triangle_and_proj32": bool(
            sum(1 for a, b in zip(n3_f1, n3_tf1) if a > b) == len(r3n)
            and sum(1 for a, b in zip(n3_f1, n3_sf1) if a > b) == len(r3n)
            and sum(1 for a, b in zip(n3_auc, n3_sauc) if a > b) == len(r3n)
            and float(np.mean(n3_f1) - np.mean(n3_sf1)) >= 0.10
            and (not is_conf or (
                g3_p_holm["p_3dn_vs_tri_f1"] < alpha_h
                and g3_p_holm["p_3dn_vs_proj32_f1"] < alpha_h
                and g3_p_holm["p_3dn_vs_proj32_auc"] < alpha_h
            ))
        ),
        "g3_3d_intact_stays_conducting": bool(
            float(np.min(i3_g)) >= 0.85
            and float(np.mean(i3_f1)) >= 0.990
            and (not is_conf or g3_p_holm["p_3d_seam_vs_intact_g"] < alpha_h)
        ),
        "g3_3d_clean_and_noisy_zero_cluster_capture": bool(
            float(np.median(clu3_all)) == 0.0
            and sum(1 for c in clu3_all if c == 0) >= (14 if is_conf else len(clu3_all))
        ),
    }

    # ---- Gate 4 (6 checks) ----
    r4n = _by_subgate(rows, "g4_nnn_noisy")
    r4dt = _by_subgate(rows, "g4_dt_fine_5x")
    r4bk = _by_subgate(rows, "g4_3d_breakdown_4x")
    pooled_seam = r4x + r5x + r6x + r3c + r3n + r4n
    pooled_wins = sum(1 for r in pooled_seam if r["metrics"]["pulse_f1"] > r["metrics"]["proj32_f1"])

    g4_p_raw = {
        "p_4n_vs_proj32_f1": exact_paired_sign_flip_p([r["metrics"]["pulse_f1"] - r["metrics"]["proj32_f1"] for r in r4n]),
        "p_4n_vs_polar_f1": exact_paired_sign_flip_p([r["metrics"]["pulse_f1"] - r["metrics"]["polar_f1"] for r in r4n]),
        "p_4n_vs_polar_auc": exact_paired_sign_flip_p([r["metrics"]["pulse_auroc"] - r["metrics"]["polar_auroc"] for r in r4n]),
        "p_pooled_vs_proj32_sign": exact_sign_test_p(pooled_wins, len(pooled_seam)),
    }
    g4_p_holm = holm_bonferroni(g4_p_raw)

    n4_f1 = [r["metrics"]["pulse_f1"] for r in r4n]
    n4_auc = [r["metrics"]["pulse_auroc"] for r in r4n]
    n4_g = [r["metrics"]["pulse_rim_g"] for r in r4n]
    n4_fwt = [r["metrics"]["fwt_rim_g"] for r in r4n]
    n4_sf1 = [r["metrics"]["proj32_f1"] for r in r4n]
    n4_pf1 = [r["metrics"]["polar_f1"] for r in r4n]
    n4_pauc = [r["metrics"]["polar_auroc"] for r in r4n]

    r5x_by_name = {r["name"]: r for r in r5x}
    dt_fine_f1 = [r["metrics"]["pulse_f1"] for r in r4dt]
    dt_fine_g = [r["metrics"]["pulse_rim_g"] for r in r4dt]
    dt_prod_f1 = [r5x_by_name[r["params"]["paired_with"]]["metrics"]["pulse_f1"] for r in r4dt]

    bk_f1 = [r["metrics"]["pulse_f1"] for r in r4bk]
    bk_g = [r["metrics"]["pulse_rim_g"] for r in r4bk]
    max_seam_k = max(r["metrics"]["pulse_seam_k_mean"] for r in pooled_seam)

    g4_checks = {
        "g4_nnn_noisy_recovery_and_uncloaking": bool(
            float(np.mean(n4_f1)) >= 0.990
            and float(np.mean(n4_auc)) >= 0.997
            and float(np.median(n4_g)) <= 1e-3
            and float(np.max(n4_g)) <= 5e-3
            and float(np.mean(n4_g)) <= 1e-3 * float(np.mean(n4_fwt))
        ),
        "g4_nnn_noisy_beats_proj32_and_polar": bool(
            sum(1 for a, b in zip(n4_f1, n4_sf1) if a > b) == len(r4n)
            and float(np.mean(n4_f1) - np.mean(n4_sf1)) >= 0.015
            and sum(1 for a, b in zip(n4_f1, n4_pf1) if a > b) == len(r4n)
            and sum(1 for a, b in zip(n4_auc, n4_pauc) if a > b) == len(r4n)
            and (not is_conf or (
                g4_p_holm["p_4n_vs_proj32_f1"] < alpha_h
                and g4_p_holm["p_4n_vs_polar_f1"] < alpha_h
                and g4_p_holm["p_4n_vs_polar_auc"] < alpha_h
            ))
        ),
        "g4_dt_fine_audit_5x_stability": bool(
            float(np.mean(dt_fine_f1)) >= 0.990
            and float(np.median(dt_fine_g)) <= 1e-3
            and abs(float(np.mean(dt_prod_f1)) - float(np.mean(dt_fine_f1))) <= 0.01
        ),
        "g4_honest_breakdown_3d_4x": bool(
            float(np.mean(bk_f1)) <= 0.85 and float(np.median(bk_g)) >= 0.05
        ),
        "g4_pooled_primary_seam_arms_beat_proj32": bool(
            pooled_wins >= (48 if is_conf else len(pooled_seam) - 1)
            and (not is_conf or g4_p_holm["p_pooled_vs_proj32_sign"] < 1e-10)
        ),
        "g4_zero_seam_healing_all_uncloaked_arms": bool(max_seam_k <= 1e-3),
    }

    # ---- 5 Structural Invariants ----
    lo, hi = (CONF_SEED_LO, CONF_SEED_HI) if is_conf else (DEV_SEED_LO, DEV_SEED_HI)
    seeds_in_split = all(lo <= int(r["seed"]) <= hi for r in rows)
    disjoint_ranges = DEV_SEED_HI < CONF_SEED_LO
    uniq_subgate_seed = len({(r["subgate"], int(r["seed"])) for r in rows}) == len(rows)

    all_fin = _all_finite(rows)
    bounded = True
    for r in rows:
        if r["gate"] == "gate1":
            continue
        m = r["metrics"]
        for k, v in m.items():
            if k.endswith("_f1") or k.endswith("_auroc"):
                if not (0.0 <= float(v) <= 1.0):
                    bounded = False
            elif k.endswith("_g") or k.endswith("_min_k_rel"):
                if float(v) < -1e-15:
                    bounded = False
            elif k.endswith("_orth_err"):
                if float(v) > 1e-10:
                    bounded = False

    expected_count = 78 if is_conf else 22
    invariants = {
        "inv1_seed_split_disjoint": bool(disjoint_ranges and seeds_in_split and uniq_subgate_seed),
        "inv2_all_finite_and_bounded": bool(all_fin and bounded),
        "inv3_clean_git_and_bundle_digest": bool(
            provenance["lean_verified"]
            and len(provenance["pre_run_bundle_sha256"]) == 64
            and (not is_conf or provenance["git_bundle_clean"])
        ),
        "inv4_exact_per_world_count": bool(len(rows) == expected_count),
        "inv5_raw_npz_parity": bool(npz_parity_ok),
    }

    gates = {
        "gate1_foundations": {
            "pass": all(g1_checks.values()),
            "passed": sum(g1_checks.values()),
            "total": len(g1_checks),
            "checks": g1_checks,
            "summary": g1,
        },
        "gate2_trap_escape_and_causal_controls": {
            "pass": all(g2_checks.values()),
            "passed": sum(g2_checks.values()),
            "total": len(g2_checks),
            "checks": g2_checks,
            "p_raw": g2_p_raw,
            "p_holm": g2_p_holm,
            "summary": {
                "g2_4x": {
                    "n": n4,
                    "pulse_mean_f1": float(np.mean(p4_f1)),
                    "pulse_mean_fixed_f1": float(np.mean([r["metrics"]["pulse_fixed_f1"] for r in r4x])),
                    "pulse_mean_auroc": float(np.mean(p4_auc)),
                    "pulse_median_rim_g": float(np.median(p4_g)),
                    "pulse_max_rim_g": float(np.max(p4_g)),
                    "pulse_uncloaked_count": int(sum(1 for x in p4_g if x <= 1e-3)),
                    "pulse_total_clusters": int(sum(p4_clu)),
                    "const_floor_min_rim_g": float(np.min(cf4_g)),
                    "const_floor_median_rim_g": float(np.median(cf4_g)),
                    "legacy_median_rim_g": float(np.median(leg4_g)),
                    "legacy_max_rim_g": float(np.max(leg4_g)),
                    "legacy_total_clusters": int(sum(leg4_clu)),
                    "proj32_mean_f1": float(np.mean(sp4_f1)),
                    "proj64_mean_f1": float(np.mean([r["metrics"]["proj64_f1"] for r in r4x])),
                    "proj128_mean_f1": float(np.mean([r["metrics"]["proj128_f1"] for r in r4x])),
                    "tri_mean_f1": float(np.mean([r["metrics"]["tri_f1"] for r in r4x])),
                    "tri_mean_auroc": float(np.mean([r["metrics"]["tri_auroc"] for r in r4x])),
                },
                "g2_5x": {
                    "n": n5,
                    "pulse_mean_f1": float(np.mean(p5_f1)),
                    "pulse_mean_fixed_f1": float(np.mean([r["metrics"]["pulse_fixed_f1"] for r in r5x])),
                    "pulse_mean_auroc": float(np.mean(p5_auc)),
                    "pulse_median_rim_g": float(np.median(p5_g)),
                    "pulse_max_rim_g": float(np.max(p5_g)),
                    "pulse_uncloaked_count": int(sum(1 for x in p5_g if x <= 1e-3)),
                    "pulse_total_cluster_verts": int(sum(p5_cverts)),
                    "slow_nopulse_mean_f1": float(np.mean(np5_f1)),
                    "slow_nopulse_median_rim_g": float(np.median(np5_g)),
                    "slow_nopulse_median_int_g": float(np.median(np5_ig)),
                    "slow_nopulse_total_cluster_verts": int(sum(np5_cverts)),
                    "fwt_mean_rim_g": float(np.mean(fwt5_g)),
                    "proj32_mean_f1": float(np.mean(sp5_f1)),
                    "proj32_mean_auroc": float(np.mean(sp5_auc)),
                    "proj64_mean_f1": float(np.mean([r["metrics"]["proj64_f1"] for r in r5x])),
                    "proj128_mean_f1": float(np.mean([r["metrics"]["proj128_f1"] for r in r5x])),
                    "tri_mean_f1": float(np.mean([r["metrics"]["tri_f1"] for r in r5x])),
                    "tri_mean_auroc": float(np.mean([r["metrics"]["tri_auroc"] for r in r5x])),
                },
                "g2_6x": {
                    "n": n6,
                    "pulse_mean_f1": float(np.mean(p6_f1)),
                    "pulse_mean_fixed_f1": float(np.mean([r["metrics"]["pulse_fixed_f1"] for r in r6x])),
                    "pulse_mean_auroc": float(np.mean(p6_auc)),
                    "pulse_median_rim_g": float(np.median(p6_g)),
                    "pulse_max_rim_g": float(np.max(p6_g)),
                    "pulse_median_int_g": float(np.median(p6_ig)),
                    "pulse_total_cluster_verts": int(sum(p6_cverts)),
                    "slow_nopulse_mean_f1": float(np.mean(np6_f1)),
                    "slow_nopulse_total_cluster_verts": int(sum(np6_cverts)),
                    "fwt_median_rim_g": float(np.median(fwt6_g)),
                    "fwt_median_int_g": float(np.median(fwt6_ig)),
                    "proj32_mean_f1": float(np.mean(sp6_f1)),
                    "proj32_mean_auroc": float(np.mean(sp6_auc)),
                    "proj64_mean_f1": float(np.mean([r["metrics"]["proj64_f1"] for r in r6x])),
                    "proj128_mean_f1": float(np.mean([r["metrics"]["proj128_f1"] for r in r6x])),
                    "tri_mean_f1": float(np.mean([r["metrics"]["tri_f1"] for r in r6x])),
                    "tri_mean_auroc": float(np.mean([r["metrics"]["tri_auroc"] for r in r6x])),
                },
                "g2_leaf_shield_leaking_rim": {
                    "exercised": bool(len(leaking_rim_only) >= 1),
                    "n_leaking_rim_runs": int(len(leaking_all)),
                    "n_rim_only_leaking_runs": int(len(leaking_rim_only)),
                    "n_total_5x_6x_runs": int(2 * (len(r5x) + len(r6x))),
                    "all_leaking_mean_rim_g": leak_all_rim_mean,
                    "all_leaking_mean_int_g": leak_all_int_mean,
                    "rim_only_median_rim_g": leak_ro_rim_med,
                    "rim_only_median_int_g": leak_ro_int_med,
                    "rim_only_max_int_g": leak_ro_int_max,
                },
                "g2_pure_expander": {
                    "n": len(rnull),
                    "max_active_triangles": int(max(null_tri)),
                    "mean_active_edges": float(np.mean([r["metrics"]["pulse_active_edges"] for r in rnull])),
                    "mean_active_cycles": float(np.mean([r["metrics"]["pulse_active_cycles"] for r in rnull])),
                    "mean_rim_g": float(np.mean([r["metrics"]["pulse_rim_g"] for r in rnull])),
                },
                "g2_intact_4x": {
                    "n": len(rint),
                    "min_rim_g": float(np.min(int4_g)),
                    "mean_f1": float(np.mean(int4_f1)),
                },
            },
        },
        "gate3_bipartite_3d_cubic": {
            "pass": all(g3_checks.values()),
            "passed": sum(g3_checks.values()),
            "total": len(g3_checks),
            "checks": g3_checks,
            "p_raw": g3_p_raw,
            "p_holm": g3_p_holm,
            "summary": {
                "g3_3d_clean": {
                    "n": len(r3c),
                    "pulse_mean_f1": float(np.mean(c3_f1)),
                    "pulse_mean_fixed_f1": float(np.mean([r["metrics"]["pulse_fixed_f1"] for r in r3c])),
                    "pulse_mean_auroc": float(np.mean(c3_auc)),
                    "pulse_median_g": float(np.median(c3_g)),
                    "pulse_max_g": float(np.max(c3_g)),
                    "fwt_mean_g": float(np.mean(c3_fwt)),
                    "tri_mean_f1": float(np.mean(c3_tf1)),
                    "tri_mean_auroc": float(np.mean(c3_tauc)),
                    "proj32_mean_f1": float(np.mean(c3_sf1)),
                    "proj32_mean_auroc": float(np.mean(c3_sauc)),
                    "proj64_mean_f1": float(np.mean([r["metrics"]["proj64_f1"] for r in r3c])),
                    "proj128_mean_f1": float(np.mean([r["metrics"]["proj128_f1"] for r in r3c])),
                },
                "g3_3d_noisy": {
                    "n": len(r3n),
                    "pulse_mean_f1": float(np.mean(n3_f1)),
                    "pulse_mean_fixed_f1": float(np.mean([r["metrics"]["pulse_fixed_f1"] for r in r3n])),
                    "pulse_mean_auroc": float(np.mean(n3_auc)),
                    "pulse_median_g": float(np.median(n3_g)),
                    "pulse_max_g": float(np.max(n3_g)),
                    "fwt_mean_g": float(np.mean(n3_fwt)),
                    "tri_mean_f1": float(np.mean(n3_tf1)),
                    "tri_mean_auroc": float(np.mean(n3_tauc)),
                    "proj32_mean_f1": float(np.mean(n3_sf1)),
                    "proj32_mean_auroc": float(np.mean(n3_sauc)),
                    "proj64_mean_f1": float(np.mean([r["metrics"]["proj64_f1"] for r in r3n])),
                    "proj128_mean_f1": float(np.mean([r["metrics"]["proj128_f1"] for r in r3n])),
                },
                "g3_3d_intact": {
                    "n": len(r3i),
                    "min_g": float(np.min(i3_g)),
                    "mean_f1": float(np.mean(i3_f1)),
                },
                "zero_cluster_count": int(sum(1 for c in clu3_all if c == 0)),
                "zero_cluster_total": int(len(clu3_all)),
            },
        },
        "gate4_noisy_2d_dt_audit_and_boundary": {
            "pass": all(g4_checks.values()),
            "passed": sum(g4_checks.values()),
            "total": len(g4_checks),
            "checks": g4_checks,
            "p_raw": g4_p_raw,
            "p_holm": g4_p_holm,
            "summary": {
                "g4_nnn_noisy": {
                    "n": len(r4n),
                    "pulse_mean_f1": float(np.mean(n4_f1)),
                    "pulse_mean_fixed_f1": float(np.mean([r["metrics"]["pulse_fixed_f1"] for r in r4n])),
                    "pulse_mean_auroc": float(np.mean(n4_auc)),
                    "pulse_median_rim_g": float(np.median(n4_g)),
                    "pulse_max_rim_g": float(np.max(n4_g)),
                    "fwt_mean_rim_g": float(np.mean(n4_fwt)),
                    "proj32_mean_f1": float(np.mean(n4_sf1)),
                    "proj64_mean_f1": float(np.mean([r["metrics"]["proj64_f1"] for r in r4n])),
                    "proj128_mean_f1": float(np.mean([r["metrics"]["proj128_f1"] for r in r4n])),
                    "polar_mean_f1": float(np.mean(n4_pf1)),
                    "tri_mean_f1": float(np.mean([r["metrics"]["tri_f1"] for r in r4n])),
                    "tri_mean_auroc": float(np.mean([r["metrics"]["tri_auroc"] for r in r4n])),
                },
                "g4_dt_fine_5x": {
                    "n": len(r4dt),
                    "fine_mean_f1": float(np.mean(dt_fine_f1)),
                    "prod_mean_f1": float(np.mean(dt_prod_f1)),
                    "fine_median_rim_g": float(np.median(dt_fine_g)),
                    "fine_max_rim_g": float(np.max(dt_fine_g)),
                },
                "g4_3d_breakdown_4x": {
                    "n": len(r4bk),
                    "mean_f1": float(np.mean(bk_f1)),
                    "median_g": float(np.median(bk_g)),
                    "proj32_mean_f1": float(np.mean([r["metrics"]["proj32_f1"] for r in r4bk])),
                    "proj64_mean_f1": float(np.mean([r["metrics"]["proj64_f1"] for r in r4bk])),
                    "proj128_mean_f1": float(np.mean([r["metrics"]["proj128_f1"] for r in r4bk])),
                    "tri_mean_f1": float(np.mean([r["metrics"]["tri_f1"] for r in r4bk])),
                },
                "pooled_proj32_wins": int(pooled_wins),
                "pooled_proj32_total": int(len(pooled_seam)),
                "max_seam_k_mean": float(max_seam_k),
            },
        },
    }

    gates_passed = sum(1 for g in gates.values() if g["pass"])
    checks_passed = sum(g["passed"] for g in gates.values())
    checks_total = sum(g["total"] for g in gates.values())
    inv_passed = sum(invariants.values())
    overall_pass = bool(gates_passed == len(gates) and inv_passed == len(invariants))

    return {
        "experiment": "R-J21_opposite_world_trap_escape",
        "mode": mode,
        "verdict": "PASS" if overall_pass else "FAIL",
        "gates_passed": int(gates_passed),
        "gates_total": int(len(gates)),
        "checks_passed": int(checks_passed),
        "checks_total": int(checks_total),
        "invariants_passed": int(inv_passed),
        "invariants_total": int(len(invariants)),
        "invariants": invariants,
        "gates": gates,
        "provenance": provenance,
    }
