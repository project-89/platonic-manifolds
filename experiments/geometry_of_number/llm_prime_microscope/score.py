"""Exact statistical scoring and 4-gate pre-registered evaluator for Experiment R-J2.

Uses:
  - Design-aware multi-shuffle Procrustes training-pairing randomization (`p_shuf_perm`) for
    Gate 2 cross-model & prompt alignment;
  - Exact full-recomputation label-permutation randomization (`p_auroc_all`, `p_auroc_nonsq`,
    `p_iso_primes_lower`) for Gate 3 coprime-to-30 LOO & InfoNCE isolation;
  - Exact combinatorial binomial sign tests + paired Wilcoxon companion diagnostics (explicitly
    scoped as conditional item-level inference given the fixed 400/399 split and fitted maps);
  - Mirror-pair-clustered paired bootstrap 95% confidence intervals for Gate 4 AUROC differences;
  - Exact step-down Holm-Bonferroni correction within each pre-registered test family.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon


def exact_sign_test_greater(diffs: Sequence[float], tol: float = 1e-14) -> Dict[str, object]:
    """Exact one-sided paired sign test for H1: median(diffs) > 0, excluding exact ties (|d| <= tol).

    Note: In Gates 2 and 4, this provides conditional item-level inference given the fixed
    400/399 split, shared retrieval gallery, and fitted maps.
    """
    arr = np.asarray(diffs, dtype=np.float64)
    wins = int(np.sum(arr > tol))
    losses = int(np.sum(arr < -tol))
    ties = int(len(arr) - wins - losses)
    n_eff = wins + losses
    if n_eff == 0:
        p_sign = 1.0
    else:
        num = sum(math.comb(n_eff, k) for k in range(wins, n_eff + 1))
        p_sign = float(num / (1 << n_eff))

    nz = arr[np.abs(arr) > tol]
    if len(nz) == 0:
        p_wilc = 1.0
    else:
        abs_nz = np.abs(nz)
        has_ties = len(np.unique(np.round(abs_nz, 12))) < len(abs_nz)
        method = "approx" if (has_ties or len(nz) > 50) else "exact"
        p_wilc = float(wilcoxon(nz, alternative="greater", method=method).pvalue)

    return {
        "n": int(len(arr)),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mean_diff": float(np.mean(arr)),
        "median_diff": float(np.median(arr)),
        "p_sign": p_sign,
        "p_wilcoxon": p_wilc,
    }


def bootstrap_ci_mean(diffs: Sequence[float], seed: int, n_boot: int = 4000) -> Tuple[float, float]:
    """Conditional item-level percentile bootstrap 95% CI for the mean paired difference."""
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def make_mirror_pair_clusters(n_items: int) -> List[Tuple[int, ...]]:
    """Partition {0, ..., n_items - 1} into disjoint mirror pairs (i, n_items - 1 - i)."""
    clusters: List[Tuple[int, ...]] = [(i, n_items - 1 - i) for i in range(n_items // 2)]
    if n_items % 2 == 1:
        clusters.append((n_items // 2,))
    return clusters


def bootstrap_auc_diff_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    is_true: Sequence[bool],
    seed: int,
    n_boot: int = 2000,
    clusters: Sequence[Sequence[int]] | None = None,
) -> Dict[str, object]:
    """Paired bootstrap 95% CI for AUROC(scores_a) - AUROC(scores_b) on training items.

    When `clusters` is provided (e.g. disjoint mirror pairs `(i, M - 1 - i)` in Gate 4), resamples
    whole clusters with replacement so mirror-pair dependence is preserved. Otherwise falls back
    to stratified item-level resampling.
    Note: Conditional on the fitted alignment and fixed corruption draw; cross-draw refitting
    variability is reported separately via `corruption_replicates`.
    """
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    mask = np.asarray(is_true, dtype=bool)
    pos_idx = np.nonzero(mask)[0]
    neg_idx = np.nonzero(~mask)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    def auc_of(s_pos: np.ndarray, s_neg: np.ndarray) -> float:
        cmp = s_pos[:, None] - s_neg[None, :]
        return float((np.sum(cmp > 0.0) + 0.5 * np.sum(cmp == 0.0)) / (len(s_pos) * len(s_neg)))

    obs_a = auc_of(sa[pos_idx], sa[neg_idx])
    obs_b = auc_of(sb[pos_idx], sb[neg_idx])
    obs_diff = obs_a - obs_b

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)

    if clusters is not None:
        cl_list = [np.asarray(c, dtype=np.int64) for c in clusters]
        n_cl = len(cl_list)
        b = 0
        attempts = 0
        max_attempts = n_boot * 20
        while b < n_boot:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError("Cluster bootstrap failed to sample both classes.")
            drawn = rng.integers(0, n_cl, size=n_cl)
            idx = np.concatenate([cl_list[c] for c in drawn])
            m_idx = mask[idx]
            pi = idx[m_idx]
            ni = idx[~m_idx]
            if len(pi) == 0 or len(ni) == 0:
                continue
            diffs[b] = auc_of(sa[pi], sa[ni]) - auc_of(sb[pi], sb[ni])
            b += 1
        scheme = "mirror_pair_clustered"
    else:
        for b in range(n_boot):
            pi = pos_idx[rng.integers(0, n_pos, size=n_pos)]
            ni = neg_idx[rng.integers(0, n_neg, size=n_neg)]
            diffs[b] = auc_of(sa[pi], sa[ni]) - auc_of(sb[pi], sb[ni])
        scheme = "stratified_item"

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "auc_a": obs_a,
        "auc_b": obs_b,
        "auc_diff": obs_diff,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "bootstrap_scheme": scheme,
    }


def holm_adjust(pvals: Sequence[float]) -> List[float]:
    """Exact step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def evaluate_all_gates(raw: Dict[str, object]) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Compute exact pre-registered 4-gate verdict (73 literal checks: 26 + 20 + 11 + 16) and summary."""
    g1 = raw["gate1"]
    g2 = raw["gate2"]
    g3 = raw["gate3"]
    g4 = raw["gate4"]

    # ==================== GATE 1 (26 checks: 6 common + 4 audits x 5) ====================
    g1_checks: Dict[str, bool] = {}
    g1_checks["domain_strictly_confirmatory"] = bool(
        g1["n_integers"] == 799
        and g1["min_integer"] == 201
        and g1["max_integer"] == 999
        and g1["dev_overlap_count"] == 0
        and g1["all_models_finite"]
    )
    g1_checks["confound_annihilation_exact"] = bool(
        g1["max_confound_proj_err"] <= 1e-11 and g1["max_projector_idemp_err"] <= 1e-11
    )
    g1_checks["layer0_digit_by_digit_zero_leak"] = bool(
        g1["qwen25_L0_dec_rel_norm"] <= 1e-5 and g1["mistral_L0_dec_rel_norm"] <= 1e-5
    )
    g1_checks["train_only_held_isolation_exact"] = bool(g1["train_only_perturb_max_diff"] == 0.0)
    g1_checks["procrustes_ortho_and_gram_exact"] = bool(
        g1["max_procrustes_ortho_err"] <= 1e-12 and g1["max_procrustes_gram_inv_err"] <= 1e-12
    )
    g1_checks["living_ode_4_audits_finite"] = bool(
        len(g1["ode_audits"]) == 4
        and all(
            all(math.isfinite(float(v)) for v in aud.values())
            for aud in g1["ode_audits"].values()
        )
    )

    for tag, aud in g1["ode_audits"].items():
        g1_checks[f"{tag}_zero_work"] = bool(aud["work_auto"] == 0.0 and aud["external_interventions"] == 0.0)
        g1_checks[f"{tag}_so_ortho_det"] = bool(aud["max_ortho_err"] <= 1e-12 and aud["max_det_err"] <= 1e-12)
        g1_checks[f"{tag}_K_strictly_pos"] = bool(aud["min_K"] > 0.0)
        g1_checks[f"{tag}_balance_and_monotone"] = bool(aud["balance_err"] <= 1e-5 and aud["min_dF"] >= -1e-9)
        g1_checks[f"{tag}_rk2_second_order"] = bool(0.20 <= aud["refine_ratio"] <= 0.30)

    g1_pass = all(g1_checks.values())

    # ==================== GATE 2 (20 checks: 6 RAW + 6 DEC + 4 emergence + 4 prompt) ====================
    g2_checks: Dict[str, bool] = {}
    pairs_raw = g2["pairs_raw_d50"]
    pairs_dec = g2["pairs_dec_d50"]
    cross_tok_gain = g2["cross_tok_d50_vs_d00"]
    prompt_inv = g2["prompt_invariance_dec_d50"]

    pair_keys = sorted(pairs_raw.keys())
    # Primary Gate 2 inference uses design-aware 9999-shuffle Procrustes training-pairing permutation p-values!
    raw_p = holm_adjust([pairs_raw[k]["p_shuf_perm"] for k in pair_keys])
    dec_p = holm_adjust([pairs_dec[k]["p_shuf_perm"] for k in pair_keys])
    for idx, k in enumerate(pair_keys):
        pairs_raw[k]["p_holm"] = raw_p[idx]
        pairs_dec[k]["p_holm"] = dec_p[idx]
        g2_checks[f"g2_raw_{k}"] = bool(
            pairs_raw[k]["p_holm"] < 0.001
            and pairs_raw[k]["ci95_lo"] > 0.0
            and pairs_raw[k]["cos_held"] >= 0.45
        )
        g2_checks[f"g2_dec_{k}"] = bool(
            pairs_dec[k]["p_holm"] < 0.001
            and pairs_dec[k]["ci95_lo"] > 0.0
            and pairs_dec[k]["cos_held"] >= 0.20
            and pairs_dec[k]["top5_held"] >= 0.10
        )

    ct_keys = sorted(cross_tok_gain.keys())
    ct_p = holm_adjust([cross_tok_gain[k]["p_sign"] for k in ct_keys])
    for idx, k in enumerate(ct_keys):
        cross_tok_gain[k]["p_holm"] = ct_p[idx]
        g2_checks[f"g2_cross_tok_emerge_{k}"] = bool(
            cross_tok_gain[k]["p_holm"] < 0.001
            and pairs_raw[k]["p_holm"] < 0.001
            and cross_tok_gain[k]["mean_diff"] >= 0.35
        )

    pm_keys = sorted(prompt_inv.keys())
    pm_p = holm_adjust([prompt_inv[k]["p_shuf_perm"] for k in pm_keys])
    for idx, k in enumerate(pm_keys):
        prompt_inv[k]["p_holm"] = pm_p[idx]
        g2_checks[f"g2_prompt_inv_{k}"] = bool(
            prompt_inv[k]["p_holm"] < 0.001
            and prompt_inv[k]["cos_held"] >= 0.50
        )

    g2_pass = all(g2_checks.values())

    # ==================== GATE 3 (11 checks: 3 Qwen mult + 5 Qwen cop30 + 2 all4 mult + 1 unseen) ====================
    g3_checks: Dict[str, bool] = {}
    q_sub = g3["subharmonic_dec_d50"]["qwen25_7b_base"]
    q_prime_mods = ["7", "11", "13"]
    q_prime_p = holm_adjust([q_sub[m]["p_perm"] for m in q_prime_mods])
    for idx, m in enumerate(q_prime_mods):
        q_sub[m]["p_holm_qwen_primes"] = q_prime_p[idx]

    g3_checks["g3_qwen_mult7_dec"] = bool(q_sub["7"]["diff"] >= 0.15 and q_sub["7"]["p_holm_qwen_primes"] < 0.01)
    g3_checks["g3_qwen_mult11_dec"] = bool(q_sub["11"]["diff"] >= 0.10 and q_sub["11"]["p_holm_qwen_primes"] < 0.01)
    g3_checks["g3_qwen_mult13_dec"] = bool(q_sub["13"]["diff"] >= 0.03 and q_sub["13"]["p_holm_qwen_primes"] < 0.05)

    q_cop_dec = g3["cop30_dec_d50"]["qwen25_7b_base"]
    q_cop_ext = g3["cop30_ext_d50"]["qwen25_7b_base"]
    q_cop_d00 = g3["cop30_dec_d00"]["qwen25_7b_base"]
    q_cop_pnum = g3["cop30_ext_p_number_d50"]["qwen25_7b_base"]

    # Exact full-recomputation label-permutation p-values (9999 permutations, Holm family of 3)
    q_cop_p = holm_adjust([q_cop_dec["p_auroc_all"], q_cop_ext["p_auroc_nonsq"], q_cop_pnum["p_auroc_all"]])
    q_cop_dec["p_holm_cop30"] = q_cop_p[0]
    q_cop_ext["p_holm_cop30"] = q_cop_p[1]
    q_cop_pnum["p_holm_cop30"] = q_cop_p[2]

    g3_checks["g3_qwen_cop30_auroc_dec"] = bool(q_cop_dec["auroc_all"] >= 0.80 and q_cop_dec["p_holm_cop30"] < 0.001)
    g3_checks["g3_qwen_cop30_nonsq_auroc_ext"] = bool(q_cop_ext["auroc_nonsq"] >= 0.80 and q_cop_ext["p_holm_cop30"] < 0.001)
    g3_checks["g3_qwen_cop30_emerges_over_L0"] = bool((q_cop_dec["auroc_all"] - q_cop_d00["auroc_all"]) >= 0.25)
    g3_checks["g3_qwen_cop30_prime_isolation"] = bool(
        q_cop_dec["infonce_dens_diff_c_minus_p"] > 0.0 and q_cop_dec["p_iso_primes_lower"] < 0.01
    )
    g3_checks["g3_qwen_p_number_transfer"] = bool(q_cop_pnum["auroc_all"] >= 0.65 and q_cop_pnum["p_holm_cop30"] < 0.001)

    all_models = sorted(g3["subharmonic_dec_d50"].keys())
    m4_p = holm_adjust([g3["subharmonic_dec_d50"][m]["4"]["p_perm"] for m in all_models])
    m8_p = holm_adjust([g3["subharmonic_dec_d50"][m]["8"]["p_perm"] for m in all_models])
    for idx, m in enumerate(all_models):
        g3["subharmonic_dec_d50"][m]["4"]["p_holm_all4"] = m4_p[idx]
        g3["subharmonic_dec_d50"][m]["8"]["p_holm_all4"] = m8_p[idx]
    g3_checks["g3_all4_mult4_dec"] = bool(
        all(g3["subharmonic_dec_d50"][m]["4"]["diff"] > 0.0 and g3["subharmonic_dec_d50"][m]["4"]["p_holm_all4"] < 0.01 for m in all_models)
    )
    g3_checks["g3_all4_mult8_dec"] = bool(
        all(g3["subharmonic_dec_d50"][m]["8"]["diff"] > 0.0 and g3["subharmonic_dec_d50"][m]["8"]["p_holm_all4"] < 0.01 for m in all_models)
    )

    unseen_tests = []
    for m in ("llama31_8b_base", "mistral_7b_v03"):
        for mod in ("7", "11", "13"):
            unseen_tests.append((m, mod, g3["subharmonic_dec_d50"][m][mod]["p_perm"]))
    unseen_p_adj = holm_adjust([x[2] for x in unseen_tests])
    unseen_any_pass = False
    for idx, (m, mod, _) in enumerate(unseen_tests):
        g3["subharmonic_dec_d50"][m][mod]["p_holm_unseen6"] = unseen_p_adj[idx]
        if g3["subharmonic_dec_d50"][m][mod]["diff"] >= 0.02 and unseen_p_adj[idx] < 0.01:
            unseen_any_pass = True
    g3_checks["g3_unseen_family_prime_subharmonic"] = bool(unseen_any_pass)

    g3_pass = all(g3_checks.values())

    # ==================== GATE 4 (16 checks: 4 conditions x 4) ====================
    g4_checks: Dict[str, bool] = {}
    cond_keys = sorted(g4["primary_conditions"].keys())
    cos_p_adj = holm_adjust([g4["primary_conditions"][k]["cos_vs_procrustes"]["p_sign"] for k in cond_keys])
    top1_p_adj = holm_adjust([g4["primary_conditions"][k]["top1_vs_procrustes"]["p_sign"] for k in cond_keys])

    for idx, k in enumerate(cond_keys):
        cond = g4["primary_conditions"][k]
        cond["cos_vs_procrustes"]["p_holm"] = cos_p_adj[idx]
        cond["top1_vs_procrustes"]["p_holm"] = top1_p_adj[idx]
        is_raw = cond["space"] == "raw"
        auc_floor = 0.85 if is_raw else 0.75

        g4_checks[f"g4_{k}_cos_vs_procrustes"] = bool(
            cond["cos_vs_procrustes"]["p_holm"] < 0.001
            and cond["cos_vs_procrustes"]["ci95_lo"] > 0.0
            and cond["cos_vs_procrustes"]["mean_diff"] >= 0.02
        )
        g4_checks[f"g4_{k}_top1_vs_procrustes"] = bool(
            cond["top1_vs_procrustes"]["p_holm"] < 0.05
            and cond["top1_vs_procrustes"]["mean_diff"] > 0.0
        )
        g4_checks[f"g4_{k}_spring_lie_sep"] = bool(
            cond["arms"]["live"]["lie_auc"] >= auc_floor
            and cond["arms"]["live"]["K_ratio"] >= 3.0
        )
        g4_checks[f"g4_{k}_live_beats_discrete_auc"] = bool(
            cond["auc_vs_discrete"]["auc_diff"] > 0.0
            and cond["auc_vs_discrete"]["ci95_lo"] > 0.0
        )

    g4_pass = all(g4_checks.values())

    all_checks = {**g1_checks, **g2_checks, **g3_checks, **g4_checks}
    n_passed = sum(1 for v in all_checks.values() if v)
    n_total = len(all_checks)
    gate_map = {"gate1": g1_pass, "gate2": g2_pass, "gate3": g3_pass, "gate4": g4_pass}
    n_gates_passed = sum(1 for v in gate_map.values() if v)

    verdict = {
        "experiment": "R-J2",
        "overall_pass": bool(all(gate_map.values())),
        "n_gates_passed": n_gates_passed,
        "n_gates_total": 4,
        "n_checks_passed": n_passed,
        "n_checks_total": n_total,
        "gates": {
            "gate1": {"pass": g1_pass, "checks": g1_checks},
            "gate2": {
                "pass": g2_pass,
                "checks": g2_checks,
                "pairs_raw_d50": pairs_raw,
                "pairs_dec_d50": pairs_dec,
                "cross_tok_d50_vs_d00": cross_tok_gain,
                "prompt_invariance_dec_d50": prompt_inv,
            },
            "gate3": {
                "pass": g3_pass,
                "checks": g3_checks,
                "subharmonic_dec_d50": g3["subharmonic_dec_d50"],
                "cop30_dec_d50": g3["cop30_dec_d50"],
                "cop30_ext_d50": g3["cop30_ext_d50"],
                "cop30_dec_d00": g3["cop30_dec_d00"],
                "cop30_ext_p_number_d50": g3["cop30_ext_p_number_d50"],
            },
            "gate4": {
                "pass": g4_pass,
                "checks": g4_checks,
                "primary_conditions": g4["primary_conditions"],
            },
        },
    }

    summary = {
        "experiment": "R-J2",
        "overall_pass": verdict["overall_pass"],
        "n_gates_passed": n_gates_passed,
        "n_gates_total": 4,
        "n_checks_passed": n_passed,
        "n_checks_total": n_total,
        "gate_pass_map": gate_map,
        "gate2_means": {
            "raw_d50_cos_min": float(min(pairs_raw[k]["cos_held"] for k in pair_keys)),
            "raw_d50_cos_mean": float(np.mean([pairs_raw[k]["cos_held"] for k in pair_keys])),
            "dec_d50_cos_min": float(min(pairs_dec[k]["cos_held"] for k in pair_keys)),
            "dec_d50_cos_mean": float(np.mean([pairs_dec[k]["cos_held"] for k in pair_keys])),
            "dec_d50_top5_min": float(min(pairs_dec[k]["top5_held"] for k in pair_keys)),
            "prompt_inv_cos_min": float(min(prompt_inv[k]["cos_held"] for k in pm_keys)),
        },
        "gate3_highlights": {
            m: {
                "mult4": g3["subharmonic_dec_d50"][m]["4"]["diff"],
                "mult7": g3["subharmonic_dec_d50"][m]["7"]["diff"],
                "mult8": g3["subharmonic_dec_d50"][m]["8"]["diff"],
                "mult11": g3["subharmonic_dec_d50"][m]["11"]["diff"],
                "mult13": g3["subharmonic_dec_d50"][m]["13"]["diff"],
                "cop30_dec_auroc": g3["cop30_dec_d50"][m]["auroc_all"],
                "cop30_dec_p_perm": g3["cop30_dec_d50"][m]["p_auroc_all"],
                "cop30_ext_nonsq_auroc": g3["cop30_ext_d50"][m]["auroc_nonsq"],
                "cop30_ext_nonsq_p_perm": g3["cop30_ext_d50"][m]["p_auroc_nonsq"],
                "cop30_iso_c_minus_p": g3["cop30_dec_d50"][m]["infonce_dens_diff_c_minus_p"],
                "cop30_iso_p_less": g3["cop30_dec_d50"][m]["p_iso_primes_lower"],
            }
            for m in all_models
        },
        "gate4_highlights": {
            k: {
                "live_cos": g4["primary_conditions"][k]["arms"]["live"]["held_cos"],
                "proc_cos": g4["primary_conditions"][k]["arms"]["procrustes_closed"]["held_cos"],
                "disc_cos": g4["primary_conditions"][k]["arms"]["discrete"]["held_cos"],
                "live_top1": g4["primary_conditions"][k]["arms"]["live"]["held_top1"],
                "proc_top1": g4["primary_conditions"][k]["arms"]["procrustes_closed"]["held_top1"],
                "live_lie_auc": g4["primary_conditions"][k]["arms"]["live"]["lie_auc"],
                "disc_lie_auc": g4["primary_conditions"][k]["arms"]["discrete"]["lie_auc"],
                "live_align_auc": g4["primary_conditions"][k]["arms"]["live"]["align_lie_auc"],
                "disc_align_auc": g4["primary_conditions"][k]["arms"]["discrete"]["align_lie_auc"],
                "proc_align_auc": g4["primary_conditions"][k]["arms"]["procrustes_closed"]["align_lie_auc"],
                "live_K_ratio": g4["primary_conditions"][k]["arms"]["live"]["K_ratio"],
                "reps_live_gt_proc_cos": g4["primary_conditions"][k]["corruption_replicates"]["n_live_gt_proc_cos"],
                "reps_total": g4["primary_conditions"][k]["corruption_replicates"]["n_replicates"],
            }
            for k in cond_keys
        },
    }
    return verdict, summary
