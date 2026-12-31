"""Pre-registered 4-gate scorer & structural-invariant checker for Experiment R-J20.

Recomputes every primary summary, multiple-testing Holm-Bonferroni p-value, and structural
invariant directly from raw per-world rows (minimal, transparent, zero bloat).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .worlds import (
    CONF_SEED_HI,
    CONF_SEED_LO,
    DEV_SEED_HI,
    DEV_SEED_LO,
    G3A_D_LIST,
    G4_D_CLUT_LIST,
    verify_split_disjointness,
)


def exact_one_sided_sign_p(wins: int, n_nonzero: int) -> float:
    """Exact one-sided binomial sign-test p-value P(Bin(n, 0.5) >= wins)."""
    if n_nonzero <= 0:
        return 1.0
    total = 0
    for k in range(wins, n_nonzero + 1):
        total += math.comb(n_nonzero, k)
    return float(total / (2 ** n_nonzero))


def exact_one_sided_fisher_p(a: int, b: int, c: int, d: int) -> float:
    """Exact one-sided hypergeometric Fisher test P(X >= a) for 2x2 table [[a, b], [c, d]]."""
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2
    denom = math.comb(n, c1)
    lo = max(a, c1 - r2)
    hi = min(r1, c1)
    num = sum(math.comb(r1, x) * math.comb(r2, c1 - x) for x in range(lo, hi + 1))
    return float(num / denom)


def exact_one_sided_sum_perm_p(xs: list[float], ys: list[float], greater: bool = True) -> float:
    """Exact one-sided two-sample sum permutation p-value (small n <= 10)."""
    import itertools
    nx, ny = len(xs), len(ys)
    vals = list(xs) + list(ys)
    obs = sum(xs)
    n_tot = nx + ny
    n_ext = 0
    total = math.comb(n_tot, nx)
    for comb in itertools.combinations(range(n_tot), nx):
        s = sum(vals[i] for i in comb)
        if greater:
            if s >= obs - 1e-12:
                n_ext += 1
        else:
            if s <= obs + 1e-12:
                n_ext += 1
    return float(n_ext / total)


def holm_adjust(raw_p: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni family-wise error adjustment."""
    items = sorted(raw_p.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, p * (m - idx))
        if val > running_max:
            running_max = val
        adj[k] = float(running_max)
    return {k: adj[k] for k in sorted(adj.keys())}


def _all_finite(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, dict):
        return all(_all_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_all_finite(v) for v in obj)
    return True


def _mean(xs: list[float]) -> float:
    return float(sum(xs) / len(xs))


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    return float(s[mid] if n % 2 == 1 else 0.5 * (s[mid - 1] + s[mid]))


def verify_lean_proof_receipt(repo_root: Path) -> bool:
    """Verify stored Lean 4 receipt.json matches OppositeWorldExpanderDecloaking.lean SHA-256 & 10 decls."""
    proof_dir = repo_root / "experiments" / "geometry_of_number" / "opposite_world_expander_decloaking_proof"
    lean_file = proof_dir / "OppositeWorldExpanderDecloaking.lean"
    receipt_file = proof_dir / "receipt.json"
    if not lean_file.exists() or not receipt_file.exists():
        return False
    rec = json.loads(receipt_file.read_text())
    actual_sha = hashlib.sha256(lean_file.read_bytes()).hexdigest()
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    deps = rec.get("dependencies", {})
    if rec.get("sha256") != actual_sha:
        return False
    if len(deps) != 10:
        return False
    for axioms in deps.values():
        if not set(axioms).issubset(allowed):
            return False
    return True


def _check_g3a_clutter_monotone(clut_surv_seq: list[float]) -> bool:
    """Strict decrease across D = 2 > 3 > 4 > 6 and non-increasing D = 6 >= 8 (allows 0.0 tie at floor)."""
    return (
        len(clut_surv_seq) == 5
        and clut_surv_seq[0] > clut_surv_seq[1] > clut_surv_seq[2] > clut_surv_seq[3] >= clut_surv_seq[4]
    )


def score_all(
    rows: list[dict[str, Any]],
    mode: str,
    repo_root: Path,
    seed_offset: int = 0,
) -> dict[str, Any]:
    """Evaluate all 4 pre-registered gates and 5 structural invariants from raw per-world rows."""
    by_gate: dict[str, list[dict[str, Any]]] = {"gate1": [], "gate2": [], "gate3": [], "gate4": []}
    for r in rows:
        by_gate[r["gate"]].append(r)

    # ==========================================================================
    # GATE 1: Foundations & Formal-Law Audits (8 checks)
    # ==========================================================================
    g1_spot = [r for r in by_gate["gate1"] if r["subgate"] == "spot"][0]
    g1_u1 = [r for r in by_gate["gate1"] if r["subgate"] == "ode_u1_bal"]
    g1_so8 = [r for r in by_gate["gate1"] if r["subgate"] == "ode_so8"]
    g1_ext = [r for r in by_gate["gate1"] if r["subgate"] == "fixed_frust_ext"]

    g1_checks = {
        "g1_gauss_cf_exactness": g1_spot["gauss_cf_max_err"] <= 1e-14,
        "g1_formal_identities_thm3_thm4_thm5_thm7": (
            g1_spot["hessian_rel_err"] <= 1e-6
            and g1_spot["thm4_frozen_over_living_ratio"] > 9.0
            and g1_spot["gauge_inv_max_err"] <= 1e-14
            and g1_spot["b3_second_moment_err"] <= 1e-15
        ),
        "g1_u1_bal_rk2_monotone_ascent": all(
            r["mono_violations_qtr"] == 0 and r["dF_qtr"] > 0.0 for r in g1_u1
        ),
        "g1_u1_bal_rk2_balance_and_order": all(
            r["bal_qtr"] <= 1e-5 and r["rk2_ratio"] <= 0.15 for r in g1_u1
        ),
        "g1_so8_rk2_monotone_ascent_and_orth": all(
            r["mono_violations_qtr"] == 0
            and r["dF_qtr"] > 0.0
            and r["max_orth_err_qtr"] <= 1e-13
            for r in g1_so8
        ),
        "g1_so8_rk2_balance_and_order": all(
            r["bal_qtr"] <= 1e-5 and r["rk2_ratio"] <= 0.15 for r in g1_so8
        ),
        "g1_production_vs_rk2_agreement": (
            g1_spot["split_u1_K_err"] <= 5e-2
            and g1_spot["split_so8_K_err"] <= 1e-2
            and g1_spot["split_so8_orth_err"] <= 1e-13
        ),
        "g1_thm9_fixed_frame_frustrated_extinction": all(
            r["envelope_violations"] == 0
            and r["max_K_rel_end"] <= 1e-4
            for r in g1_ext
        ),
    }

    g1_metrics = {
        "spot": {
            "K_star": g1_spot["K_star"],
            "gauss_cf_max_err": g1_spot["gauss_cf_max_err"],
            "hessian_rel_err": g1_spot["hessian_rel_err"],
            "thm4_frozen_over_living_ratio": g1_spot["thm4_frozen_over_living_ratio"],
            "gauge_inv_max_err": g1_spot["gauge_inv_max_err"],
            "b3_second_moment": g1_spot["b3_second_moment"],
            "b3_second_moment_err": g1_spot["b3_second_moment_err"],
            "split_u1_K_err": g1_spot["split_u1_K_err"],
            "split_so8_K_err": g1_spot["split_so8_K_err"],
            "split_so8_orth_err": g1_spot["split_so8_orth_err"],
        },
        "ode_u1_bal_rows": [
            {
                "seed": r["seed"],
                "dF_qtr": r["dF_qtr"],
                "bal_full": r["bal_full"],
                "bal_half": r["bal_half"],
                "bal_qtr": r["bal_qtr"],
                "rk2_ratio": r["rk2_ratio"],
                "mono_violations_qtr": r["mono_violations_qtr"],
            }
            for r in g1_u1
        ],
        "ode_so8_rows": [
            {
                "seed": r["seed"],
                "dF_qtr": r["dF_qtr"],
                "bal_full": r["bal_full"],
                "bal_half": r["bal_half"],
                "bal_qtr": r["bal_qtr"],
                "rk2_ratio": r["rk2_ratio"],
                "mono_violations_qtr": r["mono_violations_qtr"],
                "max_orth_err_qtr": r["max_orth_err_qtr"],
            }
            for r in g1_so8
        ],
        "fixed_frust_ext_rows": [
            {
                "seed": r["seed"],
                "c_max": r["c_max"],
                "gamma_ext": r["gamma_ext"],
                "max_K_rel_end": r["max_K_rel_end"],
                "envelope_violations": r["envelope_violations"],
            }
            for r in g1_ext
        ],
    }

    # ==========================================================================
    # GATE 2: Opposite World I — Breaking Dense Merger Wall & Het Fiedler Failure (10 checks)
    # ==========================================================================
    g2_main = [r for r in by_gate["gate2"] if r["subgate"] == "dense_balanced"]
    g2_thm4 = [r for r in by_gate["gate2"] if r["subgate"] == "thm4_subbif"]

    g2_regimes: dict[str, dict[str, Any]] = {}
    for rname in ("hom_wall", "hom_dense", "het_hard", "exp_hom", "exp_het"):
        sub = [r for r in g2_main if r["regime"] == rname]
        n = len(sub)
        cleaved = sum(1 for r in sub if r["liv_cleaved"])
        unrep_cleaved = sum(1 for r in sub if r["unrep_cleaved"])
        g2_regimes[rname] = {
            "n": n,
            "cleaved_count": cleaved,
            "cleave_rate": float(cleaved / n),
            "unrep_cleaved_count": unrep_cleaved,
            "lam2_L_frozen_mean": _mean([r["lam2_L_frozen"] for r in sub]),
            "lam2_Lsym_frozen_mean": _mean([r["lam2_Lsym_frozen"] for r in sub]),
            "liv_lam2_ratio_mean": _mean([r["liv_lam2_ratio"] for r in sub]),
            "unrep_lam2_ratio_mean": _mean([r["unrep_lam2_ratio"] for r in sub]),
            "frz_mag_mean": _mean([r["frz_mag"] for r in sub]),
            "liv_mag_mean": _mean([r["liv_mag"] for r in sub]),
            "liv_cross_k_mean": _mean([r["liv_cross_k"] for r in sub]),
            "liv_intra_k_mean": _mean([r["liv_intra_k"] for r in sub]),
            "acc_fiedler_L_mean": _mean([r["acc_fiedler_L"] for r in sub]),
            "acc_fiedler_Lsym_mean": _mean([r["acc_fiedler_Lsym"] for r in sub]),
            "acc_frz_mean": _mean([r["acc_frz"] for r in sub]),
            "acc_liv_mean": _mean([r["acc_liv"] for r in sub]),
            "dF_all_pos": all(r["liv_dF"] > 0.0 for r in sub),
        }

    # Exact Fisher/Holm tests: each dense community regime vs its degree-matched random expander null
    g2_fisher_raw = {
        "hom_wall_vs_exp_hom": exact_one_sided_fisher_p(
            g2_regimes["hom_wall"]["cleaved_count"],
            g2_regimes["hom_wall"]["n"] - g2_regimes["hom_wall"]["cleaved_count"],
            g2_regimes["exp_hom"]["cleaved_count"],
            g2_regimes["exp_hom"]["n"] - g2_regimes["exp_hom"]["cleaved_count"],
        ),
        "hom_dense_vs_exp_hom": exact_one_sided_fisher_p(
            g2_regimes["hom_dense"]["cleaved_count"],
            g2_regimes["hom_dense"]["n"] - g2_regimes["hom_dense"]["cleaved_count"],
            g2_regimes["exp_hom"]["cleaved_count"],
            g2_regimes["exp_hom"]["n"] - g2_regimes["exp_hom"]["cleaved_count"],
        ),
        "het_hard_vs_exp_het": exact_one_sided_fisher_p(
            g2_regimes["het_hard"]["cleaved_count"],
            g2_regimes["het_hard"]["n"] - g2_regimes["het_hard"]["cleaved_count"],
            g2_regimes["exp_het"]["cleaved_count"],
            g2_regimes["exp_het"]["n"] - g2_regimes["exp_het"]["cleaved_count"],
        ),
    }
    g2_fisher_holm = holm_adjust(g2_fisher_raw)

    # Paired sign test on het_hard: Degree-Balanced Living vs Plain Unnormalized Fiedler L
    het_sub = [r for r in g2_main if r["regime"] == "het_hard"]
    het_wins_vs_L = sum(1 for r in het_sub if r["acc_liv"] > r["acc_fiedler_L"] + 1e-9)
    het_losses_vs_L = sum(1 for r in het_sub if r["acc_liv"] < r["acc_fiedler_L"] - 1e-9)
    het_ties_vs_L = len(het_sub) - het_wins_vs_L - het_losses_vs_L

    # Theorem 4 sub-bifurcation energetic pruning advantage (gamma/K* = 0.16 on hom_dense)
    thm4_n = len(g2_thm4)
    thm4_liv_cleaved = sum(1 for r in g2_thm4 if r["liv_cleaved"])
    thm4_frz_synced = sum(1 for r in g2_thm4 if r["frz_synced"])
    thm4_pair_wins = sum(1 for r in g2_thm4 if r["liv_cleaved"] and r["frz_synced"])

    g2_sign_raw = {
        "het_hard_liv_gt_fiedler_L": exact_one_sided_sign_p(het_wins_vs_L, het_wins_vs_L + het_losses_vs_L),
        "thm4_subbif_liv_cleaves_while_frz_syncs": exact_one_sided_sign_p(thm4_pair_wins, thm4_n),
    }
    g2_sign_holm = holm_adjust(g2_sign_raw)

    g2_checks = {
        "g2_hom_wall_breaks_rj19_merger_wall_from_random_init": (
            g2_regimes["hom_wall"]["cleave_rate"] == 1.0
            and g2_regimes["hom_wall"]["unrep_cleaved_count"] == 0
            and g2_regimes["hom_wall"]["acc_liv_mean"] >= 0.98
            and g2_regimes["hom_wall"]["liv_intra_k_mean"] >= 0.98
        ),
        "g2_hom_dense_cleaves_from_random_init": (
            g2_regimes["hom_dense"]["cleave_rate"] == 1.0
            and g2_regimes["hom_dense"]["unrep_cleaved_count"] == 0
            and g2_regimes["hom_dense"]["acc_liv_mean"] >= 0.98
            and g2_regimes["hom_dense"]["liv_intra_k_mean"] >= 0.98
        ),
        "g2_het_hard_cleaves_and_beats_plain_fiedler_L": (
            g2_regimes["het_hard"]["cleave_rate"] == 1.0
            and g2_regimes["het_hard"]["acc_fiedler_L_mean"] <= 0.95
            and g2_regimes["het_hard"]["acc_liv_mean"] >= 0.96
            and g2_regimes["het_hard"]["acc_liv_mean"] - g2_regimes["het_hard"]["acc_fiedler_L_mean"] >= 0.04
        ),
        "g2_het_hard_matches_normalized_Lsym_within_2pp": (
            abs(g2_regimes["het_hard"]["acc_liv_mean"] - g2_regimes["het_hard"]["acc_fiedler_Lsym_mean"]) <= 0.02
        ),
        "g2_exp_hom_zero_false_cleavage": (
            g2_regimes["exp_hom"]["cleaved_count"] == 0
            and g2_regimes["exp_hom"]["liv_mag_mean"] >= 0.99
            and g2_regimes["exp_hom"]["liv_lam2_ratio_mean"] >= 0.95
        ),
        "g2_exp_het_zero_false_cleavage": (
            g2_regimes["exp_het"]["cleaved_count"] == 0
            and g2_regimes["exp_het"]["liv_mag_mean"] >= 0.99
            and g2_regimes["exp_het"]["liv_lam2_ratio_mean"] >= 0.95
        ),
        "g2_fisher_holm_dense_vs_matched_expanders": all(p < 0.01 for p in g2_fisher_holm.values()),
        "g2_thm4_subbifurcation_living_cleaves_frozen_syncs": (
            thm4_liv_cleaved == thm4_n
            and thm4_frz_synced == thm4_n
            and _mean([r["liv_cross_k"] for r in g2_thm4]) <= 1e-4
            and _mean([r["frz_mag"] for r in g2_thm4]) >= 0.98
        ),
        "g2_paired_sign_holm_het_and_thm4": all(p < 0.05 for p in g2_sign_holm.values()),
        "g2_free_capital_ascent_all_worlds": (
            all(r["liv_dF"] > 0.0 for r in g2_main)
            and all(r["liv_dF"] > 0.0 for r in g2_thm4)
        ),
    }

    g2_metrics = {
        "regimes": g2_regimes,
        "fisher_p_raw": g2_fisher_raw,
        "fisher_p_holm": g2_fisher_holm,
        "het_hard_vs_fiedler_L": {
            "wins": het_wins_vs_L,
            "ties": het_ties_vs_L,
            "losses": het_losses_vs_L,
            "mean_diff": float(g2_regimes["het_hard"]["acc_liv_mean"] - g2_regimes["het_hard"]["acc_fiedler_L_mean"]),
        },
        "thm4_subbif": {
            "n": thm4_n,
            "liv_cleaved_count": thm4_liv_cleaved,
            "frz_synced_count": thm4_frz_synced,
            "liv_cross_k_mean": _mean([r["liv_cross_k"] for r in g2_thm4]),
            "liv_intra_k_mean": _mean([r["liv_intra_k"] for r in g2_thm4]),
            "liv_lam2_ratio_mean": _mean([r["liv_lam2_ratio"] for r in g2_thm4]),
            "liv_acc_mean": _mean([r["liv_acc"] for r in g2_thm4]),
            "frz_mag_mean": _mean([r["frz_mag"] for r in g2_thm4]),
        },
        "sign_p_raw": g2_sign_raw,
        "sign_p_holm": g2_sign_holm,
    }

    # ==========================================================================
    # GATE 3: Opposite World II — Non-Abelian SO(D) Phase Transition & Controls (11 checks)
    # ==========================================================================
    g3a_rows = [r for r in by_gate["gate3"] if r["subgate"] == "dim_sweep"]
    g3b_rows = [r for r in by_gate["gate3"] if r["subgate"] == "controls"]

    g3a_by_D: dict[str, dict[str, Any]] = {}
    for D in G3A_D_LIST:
        sub = [r for r in g3a_rows if r["D"] == D]
        g3a_by_D[str(D)] = {
            "n": len(sub),
            "f1_liv_mean": _mean([r["f1_liv"] for r in sub]),
            "auroc_liv_mean": _mean([r["auroc_liv"] for r in sub]),
            "k_heal_mean": _mean([r["k_heal_mean"] for r in sub]),
            "k_seam_mean": _mean([r["k_seam_mean"] for r in sub]),
            "k_clut_mean": _mean([r["k_clut_mean"] for r in sub]),
            "clut_surv_frac_mean": _mean([r["clut_surv_frac"] for r in sub]),
            "g_liv_rel_mean": _mean([r["g_liv_rel"] for r in sub]),
            "g_frz_torn_rel_mean": _mean([r["g_frz_torn_rel"] for r in sub]),
            "uncloak_ratio_min": float(min(r["g_frz_torn_rel"] / max(r["g_liv_rel"], 1e-18) for r in sub)),
            "dF_all_pos": all(r["dF_liv"] > 0.0 for r in sub),
            "max_orth_err": float(max(r["orth_err"] for r in sub)),
        }

    g3b_by_ctrl: dict[str, dict[str, Any]] = {}
    for cname in ("seam_sheet", "intact_sheet", "pure_expander_null", "commuting_so2x4_D8"):
        sub = [r for r in g3b_rows if r["control"] == cname]
        g3b_by_ctrl[cname] = {
            "n": len(sub),
            "f1_liv_mean": _mean([r["f1_liv"] for r in sub]),
            "auroc_liv_mean": _mean([r["auroc_liv"] for r in sub]),
            "k_heal_mean": _mean([r["k_heal_mean"] for r in sub]),
            "k_seam_mean": _mean([r["k_seam_mean"] for r in sub]),
            "k_clut_mean": _mean([r["k_clut_mean"] for r in sub]),
            "clut_surv_frac_mean": _mean([r["clut_surv_frac"] for r in sub]),
            "g_liv_rel_mean": _mean([r["g_liv_rel"] for r in sub]),
            "g_frz_torn_rel_mean": _mean([r["g_frz_torn_rel"] for r in sub]),
            "active_edges_mean": _mean([r["active_edges"] for r in sub]),
            "mean_active_deg_mean": _mean([r["mean_active_deg"] for r in sub]),
            "active_triangles_mean": _mean([r["active_triangles"] for r in sub]),
            "active_triangles_max": int(max(r["active_triangles"] for r in sub)),
            "active_triangles_min": int(min(r["active_triangles"] for r in sub)),
            "dF_all_pos": all(r["dF_liv"] > 0.0 for r in sub),
            "max_orth_err": float(max(r["orth_err"] for r in sub)),
        }

    seam_g = [r["g_liv_rel"] for r in g3b_rows if r["control"] == "seam_sheet"]
    intact_g = [r["g_liv_rel"] for r in g3b_rows if r["control"] == "intact_sheet"]
    comm_g = [r["g_liv_rel"] for r in g3b_rows if r["control"] == "commuting_so2x4_D8"]
    seam_tri = [float(r["active_triangles"]) for r in g3b_rows if r["control"] == "seam_sheet"]
    intact_tri = [float(r["active_triangles"]) for r in g3b_rows if r["control"] == "intact_sheet"]
    null_tri = [float(r["active_triangles"]) for r in g3b_rows if r["control"] == "pure_expander_null"]

    g3b_perm_raw = {
        "intact_g_gt_seam_g": exact_one_sided_sum_perm_p(intact_g, seam_g, greater=True),
        "commuting_g_gt_seam_g": exact_one_sided_sum_perm_p(comm_g, seam_g, greater=True),
        "seam_tri_gt_null_tri": exact_one_sided_sum_perm_p(seam_tri, null_tri, greater=True),
        "intact_tri_gt_null_tri": exact_one_sided_sum_perm_p(intact_tri, null_tri, greater=True),
    }
    g3b_perm_holm = holm_adjust(g3b_perm_raw)

    clut_surv_seq = [g3a_by_D[str(D)]["clut_surv_frac_mean"] for D in G3A_D_LIST]
    g3_checks = {
        "g3a_abelian_D2_clutter_survives_and_cloaks": (
            g3a_by_D["2"]["clut_surv_frac_mean"] >= 0.20
            and g3a_by_D["2"]["g_liv_rel_mean"] >= 5.0
            and g3a_by_D["2"]["f1_liv_mean"] <= 0.72
        ),
        "g3a_clutter_survival_monotone_decreasing_with_D": _check_g3a_clutter_monotone(clut_surv_seq),
        "g3a_nonabelian_D8_evaporates_clutter_and_recovers_sheet": (
            g3a_by_D["8"]["clut_surv_frac_mean"] <= 0.005
            and g3a_by_D["8"]["f1_liv_mean"] >= 0.98
            and g3a_by_D["8"]["auroc_liv_mean"] >= 0.995
            and g3a_by_D["8"]["k_seam_mean"] <= 1e-4
        ),
        "g3a_nonabelian_D8_uncloaks_vs_frozen_wall_torn": (
            g3a_by_D["8"]["g_liv_rel_mean"] <= 1e-4
            and g3a_by_D["8"]["g_frz_torn_rel_mean"] >= 20.0
            and g3a_by_D["8"]["uncloak_ratio_min"] >= 1e5
        ),
        "g3b_seam_sheet_dc24_uncloaks_cleanly": (
            g3b_by_ctrl["seam_sheet"]["f1_liv_mean"] >= 0.97
            and g3b_by_ctrl["seam_sheet"]["auroc_liv_mean"] >= 0.99
            and g3b_by_ctrl["seam_sheet"]["g_liv_rel_mean"] <= 1e-4
            and g3b_by_ctrl["seam_sheet"]["g_frz_torn_rel_mean"] >= 40.0
            and g3b_by_ctrl["seam_sheet"]["active_triangles_min"] >= 600
        ),
        "g3b_intact_sheet_dc24_evaporates_expander_and_conducts": (
            g3b_by_ctrl["intact_sheet"]["clut_surv_frac_mean"] <= 0.005
            and g3b_by_ctrl["intact_sheet"]["f1_liv_mean"] >= 0.95
            and 0.85 <= g3b_by_ctrl["intact_sheet"]["g_liv_rel_mean"] <= 1.05
            and g3b_by_ctrl["intact_sheet"]["active_triangles_min"] >= 700
        ),
        "g3b_pure_expander_null_dc24_loop_free_spanning_forest": (
            g3b_by_ctrl["pure_expander_null"]["mean_active_deg_mean"] < 2.1
            and g3b_by_ctrl["pure_expander_null"]["active_triangles_max"] <= 2
            and g3b_by_ctrl["pure_expander_null"]["k_clut_mean"] <= 0.12
        ),
        "g3b_commuting_so2x4_D8_remains_cloaked": (
            g3b_by_ctrl["commuting_so2x4_D8"]["clut_surv_frac_mean"] >= 0.03
            and g3b_by_ctrl["commuting_so2x4_D8"]["g_liv_rel_mean"] >= 1.0
            and g3b_by_ctrl["commuting_so2x4_D8"]["f1_liv_mean"] <= 0.85
        ),
        "g3b_perm_holm_seam_vs_intact_commuting_and_null_loops": all(p < 0.05 for p in g3b_perm_holm.values()),
        "g3_free_capital_ascent_all_worlds": (
            all(r["dF_liv"] > 0.0 for r in g3a_rows)
            and all(r["dF_liv"] > 0.0 for r in g3b_rows)
        ),
        "g3_cayley_orthogonality_all_worlds": (
            all(r["orth_err"] <= 1e-12 for r in g3a_rows)
            and all(r["orth_err"] <= 1e-12 for r in g3b_rows)
        ),
    }

    g3_metrics = {
        "g3a_by_D": g3a_by_D,
        "g3b_by_control": g3b_by_ctrl,
        "g3b_perm_p_raw": g3b_perm_raw,
        "g3b_perm_p_holm": g3b_perm_holm,
    }

    # ==========================================================================
    # GATE 4: Heavy-Clutter Stress & Living vs. Frozen / Spectral Baselines (9 checks)
    # ==========================================================================
    g4_rows = by_gate["gate4"]
    g4_by_dc: dict[str, dict[str, Any]] = {}
    for dc in G4_D_CLUT_LIST:
        sub = [r for r in g4_rows if r["d_clutter"] == dc]
        g4_by_dc[str(dc)] = {
            "n": len(sub),
            "clutter_ratio": float(dc / 8.0),
            "liv_f1_mean": _mean([r["f1_liv"] for r in sub]),
            "liv_auroc_mean": _mean([r["auroc_liv"] for r in sub]),
            "liv_g_rel_mean": _mean([r["g_liv_rel"] for r in sub]),
            "liv_g_rel_median": _median([r["g_liv_rel"] for r in sub]),
            "frz_torn_g_rel_mean": _mean([r["g_frz_torn_rel"] for r in sub]),
            "frz_best_f1_mean": _mean([r["f1_frz_oracle"] for r in sub]),
            "frz_auroc_mean": _mean([r["auroc_frz"] for r in sub]),
            "spec_polar_best_f1_mean": _mean([r["f1_spec_polar_oracle"] for r in sub]),
            "spec_polar_auroc_mean": _mean([r["auroc_spec_polar"] for r in sub]),
            "spec_proj_D_best_f1_mean": _mean([r["f1_spec_proj_D_oracle"] for r in sub]),
            "spec_proj_D_auroc_mean": _mean([r["auroc_spec_proj_D"] for r in sub]),
            "spec_proj_2D_best_f1_mean": _mean([r["f1_spec_proj_2D_oracle"] for r in sub]),
            "spec_proj_2D_auroc_mean": _mean([r["auroc_spec_proj_2D"] for r in sub]),
            "spec_proj_4D_best_f1_mean": _mean([r["f1_spec_proj_4D_oracle"] for r in sub]),
            "spec_proj_4D_auroc_mean": _mean([r["auroc_spec_proj_4D"] for r in sub]),
            "tri_fixed_f1_mean": _mean([r["f1_tri_fixed"] for r in sub]),
            "tri_oracle_f1_mean": _mean([r["f1_tri_oracle"] for r in sub]),
            "tri_auroc_mean": _mean([r["auroc_tri"] for r in sub]),
            "liv_minus_frz_f1": _mean([r["f1_liv"] - r["f1_frz_oracle"] for r in sub]),
            "liv_minus_spec_polar_f1": _mean([r["f1_liv"] - r["f1_spec_polar_oracle"] for r in sub]),
            "liv_minus_spec_proj_D_f1": _mean([r["f1_liv"] - r["f1_spec_proj_D_oracle"] for r in sub]),
            "dF_all_pos": all(r["dF_liv"] > 0.0 for r in sub),
            "max_orth_err": float(max(r["orth_err"] for r in sub)),
        }

    # Pooled 2x-4x operating band (dc in {16, 24, 32}) paired sign tests vs Frozen SO(8) & Polar Top-D Sync (Holm-4)
    g4_band = [r for r in g4_rows if r["d_clutter"] in (16, 24, 32)]
    w_f1_frz = sum(1 for r in g4_band if r["f1_liv"] > r["f1_frz_oracle"] + 1e-9)
    l_f1_frz = sum(1 for r in g4_band if r["f1_liv"] < r["f1_frz_oracle"] - 1e-9)
    w_f1_spc = sum(1 for r in g4_band if r["f1_liv"] > r["f1_spec_polar_oracle"] + 1e-9)
    l_f1_spc = sum(1 for r in g4_band if r["f1_liv"] < r["f1_spec_polar_oracle"] - 1e-9)
    w_auc_frz = sum(1 for r in g4_band if r["auroc_liv"] > r["auroc_frz"] + 1e-9)
    l_auc_frz = sum(1 for r in g4_band if r["auroc_liv"] < r["auroc_frz"] - 1e-9)
    w_auc_spc = sum(1 for r in g4_band if r["auroc_liv"] > r["auroc_spec_polar"] + 1e-9)
    l_auc_spc = sum(1 for r in g4_band if r["auroc_liv"] < r["auroc_spec_polar"] - 1e-9)

    g4_sign_raw = {
        "band_liv_f1_gt_frz_oracle": exact_one_sided_sign_p(w_f1_frz, w_f1_frz + l_f1_frz),
        "band_liv_f1_gt_spec_polar_oracle": exact_one_sided_sign_p(w_f1_spc, w_f1_spc + l_f1_spc),
        "band_liv_auroc_gt_frz": exact_one_sided_sign_p(w_auc_frz, w_auc_frz + l_auc_frz),
        "band_liv_auroc_gt_spec_polar": exact_one_sided_sign_p(w_auc_spc, w_auc_spc + l_auc_spc),
    }
    g4_sign_holm = holm_adjust(g4_sign_raw)

    g4_checks = {
        "g4_dc16_2x_near_exact_recovery_and_uncloaking": (
            g4_by_dc["16"]["liv_f1_mean"] >= 0.98
            and g4_by_dc["16"]["liv_auroc_mean"] >= 0.995
            and g4_by_dc["16"]["liv_g_rel_mean"] <= 1e-4
        ),
        "g4_dc24_3x_recovery_and_uncloaking": (
            g4_by_dc["24"]["liv_f1_mean"] >= 0.97
            and g4_by_dc["24"]["liv_auroc_mean"] >= 0.99
            and g4_by_dc["24"]["liv_g_rel_mean"] <= 1e-4
        ),
        "g4_dc32_4x_recovery_and_uncloaking": (
            g4_by_dc["32"]["liv_f1_mean"] >= 0.95
            and g4_by_dc["32"]["liv_auroc_mean"] >= 0.985
            and g4_by_dc["32"]["liv_g_rel_median"] <= 1e-3
            and g4_by_dc["32"]["liv_g_rel_mean"] <= 0.25
        ),
        "g4_dc32_4x_beats_frozen_and_polar_spectral_by_wide_margin": (
            g4_by_dc["32"]["liv_minus_frz_f1"] >= 0.08
            and g4_by_dc["32"]["liv_minus_spec_polar_f1"] >= 0.20
        ),
        "g4_band_paired_sign_holm_beats_frozen_and_polar_spectral": all(p < 0.01 for p in g4_sign_holm.values()),
        "g4_dc48_6x_honest_breakdown_wall": (
            g4_by_dc["16"]["liv_f1_mean"] - g4_by_dc["48"]["liv_f1_mean"] >= 0.15
            and g4_by_dc["48"]["liv_g_rel_mean"] >= 1e-1
        ),
        "g4_dc48_6x_living_still_leads_frozen_and_polar_spectral": (
            g4_by_dc["48"]["liv_f1_mean"] > g4_by_dc["48"]["frz_best_f1_mean"] + 0.08
            and g4_by_dc["48"]["liv_f1_mean"] > g4_by_dc["48"]["spec_polar_best_f1_mean"] + 0.10
        ),
        "g4_free_capital_ascent_all_worlds": all(r["dF_liv"] > 0.0 for r in g4_rows),
        "g4_cayley_orthogonality_all_worlds": all(r["orth_err"] <= 1e-12 for r in g4_rows),
    }

    g4_metrics = {
        "by_dc": g4_by_dc,
        "band_2x_4x_paired": {
            "n": len(g4_band),
            "f1_vs_frz_oracle": {"wins": w_f1_frz, "losses": l_f1_frz, "ties": len(g4_band) - w_f1_frz - l_f1_frz},
            "f1_vs_spec_polar_oracle": {"wins": w_f1_spc, "losses": l_f1_spc, "ties": len(g4_band) - w_f1_spc - l_f1_spc},
            "auroc_vs_frz": {"wins": w_auc_frz, "losses": l_auc_frz, "ties": len(g4_band) - w_auc_frz - l_auc_frz},
            "auroc_vs_spec_polar": {"wins": w_auc_spc, "losses": l_auc_spc, "ties": len(g4_band) - w_auc_spc - l_auc_spc},
        },
        "sign_p_raw": g4_sign_raw,
        "sign_p_holm": g4_sign_holm,
    }

    # ==========================================================================
    # Structural Invariants (5 non-duplicated invariants)
    # ==========================================================================
    split_info = verify_split_disjointness()
    lo_exp = (DEV_SEED_LO if mode == "DEV" else CONF_SEED_LO) + seed_offset
    hi_exp = (DEV_SEED_HI if mode == "DEV" else CONF_SEED_HI) + seed_offset
    seeds_in_range = all(lo_exp <= int(r["seed"]) <= hi_exp for r in rows)
    unique_primary_seeds = len({int(r["seed"]) for r in rows}) == len(rows)

    invariants = {
        "all_rows_finite": _all_finite(rows),
        "split_disjoint_and_nonempty": (
            split_info["dev_task_count"] > 0
            and split_info["confirm_task_count"] > 0
            and split_info["dev_unique_seeds"] >= split_info["dev_task_count"]
            and split_info["confirm_unique_seeds"] >= split_info["confirm_task_count"]
        ),
        "all_primary_seeds_unique_and_in_split": seeds_in_range and unique_primary_seeds,
        "lean_receipt_and_proof_sha_match_10_decls": verify_lean_proof_receipt(repo_root),
        "all_so_orthogonality_preserved": all(
            r.get("orth_err", r.get("max_orth_err_qtr", 0.0)) <= 1e-12
            for r in (g1_so8 + g3a_rows + g3b_rows + g4_rows)
        ),
    }

    gates = {
        "gate1_foundations": {
            "checks": g1_checks,
            "metrics": g1_metrics,
            "passed": sum(1 for v in g1_checks.values() if v),
            "total": len(g1_checks),
            "pass": all(g1_checks.values()),
        },
        "gate2_dense_merger_wall_and_het_sbm": {
            "checks": g2_checks,
            "metrics": g2_metrics,
            "passed": sum(1 for v in g2_checks.values() if v),
            "total": len(g2_checks),
            "pass": all(g2_checks.values()),
        },
        "gate3_nonabelian_expander_decloaking": {
            "checks": g3_checks,
            "metrics": g3_metrics,
            "passed": sum(1 for v in g3_checks.values() if v),
            "total": len(g3_checks),
            "pass": all(g3_checks.values()),
        },
        "gate4_heavy_clutter_living_vs_frozen_and_spectral": {
            "checks": g4_checks,
            "metrics": g4_metrics,
            "passed": sum(1 for v in g4_checks.values() if v),
            "total": len(g4_checks),
            "pass": all(g4_checks.values()),
        },
    }

    gates_passed = sum(1 for g in gates.values() if g["pass"])
    checks_passed = sum(g["passed"] for g in gates.values())
    checks_total = sum(g["total"] for g in gates.values())
    inv_passed = sum(1 for v in invariants.values() if v)
    inv_total = len(invariants)
    overall_pass = (gates_passed == len(gates)) and (inv_passed == inv_total)

    return {
        "experiment": "R-J20",
        "name": "opposite_world_expander_decloaking",
        "mode": mode,
        "overall_verdict": "PASS" if overall_pass else "FAIL",
        "gates_passed": gates_passed,
        "gates_total": len(gates),
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "invariants_passed": inv_passed,
        "invariants_total": inv_total,
        "structural_invariants": invariants,
        "split_info": split_info,
        "gates": gates,
    }
