"""Pre-registered gate scoring, Holm-Bonferroni corrections & structural invariants for Experiment R-J19."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import binomtest, fisher_exact

from physics import K_STAR, alpha_from_screening_ratio, lean_separatrix_bounds
from worlds import (
    G2A_DEG_GRID,
    G2A_FROZEN_NE_GRID,
    G2A_L_GRID,
    G2A_SUBCRIT_DEGS,
    G2B_RATIO_GRID,
    G3_N_GRID,
    G4B_L_GRID,
    G4C_L_GRID,
    G4C_U_GRID,
    assert_disjoint_splits,
)

HERE = Path(__file__).resolve().parent
PROOF_DIR = HERE.parent / "living_shortcut_uncloaking_bridge_proof"


def holm_bonferroni(p_vals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_vals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, (m - idx) * float(p))
        running_max = max(running_max, adj)
        out[k] = running_max
    return out


def _collapse_metrics(rows_by_L: Dict[int, List[Dict[str, Any]]]) -> Dict[str, float]:
    u_grid = np.asarray(G4C_U_GRID, dtype=np.float64)
    means_by_L: Dict[int, np.ndarray] = {}
    alphas_by_L: Dict[int, np.ndarray] = {}
    for L in G4C_L_GRID:
        arr = np.asarray([r["drops"] for r in rows_by_L[L]], dtype=np.float64)
        means_by_L[L] = np.mean(arr, axis=0)
        alphas_by_L[L] = np.asarray([alpha_from_screening_ratio(L, float(u)) for u in u_grid], dtype=np.float64)

    # Spread across L at matched u
    stack_u = np.stack([means_by_L[L] for L in G4C_L_GRID], axis=0)  # (3, n_u)
    mean_u = np.mean(stack_u, axis=0, keepdims=True)
    rmse_u = float(np.sqrt(np.mean((stack_u - mean_u) ** 2)))

    # Spread across L at matched raw alpha inside shared overlap interval
    lo_a = max(float(alphas_by_L[L][0]) for L in G4C_L_GRID)
    hi_a = min(float(alphas_by_L[L][-1]) for L in G4C_L_GRID)
    if hi_a <= lo_a:
        raise ValueError(f"Empty raw-alpha overlap interval: [{lo_a}, {hi_a}]")
    grid_log_a = np.linspace(math.log(lo_a), math.log(hi_a), 16)
    interp_rows = []
    for L in G4C_L_GRID:
        la = np.log(alphas_by_L[L])
        interp_rows.append(np.interp(grid_log_a, la, means_by_L[L]))
    stack_a = np.stack(interp_rows, axis=0)
    mean_a = np.mean(stack_a, axis=0, keepdims=True)
    rmse_alpha = float(np.sqrt(np.mean((stack_a - mean_a) ** 2)))

    return {
        "rmse_u": rmse_u,
        "rmse_alpha": rmse_alpha,
        "collapse_gain": rmse_alpha / max(rmse_u, 1e-12),
        "alpha_overlap_lo": lo_a,
        "alpha_overlap_hi": hi_a,
        "drop_L128_u6": float(means_by_L[128][-1]),
        "alpha_L128_u6": float(alphas_by_L[128][-1]),
    }


def _bootstrap_collapse_ci(rows_by_L: Dict[int, List[Dict[str, Any]]], n_boot: int = 1000, seed: int = 799_001) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    gains = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        boot_by_L: Dict[int, List[Dict[str, Any]]] = {}
        for L in G4C_L_GRID:
            lst = rows_by_L[L]
            idxs = rng.integers(0, len(lst), size=len(lst))
            boot_by_L[L] = [lst[int(i)] for i in idxs]
        gains[b] = _collapse_metrics(boot_by_L)["collapse_gain"]
    return {
        "ci95_lo": float(np.quantile(gains, 0.025)),
        "median": float(np.median(gains)),
        "ci95_hi": float(np.quantile(gains, 0.975)),
    }


def evaluate_all_gates(
    spot_checks: Dict[str, Any],
    ode_rows: List[Dict[str, Any]],
    world_rows: List[Dict[str, Any]],
    *,
    smoke: bool,
) -> Dict[str, Any]:
    # -----------------------------------------------------------------------
    # Structural & Algebraic Invariants (Reported separately from empirical checks)
    # -----------------------------------------------------------------------
    split_info = assert_disjoint_splits()
    receipt_p = PROOF_DIR / "receipt.json"
    proof_p = PROOF_DIR / "LivingShortcutUncloakingBridge.lean"
    lean_receipt_ok = False
    lean_decl_count = 0
    if receipt_p.exists() and proof_p.exists():
        rec = json.loads(receipt_p.read_text(encoding="utf-8"))
        lean_decl_count = len(rec.get("dependencies", {}))
        proof_sha = hashlib.sha256(proof_p.read_bytes()).hexdigest()
        lean_receipt_ok = bool(
            rec.get("tier") == "PROVEN (Lean 4)"
            and lean_decl_count == 10
            and rec.get("sha256") == proof_sha
        )

    bounds = lean_separatrix_bounds()
    g3_rows_all = [r for r in world_rows if r["gate"] == "gate3"]
    structural_invariants = {
        "lean_receipt_and_proof_sha_match_10_decls": lean_receipt_ok,
        "split_disjoint_verified": bool(split_info["dev_unique_seeds"] > 0 and split_info["confirm_unique_seeds"] > 0),
        "lean_bracket_well_ordered": bool(0.0 < bounds["d_cross_lower"] < bounds["d_cross_upper"]),
        "lean_subcrit_cos045_gt_four_fifths": bool(bounds["cos_subcrit_045"] > 0.8),
        "gate3_rayleigh_upper_bound_all_worlds": bool(all(r["rayleigh_ok"] for r in g3_rows_all)),
        "all_rows_finite": bool(
            all(
                math.isfinite(float(v))
                for r in world_rows
                for v in r.values()
                if isinstance(v, (int, float))
            )
        ),
    }

    # -----------------------------------------------------------------------
    # GATE 1: Foundation JointCoherenceAscent & Integrator Verification
    # -----------------------------------------------------------------------
    ode_2d = [r for r in ode_rows if r["kind"] == "2d_weyl"]
    ode_sc = [r for r in ode_rows if r["kind"] == "scrambled"]

    g1_checks = {
        "gauss_cf_exactness": bool(spot_checks["gauss_cf_max_err"] <= 1e-14),
        "pcg_vs_direct_lu_2d_weyl": bool(spot_checks["pcg_rel_err"] <= 1e-9),
        "ode_2d_weyl_monotone_ascent": bool(
            all(r["dF_qtr"] > 0.0 and r["mono_violations_qtr"] == 0 for r in ode_2d)
        ),
        "ode_2d_weyl_rk2_balance_and_order": bool(
            all(r["bal_qtr"] <= 1e-3 and (r["rk2_ratio"] <= 0.15 or r["bal_qtr"] <= 1e-5) for r in ode_2d)
        ),
        "ode_scrambled_monotone_ascent": bool(
            all(r["dF_qtr"] > 0.0 and r["mono_violations_qtr"] == 0 for r in ode_sc)
        ),
        "ode_scrambled_rk2_balance_and_order": bool(
            all(r["bal_qtr"] <= 1e-3 and (r["rk2_ratio"] <= 0.15 or r["bal_qtr"] <= 1e-5) for r in ode_sc)
        ),
        "split_euler_vs_rk2_2d_weyl": bool(
            spot_checks["split_2d_K_err"] <= 0.01 and spot_checks["split_2d_G_err"] <= 0.01
        ),
        "split_euler_vs_rk2_scrambled": bool(
            spot_checks["split_sc_K_err"] <= 0.01 and spot_checks["split_sc_l2_err"] <= 0.01
        ),
    }
    g1_metrics = {
        "autonomous_zero_work_ode": True,
        "spot_checks": spot_checks,
        "ode_rows": ode_rows,
    }

    # -----------------------------------------------------------------------
    # GATE 2: Living vs Frozen Weyl-Shortcut Self-Uncloaking Bridge (A=0, K0=K*)
    # -----------------------------------------------------------------------
    g2a_rows = [r for r in world_rows if r["gate"] == "gate2a"]
    g2a_frz_rows = [r for r in world_rows if r["gate"] == "gate2a_frozen_cross"]
    g2b_c_rows = [r for r in world_rows if r["gate"] == "gate2b_causal"]
    g2b_r_rows = [r for r in world_rows if r["gate"] == "gate2b_ratio"]

    g2a_grid: Dict[str, Dict[str, Any]] = {}
    for L in G2A_L_GRID:
        for deg in G2A_DEG_GRID:
            sub = [r for r in g2a_rows if r["L"] == L and abs(r["deg_target"] - deg) < 1e-9]
            key = f"L{L}_d{deg:.3f}"
            uncloaked_n = int(
                sum(
                    r["living_g_rel"] <= 0.01
                    and r["living_wall_k"] <= 0.01
                    and r["living_cross_k"] <= 0.01
                    and r["living_cross_max"] <= 0.05
                    for r in sub
                )
            )
            g2a_grid[key] = {
                "n": len(sub),
                "uncloaked_count": uncloaked_n,
                "uncloaked_frac": float(uncloaked_n / max(len(sub), 1)),
                "cross_edge_frac_mean": float(np.mean([r["cross_edge_frac"] for r in sub])),
                "frozen_g_rel_mean": float(np.mean([r["frozen_g_rel"] for r in sub])),
                "living_g_rel_mean": float(np.mean([r["living_g_rel"] for r in sub])),
                "living_wall_k_mean": float(np.mean([r["living_wall_k"] for r in sub])),
                "living_cross_k_mean": float(np.mean([r["living_cross_k"] for r in sub])),
                "living_cross_max_mean": float(np.mean([r["living_cross_max"] for r in sub])),
                "living_intra_k_mean": float(np.mean([r["living_intra_k"] for r in sub])),
                "living_phase_sep_mean": float(np.mean([r["living_phase_sep"] for r in sub])),
                "living_wins_vs_frozen": int(sum(r["living_g_rel"] < r["frozen_g_rel"] for r in sub)),
                "living_dF_all_pos": bool(all(r["living_dF"] > 0.0 for r in sub)),
            }

    # Exact pooled sign tests across the 3 subcritical degs per L (confirm: n=18 per L; smoke: n=6 per L)
    g2a_p_raw: Dict[str, float] = {}
    g2a_wins_by_L: Dict[int, Tuple[int, int]] = {}
    for L in G2A_L_GRID:
        sub = [r for r in g2a_rows if r["L"] == L and any(abs(r["deg_target"] - d) < 1e-9 for d in G2A_SUBCRIT_DEGS)]
        wins = sum(r["living_g_rel"] < r["frozen_g_rel"] for r in sub)
        n_tot = len(sub)
        g2a_wins_by_L[L] = (wins, n_tot)
        g2a_p_raw[f"L{L}_subcrit_living_lt_frozen"] = float(binomtest(wins, n_tot, 0.5, alternative="greater").pvalue)
    g2a_p_holm = holm_bonferroni(g2a_p_raw)

    # 100% EMPIRICAL O(1) vs O(1/L^2) crossing-degree tolerance ratios across L=32, 64, 128
    def _interp_crossing(xs: List[float], ys: List[float], target: float = 0.5) -> float:
        for i in range(len(xs) - 1):
            if ys[i] < target <= ys[i + 1]:
                frac = (target - ys[i]) / max(ys[i + 1] - ys[i], 1e-12)
                return float(xs[i] + frac * (xs[i + 1] - xs[i]))
        return float("nan")

    emp_tol_by_L: Dict[int, Dict[str, float]] = {}
    for L in G2A_L_GRID:
        # Empirical frozen crossing degree from gate2a_frozen_cross (n_e in {1, 2, 4, 8, 16})
        sub_frz = [r for r in g2a_frz_rows if r["L"] == L]
        frz_means = np.mean(np.asarray([r["g_rels"] for r in sub_frz], dtype=np.float64), axis=0).tolist()
        ne_cross = _interp_crossing([float(n) for n in G2A_FROZEN_NE_GRID], frz_means, 0.5)
        deg_frz_05 = (2.0 * ne_cross / float(L * L)) if math.isfinite(ne_cross) else float("nan")

        # Empirical living crossing degree from gate2a mean living_g_rel curve across G2A_DEG_GRID
        liv_degs = [float(d) for d in G2A_DEG_GRID]
        liv_means = [g2a_grid[f"L{L}_d{d:.3f}"]["living_g_rel_mean"] for d in G2A_DEG_GRID]
        deg_liv_05 = _interp_crossing(liv_degs, liv_means, 0.5)
        tol_ratio = (deg_liv_05 / deg_frz_05) if (math.isfinite(deg_liv_05) and math.isfinite(deg_frz_05) and deg_frz_05 > 0.0) else float("nan")
        emp_tol_by_L[L] = {
            "ne_frozen_05": ne_cross,
            "deg_frozen_05": deg_frz_05,
            "deg_living_05": deg_liv_05,
            "emp_tol_ratio": tol_ratio,
            "frozen_ne_means": frz_means,
        }

    # Gate 2B causal controls
    g2b_causal_summary: Dict[str, Dict[str, float]] = {}
    for mode in ("in_phase", "subcrit_decoy", "supercrit_living"):
        sub = [r for r in g2b_c_rows if r["mode"] == mode]
        g2b_causal_summary[mode] = {
            "n": len(sub),
            "g_rel_mean": float(np.mean([r["g_rel"] for r in sub])),
            "wall_k_mean": float(np.mean([r["wall_k"] for r in sub])),
            "cross_k_mean": float(np.mean([r["cross_k"] for r in sub])),
            "intra_k_mean": float(np.mean([r["intra_k"] for r in sub])),
            "phase_sep_mean": float(np.mean([r["phase_sep"] for r in sub])),
        }

    # Gate 2B ratio sweep
    g2b_ratio_summary: Dict[str, Dict[str, float]] = {}
    ratio_means: List[float] = []
    for ratio in G2B_RATIO_GRID:
        sub = [r for r in g2b_r_rows if abs(r["ratio"] - ratio) < 1e-9]
        m_dc = float(np.mean([r["deg_c"] for r in sub]))
        ratio_means.append(m_dc)
        g2b_ratio_summary[f"ratio_{ratio:.1f}"] = {
            "n": len(sub),
            "deg_c_mean": m_dc,
            "deg_c_min": float(np.min([r["deg_c"] for r in sub])),
            "deg_c_max": float(np.max([r["deg_c"] for r in sub])),
        }

    p_cut_g2 = 0.05 if smoke else 0.001
    tol32 = emp_tol_by_L[32]["emp_tol_ratio"]
    tol64 = emp_tol_by_L[64]["emp_tol_ratio"]
    tol128 = emp_tol_by_L[128]["emp_tol_ratio"]
    g2_checks = {
        "g2a_subcrit_d045_living_uncloaks_all_L": bool(
            # Strict 100%-mean rule at L=64, 128 and at L=32 deg=0.25; finite-size >=80% (>=5/6) rule at L=32 deg=0.45
            g2a_grid["L32_d0.250"]["living_g_rel_mean"] <= 0.01
            and g2a_grid["L32_d0.250"]["living_wall_k_mean"] <= 0.01
            and g2a_grid["L32_d0.250"]["living_cross_k_mean"] <= 0.01
            and g2a_grid["L32_d0.450"]["uncloaked_frac"] >= 0.80
            and all(
                g2a_grid[f"L{L}_d0.450"]["living_g_rel_mean"] <= 0.01
                and g2a_grid[f"L{L}_d0.450"]["living_wall_k_mean"] <= 0.01
                and g2a_grid[f"L{L}_d0.450"]["living_cross_k_mean"] <= 0.01
                and g2a_grid[f"L{L}_d0.450"]["living_cross_max_mean"] <= 0.05
                for L in (64, 128)
            )
        ),
        "g2a_subcrit_d045_selective_intra_preserved_all_L": bool(
            all(g2a_grid[f"L{L}_d0.450"]["living_intra_k_mean"] >= 0.95 for L in G2A_L_GRID)
        ),
        "g2a_L128_frozen_cloaks_already_at_d0004": bool(
            g2a_grid["L128_d0.004"]["frozen_g_rel_mean"] >= 1.5
            and g2a_grid["L128_d0.004"]["living_g_rel_mean"] <= 0.01
        ),
        "g2a_L128_d045_frozen_strongly_cloaked": bool(
            g2a_grid["L128_d0.450"]["frozen_g_rel_mean"] >= 20.0
        ),
        "g2a_subcrit_living_beats_frozen_holm_all_L": bool(
            all(
                g2a_wins_by_L[L][0] >= g2a_wins_by_L[L][1] - (1 if L == 32 else 0)
                and g2a_p_holm[f"L{L}_subcrit_living_lt_frozen"] <= p_cut_g2
                for L in G2A_L_GRID
            )
        ),
        "g2a_empirical_O1_vs_invL2_tolerance_growth": bool(
            math.isfinite(tol32)
            and math.isfinite(tol64)
            and math.isfinite(tol128)
            and tol128 >= 400.0
            and tol128 > tol64 > tol32
            and (tol128 / tol32) >= 8.0
        ),
        "g2a_supercrit_d200_opposite_world_merger_all_L": bool(
            all(
                g2a_grid[f"L{L}_d2.000"]["living_cross_k_mean"] >= 0.85
                and g2a_grid[f"L{L}_d2.000"]["living_wall_k_mean"] >= 0.85
                and g2a_grid[f"L{L}_d2.000"]["living_phase_sep_mean"] <= 0.15
                and g2a_grid[f"L{L}_d2.000"]["living_g_rel_mean"] >= 0.85 * g2a_grid[f"L{L}_d2.000"]["frozen_g_rel_mean"]
                for L in G2A_L_GRID
            )
        ),
        "g2a_living_free_capital_ascent_all_worlds": bool(all(r["living_dF"] > 0.0 for r in g2a_rows)),
        "g2b_in_phase_control_stays_intact": bool(
            g2b_causal_summary["in_phase"]["wall_k_mean"] >= 0.98
            and g2b_causal_summary["in_phase"]["cross_k_mean"] >= 0.98
            and g2b_causal_summary["in_phase"]["g_rel_mean"] >= 10.0
        ),
        "g2b_subcrit_decoy_heals_completely": bool(
            g2b_causal_summary["subcrit_decoy"]["wall_k_mean"] >= 0.95
            and g2b_causal_summary["subcrit_decoy"]["cross_k_mean"] >= 0.98
            and g2b_causal_summary["subcrit_decoy"]["g_rel_mean"] >= 10.0
        ),
        "g2b_supercrit_double_dissociation": bool(
            g2b_causal_summary["supercrit_living"]["wall_k_mean"] <= 0.01
            and g2b_causal_summary["supercrit_living"]["cross_k_mean"] <= 0.01
            and g2b_causal_summary["supercrit_living"]["g_rel_mean"] <= 0.01
        ),
        "g2b_timescale_ratio_strictly_monotone": bool(
            all(ratio_means[i] < ratio_means[i + 1] for i in range(len(ratio_means) - 1))
            and (ratio_means[-1] / max(ratio_means[0], 1e-12)) >= 2.2
        ),
    }
    g2_metrics = {
        "g2a_grid": g2a_grid,
        "g2a_subcrit_wins_by_L": {str(k): {"wins": v[0], "total": v[1]} for k, v in g2a_wins_by_L.items()},
        "g2a_p_raw": g2a_p_raw,
        "g2a_p_holm": g2a_p_holm,
        "empirical_tolerance_by_L": {str(k): v for k, v in emp_tol_by_L.items()},
        "emp_tol_growth_128_over_32": float(tol128 / tol32) if (math.isfinite(tol128) and math.isfinite(tol32) and tol32 > 0.0) else float("nan"),
        "g2b_causal": g2b_causal_summary,
        "g2b_ratio": g2b_ratio_summary,
    }

    # -----------------------------------------------------------------------
    # GATE 3: Label-Free Living Amplification & Self-Verification of a Spectral Cut
    # -----------------------------------------------------------------------
    g3_summary: Dict[str, Dict[str, Any]] = {}
    for N in G3_N_GRID:
        for reg in ("mod_low", "mod_low_rand_init", "mod_low_subcrit", "mod_wall", "er_null"):
            sub = [r for r in g3_rows_all if r["N"] == N and r["regime"] == reg]
            g3_summary[f"N{N}_{reg}"] = {
                "n": len(sub),
                "cleaved_count": int(sum(r["cleaved"] for r in sub)),
                "cleave_rate": float(np.mean([1.0 if r["cleaved"] else 0.0 for r in sub])),
                "cross_k_mean": float(np.mean([r["cross_k"] for r in sub])),
                "intra_k_mean": float(np.mean([r["intra_k"] for r in sub])),
                "lam2_frozen_mean": float(np.mean([r["lam2_frozen"] for r in sub])),
                "lam2_living_mean": float(np.mean([r["lam2_living"] for r in sub])),
                "lam2_ratio_mean": float(np.mean([r["lam2_ratio"] for r in sub])),
                "acc_frozen_mean": float(np.mean([r["acc_frozen"] for r in sub])),
                "acc_living_mean": float(np.mean([r["acc_living"] for r in sub])),
                "dF_all_pos": bool(all(r["dF"] > 0.0 for r in sub)),
            }

    g3_p_raw: Dict[str, float] = {}
    for N in G3_N_GRID:
        m_c = g3_summary[f"N{N}_mod_low"]["cleaved_count"]
        m_n = g3_summary[f"N{N}_mod_low"]["n"]
        e_c = g3_summary[f"N{N}_er_null"]["cleaved_count"]
        e_n = g3_summary[f"N{N}_er_null"]["n"]
        r_c = g3_summary[f"N{N}_mod_low_rand_init"]["cleaved_count"]
        r_n = g3_summary[f"N{N}_mod_low_rand_init"]["n"]
        _, p_er = fisher_exact([[m_c, m_n - m_c], [e_c, e_n - e_c]], alternative="greater")
        _, p_rand = fisher_exact([[m_c, m_n - m_c], [r_c, r_n - r_c]], alternative="greater")
        g3_p_raw[f"N{N}_mod_low_vs_er_null"] = float(p_er)
        g3_p_raw[f"N{N}_mod_low_vs_rand_init"] = float(p_rand)
    g3_p_holm = holm_bonferroni(g3_p_raw)
    p_cut_g3 = 0.05 if smoke else 0.001

    g3_checks = {
        "g3_N256_mod_low_spectral_cut_amplification": bool(
            g3_summary["N256_mod_low"]["cleave_rate"] >= 0.90
            and g3_summary["N256_mod_low"]["cross_k_mean"] <= 0.02
            and g3_summary["N256_mod_low"]["intra_k_mean"] >= 0.98
            and g3_summary["N256_mod_low"]["lam2_ratio_mean"] <= 0.01
            and g3_summary["N256_mod_low"]["acc_frozen_mean"] >= 0.98
            and g3_summary["N256_mod_low"]["acc_living_mean"] >= 0.98
            and abs(g3_summary["N256_mod_low"]["acc_living_mean"] - g3_summary["N256_mod_low"]["acc_frozen_mean"]) <= 0.02
        ),
        "g3_N512_mod_low_spectral_cut_amplification": bool(
            g3_summary["N512_mod_low"]["cleave_rate"] >= 0.90
            and g3_summary["N512_mod_low"]["cross_k_mean"] <= 0.02
            and g3_summary["N512_mod_low"]["intra_k_mean"] >= 0.98
            and g3_summary["N512_mod_low"]["lam2_ratio_mean"] <= 0.01
            and g3_summary["N512_mod_low"]["acc_frozen_mean"] >= 0.98
            and g3_summary["N512_mod_low"]["acc_living_mean"] >= 0.98
            and abs(g3_summary["N512_mod_low"]["acc_living_mean"] - g3_summary["N512_mod_low"]["acc_frozen_mean"]) <= 0.02
        ),
        "g3_rand_init_control_zero_cleavage_both_N": bool(
            g3_summary["N256_mod_low_rand_init"]["cleaved_count"] == 0
            and g3_summary["N512_mod_low_rand_init"]["cleaved_count"] == 0
            and g3_summary["N256_mod_low_rand_init"]["cross_k_mean"] >= 0.95
            and g3_summary["N512_mod_low_rand_init"]["cross_k_mean"] >= 0.95
            and g3_summary["N256_mod_low_rand_init"]["lam2_ratio_mean"] >= 0.95
            and g3_summary["N512_mod_low_rand_init"]["lam2_ratio_mean"] >= 0.95
        ),
        "g3_er_null_zero_false_cleavage_both_N": bool(
            g3_summary["N256_er_null"]["cleaved_count"] == 0
            and g3_summary["N512_er_null"]["cleaved_count"] == 0
            and g3_summary["N256_er_null"]["cross_k_mean"] >= 0.95
            and g3_summary["N512_er_null"]["cross_k_mean"] >= 0.95
            and g3_summary["N256_er_null"]["lam2_ratio_mean"] >= 0.95
            and g3_summary["N512_er_null"]["lam2_ratio_mean"] >= 0.95
        ),
        "g3_subcrit_modular_heals_zero_cleavage_both_N": bool(
            g3_summary["N256_mod_low_subcrit"]["cleaved_count"] == 0
            and g3_summary["N512_mod_low_subcrit"]["cleaved_count"] == 0
            and g3_summary["N256_mod_low_subcrit"]["cross_k_mean"] >= 0.95
            and g3_summary["N512_mod_low_subcrit"]["cross_k_mean"] >= 0.95
        ),
        "g3_mod_wall_honest_opposite_world_merger_both_N": bool(
            g3_summary["N256_mod_wall"]["cleave_rate"] <= 0.10
            and g3_summary["N512_mod_wall"]["cleave_rate"] <= 0.10
            and g3_summary["N256_mod_wall"]["cross_k_mean"] >= 0.90
            and g3_summary["N512_mod_wall"]["cross_k_mean"] >= 0.90
            and g3_summary["N256_mod_wall"]["lam2_ratio_mean"] >= 0.90
            and g3_summary["N512_mod_wall"]["lam2_ratio_mean"] >= 0.90
        ),
        "g3_fisher_holm_modular_vs_controls_both_N": bool(
            all(p <= p_cut_g3 for p in g3_p_holm.values())
        ),
        "g3_free_capital_ascent_all_worlds": bool(all(r["dF"] > 0.0 for r in g3_rows_all)),
    }
    g3_metrics = {
        "regimes": g3_summary,
        "p_raw": g3_p_raw,
        "p_holm": g3_p_holm,
    }

    # -----------------------------------------------------------------------
    # GATE 4: Complete Local-Sheet Closure (R-J18 P2-2, P2-5, P2-7)
    # -----------------------------------------------------------------------
    g4a_rows = [r for r in world_rows if r["gate"] == "gate4a"]
    g4b_rows = [r for r in world_rows if r["gate"] == "gate4b"]
    g4c_rows = [r for r in world_rows if r["gate"] == "gate4c"]

    # 4A: Complete tearing of ell=16, 32, 64 slits on 128x128 under unified R-J19 rates (1.0/0.5, T=80) vs R-J18 baseline (0.5/4.0, T=65)
    g4a_summary: Dict[str, Dict[str, float]] = {}
    for lbl in ("ell16_unified", "ell32_unified", "ell64_rj18_short", "ell64_unified"):
        sub = [r for r in g4a_rows if r["label"] == lbl]
        g4a_summary[lbl] = {
            "n": len(sub),
            "k_slit_mean": float(np.mean([r["k_slit_mean"] for r in sub])),
            "k_slit_max": float(np.max([r["k_slit_max"] for r in sub])),
            "gain_living_mean": float(np.mean([r["gain_living"] for r in sub])),
            "gain_ideal": float(sub[0]["gain_ideal"]),
            "gain_per_ell_living_mean": float(np.mean([r["gain_per_ell_living"] for r in sub])),
            "gain_per_ell_ideal": float(sub[0]["gain_per_ell_ideal"]),
            "rel_gap_to_ideal_max": float(np.max([r["rel_gap_to_ideal"] for r in sub])),
        }
    ell64_short_by_seed = {r["seed"]: r for r in g4a_rows if r["label"] == "ell64_rj18_short"}
    ell64_unif_by_seed = {r["seed"]: r for r in g4a_rows if r["label"] == "ell64_unified"}
    ell64_paired_improved = all(
        ell64_unif_by_seed[sd]["rel_gap_to_ideal"] < ell64_short_by_seed[sd]["rel_gap_to_ideal"]
        and ell64_unif_by_seed[sd]["k_slit_mean"] < ell64_short_by_seed[sd]["k_slit_mean"]
        for sd in ell64_unif_by_seed
    )

    # 4B: Three-regime noise-model phase map
    g4b_summary: Dict[str, Dict[str, float]] = {}
    for L in G4B_L_GRID:
        sub = [r for r in g4b_rows if r["L"] == L]
        for crack in ("full", "slit"):
            k = f"L{L}_{crack}"
            g4b_summary[k] = {
                "n": len(sub),
                "coarse_snr_schur": float(np.mean([r[crack]["coarse_snr_schur"] for r in sub])),
                "coarse_snr_rigid": float(np.mean([r[crack]["coarse_snr_rigid"] for r in sub])),
                "coarse_auroc_schur": float(np.mean([r[crack]["coarse_auroc_schur"] for r in sub])),
                "coarse_auroc_rigid": float(np.mean([r[crack]["coarse_auroc_rigid"] for r in sub])),
                "add_snr_schur": float(np.mean([r[crack]["add_snr_schur"] for r in sub])),
                "add_snr_rigid": float(np.mean([r[crack]["add_snr_rigid"] for r in sub])),
                "add_auroc_schur": float(np.mean([r[crack]["add_auroc_schur"] for r in sub])),
                "add_auroc_rigid": float(np.mean([r[crack]["add_auroc_rigid"] for r in sub])),
                "mult_snr_schur": float(np.mean([r[crack]["mult_snr_schur"] for r in sub])),
                "mult_snr_rigid": float(np.mean([r[crack]["mult_snr_rigid"] for r in sub])),
                "mult_auroc_schur": float(np.mean([r[crack]["mult_auroc_schur"] for r in sub])),
                "mult_auroc_rigid": float(np.mean([r[crack]["mult_auroc_rigid"] for r in sub])),
            }
            g4b_summary[k]["coarse_snr_ratio"] = g4b_summary[k]["coarse_snr_schur"] / max(g4b_summary[k]["coarse_snr_rigid"], 1e-12)
            g4b_summary[k]["add_snr_ratio"] = g4b_summary[k]["add_snr_schur"] / max(g4b_summary[k]["add_snr_rigid"], 1e-12)
            g4b_summary[k]["mult_snr_ratio"] = g4b_summary[k]["mult_snr_schur"] / max(g4b_summary[k]["mult_snr_rigid"], 1e-12)

    # 4C: High-sample 2D frozen Weyl screening collapse
    g4c_by_L = {L: [r for r in g4c_rows if r["L"] == L] for L in G4C_L_GRID}
    g4c_collapse = _collapse_metrics(g4c_by_L)
    g4c_boot = _bootstrap_collapse_ci(g4c_by_L, n_boot=400 if smoke else 1000, seed=799_001)

    g4_checks = {
        "g4a_ell64_unified_complete_tearing_and_ideal_match": bool(
            g4a_summary["ell64_unified"]["k_slit_mean"] <= 0.001
            and g4a_summary["ell64_unified"]["rel_gap_to_ideal_max"] <= 0.01
        ),
        "g4a_ell64_unified_beats_rj18_T65_every_world": bool(ell64_paired_improved),
        "g4a_all_slits_match_discrete_ideal_within_1pct": bool(
            all(g4a_summary[lbl]["rel_gap_to_ideal_max"] <= 0.01 for lbl in ("ell16_unified", "ell32_unified", "ell64_unified"))
        ),
        "g4b_coarse_readout_L128_schur_wins_rigid_collapses": bool(
            g4b_summary["L128_full"]["coarse_auroc_schur"] >= 0.99
            and g4b_summary["L128_full"]["coarse_auroc_rigid"] <= 0.65
            and g4b_summary["L128_full"]["coarse_snr_ratio"] >= 100.0
        ),
        "g4b_additive_per_bond_full_seam_measured_advantage_L32_to_L128": bool(
            g4b_summary["L128_full"]["add_snr_rigid"] >= 2.0
            and g4b_summary["L128_full"]["add_snr_ratio"] >= 2.0
            and g4b_summary["L128_full"]["add_snr_ratio"] > g4b_summary["L32_full"]["add_snr_ratio"]
        ),
        "g4b_additive_per_bond_slit16_L128_schur_dominates": bool(
            g4b_summary["L128_slit"]["add_snr_schur"] >= 1.5
            and g4b_summary["L128_slit"]["add_auroc_schur"] >= 0.85
            and (g4b_summary["L128_slit"]["add_auroc_schur"] - g4b_summary["L128_slit"]["add_auroc_rigid"]) >= 0.18
            and (g4b_summary["L128_slit"]["add_snr_schur"] - g4b_summary["L128_slit"]["add_snr_rigid"]) >= 1.0
        ),
        "g4b_multiplicative_per_bond_full_seam_linear_schur_growth": bool(
            g4b_summary["L128_full"]["mult_snr_rigid"] >= 2.0
            and g4b_summary["L128_full"]["mult_snr_ratio"] >= 60.0
            and g4b_summary["L128_full"]["mult_snr_ratio"] >= 2.0 * g4b_summary["L32_full"]["mult_snr_ratio"]
        ),
        "g4c_high_sample_weyl_collapse_gain_and_rmse": bool(
            g4c_collapse["collapse_gain"] >= 6.0
            and g4c_collapse["rmse_u"] <= 0.03
            and g4c_boot["ci95_lo"] >= 4.0
        ),
        "g4c_L128_u6_tiny_alpha_cloaking": bool(
            g4c_collapse["alpha_L128_u6"] <= 0.0012
            and g4c_collapse["drop_L128_u6"] <= 0.05
        ),
    }
    g4_metrics = {
        "g4a": g4a_summary,
        "g4b": g4b_summary,
        "g4c_collapse": g4c_collapse,
        "g4c_bootstrap": g4c_boot,
    }

    gates_raw = {
        "gate1_foundations": (g1_checks, g1_metrics),
        "gate2_living_shortcut_bridge": (g2_checks, g2_metrics),
        "gate3_zero_oracle_scrambled_world": (g3_checks, g3_metrics),
        "gate4_local_sheet_closure": (g4_checks, g4_metrics),
    }

    gates_out: Dict[str, Any] = {}
    gates_passed = 0
    checks_passed = 0
    checks_total = 0
    for gname, (chk, met) in gates_raw.items():
        p_cnt = sum(1 for v in chk.values() if v)
        t_cnt = len(chk)
        g_pass = p_cnt == t_cnt
        if g_pass:
            gates_passed += 1
        checks_passed += p_cnt
        checks_total += t_cnt
        gates_out[gname] = {
            "pass": g_pass,
            "passed": p_cnt,
            "total": t_cnt,
            "checks": chk,
            "metrics": met,
        }

    inv_passed = sum(1 for v in structural_invariants.values() if v)
    inv_total = len(structural_invariants)
    overall_pass = (gates_passed == 4) and (inv_passed == inv_total)

    return {
        "experiment": "R-J19",
        "name": "living_shortcut_uncloaking_bridge",
        "mode": "DEV_SMOKE" if smoke else "SEALED_CONFIRMATORY",
        "overall_verdict": "PASS" if overall_pass else "FAIL",
        "gates_passed": gates_passed,
        "gates_total": 4,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "invariants_passed": inv_passed,
        "invariants_total": inv_total,
        "structural_invariants": structural_invariants,
        "split_info": split_info,
        "gates": gates_out,
    }
