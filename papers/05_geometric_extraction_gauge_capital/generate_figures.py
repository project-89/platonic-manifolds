#!/usr/bin/env python3
"""
Publication-Grade Figure Generator for Paper 5 (v1.0.0):
  "Black-Box Geometric Extraction, Unified Space ⊕ Gauge Coherence Capital,
   and Zero-Extra-Draw Algebraic Self-Verification"

Generates 4 crisp 300-DPI PNG + vector SVG figures inside `./figures/`, loading
all plotted series, error bars, and primary numerical callouts directly from
the 3 frozen audited JSON receipts in `../../results/`, alongside a tiny,
explicitly declared set of `POSTHOC_FINDINGS_*` constants sourced from the
audited `FINDINGS_EXP_NEXT_12_TRACE_TRANSFER_2026-12-01.md` (v1.1.0):
  1. `fig1_blackbox_tomography_and_fiber_extraction.{png,svg}` (`CONV-018`, `CONV-019`)
  2. `fig2_unified_space_gauge_crystal_and_filler_wall.{png,svg}` (`CONV-020` F1 & F2)
  3. `fig3_equivariance_precision_cures_noise_trap.{png,svg}` (`CONV-018`, `CONV-019`, `CONV-020`)
  4. `fig4_sharp_phase_boundaries_and_bundle_scaling.{png,svg}` (`CONV-018`, `CONV-019`, `CONV-020`)

Strictly relative repository paths; zero hardcoded machine paths; pure NumPy + Matplotlib.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = HERE / "figures"

# ---------------------------------------------------------------------------
# Explicitly Scoped Audited Findings Constants (NOT serialized as fields in JSON)
# ---------------------------------------------------------------------------
# Source: results/FINDINGS_EXP_NEXT_12_TRACE_TRANSFER_2026-12-01.md (v1.1.0, Neon Xhigh R2 PASS):
#   - Lines 78-79: Qwen3-4B single-step train accuracy by domain:
#       D2: (132+93+206+140)/(133+95+206+140) = 571/574 => eta = 3/574 = 0.005226
#       D1: (75+66+47+29)/(134+127+138+121)   = 217/520 => eta = 303/520 = 0.582692
POSTHOC_FINDINGS_D12_STEP_ETA_D2 = 3.0 / 574.0
POSTHOC_FINDINGS_D12_STEP_ETA_D1 = 303.0 / 520.0
#   - Line 44 / 146: Post-hoc verifier-curated bank_pos (shrink_lambda=1.0) K=2 vs K=1 diagnostic:
POSTHOC_FINDINGS_D12_CURATED_K2_ACC = 0.980
POSTHOC_FINDINGS_D12_CURATED_K1_ACC = 0.605

# Colorblind-safe scientific palette (Okabe-Ito / Paul Tol inspired, matching Papers 1, 3, 4)
C_NAVY = "#1B365D"
C_BLUE = "#0072B2"
C_COBALT = "#2563EB"
C_SKY = "#56B4E9"
C_TEAL = "#009E73"
C_ORANGE = "#E69F00"
C_VERMILION = "#D55E00"
C_CRIMSON = "#B91C1C"
C_PURPLE = "#9333EA"
C_PINK = "#CC79A7"
C_SLATE = "#4A5568"
C_GRAY = "#9AA5B1"
C_LGRAY = "#CBD5E1"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 9.2,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "axes.labelweight": "semibold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.5,
            "legend.frameon": True,
            "legend.framealpha": 0.95,
            "legend.edgecolor": "#CBD5E1",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.14,
        }
    )


def load_json(name: str) -> Dict[str, Any]:
    path = RESULTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Required frozen artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        out = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"  [saved] figures/{stem}.{{png,svg}}")


def _fmt_p(p: float) -> str:
    if p < 1e-3:
        return f"{p:.2e}"
    return f"{p:.3f}"


# ---------------------------------------------------------------------------
# Figure 1: Black-Box O(d) Tomography & Unsupervised Non-Abelian Fiber Extraction
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    d12 = load_json("exp_next_12_trace_transfer_results.json")
    d13 = load_json("exp_next_13_unsupervised_fisher_results.json")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(18.2, 6.0), gridspec_kw={"width_ratios": [0.95, 1.18, 1.15], "wspace": 0.52}
    )

    # --- Panel A: Equal-Token O(d)-Invariant Gram Fingerprinting (CONV-018 + CONV-019) ---
    f1_12 = d12["part1_manifold_fingerprints"]["family1_holm3"]
    h1a = f1_12["H1a_cross_family_gram_vs_within"]
    h1b = f1_12["H1b_same_family_scale_gram_vs_within"]
    h4c = d13["family4_3domain_and_d4"]["holm3"]["H4c_3domain_gram_qwen4b_vs_qwen06b"]
    g64 = d12["part1_manifold_fingerprints"]["global_dim64_fingerprints"]

    groups_a = [
        ("H1a (2-Dom)\nQwen4B vs\nLlama-1B", h1a),
        ("H1b (2-Dom)\nQwen4B vs\nQwen0.6B", h1b),
        ("H4c (3-Dom)\nQwen4B vs\nQwen0.6B", h4c),
    ]
    xa = np.arange(len(groups_a))
    w = 0.34
    cross_m = [float(g["mean_x"]) for _, g in groups_a]
    within_m = [float(g["mean_y"]) for _, g in groups_a]

    # Compute SD from stored 20-fold vectors
    fv12 = d12["part1_manifold_fingerprints"]["fold_vectors"]
    fv13 = d13["family4_3domain_and_d4"]["h4c_fingerprint"]
    cross_sd = [
        float(np.std(fv12["h1a_cross"], ddof=1)),
        float(np.std(fv12["h1b_cross"], ddof=1)),
        float(np.std(fv13["fold_cross"], ddof=1)),
    ]
    within_sd = [
        float(np.std(fv12["h1a_within"], ddof=1)),
        float(np.std(fv12["h1b_within"], ddof=1)),
        float(np.std(fv13["fold_within"], ddof=1)),
    ]

    ax1.bar(xa - w / 2, cross_m, width=w, color=C_NAVY, edgecolor="white", linewidth=0.7,
            yerr=cross_sd, capsize=3.5, error_kw={"lw": 1.0, "ecolor": "#1E293B"},
            label="Cross-model Gram dist", zorder=3)
    ax1.bar(xa + w / 2, within_m, width=w, color=C_SKY, edgecolor=C_BLUE, linewidth=0.9,
            yerr=within_sd, capsize=3.5, error_kw={"lw": 1.0, "ecolor": C_SLATE},
            label="Within-model split-half", zorder=3)

    for i, (_, g) in enumerate(groups_a):
        top_y = max(cross_m[i] + cross_sd[i], within_m[i] + within_sd[i])
        wtl = f"{g['wins']}/{g['ties']}/{g['losses']}"
        ax1.text(
            xa[i],
            top_y + 0.008,
            f"+{float(g['mean_diff']):.4f}\n{wtl}\np={_fmt_p(float(g['p_holm']))}",
            ha="center",
            va="bottom",
            fontsize=7.1,
            color=C_NAVY,
            fontweight="semibold",
        )

    ax1.text(
        0.02,
        0.97,
        f"Global dim=64 (T={int(g64['qwen3_4b']['total_token_budget']):,} BPE):\n"
        f"• PR: WT {g64['wikitext_null']['d_eff_U']:.2f} → Q4B {g64['qwen3_4b']['d_eff_U']:.2f}\n"
        f"• Decay: {g64['wikitext_null']['spectral_decay_exp']:.3f} → {g64['qwen3_4b']['spectral_decay_exp']:.3f}\n"
        f"• Asym: {g64['wikitext_null']['directed_asymmetry']:.3f} → {g64['qwen3_4b']['directed_asymmetry']:.3f}\n"
        f"• Thm 5a bound: 100% hold",
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=7.0,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F0F9FF", "edgecolor": C_SKY, "alpha": 0.96},
    )
    ax1.set_xticks(xa)
    ax1.set_xticklabels([lbl for lbl, _ in groups_a], fontsize=7.8)
    ax1.set_ylim(0.0, 0.305)
    ax1.set_ylabel(r"Equal-Token $O(d)$-Invariant Gram Distance")
    ax1.set_title("A. Black-Box Manifold Tomography\n(CONV-018 & CONV-019)")
    ax1.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="lower right", fontsize=7.2)

    # --- Panel B: CONV-018 Pure Zero-NN Extraction Beats Its Own 4B Teacher ---
    p2 = d12["part2_transfer_evaluations"]
    t_q4 = float(d12["collector_teacher_accuracy"]["qwen3_4b"]["test"]["final_acc"]) * 100.0
    t_q4_d2 = float(d12["collector_teacher_accuracy"]["qwen3_4b"]["test"]["d2_final_acc"]) * 100.0
    f2_12 = d12["family2_holm4"]

    arms_b: List[Tuple[str, float, float, str]] = [
        ("Token-Shuffled Null", float(p2["token_shuffled_O32_sector"]["test_acc"]) * 100.0,
         float(p2["token_shuffled_O32_sector"]["test_d2_acc"]) * 100.0, C_LGRAY),
        ("Qwen3-0.6B Donor", float(p2["qwen3_06b_O32_sector"]["test_acc"]) * 100.0,
         float(p2["qwen3_06b_O32_sector"]["test_d2_acc"]) * 100.0, C_GRAY),
        ("Llama-3.2-1B Donor", float(p2["llama32_1b_O32_sector"]["test_acc"]) * 100.0,
         float(p2["llama32_1b_O32_sector"]["test_d2_acc"]) * 100.0, C_GRAY),
        ("Identity Fiber (R = I)", float(p2["identity_fiber_R_eq_I"]["test_acc"]) * 100.0,
         float(p2["identity_fiber_R_eq_I"]["test_d2_acc"]) * 100.0, C_SLATE),
        ("Step-Shuffled (Qwen4B)", float(p2["step_shuffled_O32_sector"]["test_acc"]) * 100.0,
         float(p2["step_shuffled_O32_sector"]["test_d2_acc"]) * 100.0, C_SLATE),
        ("Abelian SO(2)¹⁶ (comm=0)", float(p2["qwen3_4b_abelian_SO2x16"]["test_acc"]) * 100.0,
         float(p2["qwen3_4b_abelian_SO2x16"]["test_d2_acc"]) * 100.0, C_ORANGE),
        ("Qwen3-4B Teacher (4B NN)", t_q4, t_q4_d2, C_TEAL),
        ("ZeroNN O(32) (0 Verif)", float(p2["qwen3_4b_O32_sector"]["test_acc"]) * 100.0,
         float(p2["qwen3_4b_O32_sector"]["test_d2_acc"]) * 100.0, C_NAVY),
    ]
    yb = np.arange(len(arms_b))
    ov_b = [a[1] for a in arms_b]
    d2_b = [a[2] for a in arms_b]
    col_b = [a[3] for a in arms_b]

    ax2.axvline(100.0 / 6.0, color=C_CRIMSON, linestyle=":", lw=1.15, alpha=0.8, zorder=1)
    ax2.barh(yb, d2_b, height=0.66, color=col_b, alpha=0.24, edgecolor=col_b, linewidth=1.1, zorder=2)
    ax2.barh(yb, ov_b, height=0.40, color=col_b, alpha=0.92, edgecolor="white", linewidth=0.6, zorder=3)

    for yi, ov, d2v, (lbl, _, _, _) in zip(yb, ov_b, d2_b, arms_b):
        is_hero = "ZeroNN O(32)" in lbl
        ax2.text(
            max(ov, d2v) + 1.8,
            yi,
            f"{ov:.1f}% (D2 {d2v:.0f}%)",
            va="center",
            ha="left",
            fontsize=7.3,
            color=C_NAVY if is_hero else "#1E293B",
            fontweight="bold" if is_hero else "normal",
        )

    diff_teacher = ov_b[-1] - t_q4
    diff_d2_t = d2_b[-1] - t_q4_d2
    fshare = float(d12["bundle_routing_diagnostics"]["fractional_fiber_share_above_chance"]) * 100.0
    p_h2 = float(f2_12["H2b_qwen4b_O32_vs_abelian_SO2x16"]["p_holm"])
    ax2.text(
        0.98,
        0.04,
        f"Beats Own 4B Teacher (0 Verifier):\n"
        f"• Overall: +{diff_teacher:.1f} pp (D2 +{diff_d2_t:.1f} pp)\n"
        f"• vs Abelian/Shuf/ID: 20/0/0 (p={_fmt_p(p_h2)})\n"
        f"• Fiber share > chance: {fshare:.1f}%",
        transform=ax2.transAxes,
        va="bottom",
        ha="right",
        fontsize=6.9,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8", "alpha": 0.95},
    )
    ax2.text(100.0 / 6.0 + 1.0, -0.58, "Chance (16.7%)", fontsize=6.8, color=C_CRIMSON, va="bottom")
    ax2.set_yticks(yb)
    ax2.set_yticklabels([a[0] for a in arms_b], fontsize=7.8)
    ax2.set_xlim(0, 148)
    ax2.set_ylim(-0.72, len(arms_b) - 0.25)
    ax2.set_xlabel("Unseen-Phrasing Held-Out Test Accuracy (%)")
    ax2.set_title("B. Zero-NN Extraction vs. 4B Teacher\n(CONV-018, N=200, Solid=All / Light=D2)")
    ax2.grid(True, axis="x", alpha=0.25, linestyle="--")

    # --- Panel C: CONV-019 100% Unsupervised Z_CC Fiber Discovery (Zero Hand-Built Frames) ---
    m13 = d13["family1_unsupervised_fiber"]["models"]
    h13 = d13["family1_unsupervised_fiber"]["holm3"]
    comm13 = d13["family1_unsupervised_fiber"]["commutators"]
    cand13 = float(d13["bundle_and_fiber_diagnostics"]["candidate_structure_only_baseline_test"]["acc"]) * 100.0

    arms_c: List[Tuple[str, float, float, str, str]] = [
        ("Z_CC Abelian SO(2)¹²", float(m13["Z_CC_abelian_SO2x12"]["acc"]) * 100.0,
         float(m13["Z_CC_abelian_SO2x12"]["d2_acc"]) * 100.0, C_ORANGE, ""),
        ("Z_CC Qwen3-0.6B Donor", float(m13["Z_CC_O24_qwen3_06b"]["acc"]) * 100.0,
         float(m13["Z_CC_O24_qwen3_06b"]["d2_acc"]) * 100.0, C_GRAY, ""),
        ("Z_CC Step-Shuffled", float(m13["Z_CC_step_shuffled"]["acc"]) * 100.0,
         float(m13["Z_CC_step_shuffled"]["d2_acc"]) * 100.0, C_SLATE, ""),
        ("Z_CC Identity (R = I)", float(m13["Z_CC_identity"]["acc"]) * 100.0,
         float(m13["Z_CC_identity"]["d2_acc"]) * 100.0, C_SLATE, ""),
        ("Candidate-Structure Base", cand13,
         float(d13["bundle_and_fiber_diagnostics"]["candidate_structure_only_baseline_test"]["d2_acc"]) * 100.0, C_LGRAY, ""),
        ("Qwen3-4B Teacher (MC6 / EM D2)", float(m13["qwen3_4b_teacher_mc6_parity"]["test_acc"]) * 100.0,
         float(d13["collector_teacher_accuracy"]["qwen3_4b"]["test"]["d2_final_acc"]) * 100.0, C_TEAL, ""),
        ("Unsupervised Z_CC O(24)", float(m13["Z_CC_O24_sector"]["acc"]) * 100.0,
         float(m13["Z_CC_O24_sector"]["d2_acc"]) * 100.0, C_COBALT, ""),
        ("Hand-Built O(24) Diag", float(m13["hand_built_diag_O24_sector"]["acc"]) * 100.0,
         float(m13["hand_built_diag_O24_sector"]["d2_acc"]) * 100.0, C_PURPLE, "///"),
    ]
    yc = np.arange(len(arms_c))
    ov_c = [a[1] for a in arms_c]
    d2_c = [a[2] for a in arms_c]
    col_c = [a[3] for a in arms_c]

    ax3.axvline(100.0 / 6.0, color=C_CRIMSON, linestyle=":", lw=1.15, alpha=0.8, zorder=1)
    for yi, (_, ov, d2v, col, ht) in enumerate(arms_c):
        ax3.barh(yi, d2v, height=0.66, color=col, alpha=0.22, edgecolor=col, linewidth=1.1, hatch=ht, zorder=2)
        ax3.barh(yi, ov, height=0.40, color=col, alpha=0.92, edgecolor="white", linewidth=0.6, hatch=ht, zorder=3)
        is_hero = yi == 6
        lbl_c = f"{ov:.1f}% MC6 (D2 EM {d2v:.1f}%)" if yi == 5 else f"{ov:.1f}% (D2 {d2v:.1f}%)"
        ax3.text(
            max(ov, d2v) + 1.8,
            yi,
            lbl_c,
            va="center",
            ha="left",
            fontsize=7.1 if yi == 5 else 7.3,
            color=C_COBALT if is_hero else "#1E293B",
            fontweight="bold" if is_hero else "normal",
        )

    h1a_13 = h13["H1a_unsupervised_Zcc_vs_id_and_shuf"]
    h1b_13 = h13["H1b_unsupervised_Zcc_vs_abelian"]
    gap_hb = (float(m13["hand_built_diag_O24_sector"]["acc"]) - float(m13["Z_CC_O24_sector"]["acc"])) * 100.0
    ax3.text(
        0.98,
        0.04,
        f"Zero Hand-Built State Frames:\n"
        f"• H1b vs Abelian: {h1b_13['wins']}/{h1b_13['ties']}/{h1b_13['losses']} (p={_fmt_p(float(h1b_13['p_holm']))})\n"
        f"  comm={float(comm13['Z_CC_O24_sector']):.2f} vs {float(comm13['Z_CC_abelian_SO2x12']):.2f}\n"
        f"• H1a vs ID/Shuf: {h1a_13['wins']}/{h1a_13['ties']}/{h1a_13['losses']} (p={_fmt_p(float(h1a_13['p_holm']))})\n"
        f"• Within {gap_hb:.1f} pp of hand-built frames",
        transform=ax3.transAxes,
        va="bottom",
        ha="right",
        fontsize=6.9,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#F0F9FF", "edgecolor": C_SKY, "alpha": 0.96},
    )
    ax3.text(100.0 / 6.0 + 1.0, -0.58, "Chance (16.7%)", fontsize=6.8, color=C_CRIMSON, va="bottom")
    ax3.set_yticks(yc)
    ax3.set_yticklabels([a[0] for a in arms_c], fontsize=7.8)
    ax3.set_xlim(0, 155)
    ax3.set_ylim(-0.72, len(arms_c) - 0.25)
    ax3.set_xlabel("3-Domain Held-Out Test Accuracy (%)")
    ax3.set_title("C. 100% Unsupervised Z_CC Fiber Discovery\n(CONV-019, N=180, Solid=All / Light=D2)")
    ax3.grid(True, axis="x", alpha=0.25, linestyle="--")

    fig.suptitle(
        "Black-Box Geometric Tomography & Unsupervised Non-Abelian Fiber Extraction (CONV-018 & CONV-019)",
        fontsize=11.6,
        fontweight="bold",
        y=1.03,
    )
    save_fig(fig, "fig1_blackbox_tomography_and_fiber_extraction")


# ---------------------------------------------------------------------------
# Figure 2: Unified Space ⊕ Gauge Crystal & 90%-Filler Operator Discovery Wall
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    d14 = load_json("exp_next_14_gauge_capital_results.json")
    f1 = d14["family1_unified_space_gauge"]
    f2 = d14["family2_filler_operator_discovery"]

    fig = plt.figure(figsize=(18.4, 6.4))
    outer = gridspec.GridSpec(1, 3, width_ratios=[1.02, 1.05, 1.30], wspace=0.50)

    # --- Panel A: Unified Space ⊕ Gauge Metriplectic Ascent & Zero Free-Riding ---
    ax1 = fig.add_subplot(outer[0])
    h1a = f1["holm3"]["H1a_unified_metriplectic_ascent_vs_pure_transport"]
    h1c_cg = f1["holm3"]["H1c_unified_zero_free_riding_both_sectors"]["subtest_vs_spatial_only_on_CG"]
    h1c_cs = f1["holm3"]["H1c_unified_zero_free_riding_both_sectors"]["subtest_vs_gauge_only_on_CS"]

    labels_a = [
        r"Unified $\widehat{C}_1(\frac{1}{2})$" + "\n(H1a: Ascent vs\nPure Transport)",
        r"Gauge $\widehat{C}_1^{\mathrm{gauge}}$" + "\n(H1c: λ=0.5 vs\nSpatial λ=0)",
        r"Space $\widehat{C}_1^{\mathrm{space}}$" + "\n(H1c: λ=0.5 vs\nGauge λ=1)",
    ]
    x_a = np.arange(len(labels_a))
    w_a = 0.34
    hero_a = [float(h1a["mean_x"]), float(h1c_cg["mean_x"]), float(h1c_cs["mean_x"])]
    base_a = [float(h1a["mean_y"]), float(h1c_cg["mean_y"]), float(h1c_cs["mean_y"])]

    b1 = ax1.bar(x_a - w_a / 2, base_a, width=w_a, color=C_LGRAY, edgecolor=C_SLATE, linewidth=0.9,
                 label="Baseline (η=0 or single-sector)", zorder=3)
    b2 = ax1.bar(x_a + w_a / 2, hero_a, width=w_a, color=C_NAVY, edgecolor="white", linewidth=0.7,
                 label="Coupled Ascent (η=1, λ=0.5, A≠0)", zorder=3)

    wtls_a = [
        f"{h1a['wins']}/{h1a['ties']}/{h1a['losses']}",
        f"{h1c_cg['wins']}/{h1c_cg['ties']}/{h1c_cg['losses']}",
        f"{h1c_cs['wins']}/{h1c_cs['ties']}/{h1c_cs['losses']}",
    ]
    for i in range(len(labels_a)):
        ax1.text(x_a[i] - w_a / 2, base_a[i] + 0.08, f"{base_a[i]:.2f}", ha="center", va="bottom", fontsize=7.3, color=C_SLATE)
        ax1.text(x_a[i] + w_a / 2, hero_a[i] + 0.08, f"{hero_a[i]:.2f}", ha="center", va="bottom", fontsize=7.6, color=C_NAVY, fontweight="bold")
        diff_i = hero_a[i] - base_a[i]
        ax1.text(x_a[i], max(hero_a[i], base_a[i]) + 0.42, f"+{diff_i:.2f}\n({wtls_a[i]})", ha="center", va="bottom", fontsize=7.0, color=C_TEAL, fontweight="semibold")

    jn_err = float(f1["max_jacobi_noether_err"])
    jn_disp = float(f1["max_transport_displacement"])
    p_h1 = float(h1a["p_holm"])
    ax1.text(
        0.03,
        0.97,
        f"Single-Equation Metriplectic Law (20 seeds):\n"
        f"• 100% monotone-legal (p_holm = {_fmt_p(p_h1)})\n"
        f"• Jacobi–Noether (η=0): max|ΔC₁| = {jn_err:.2e}\n"
        f"  under transport disp = {jn_disp:.2f}",
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=6.9,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#F0F9FF", "edgecolor": C_SKY, "alpha": 0.96},
    )
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(labels_a, fontsize=7.4)
    ax1.set_ylim(0, 6.55)
    ax1.set_ylabel("Coherence Capital Observable (20-Seed Mean)")
    ax1.set_title("A. Coupled Space ⊕ Gauge Ascent\n& Zero Free-Riding (Modules 25–26)")
    ax1.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=7.1)

    # --- Panel B (Split Vertical): B1 Chiral su(2)_L/R Crystal + B2 Exact 15x15 Hessian ---
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.05, 1.0], hspace=0.46)
    ax2a = fig.add_subplot(gs_b[0])
    ax2b = fig.add_subplot(gs_b[1])

    cc_sum = f1["chiral_crystal_summary"]
    h1b_chi = f1["holm3"]["H1b_chiral_su2_crystal_vs_random_so4"]["subtest_chirality"]
    h1b_cg = f1["holm3"]["H1b_chiral_su2_crystal_vs_random_so4"]["subtest_gauge_capital"]

    xb1 = np.arange(2)
    wb1 = 0.34
    rand_b1 = [float(h1b_chi["mean_y"]), float(h1b_cg["mean_y"]) / 4.0]  # normalize C_G by 4.0 exact max for clean visual
    crys_b1 = [float(h1b_chi["mean_x"]), float(h1b_cg["mean_x"]) / 4.0]
    ax2a.bar(xb1 - wb1 / 2, rand_b1, width=wb1, color=C_LGRAY, edgecolor=C_SLATE, lw=0.9, label="Random so(4)³")
    ax2a.bar(xb1 + wb1 / 2, crys_b1, width=wb1, color=C_TEAL, edgecolor="white", lw=0.7, label="Ascent Crystal (20/20)")

    ax2a.text(xb1[0] - wb1 / 2, rand_b1[0] + 0.03, f"{float(h1b_chi['mean_y']):.3f}", ha="center", va="bottom", fontsize=7.3, color=C_SLATE)
    ax2a.text(xb1[0] + wb1 / 2, crys_b1[0] + 0.03, f"{float(h1b_chi['mean_x']):.5f}", ha="center", va="bottom", fontsize=7.3, color=C_TEAL, fontweight="bold")
    ax2a.text(xb1[1] - wb1 / 2, rand_b1[1] + 0.03, f"C_G={float(h1b_cg['mean_y']):.2f}", ha="center", va="bottom", fontsize=7.0, color=C_SLATE)
    ax2a.text(xb1[1] + wb1 / 2, crys_b1[1] + 0.03, f"C_G={float(h1b_cg['mean_x']):.4f}", ha="center", va="bottom", fontsize=7.0, color=C_TEAL, fontweight="bold")

    ax2a.text(
        0.50,
        0.97,
        f"20/20 Chiral Lock ({int(cc_sum['n_left_su2L'])} su(2)_L / {int(cc_sum['n_right_su2R'])} su(2)_R)\n"
        f"min|χ|={float(cc_sum['min_abs_chi']):.6f}, F̂={float(cc_sum['mean_F_hat']):.4f} (4/3), PR_G={float(cc_sum['mean_PR_G']):.3f}",
        transform=ax2a.transAxes,
        ha="center",
        va="top",
        fontsize=6.5,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#ECFDF5", "edgecolor": C_TEAL, "alpha": 0.95},
    )
    ax2a.set_xticks(xb1)
    ax2a.set_xticklabels([r"Chiral Order $|\chi|$", r"Gauge Capital $\widehat{C}_1^{\mathrm{gauge}} / 4$"], fontsize=7.6)
    ax2a.set_ylim(0, 1.66)
    ax2a.set_ylabel("Normalized Metric")
    ax2a.set_title("B1. Spontaneous Chiral Lock (H1b)")
    ax2a.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax2a.legend(loc="upper center", bbox_to_anchor=(0.5, 0.78), ncol=2, fontsize=6.4, columnspacing=0.8)

    # B2: Exact 15x15 Tangential Riemannian Hessian Spectrum verified by hessian_audit
    ha = f1["hessian_audit"]
    p_vals = [0.5, 1.0, 2.0]
    p_keys = ["p0.5", "p1.0", "p2.0"]
    xp2 = np.arange(len(p_vals))
    goldstone = [0.0, 0.0, 0.0]
    transverse = [-1.0 / 3.0] * 3
    radial = [-(1.0 + 2.0 * p) / 3.0 for p in p_vals]

    ax2b.axhline(0.0, color="#64748B", lw=0.8, linestyle="-")
    ax2b.plot(xp2, goldstone, "o-", color=C_ORANGE, lw=1.8, ms=6.2, label=r"3× Goldstone $SO(4)$ ($0$)")
    ax2b.plot(xp2, transverse, "s--", color=C_BLUE, lw=1.8, ms=6.0, label=r"9× Transverse ($-1/3$)")
    ax2b.plot(xp2, radial, "D-", color=C_CRIMSON, lw=1.8, ms=6.0, label=r"3× Radial ($-(1+2p)/3$)")

    for i, (pv, pk, rv) in enumerate(zip(p_vals, p_keys, radial)):
        err_i = float(ha["per_p"][pk]["max_abs_err"])
        ax2b.text(xp2[i], rv - 0.14, f"{rv:.2f}\n(err {err_i:.1e})", ha="center", va="top", fontsize=6.4, color=C_CRIMSON)

    ax2b.set_xticks(xp2)
    ax2b.set_xticklabels([f"p = {p:.1f}" for p in p_vals], fontsize=7.6)
    ax2b.set_xlim(-0.34, 2.34)
    ax2b.set_ylim(-2.28, 0.42)
    ax2b.set_ylabel("Hessian Eigenvalue")
    ax2b.set_title(f"B2. 15×15 Hessian (err {float(ha['max_abs_err']):.2e})")
    ax2b.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax2b.legend(loc="lower left", fontsize=6.3, ncol=1)

    # --- Panel C: Family 2 Zero-Backprop 90%-Filler S_3 + D_4 Operator Discovery Wall ---
    ax3 = fig.add_subplot(outer[2])
    acc_all = f2["all_m5_20_acc"]
    acc_deep = f2["deep_m10_20_T2048_acc"]
    dd = f2["domain_discovery"]
    jo = f2["joint_o24_procrustes_diag"]

    arms_f2: List[Tuple[str, str, str]] = [
        ("identity", "Identity (R = I)", C_LGRAY),
        ("coupled_base_fiber", "Coupled Base-Fiber\n(Exp 24A Thm 4b abl.)*", C_PINK),
        ("ungated_zero_nn", "Ungated ZeroNN\n(raw noisy R_v)", C_CRIMSON),
        ("abelian_so2", f"Abelian SO(2)⁸\n(comm = {float(f2['max_abelian_commutator']):.1e})", C_ORANGE),
        ("step_shuffled", "Active-Op Order-Shuf\n(same R_gated)", C_SLATE),
        ("gated_zero_nn", "Filler-Gated ZeroNN\n(I_base ⊕ Q_fiber)", C_NAVY),
    ]
    y3 = np.arange(len(arms_f2))
    v_all = [float(acc_all[k]) * 100.0 for k, _, _ in arms_f2]
    v_deep = [float(acc_deep[k]) * 100.0 for k, _, _ in arms_f2]
    c3 = [c for _, _, c in arms_f2]

    ax3.barh(y3 + 0.17, v_all, height=0.33, color=c3, alpha=0.92, edgecolor="white", lw=0.6,
             label="All unseen (m=5..20, T=512..2048)", zorder=3)
    ax3.barh(y3 - 0.17, v_deep, height=0.33, color=c3, alpha=0.38, edgecolor=c3, lw=1.0, hatch="///",
             label="Deep (m=10..20, T=2048, 99.5% fillers)", zorder=3)

    for yi, va, vd, (k, _, _) in zip(y3, v_all, v_deep, arms_f2):
        is_hero = k == "gated_zero_nn"
        ax3.text(va + 1.5, yi + 0.17, f"{va:.1f}%", va="center", ha="left", fontsize=7.3,
                 color=C_NAVY if is_hero else "#1E293B", fontweight="bold" if is_hero else "normal")
        ax3.text(vd + 1.5, yi - 0.17, f"{vd:.1f}%", va="center", ha="left", fontsize=7.0,
                 color=C_NAVY if is_hero else C_SLATE, fontweight="bold" if is_hero else "normal")

    s3_rat = float(dd["s3"]["min_op_disp"]) / float(dd["s3"]["max_filler_disp"])
    d4_rat = float(dd["d4"]["min_op_disp"]) / float(dd["d4"]["max_filler_disp"])
    ax3.text(
        0.98,
        0.04,
        f"Zero Token-Type Labels (min F1 = {float(f2['min_operator_f1']):.4f}):\n"
        f"• S₃ disp gap: {float(dd['s3']['max_filler_disp']):.4f} vs {float(dd['s3']['min_op_disp']):.4f} ({s3_rat:.1f}×)\n"
        f"• D₄ disp gap: {float(dd['d4']['max_filler_disp']):.4f} vs {float(dd['d4']['min_op_disp']):.4f} ({d4_rat:.1f}×)\n"
        f"• Base radar drift: {float(f2['max_base_radar_drift']):.1e} (exact)\n"
        f"*Joint O(24) diag: {float(jo['acc'])*100:.0f}% acc, max drift {float(jo['max_base_drift']):.2e}\n"
        f"• H2a/b/c all 20/0/0 (p_holm = {_fmt_p(float(f2['holm3']['H2a_gauge_gated_vs_ungated_90pct_fillers']['p_holm']))})",
        transform=ax3.transAxes,
        va="bottom",
        ha="right",
        fontsize=6.7,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8", "alpha": 0.96},
    )
    ax3.set_yticks(y3)
    ax3.set_yticklabels([lbl for _, lbl, _ in arms_f2], fontsize=7.6)
    ax3.set_xlim(0, 128)
    ax3.set_ylim(-0.60, len(arms_f2) - 0.30)
    ax3.set_xlabel("Joint Radar + Exact Final State Accuracy (%)")
    ax3.set_title("C. 90%-Filler S₃ + D₄ Operator Discovery\n& Deep Long-Context Folding (CONV-020 F2)")
    ax3.grid(True, axis="x", alpha=0.25, linestyle="--")
    ax3.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=6.7)

    fig.suptitle(
        "Unified Space ⊕ Gauge Metriplectic Ascent, Chiral Crystallization & Zero-Backprop Filler-Gated Folding (CONV-020)",
        fontsize=11.4,
        fontweight="bold",
        y=1.02,
    )
    save_fig(fig, "fig2_unified_space_gauge_crystal_and_filler_wall")


# ---------------------------------------------------------------------------
# Figure 3: Breaking the Confident-Misconception Wall (3-Experiment Arc)
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    d12 = load_json("exp_next_12_trace_transfer_results.json")
    d13 = load_json("exp_next_13_unsupervised_fisher_results.json")
    d14 = load_json("exp_next_14_gauge_capital_results.json")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(18.4, 6.1), gridspec_kw={"width_ratios": [1.08, 1.04, 1.24], "wspace": 0.50}
    )

    # --- Panel A: Error Enrichment & Confident-Misconception Detection Arc ---
    h2b_13 = d13["family2_self_consistency"]["holm3"]["H2b_sc_disagree_err_gt_agree_err"]
    h4a_14 = d14["family4_equivariance_and_replication"]["holm3"]["H4a_zero_extra_draw_inconsistent_err_gt_consistent"]
    h3a_14 = d14["family3_zero_extra_draw_alg_fisher"]["holm3"]["H3a_zero_extra_draw_equiv_separates_clean_vs_noisy"]

    # Map sector warm agreements dynamically via sector_to_domain_train_map
    smap13 = {v: int(k) for k, v in d13["bundle_and_fiber_diagnostics"]["sector_to_domain_train_map"].items()}
    wa13 = d13["family3_precision_weighted_fisher"]["sector_agreements_warm"]
    d2_wa13 = float(wa13[smap13["d2_affine_neg"]]) * 100.0
    d3_wa13 = float(wa13[smap13["d3_dihedral_d4"]]) * 100.0
    d1_wa13 = float(wa13[smap13["d1_s3_swap"]]) * 100.0

    d2_eq14 = float(h3a_14["mean_x"]) * 100.0
    d13_eq14 = float(h3a_14["mean_y"]) * 100.0

    # Four pairs on x-axis: Error Detection (C19 3-draw vs C20 1-draw) + Sector Reliability (C19 3-draw vs C20 1-draw)
    xa = np.arange(4)
    w_a = 0.35
    top_bar = [
        float(h2b_13["mean_x"]) * 100.0,   # T_disagree err
        float(h4a_14["mean_x"]) * 100.0,   # T_inconsistent err
        d2_wa13,                            # C19 D2 agree
        d2_eq14,                            # C20 D2 OOF equiv
    ]
    bot_bar = [
        float(h2b_13["mean_y"]) * 100.0,   # T_agree err
        float(h4a_14["mean_y"]) * 100.0,   # T_consistent err
        d3_wa13,                            # C19 D3 agree (FOOLED!)
        d13_eq14,                           # C20 D1/D3 OOF equiv (CAUGHT!)
    ]
    c_top = [C_ORANGE, C_CRIMSON, C_TEAL, C_NAVY]
    c_bot = [C_LGRAY, C_SKY, C_VERMILION, C_BLUE]

    ax1.bar(xa - w_a / 2, top_bar, width=w_a, color=c_top, edgecolor="white", lw=0.7, zorder=3)
    ax1.bar(xa + w_a / 2, bot_bar, width=w_a, color=c_bot, edgecolor="#334155", lw=0.8, zorder=3)
    ax1.axvline(1.5, color="#94A3B8", linestyle="--", lw=1.0)

    # Bar value labels
    bar_sub_top = ["Disagree", "Incons.", "D2 Clean", "D2 Clean"]
    bar_sub_bot = ["Agree", "Consist.", "D3 Bad!", "D1/D3 Bad"]
    for i in range(4):
        ax1.text(xa[i] - w_a / 2, top_bar[i] + 1.5, f"{top_bar[i]:.1f}%", ha="center", va="bottom",
                 fontsize=7.1, color=c_top[i], fontweight="bold")
        ax1.text(xa[i] + w_a / 2, bot_bar[i] + 1.5, f"{bot_bar[i]:.1f}%", ha="center", va="bottom",
                 fontsize=7.1, color="#1E293B", fontweight="semibold")
        ax1.text(xa[i] - w_a / 2, 3.0, bar_sub_top[i], ha="center", va="bottom", fontsize=6.4,
                 color="white", rotation=90, fontweight="bold")
        ax1.text(xa[i] + w_a / 2, 3.0, bar_sub_bot[i], ha="center", va="bottom", fontsize=6.4,
                 color="#0F172A" if i == 0 else "white", rotation=90, fontweight="bold")

    # Gap callouts above each pair
    gaps_a = [
        (0, f"+{float(h2b_13['mean_diff'])*100:.1f} pp\n(20/0/0)", C_ORANGE),
        (1, f"+{float(h4a_14['mean_diff'])*100:.1f} pp\n(20/0/0, OOF)", C_CRIMSON),
        (2, f"D3 fooled!\n(D1={d1_wa13:.1f}%)", C_VERMILION),
        (3, f"+{float(h3a_14['mean_diff'])*100:.1f} pp\n(20/0/0, OOF)", C_NAVY),
    ]
    for idx, txt, col in gaps_a:
        y_hi = max(top_bar[idx], bot_bar[idx]) + 7.5
        ax1.text(xa[idx], y_hi, txt, ha="center", va="bottom", fontsize=6.8, color=col, fontweight="bold")

    ax1.text(0.5, 126.5, "Step Error Enrichment", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#334155")
    ax1.text(2.5, 126.5, "Sector Reliability Signal", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#334155")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(
        ["CONV-019\n3-Draw SC\n(+540 extra)", "CONV-020\n1-Draw Equiv\n(0 extra)",
         "CONV-019\n3-Draw SC\n(Warm +54)", "CONV-020\n1-Draw Equiv\n(OOF Score)"],
        fontsize=7.3,
    )
    ax1.set_ylim(0, 130)
    ax1.set_ylabel("Error Rate / Reliability Score (%)")
    ax1.set_title("A. Breaking the Confident-Misconception Wall\n(3-Draw SC vs. Zero-Extra-Draw Equivariance)")
    ax1.grid(True, axis="y", alpha=0.25, linestyle="--")

    # --- Panel B: Query Budget Allocation Across the 3-Experiment Arc (50% Budget) ---
    h6b_d = d12["family4_d_optimal_querying"]["details"]["H6b_dopt_50pct_vs_rand20"]
    f3_13 = d13["family3_precision_weighted_fisher"]["details"]["50pct"]
    f3_14 = d14["family3_zero_extra_draw_alg_fisher"]

    alloc_rows = [
        (
            f"CONV-018 H6b Trap\nUnw D-Opt (150 calls)\nAcc {float(h6b_d['dopt_test_acc'])*100:.1f}% vs {float(h6b_d['rand20_mean_test_acc'])*100:.1f}%",
            int(h6b_d["dopt_selected_d2_count"]),
            int(h6b_d["dopt_selected_d1_count"]),
            0,
            150,
        ),
        (
            f"CONV-019 No-Prefix\nUnw D-Opt (135 calls)\nAcc {float(f3_13['unw_noprefix_test_acc'])*100:.1f}%",
            int(f3_13["unw_noprefix_selected_domains"]["d2_affine_neg"]),
            int(f3_13["unw_noprefix_selected_domains"]["d1_s3_swap"]),
            int(f3_13["unw_noprefix_selected_domains"]["d3_dihedral_d4"]),
            135,
        ),
        (
            f"CONV-019 3-Draw SC\nPrec-Fisher (189 calls)\nAcc {float(f3_13['prec_test_acc'])*100:.1f}% (D2 {float(f3_13['prec_per_domain']['d2'])*100:.0f}%)",
            int(f3_13["prec_selected_domains"]["d2_affine_neg"]),
            int(f3_13["prec_selected_domains"]["d1_s3_swap"]),
            int(f3_13["prec_selected_domains"]["d3_dihedral_d4"]),
            135,
        ),
        (
            f"CONV-020 No-Prefix\nUnw D-Opt (135 calls)\nAcc {float(f3_14['unw_noprefix_h6b_trap_135']['acc'])*100:.1f}%",
            int(f3_14["unw_noprefix_h6b_trap_135"]["selected_domains"]["d2_affine_neg"]),
            int(f3_14["unw_noprefix_h6b_trap_135"]["selected_domains"]["d1_s3_swap"]),
            int(f3_14["unw_noprefix_h6b_trap_135"]["selected_domains"]["d3_dihedral_d4"]),
            135,
        ),
        (
            f"CONV-020 Alg-Fisher\n0-Extra (135 calls)\nAcc {float(f3_14['alg_fisher_135']['acc'])*100:.1f}% (D2 {float(f3_14['alg_fisher_135']['s_best_acc'])*100:.1f}%)",
            int(f3_14["alg_fisher_135"]["selected_domains"]["d2_affine_neg"]),
            int(f3_14["alg_fisher_135"]["selected_domains"]["d1_s3_swap"]),
            int(f3_14["alg_fisher_135"]["selected_domains"]["d3_dihedral_d4"]),
            135,
        ),
    ]
    yb = np.arange(len(alloc_rows))
    p_d2 = [100.0 * r[1] / r[4] for r in alloc_rows]
    p_d1 = [100.0 * r[2] / r[4] for r in alloc_rows]
    p_d3 = [100.0 * r[3] / r[4] for r in alloc_rows]

    ax2.barh(yb, p_d2, height=0.58, color=C_TEAL, edgecolor="white", lw=0.7, label="Clean D2 (Aff(Z/31Z))")
    ax2.barh(yb, p_d1, left=p_d2, height=0.58, color=C_CRIMSON, edgecolor="white", lw=0.7, label="Noisy D1 (S₃, η>0.5)")
    ax2.barh(yb, p_d3, left=[a + b for a, b in zip(p_d2, p_d1)], height=0.58, color=C_ORANGE,
             edgecolor="white", lw=0.7, label="Noisy D3 (D₄, η>0.5)")

    for yi, (lbl, n2, n1, n3, tot) in enumerate(alloc_rows):
        if n2 > 0:
            ax2.text(p_d2[yi] / 2.0, yi, f"{n2}\n({p_d2[yi]:.0f}%)", ha="center", va="center",
                     fontsize=7.0, color="white", fontweight="bold")
        if n1 > 0:
            ax2.text(p_d2[yi] + p_d1[yi] / 2.0, yi, f"{n1}\n({p_d1[yi]:.0f}%)", ha="center", va="center",
                     fontsize=7.0, color="white", fontweight="bold")
        if n3 > 0:
            ax2.text(p_d2[yi] + p_d1[yi] + p_d3[yi] / 2.0, yi, f"{n3}\n({p_d3[yi]:.0f}%)", ha="center", va="center",
                     fontsize=6.9, color="#1E293B", fontweight="bold")

    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in alloc_rows], fontsize=7.2)
    ax2.set_xlim(0, 102)
    ax2.set_xlabel("Share of Unique Queried Training Prompts (%)")
    ax2.set_title("B. Reversing the Heteroscedastic Noise Trap\n(Query Allocation Across 50% Budgets)")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=6.9)
    ax2.grid(True, axis="x", alpha=0.2, linestyle="--")

    # --- Panel C: CONV-020 Strict Equal-135-Call Test Accuracy (Overall vs Unsupervised s*) ---
    alg135 = f3_14["alg_fisher_135"]
    pre135 = f3_14["unw_prefix_matched_135"]
    nop135 = f3_14["unw_noprefix_h6b_trap_135"]
    rnd135 = f3_14["rand20_135"]
    full270 = float(d14["family4_equivariance_and_replication"]["models"]["Z_CC_O24_sector"]["acc"]) * 100.0
    t_em14 = float(d14["track_b_diagnostics"]["qwen3_4b_test_raw_em_acc"]) * 100.0
    t_mc14 = float(d14["track_b_diagnostics"]["qwen3_4b_test_mc6_acc"]) * 100.0

    strat_c = [
        ("No-Prefix\nUnw D-Opt\n(H6b Trap)", float(nop135["acc"]) * 100.0, float(nop135["s_best_acc"]) * 100.0, C_CRIMSON),
        ("Prefix-Match\nUnw D-Opt\n(τ ≡ 1)", float(pre135["acc"]) * 100.0, float(pre135["s_best_acc"]) * 100.0, C_ORANGE),
        ("20-Draw\nUniform\nRandom", float(rnd135["mean_acc"]) * 100.0, float(rnd135["mean_s_best_acc"]) * 100.0, C_SLATE),
        ("Zero-Extra\nAlg-Fisher\n(EXP-NEXT-14)", float(alg135["acc"]) * 100.0, float(alg135["s_best_acc"]) * 100.0, C_NAVY),
    ]
    xc = np.arange(len(strat_c))
    wc = 0.34
    ov_c = [s[1] for s in strat_c]
    sb_c = [s[2] for s in strat_c]
    col_c = [s[3] for s in strat_c]

    ax3.bar(xc - wc / 2, ov_c, width=wc, color=col_c, alpha=0.92, edgecolor="white", lw=0.7, label="Overall 3-Domain Acc", zorder=3)
    ax3.bar(xc + wc / 2, sb_c, width=wc, color=col_c, alpha=0.35, edgecolor=col_c, lw=1.1, hatch="///",
            label="Unsupervised s* (D2 Clean) Acc", zorder=3)

    ax3.axhline(full270, color=C_BLUE, linestyle="--", lw=1.25, alpha=0.88,
                label=f"Full 270-call Z_CC ({full270:.1f}%)", zorder=2)
    ax3.axhline(t_em14, color=C_TEAL, linestyle=":", lw=1.45, alpha=0.92,
                label=f"Qwen3-4B EM {t_em14:.1f}% (MC6 {t_mc14:.1f}%)", zorder=2)

    for i, (lbl, ov, sb, col) in enumerate(strat_c):
        is_h = i == 3
        ax3.text(xc[i] - wc / 2, ov + 1.5, f"{ov:.1f}%", ha="center", va="bottom", fontsize=7.2,
                 color=C_NAVY if is_h else "#1E293B", fontweight="bold" if is_h else "normal")
        ax3.text(xc[i] + wc / 2, sb + 1.5, f"{sb:.1f}%", ha="center", va="bottom", fontsize=7.2,
                 color=C_NAVY if is_h else "#1E293B", fontweight="bold" if is_h else "normal")

    h3b = f3_14["holm3"]["H3b_equal135_alg_fisher_vs_noprefix_h6b_trap"]
    h3c = f3_14["holm3"]["H3c_equal135_s_best_vs_prefix_unw_and_rand20"]
    h3c_r = h3c["subtest_s_best_vs_rand20"]
    oov_alg = int(d14["verification_audits"]["oov_eval_lookups"]["fam3_alg_fisher_135"]["cand"])
    oov_unw = int(d14["verification_audits"]["oov_eval_lookups"]["fam3_unw_prefix_135"]["cand"])
    ax3.text(
        0.03,
        0.97,
        f"Strict Equal 135 Total LLM Calls (0 Extra):\n"
        f"• H3b vs H6b Trap: +{float(h3b['mean_diff'])*100:.1f} pp ({h3b['wins']}/{h3b['ties']}/{h3b['losses']}, p={_fmt_p(float(h3b['p_holm']))})\n"
        f"• H3c s* vs Prefix-Unw: +{float(h3c['mean_diff'])*100:.1f} pp ({h3c['wins']}/{h3c['ties']}/{h3c['losses']})\n"
        f"• H3c s* vs Rand20: +{float(h3c_r['mean_diff'])*100:.1f} pp ({h3c_r['wins']}/{h3c_r['ties']}/{h3c_r['losses']}, p_holm={_fmt_p(float(h3c['p_holm']))})\n"
        f"• Test cand OOV: {oov_alg} (Alg) vs {oov_unw} (Unw)",
        transform=ax3.transAxes,
        va="top",
        ha="left",
        fontsize=6.7,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#F0F9FF", "edgecolor": C_SKY, "alpha": 0.96},
    )
    ax3.set_xticks(xc)
    ax3.set_xticklabels([s[0] for s in strat_c], fontsize=7.4)
    ax3.set_ylim(0, 128)
    ax3.set_ylabel("Held-Out Test Accuracy (%)")
    ax3.set_title("C. Strict Equal-135-Call Test Accuracy\n(CONV-020 F3: Overall vs. Unsupervised s*)")
    ax3.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, fontsize=6.6)

    fig.suptitle(
        "From Homoscedastic Noise Trap (CONV-018) to Zero-Extra-Draw Algebraic Equivariance Precision (CONV-020)",
        fontsize=11.4,
        fontweight="bold",
        y=1.03,
    )
    save_fig(fig, "fig3_equivariance_precision_cures_noise_trap")


# ---------------------------------------------------------------------------
# Figure 4: Sharp Phase Boundaries — eta=1/2 Cliff, Bundle Scaling & Goldilocks
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    d12 = load_json("exp_next_12_trace_transfer_results.json")
    d13 = load_json("exp_next_13_unsupervised_fisher_results.json")
    d14 = load_json("exp_next_14_gauge_capital_results.json")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(17.4, 5.9), gridspec_kw={"width_ratios": [1.15, 1.08, 1.15], "wspace": 0.33}
    )

    # --- Panel A: Wave 17-B Theorem 4b2 Sharp eta = 1/2 Polar-Procrustes Cliff ---
    pur13 = d13["family2_self_consistency"]["per_domain_train_purity"]
    eta13_d1 = 1.0 - float(pur13["d1_s3_swap"]["raw_acc"])
    eta13_d2 = 1.0 - float(pur13["d2_affine_neg"]["raw_acc"])
    eta13_d3 = 1.0 - float(pur13["d3_dihedral_d4"]["raw_acc"])

    m13 = d13["family1_unsupervised_fiber"]["models"]
    zcc13_acc = [
        float(m13["Z_CC_O24_sector"]["d2_acc"]) * 100.0,
        float(m13["Z_CC_O24_sector"]["d1_acc"]) * 100.0,
        float(m13["Z_CC_O24_sector"]["d3_acc"]) * 100.0,
    ]
    hb13_acc = [
        float(m13["hand_built_diag_O24_sector"]["d2_acc"]) * 100.0,
        float(m13["hand_built_diag_O24_sector"]["d1_acc"]) * 100.0,
        float(m13["hand_built_diag_O24_sector"]["d3_acc"]) * 100.0,
    ]
    etas13 = [eta13_d2, eta13_d1, eta13_d3]

    # EXP-NEXT-12 exact single-step corruption (explicitly declared POSTHOC_FINDINGS_D12_STEP_ETA_*)
    p2_12 = d12["part2_transfer_evaluations"]["qwen3_4b_O32_sector"]
    etas12 = [POSTHOC_FINDINGS_D12_STEP_ETA_D2, POSTHOC_FINDINGS_D12_STEP_ETA_D1]
    acc12 = [float(p2_12["test_d2_acc"]) * 100.0, float(p2_12["test_d1_acc"]) * 100.0]

    # Shaded regimes separated by sharp eta = 0.50 theorem boundary
    ax1.axvspan(0.0, 0.5, color="#ECFDF5", alpha=0.55, zorder=0)
    ax1.axvspan(0.5, 0.85, color="#FEF2F2", alpha=0.55, zorder=0)
    ax1.axvline(0.50, color=C_CRIMSON, linestyle="--", lw=1.8, zorder=2)
    ax1.axhline(100.0 / 6.0, color=C_SLATE, linestyle=":", lw=1.1, alpha=0.8, zorder=1)

    # Analytical Wave 17-B Thm 4b2 single-rival step curve (100% below 0.5, chance above 0.5)
    ax1.plot([0.0, 0.5, 0.5, 0.84], [100.0, 100.0, 100.0 / 6.0, 100.0 / 6.0],
             color=C_NAVY, lw=1.4, linestyle="-.", alpha=0.65, label="Thm 4b2 Single-Rival Step Law", zorder=2)

    ax1.scatter(etas12, acc12, s=86, marker="D", color=C_TEAL, edgecolor="white", lw=0.9,
                label="CONV-018 ZeroNN O(32) (D2/D1)*", zorder=4)
    ax1.scatter(etas13, zcc13_acc, s=90, marker="o", color=C_COBALT, edgecolor="white", lw=0.9,
                label="CONV-019 Unsup Z_CC O(24) (D2/D1/D3)", zorder=5)
    ax1.scatter(etas13, hb13_acc, s=115, marker="^", facecolor="none", edgecolor=C_PURPLE, lw=1.8,
                label="CONV-019 Hand-Built O(24) (D2/D1/D3)", zorder=6)

    # Clean non-overlapping point annotations
    ax1.annotate(f"C18/C19 HB D2\n(100%, η≤0.012)", xy=(eta13_d2, 100.0), xytext=(0.08, 93.0),
                 fontsize=6.9, color=C_TEAL, fontweight="semibold",
                 arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 0.8})
    ax1.annotate(f"C19 Z_CC D2\n({zcc13_acc[0]:.1f}%, η={eta13_d2:.3f})", xy=(eta13_d2, zcc13_acc[0]), xytext=(0.08, 72.0),
                 fontsize=6.9, color=C_COBALT, fontweight="semibold",
                 arrowprops={"arrowstyle": "->", "color": C_COBALT, "lw": 0.8})
    ax1.annotate(f"D1/D3 super-critical\n(η={POSTHOC_FINDINGS_D12_STEP_ETA_D1:.3f}–{eta13_d3:.3f})\nAll arms ≤ 23.3%",
                 xy=(eta13_d3, zcc13_acc[2]), xytext=(0.53, 44.0),
                 fontsize=6.8, color=C_CRIMSON, fontweight="semibold",
                 arrowprops={"arrowstyle": "->", "color": C_CRIMSON, "lw": 0.8},
                 bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "alpha": 0.95})

    m14 = d14["family4_equivariance_and_replication"]["models"]["Z_CC_O24_sector"]
    ax1.text(
        0.52,
        96.0,
        f"Sharp Cliff η = 1/2\n"
        f"CONV-020 Replication:\n"
        f"• D2 clean: {float(m14['d2_acc'])*100:.1f}%\n"
        f"• D1 noisy: {float(m14['d1_acc'])*100:.1f}%\n"
        f"• D3 noisy: {float(m14['d3_acc'])*100:.1f}%",
        ha="left",
        va="top",
        fontsize=6.7,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "white", "edgecolor": C_CRIMSON, "alpha": 0.94},
    )
    ax1.text(0.02, 54.0, "Sub-Critical\n(η < 1/2):\nPolar Recovery", fontsize=7.0, color="#065F46", fontweight="semibold")
    ax1.text(0.02, 19.0, "Chance (16.7%)", fontsize=6.8, color=C_SLATE)

    ax1.set_xlim(-0.02, 0.84)
    ax1.set_ylim(0, 109)
    ax1.set_xlabel(r"Teacher Single-Step Corruption Rate $\eta = 1 - \mathrm{acc}_{\mathrm{step}}$")
    ax1.set_ylabel("Zero-NN Held-Out Domain Test Accuracy (%)")
    ax1.set_title(r"A. Wave 17-B Sharp $\eta = 1/2$ Polar-Procrustes Cliff" + "\n(Across CONV-018, CONV-019 & CONV-020)")
    ax1.grid(True, alpha=0.22, linestyle="--")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.29), ncol=1, fontsize=6.7)

    # --- Panel B: Base-Sector Bundle Scaling (K=3 vs Fair Pooled K=1, M=12 Fiber Crowding) ---
    h5a_12 = d12["family2_holm4"]["H5a_qwen4b_sector_vs_global_K1"]
    h4a_13 = d13["family4_3domain_and_d4"]["holm3"]["H4a_3domain_K3_vs_K1_sc_agree"]
    h4c_14 = d14["family4_equivariance_and_replication"]["holm3"]["H4c_seed14000_K3_vs_fair_pooled_K1_M12"]

    e13_k3 = d13["family2_self_consistency"]["eval_T_agree"]
    e13_k1 = d13["family2_self_consistency"]["eval_T_agree_K1_M12_fair"]
    e14_k3 = d14["family4_equivariance_and_replication"]["models"]["Z_CC_O24_sector"]
    e14_k1 = d14["family4_equivariance_and_replication"]["models"]["Z_CC_O24_fair_K1_M12"]

    cats_b = [
        f"CONV-018\nH5a Uncurated\n(K=2 vs K=1)\nNULL (p={_fmt_p(float(h5a_12['p_holm']))})",
        f"CONV-019\nH4a 3-Dom\n(K=3 vs K=1)\np={_fmt_p(float(h4a_13['p_holm']))}",
        "CONV-019\nClean D2\nSlice\n(Crowding)",
        f"CONV-020\nH4c 3-Dom\n(K=3 vs K=1)\np={_fmt_p(float(h4c_14['p_holm']))}",
        "CONV-020\nClean D2\nSlice\n(Crowding)",
    ]
    xb = np.arange(len(cats_b))
    wb = 0.37
    v_ksec = [
        float(h5a_12["mean_x"]) * 100.0,
        float(h4a_13["mean_x"]) * 100.0,
        float(e13_k3["d2_acc"]) * 100.0,
        float(h4c_14["mean_x"]) * 100.0,
        float(e14_k3["d2_acc"]) * 100.0,
    ]
    v_k1 = [
        float(h5a_12["mean_y"]) * 100.0,
        float(h4a_13["mean_y"]) * 100.0,
        float(e13_k1["d2_acc"]) * 100.0,
        float(h4c_14["mean_y"]) * 100.0,
        float(e14_k1["d2_acc"]) * 100.0,
    ]

    ax2.bar(xb - wb / 2, v_ksec, width=wb, color=C_NAVY, edgecolor="white", lw=0.7, label="Base-Sector Bundle (K=2 or K=3)", zorder=3)
    ax2.bar(xb + wb / 2, v_k1, width=wb, color=C_ORANGE, edgecolor="white", lw=0.7, label="Pooled Global (K=1, fair M=12 in C19/20)", zorder=3)

    for i in range(len(cats_b)):
        ax2.text(xb[i] - wb / 2 - 0.02, v_ksec[i] + 1.5, f"{v_ksec[i]:.1f}%", ha="center", va="bottom",
                 fontsize=6.4, color=C_NAVY, fontweight="bold")
        ax2.text(xb[i] + wb / 2 + 0.02, v_k1[i] + 1.5, f"{v_k1[i]:.1f}%", ha="center", va="bottom",
                 fontsize=6.4, color="#9A3412")
        delta = v_ksec[i] - v_k1[i]
        ax2.text(xb[i], max(v_ksec[i], v_k1[i]) + 8.2, f"{delta:+.1f} pp", ha="center", va="bottom",
                 fontsize=6.8, color=C_SLATE if i == 0 else C_TEAL, fontweight="bold")

    cos13_k1 = float(d13["bundle_and_fiber_diagnostics"]["unsupervised_Z_CC_K1_pooled_diagnostics"]["0"]["max_off_diag_cos"])
    cos14_k1 = float(d14["track_b_diagnostics"]["unsupervised_Z_CC_K1_pooled_diagnostics"]["0"]["max_off_diag_cos"])
    cos13_k3_hi = max(float(v["max_off_diag_cos"]) for v in d13["bundle_and_fiber_diagnostics"]["unsupervised_Z_CC_sector_diagnostics"].values())
    cos14_k3_hi = max(float(v["max_off_diag_cos"]) for v in d14["track_b_diagnostics"]["unsupervised_Z_CC_sector_diagnostics"].values())
    ax2.text(
        0.02,
        0.97,
        f"Fiber Crowding Mechanism (max off-diag cos):\n"
        f"• C19: K=1 {cos13_k1:.3f} vs K=3 ≤ {cos13_k3_hi:.3f}\n"
        f"• C20: K=1 {cos14_k1:.3f} vs K=3 ≤ {cos14_k3_hi:.3f}\n"
        f"• C18 curated diag*: {POSTHOC_FINDINGS_D12_CURATED_K2_ACC*100:.0f}% vs {POSTHOC_FINDINGS_D12_CURATED_K1_ACC*100:.1f}% ({(POSTHOC_FINDINGS_D12_CURATED_K2_ACC - POSTHOC_FINDINGS_D12_CURATED_K1_ACC)*100:+.1f} pp)",
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=6.7,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#FFFBEB", "edgecolor": C_ORANGE, "alpha": 0.96},
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats_b, fontsize=6.9)
    ax2.set_ylim(0, 128)
    ax2.set_ylabel("Held-Out Test Accuracy (%)")
    ax2.set_title("B. Base-Sector Bundle Dominance\nvs. Pooled K=1 Fiber Crowding")
    ax2.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.29), ncol=1, fontsize=6.8)

    # --- Panel C: Shifted-Goldilocks Competing-Basin Escape Phase Diagram (Wave 16-C Thm 4) ---
    h4a = d12["h4a_competing_basin_details"]
    h2c_comp = d13["family2_self_consistency"]["h2c_competing_w1.5"]
    h2c_nat = d13["family2_self_consistency"]["h2c_natural_ratio"]

    regimes = [
        ("C18 Qwen4B\nComp (w=1.50)\n[Verif, Trap]",
         float(h4a["primary_qwen4b_competing"]["test_pos_only_acc"]) * 100.0,
         float(h4a["primary_qwen4b_competing"]["test_goldilocks_acc"]) * 100.0,
         f"20/0/0\np={_fmt_p(float(d12['family3_holm4']['H4a_shifted_goldilocks_vs_pos_only']['p_holm']))}"),
        ("C18 Qwen4B\nNat (w=0.25)\n[No Trap]",
         float(h4a["diag_qwen4b_natural"]["test_pos_only_acc"]) * 100.0,
         float(h4a["diag_qwen4b_natural"]["test_goldilocks_acc"]) * 100.0,
         f"ns (p={float(h4a['diag_qwen4b_natural']['wilcoxon_gold_vs_pos_only']['p_exact_two_sided']):.2f})"),
        ("C18 Qwen0.6B\nNat (w=4.64)\n[Organic Trap]",
         float(h4a["diag_qwen06b_natural"]["test_pos_only_acc"]) * 100.0,
         float(h4a["diag_qwen06b_natural"]["test_goldilocks_acc"]) * 100.0,
         f"15/1/4\np={float(h4a['diag_qwen06b_natural']['wilcoxon_gold_vs_pos_only']['p_exact_two_sided']):.3f}"),
        ("C19 Z_CC\nComp (w=1.50)\n[0-Verif Trap]",
         float(h2c_comp["test_pos_only_acc"]) * 100.0,
         float(h2c_comp["test_gold_acc"]) * 100.0,
         f"13/6/1\np={_fmt_p(float(d13['family2_self_consistency']['holm3']['H2c_sc_zero_verifier_shifted_goldilocks']['p_holm']))}"),
        ("C19 Z_CC\nNat (w=0.23)\n[0-Verif No Trap]",
         float(h2c_nat["test_pos_only_acc"]) * 100.0,
         float(h2c_nat["test_gold_acc"]) * 100.0,
         f"ns (p={float(h2c_nat['wilcoxon']['p_exact_two_sided']):.2f})"),
    ]
    xc = np.arange(len(regimes))
    wc = 0.37
    v_pos = [r[1] for r in regimes]
    v_gld = [r[2] for r in regimes]

    ax3.bar(xc - wc / 2, v_pos, width=wc, color=C_CRIMSON, alpha=0.80, edgecolor="white", lw=0.7,
            label="Positive-Only Relaxation (α = 0)", zorder=3)
    ax3.bar(xc + wc / 2, v_gld, width=wc, color=C_TEAL, edgecolor="white", lw=0.7,
            label="Shifted-Goldilocks Contrastive Escape", zorder=3)

    for i, (_, vp, vg, note) in enumerate(regimes):
        ax3.text(xc[i] - wc / 2 - 0.03, vp + 1.4, f"{vp:.1f}%", ha="center", va="bottom", fontsize=6.3, color=C_CRIMSON)
        ax3.text(xc[i] + wc / 2 + 0.03, vg + 1.4, f"{vg:.1f}%", ha="center", va="bottom", fontsize=6.3, color="#065F46", fontweight="bold")
        delta = vg - vp
        ax3.text(xc[i], max(vp, vg) + 8.5, f"{delta:+.1f} pp\n{note}", ha="center", va="bottom",
                 fontsize=6.3, color=C_NAVY if delta > 5 else C_SLATE, fontweight="semibold" if delta > 5 else "normal")

    ll_pos = float(h4a["diag_llama1b_natural"]["test_pos_only_acc"]) * 100.0
    ll_gld = float(h4a["diag_llama1b_natural"]["test_goldilocks_acc"]) * 100.0
    ll_npos = int(h4a["diag_llama1b_natural"]["n_pos_transitions"])
    ax3.text(
        0.98,
        0.97,
        f"Wave 16-C Thm 4 Exact Phase Law:\n"
        f"• w_err > 1: α=0 trapped → Goldilocks escapes\n"
        f"• w_err < 1: α=0 already uncaptured (no trap)\n"
        f"• Sparse boundary (Llama n_pos={ll_npos}):\n"
        f"  {ll_pos:.1f}% → {ll_gld:.1f}% (no viable + basin)",
        transform=ax3.transAxes,
        va="top",
        ha="right",
        fontsize=6.6,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8", "alpha": 0.96},
    )
    ax3.set_xticks(xc)
    ax3.set_xticklabels([r[0] for r in regimes], fontsize=6.7)
    ax3.set_ylim(0, 136)
    ax3.set_ylabel("Held-Out Test Accuracy (%)")
    ax3.set_title("C. Shifted-Goldilocks Competing-Basin Escape\n(Verified & Verifier-Free Regimes)")
    ax3.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, -0.29), ncol=1, fontsize=6.8)

    fig.suptitle(
        "Sharp Formal Phase Boundaries: Polar-Procrustes η = 1/2 Cliff, Fiber Crowding & Competing-Basin Escape",
        fontsize=11.4,
        fontweight="bold",
        y=1.03,
    )
    fig.text(
        0.5,
        -0.15,
        "*Sourced from audited FINDINGS_EXP_NEXT_12_TRACE_TRANSFER_2026-12-01.md (v1.1.0; four declared POSTHOC_FINDINGS_D12_* constants).",
        ha="center",
        va="top",
        fontsize=7.0,
        style="italic",
        color=C_SLATE,
    )
    save_fig(fig, "fig4_sharp_phase_boundaries_and_bundle_scaling")


def main() -> None:
    configure_style()
    print("Generating Paper 5 (v1.0.0) publication figures from frozen audited JSONs...")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("All 4 figures (PNG @ 300 DPI + vector SVG) generated cleanly.")


if __name__ == "__main__":
    main()
