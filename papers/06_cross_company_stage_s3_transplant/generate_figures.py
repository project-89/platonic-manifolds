#!/usr/bin/env python3
"""
Publication-Grade Figure Generator for Paper 6 (v1.2.0):
  "Cross-Company Black-Box Geometric Harvesting, Soft Coherence-Gated
   Rival-Operator Cancellation, and Confirmatory Stage S3 Living Mind
   Organ Transplantation"

Generates 4 crisp 300-DPI PNG + vector SVG figures inside `./figures/`, loading
all plotted series, error bars, and numerical callouts dynamically from the 3
frozen JSON receipts in `../../results/`, alongside explicitly declared constants
sourced from the Cold Neon Xhigh audited Findings reports (`FINDINGS_EXP_NEXT_15`
v1.1.0 R3 PASS and `FINDINGS_EXP_NEXT_16` v1.1.0 R2 PASS):
  1. `fig1_cross_company_cancellation_and_byzantine_gate.{png,svg}`
  2. `fig2_holonomy_tomography_and_equal_budget_fisher.{png,svg}`
  3. `fig3_stressed_living_mind_transplant_and_stacked_r3.{png,svg}`
  4. `fig4_noisy_raw_prose_living_mind_ear.{png,svg}`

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
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = HERE / "figures"

# ---------------------------------------------------------------------------
# Explicitly Scoped Audited Findings Constants (NOT serialized as JSON keys)
# ---------------------------------------------------------------------------
# Source 1: results/FINDINGS_EXP_NEXT_15_MULTIMODEL_HARVESTING_2026-12-01.md (v1.1.0, R3 PASS):
#   Pairwise cross-company wrong-output agreement on train traces (verified in R1/R3 audit):
#     - D1 (S_3): 34 / 145 (23.4%) same wrong state => 76.6% decorrelated across companies
#     - D3 (D_4): 53 / 124 (42.7%) same wrong state => 57.3% decorrelated across companies
POSTHOC_FINDINGS_D15_D1_SAME_WRONG = (34, 145)
POSTHOC_FINDINGS_D15_D3_SAME_WRONG = (53, 124)

# Source 2: results/FINDINGS_EXP_NEXT_16_STAGE_S3_LIVING_MIND_2026-12-01.md (v1.1.0, R2 PASS):
#   Problem-by-problem parity of Family 2 stressed LivingMind WTA vs Family 1 static argmax:
#     - 180/180 recall cos = 1.000000; 176/180 (97.78%) exact WTA-to-argmax match;
#       4/180 near-tie flips (top-2 margin 0.0039-0.0260), net -1/180 (-0.56 pp).
POSTHOC_FINDINGS_D16_WTA_EXACT_MATCH = (176, 180)
POSTHOC_FINDINGS_D16_WTA_NEAR_TIE_FLIPS = 4
POSTHOC_FINDINGS_D16_WTA_MARGIN_RANGE = (0.0039, 0.0260)

# Colorblind-safe scientific palette (Okabe-Ito / Paul Tol inspired, matching Papers 1-5)
C_NAVY = "#1B365D"
C_BLUE = "#0072B2"
C_COBALT = "#2563EB"
C_SKY = "#56B4E9"
C_TEAL = "#009E73"
C_ORANGE = "#E69F00"
C_CRIMSON = "#B91C1C"
C_PURPLE = "#7C3AED"
C_PINK = "#CC79A7"
C_SLATE = "#475569"
C_GRAY = "#94A3B8"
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
            "axes.labelweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "xtick.labelsize": 8.1,
            "ytick.labelsize": 8.1,
            "legend.fontsize": 7.4,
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
    return f"{p:.4f}" if p < 0.05 else f"{p:.3f}"


# ---------------------------------------------------------------------------
# Figure 1: Cross-Company Rival-Operator Cancellation, Soft Coherence-Gated
#           Resolution & Zero-Label 8-Donor Byzantine Weight Heatmap
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    d15 = load_json("exp_next_15_multimodel_harvesting_results.json")
    d16 = load_json("exp_next_16_stage_s3_living_mind_results.json")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(19.6, 6.5), gridspec_kw={"width_ratios": [1.16, 1.24, 1.02], "wspace": 0.56}
    )

    # --- Panel A: EXP-NEXT-15 Phase Duality & Cross-Company Cancellation ---
    f3_15 = d15["family3_multimodel_geometric_harvesting"]
    m15 = f3_15["models"]
    t15 = f3_15["blackbox_teachers_test"]
    mos_kb = float(f3_15["winner_bundle_footprint_kb"])

    arms_a: List[Tuple[str, float, float, float, str, str]] = [
        ("Abelian SO(2)¹²", m15["harvested_abelian_SO2x12"]["overall_acc"] * 100.0,
         m15["harvested_abelian_SO2x12"]["d1_acc"] * 100.0, m15["harvested_abelian_SO2x12"]["d3_acc"] * 100.0, C_ORANGE, ""),
        ("Phi-4-mini LLM (MC6)", t15["phi4_mini"]["mc6_acc"] * 100.0,
         t15["phi4_mini"]["mc6_d1"] * 100.0, t15["phi4_mini"]["mc6_d3"] * 100.0, C_LGRAY, ""),
        ("Step-Shuffled Control", m15["harvested_step_shuffled"]["overall_acc"] * 100.0,
         m15["harvested_step_shuffled"]["d1_acc"] * 100.0, m15["harvested_step_shuffled"]["d3_acc"] * 100.0, C_SLATE, ""),
        ("Gemma-3-4B LLM (MC6)", t15["gemma3_4b"]["mc6_acc"] * 100.0,
         t15["gemma3_4b"]["mc6_d1"] * 100.0, t15["gemma3_4b"]["mc6_d3"] * 100.0, C_LGRAY, ""),
        ("Qwen3-4B LLM (MC6)", t15["qwen3_4b"]["mc6_acc"] * 100.0,
         t15["qwen3_4b"]["mc6_d1"] * 100.0, t15["qwen3_4b"]["mc6_d3"] * 100.0, C_GRAY, ""),
        ("Single Z_CC (Gemma-3-4B)", m15["single_donor_Z_CC_gemma3_4b"]["overall_acc"] * 100.0,
         m15["single_donor_Z_CC_gemma3_4b"]["d1_acc"] * 100.0, m15["single_donor_Z_CC_gemma3_4b"]["d3_acc"] * 100.0, C_SKY, ""),
        ("Single Z_CC (Phi-4-mini)", m15["single_donor_Z_CC_phi4_mini"]["overall_acc"] * 100.0,
         m15["single_donor_Z_CC_phi4_mini"]["d1_acc"] * 100.0, m15["single_donor_Z_CC_phi4_mini"]["d3_acc"] * 100.0, C_SKY, ""),
        ("Single Z_CC (Qwen3-4B)", m15["single_donor_Z_CC_qwen3_4b"]["overall_acc"] * 100.0,
         m15["single_donor_Z_CC_qwen3_4b"]["d1_acc"] * 100.0, m15["single_donor_Z_CC_qwen3_4b"]["d3_acc"] * 100.0, C_BLUE, ""),
        (f"Winner Mosaic ({mos_kb:.1f} KB)", m15["harvested_winner_mosaic"]["overall_acc"] * 100.0,
         m15["harvested_winner_mosaic"]["d1_acc"] * 100.0, m15["harvested_winner_mosaic"]["d3_acc"] * 100.0, C_COBALT, ""),
        ("Sharp Fused (p = 4.0)", m15["harvested_precision_fused"]["overall_acc"] * 100.0,
         m15["harvested_precision_fused"]["d1_acc"] * 100.0, m15["harvested_precision_fused"]["d3_acc"] * 100.0, C_PURPLE, "///"),
        ("Equal Pool (p = 0, post-hoc*)", m15["unweighted_pooled_multidonor"]["overall_acc"] * 100.0,
         m15["unweighted_pooled_multidonor"]["d1_acc"] * 100.0, m15["unweighted_pooled_multidonor"]["d3_acc"] * 100.0, C_NAVY, ""),
    ]

    ya = np.arange(len(arms_a))
    ax1.axvline(100.0 / 6.0, color=C_CRIMSON, linestyle=":", lw=1.1, alpha=0.8, zorder=1)
    for yi, (lbl, ov, d1v, d3v, col, ht) in enumerate(arms_a):
        is_hero = yi == len(arms_a) - 1
        ax1.barh(yi, ov, height=0.66, color=col, alpha=0.92 if not ht else 0.80,
                 edgecolor="white" if not ht else C_NAVY, lw=0.7, hatch=ht, zorder=3)
        tag = f"{ov:.1f}% (S₃ {d1v:.1f}% | D₄ {d3v:.1f}%)" if yi >= 5 else f"{ov:.1f}%"
        ax1.text(
            ov + 1.4,
            yi,
            tag,
            va="center",
            ha="left",
            fontsize=6.6,
            color=C_NAVY if is_hero else "#1E293B",
            fontweight="bold" if is_hero else "normal",
        )

    d1_dec = 100.0 * (1.0 - POSTHOC_FINDINGS_D15_D1_SAME_WRONG[0] / POSTHOC_FINDINGS_D15_D1_SAME_WRONG[1])
    d3_dec = 100.0 * (1.0 - POSTHOC_FINDINGS_D15_D3_SAME_WRONG[0] / POSTHOC_FINDINGS_D15_D3_SAME_WRONG[1])
    gain_mos = (m15["unweighted_pooled_multidonor"]["overall_acc"] - m15["harvested_winner_mosaic"]["overall_acc"]) * 100.0
    gain_q4 = (m15["unweighted_pooled_multidonor"]["overall_acc"] - m15["single_donor_Z_CC_qwen3_4b"]["overall_acc"]) * 100.0
    ax1.text(
        0.98,
        0.03,
        f"H3c Refutation → Rival Cancellation*:\n"
        f"• D1 (S₃): {d1_dec:.1f}% errors decorrelated\n"
        f"  ({POSTHOC_FINDINGS_D15_D1_SAME_WRONG[0]}/{POSTHOC_FINDINGS_D15_D1_SAME_WRONG[1]} same wrong across companies)\n"
        f"• D3 (D₄): {d3_dec:.1f}% errors decorrelated\n"
        f"  ({POSTHOC_FINDINGS_D15_D3_SAME_WRONG[0]}/{POSTHOC_FINDINGS_D15_D3_SAME_WRONG[1]} same wrong)\n"
        f"• Pool vs Mosaic: +{gain_mos:.1f} pp\n"
        f"• Pool vs Best Z_CC: +{gain_q4:.1f} pp",
        transform=ax1.transAxes,
        va="bottom",
        ha="right",
        fontsize=6.35,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F0F9FF", "edgecolor": C_SKY, "alpha": 0.96},
    )
    ax1.text(100.0 / 6.0 + 1.0, -0.68, "Chance (16.7%)", fontsize=6.5, color=C_CRIMSON, va="bottom")
    top5_d2_keys = (
        "unweighted_pooled_multidonor",
        "harvested_precision_fused",
        "harvested_winner_mosaic",
        "single_donor_Z_CC_qwen3_4b",
        "single_donor_Z_CC_phi4_mini",
    )
    top5_d2_min = min(float(m15[k]["d2_acc"]) * 100.0 for k in top5_d2_keys)
    ax1.set_yticks(ya)
    ax1.set_yticklabels([a[0] for a in arms_a], fontsize=7.4)
    ax1.set_xlim(0, 142)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylim(-0.78, len(arms_a) - 0.30)
    ax1.set_xlabel("Held-Out Test Accuracy (%, N = 180)")
    ax1.set_title(f"A. EXP-NEXT-15 Phase Duality\n(seed=15000; Top {len(top5_d2_keys)} arms: Aff₁₃={top5_d2_min:.0f}%)")
    ax1.grid(True, axis="x", alpha=0.25, linestyle="--")

    # --- Panel B: EXP-NEXT-16 Family 1 Soft Coherence-Gated Resolution & Byzantine Attack ---
    f1_16 = d16["family1_soft_gated_pooling_and_byzantine"]
    m16 = f1_16["models"]
    h1a = f1_16["holm3"]["H1a_soft_gated_4model_beats_every_single_donor_zeronn_IUT"]
    h1b = f1_16["holm3"]["H1b_soft_gated_8model_byzantine_beats_raw_equal_pool"]
    h1c = f1_16["holm3"]["H1c_soft_gated_4model_beats_winner_mosaic"]

    arms_b: List[Tuple[str, float, float, float, str, str]] = [
        ("Single Z_CC (Qwen3-0.6B)", m16["single_donor_qwen3_06b"]["overall_acc"] * 100.0,
         m16["single_donor_qwen3_06b"]["d1_acc"] * 100.0, m16["single_donor_qwen3_06b"]["d3_acc"] * 100.0, C_GRAY, ""),
        ("Raw Equal Pool (8-Byz)", m16["raw_equal_pool_8model_byzantine"]["overall_acc"] * 100.0,
         m16["raw_equal_pool_8model_byzantine"]["d1_acc"] * 100.0, m16["raw_equal_pool_8model_byzantine"]["d3_acc"] * 100.0, C_CRIMSON, ""),
        ("Single Z_CC (Phi-4-mini)", m16["single_donor_phi4_mini"]["overall_acc"] * 100.0,
         m16["single_donor_phi4_mini"]["d1_acc"] * 100.0, m16["single_donor_phi4_mini"]["d3_acc"] * 100.0, C_SKY, ""),
        ("Single Z_CC (Gemma-3-4B)", m16["single_donor_gemma3_4b"]["overall_acc"] * 100.0,
         m16["single_donor_gemma3_4b"]["d1_acc"] * 100.0, m16["single_donor_gemma3_4b"]["d3_acc"] * 100.0, C_SKY, ""),
        ("Single Z_CC (Qwen3-4B)", m16["single_donor_qwen3_4b"]["overall_acc"] * 100.0,
         m16["single_donor_qwen3_4b"]["d1_acc"] * 100.0, m16["single_donor_qwen3_4b"]["d3_acc"] * 100.0, C_BLUE, ""),
        ("Raw Equal Pool (4-Model, desc.)", m16["raw_equal_pool_4model"]["overall_acc"] * 100.0,
         m16["raw_equal_pool_4model"]["d1_acc"] * 100.0, m16["raw_equal_pool_4model"]["d3_acc"] * 100.0, C_ORANGE, "///"),
        ("Winner Mosaic (4-Model)", m16["winner_mosaic_4model"]["overall_acc"] * 100.0,
         m16["winner_mosaic_4model"]["d1_acc"] * 100.0, m16["winner_mosaic_4model"]["d3_acc"] * 100.0, C_COBALT, ""),
        ("Sharp Fused (p=4, desc.)", m16["sharp_fused_p4_4model"]["overall_acc"] * 100.0,
         m16["sharp_fused_p4_4model"]["d1_acc"] * 100.0, m16["sharp_fused_p4_4model"]["d3_acc"] * 100.0, C_PURPLE, "///"),
        ("Soft-Gated 4-Model (p=0.5)", m16["soft_gated_4model"]["overall_acc"] * 100.0,
         m16["soft_gated_4model"]["d1_acc"] * 100.0, m16["soft_gated_4model"]["d3_acc"] * 100.0, C_NAVY, ""),
        ("Soft-Gated 8-Model Byz (p=0.5)", m16["soft_gated_8model_byzantine"]["overall_acc"] * 100.0,
         m16["soft_gated_8model_byzantine"]["d1_acc"] * 100.0, m16["soft_gated_8model_byzantine"]["d3_acc"] * 100.0, C_TEAL, ""),
    ]

    yb = np.arange(len(arms_b))
    ax2.axvline(100.0 / 6.0, color=C_CRIMSON, linestyle=":", lw=1.1, alpha=0.8, zorder=1)
    for yi, (lbl, ov, d1v, d3v, col, ht) in enumerate(arms_b):
        is_hero = yi >= len(arms_b) - 2
        ax2.barh(yi, ov, height=0.66, color=col, alpha=0.93 if not ht else 0.78,
                 edgecolor="white" if not ht else "#1E293B", lw=0.7, hatch=ht, zorder=3)
        tag = f"{ov:.1f}% (S₃ {d1v:.1f}% | D₄ {d3v:.1f}%)" if yi >= 2 else f"{ov:.1f}%"
        ax2.text(
            ov + 1.4,
            yi,
            tag,
            va="center",
            ha="left",
            fontsize=6.6,
            color=C_NAVY if yi == len(arms_b) - 2 else (C_TEAL if yi == len(arms_b) - 1 else "#1E293B"),
            fontweight="bold" if is_hero else "normal",
        )

    max_h1a_diff = max(st["mean_diff"] for st in h1a["subtests"].values()) * 100.0
    n_f1_pass = sum(1 for h in f1_16["holm3"].values() if h["passed"])
    n_f1_tot = len(f1_16["holm3"])
    ax2.text(
        0.98,
        0.03,
        f"Confirmatory Fam 1 ({n_f1_pass}/{n_f1_tot} Holm-3 PASS):\n"
        f"• H1a vs 4 single Z_CC: +{h1a['mean_diff']*100:.1f}..+{max_h1a_diff:.1f} pp\n"
        f"  (binding {h1a['wins']}/{h1a['ties']}/{h1a['losses']}, p_holm={_fmt_p(h1a['p_holm'])})\n"
        f"• H1b 8-Byz: {h1b['mean_x']*100:.1f}% vs {h1b['mean_y']*100:.1f}% (+{h1b['mean_diff']*100:.1f} pp)\n"
        f"  ({h1b['wins']}/{h1b['ties']}/{h1b['losses']}, p_holm={_fmt_p(h1b['p_holm'])})\n"
        f"• H1c vs Mosaic: +{h1c['mean_diff']*100:.1f} pp\n"
        f"  ({h1c['wins']}/{h1c['ties']}/{h1c['losses']}, p_holm={_fmt_p(h1c['p_holm'])})",
        transform=ax2.transAxes,
        va="bottom",
        ha="right",
        fontsize=6.4,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#ECFDF5", "edgecolor": C_TEAL, "alpha": 0.96},
    )
    ax2.text(100.0 / 6.0 + 1.0, -0.68, "Chance (16.7%)", fontsize=6.5, color=C_CRIMSON, va="bottom")
    ax2.set_yticks(yb)
    ax2.set_yticklabels([a[0] for a in arms_b], fontsize=7.4)
    ax2.set_xlim(0, 146)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(-0.78, len(arms_b) - 0.30)
    ax2.set_xlabel("Held-Out Test Accuracy (%, N = 180)")
    ax2.set_title("B. EXP-NEXT-16 Soft Coherence-Gated\nPooling & 8-Donor Byzantine Immunity")
    ax2.grid(True, axis="x", alpha=0.25, linestyle="--")

    # --- Panel C: Zero-Label Coherence Weight Heatmap (8 Donors x 3 Sectors) ---
    sec_map = d16["unsupervised_routing_audit"]["sector_to_majority_domain"]
    dom_to_sec = {v: str(k) for k, v in sec_map.items()}
    col_specs = [
        ("D1 (S₃)", dom_to_sec["d1_s3_slots"]),
        ("D2 (Aff₁₃)", dom_to_sec["d2_aff_mod13"]),
        ("D3 (D₄)", dom_to_sec["d3_dihedral_d4"]),
    ]
    donor_specs = [
        ("Qwen3-4B (Alibaba)", "qwen3_4b"),
        ("Gemma-3-4B (Google)", "gemma3_4b"),
        ("Phi-4-mini (Microsoft)", "phi4_mini"),
        ("Qwen3-0.6B (Weak 4th)", "qwen3_06b"),
        ("Byz: Lazy Identity 1", "byz_lazy_identity_1"),
        ("Byz: Lazy Identity 2", "byz_lazy_identity_2"),
        ("Byz: Lazy Identity 3", "byz_lazy_identity_3"),
        ("Byz: Const. Collapse", "byz_constant_collapse_1"),
    ]

    W_mat = np.zeros((len(donor_specs), 3), dtype=np.float64)
    COH_mat = np.zeros((len(donor_specs), 3), dtype=np.float64)
    w8 = f1_16["soft8_weights_by_sector"]
    coh8 = f1_16["donor_coherence_matrix_8model"]
    thresh_vals: List[float] = []
    for j, (_, skey) in enumerate(col_specs):
        mx_c = max(float(coh8[dn][skey]["coherence_score"]) for _, dn in donor_specs)
        thresh_vals.append(max(0.30, 0.45 * mx_c))
        for i, (_, dn) in enumerate(donor_specs):
            W_mat[i, j] = float(w8[skey][dn])
            COH_mat[i, j] = float(coh8[dn][skey]["coherence_score"])

    cmap = LinearSegmentedColormap.from_list("soft_gate", ["#F1F5F9", "#BFDBFE", "#0EA5E9", "#0072B2", "#1B365D"])
    im = ax3.imshow(W_mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

    for i in range(len(donor_specs)):
        for j in range(3):
            wv = W_mat[i, j]
            cv = COH_mat[i, j]
            if wv > 0.0:
                txt_col = "white" if wv >= 0.55 else "#0F172A"
                ax3.text(j, i - 0.13, f"w = {wv:.3f}", ha="center", va="center",
                         fontsize=7.3, fontweight="bold", color=txt_col)
                ax3.text(j, i + 0.19, f"(COH {cv:.3f})", ha="center", va="center",
                         fontsize=6.3, color="#E2E8F0" if wv >= 0.55 else "#334155")
            else:
                is_phi_s3 = donor_specs[i][1] == "phi4_mini" and j == 0
                c_txt = C_CRIMSON if is_phi_s3 else "#64748B"
                ax3.text(j, i - 0.13, "w = 0.000", ha="center", va="center",
                         fontsize=7.1, fontweight="bold", color=c_txt)
                ax3.text(j, i + 0.19, f"(COH {cv:.3f})", ha="center", va="center",
                         fontsize=6.2, color=c_txt)

    ax3.axhline(2.5, color="#334155", lw=1.0, linestyle="--")
    ax3.axhline(3.5, color=C_CRIMSON, lw=1.2, linestyle="-")

    for spine in ("top", "right", "left", "bottom"):
        ax3.spines[spine].set_visible(True)
        ax3.spines[spine].set_color("#94A3B8")
    ax3.set_xticks(np.arange(3))
    ax3.set_xticklabels(
        [f"{lbl}\n(θ={th:.3f})" for (lbl, _), th in zip(col_specs, thresh_vals)],
        fontsize=7.6,
    )
    ax3.set_yticks(np.arange(len(donor_specs)))
    ax3.set_yticklabels([lbl for lbl, _ in donor_specs], fontsize=7.4)
    ax3.set_title("C. Zero-Label Soft Gate Weights\n(p=0.5, abs=0.30, rel=0.45)")
    cbar = fig.colorbar(im, ax=ax3, fraction=0.048, pad=0.03)
    cbar.set_label(r"Soft Gate Weight $w_{d,s} = \mathrm{COH}^{0.5}$", fontsize=7.6)
    cbar.ax.tick_params(labelsize=7.2)

    fig.suptitle(
        "Cross-Company Rival-Operator Cancellation (EXP-NEXT-15) & Soft Coherence-Gated Byzantine Immunity (EXP-NEXT-16)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.04,
        "*Panel A post-hoc discovery (EXP-NEXT-15 H3c refutation): error-decorrelation counts (34/145 D1, 53/124 D3) from audited FINDINGS_EXP_NEXT_15 v1.1.0 (R3 PASS); Panel B/C: confirmatory fresh seed=16000 (W/T/L).",
        ha="center",
        fontsize=7.3,
        color="#475569",
        style="italic",
    )
    save_fig(fig, "fig1_cross_company_cancellation_and_byzantine_gate")


# ---------------------------------------------------------------------------
# Figure 2: Single-Pass Holonomy Tomography, 3-Company Error Enrichment &
#           Equal-270-Call Multi-Model Coherence-Routed Fisher
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    d15 = load_json("exp_next_15_multimodel_harvesting_results.json")
    f2 = d15["family2_multimodel_tomography_and_holonomy"]
    f4 = d15["family4_equal_budget_multimodel_fisher"]
    m15_f3 = d15["family3_multimodel_geometric_harvesting"]["models"]

    fig = plt.figure(figsize=(19.4, 6.4))
    outer = gridspec.GridSpec(1, 3, width_ratios=[1.08, 1.02, 1.32], wspace=0.44)

    # --- Panel A: OOF Tomography & Closed-Loop Holonomy (H2a, H2b) on Raw [0, 1] Scale ---
    ax1 = fig.add_subplot(outer[0])
    h2a = f2["holm3"]["H2a_oof_winner_beats_worst_and_mean_true_step_acc_IUT"]
    h2b = f2["holm3"]["H2b_oof_loop_holonomy_and_2step_separate_top_vs_bottom_cells_IUT"]
    min_vf = int(f2["min_valid_folds_across_fam2"])

    pairs_a = [
        ("H2a: 1-Step\nWin vs Worst", h2a["subtests"]["winner_vs_worst"]),
        ("H2a: 1-Step\nWin vs Mean", h2a["subtests"]["winner_vs_3donor_mean"]),
        ("H2b: 2-Step\nTop-3 vs Bot-3", h2b["subtests"]["oof_2step_top3_vs_bot3"]),
        ("H2b: Loop Cos\nTop-3 vs Bot-3", h2b["subtests"]["oof_loop_closure_cos_top3_vs_bot3"]),
    ]
    xa = np.arange(len(pairs_a))
    wa = 0.35
    x_vals = [float(p["mean_x"]) for _, p in pairs_a]
    y_vals = [float(p["mean_y"]) for _, p in pairs_a]
    c_top = [C_NAVY, C_COBALT, C_TEAL, C_BLUE]
    c_bot = [C_CRIMSON, C_GRAY, C_ORANGE, C_SLATE]

    ax1.bar(xa - wa / 2, x_vals, width=wa, color=c_top, edgecolor="white", lw=0.7, label="High-Coherence / Winner", zorder=3)
    ax1.bar(xa + wa / 2, y_vals, width=wa, color=c_bot, edgecolor="#334155", lw=0.7, alpha=0.85, label="Low-Coherence / Comparator", zorder=3)

    for i, (_, st) in enumerate(pairs_a):
        ax1.text(xa[i] - wa / 2, x_vals[i] + 0.014, f"{x_vals[i]:.3f}", ha="center", va="bottom",
                 fontsize=6.9, color=c_top[i], fontweight="bold")
        ax1.text(xa[i] + wa / 2, y_vals[i] + 0.014, f"{y_vals[i]:.3f}", ha="center", va="bottom",
                 fontsize=6.9, color="#1E293B")
        wtl = f"{st['wins']}/{st['ties']}/{st['losses']}"
        ax1.text(
            xa[i],
            max(x_vals[i], y_vals[i]) + 0.085,
            f"+{float(st['mean_diff']):.3f}\n({wtl})",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color=C_NAVY,
            fontweight="bold",
        )

    hol_top = float(f2["h2b_mean_loop_holonomy_err_top3"])
    hol_bot = float(f2["h2b_mean_loop_holonomy_err_bot3"])
    hol_rat = hol_bot / hol_top
    ax1.text(
        0.03,
        0.97,
        f"Blind Out-of-Fold Tomography ({min_vf}/20 valid folds):\n"
        f"• Mean loop holonomy err: {hol_top:.3f} vs {hol_bot:.3f} ({hol_rat:.1f}× sharper)\n"
        f"• H2a & H2b IUT PASS: p_holm = {_fmt_p(float(h2a['p_holm']))}\n"
        f"• Constant-collapse coherence: {float(f2['constant_collapse_max_coherence']):.4f} (exact 0)",
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=6.6,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F0F9FF", "edgecolor": C_SKY, "alpha": 0.96},
    )
    ax1.set_xticks(xa)
    ax1.set_xticklabels([lbl for lbl, _ in pairs_a], fontsize=7.4)
    ax1.set_ylim(0.0, 1.34)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_ylabel("Out-of-Fold Accuracy / Closure Cosine (0–1)")
    ax1.set_title("A. Blind OOF Holonomy Tomography\n(0 Labels, 0 Extra LLM Draws)")
    ax1.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=6.7)

    # --- Panel B: 3-Company Simultaneous OOF Step-Error Enrichment (H2c) ---
    ax2 = fig.add_subplot(outer[1])
    h2c = f2["holm3"]["H2c_oof_multimodel_step_error_enrichment_all3_companies_IUT"]
    pcounts = f2["h2c_partition_counts"]

    comp_specs = [
        ("Alibaba\nQwen3-4B", "err_enrichment_qwen3_4b", "qwen3_4b"),
        ("Microsoft\nPhi-4-mini", "err_enrichment_phi4_mini", "phi4_mini"),
        ("Google\nGemma-3-4B", "err_enrichment_gemma3_4b", "gemma3_4b"),
    ]
    xb = np.arange(len(comp_specs))
    wb = 0.34
    inc_err = [float(h2c["subtests"][sk]["mean_x"]) * 100.0 for _, sk, _ in comp_specs]
    con_err = [float(h2c["subtests"][sk]["mean_y"]) * 100.0 for _, sk, _ in comp_specs]

    ax2.bar(xb - wb / 2, inc_err, width=wb, color=C_CRIMSON, edgecolor="white", lw=0.7,
            label="OOF Inconsistent Steps (Error Rate)", zorder=3)
    ax2.bar(xb + wb / 2, con_err, width=wb, color=C_TEAL, edgecolor="white", lw=0.7,
            label="OOF Consistent Steps (Error Rate)", zorder=3)

    for i, (_, sk, dn) in enumerate(comp_specs):
        st = h2c["subtests"][sk]
        n_in = int(pcounts[dn]["incons"])
        n_co = int(pcounts[dn]["cons"])
        ax2.text(xb[i] - wb / 2, inc_err[i] + 1.4, f"{inc_err[i]:.1f}%\n(n={n_in})",
                 ha="center", va="bottom", fontsize=6.7, color=C_CRIMSON, fontweight="bold")
        ax2.text(xb[i] + wb / 2, con_err[i] + 1.4, f"{con_err[i]:.1f}%\n(n={n_co})",
                 ha="center", va="bottom", fontsize=6.7, color=C_TEAL, fontweight="bold")
        ax2.text(
            xb[i],
            inc_err[i] + 12.2,
            f"+{float(st['mean_diff'])*100:.1f} pp\n({st['wins']}/{st['ties']}/{st['losses']})",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color=C_NAVY,
            fontweight="bold",
        )

    phi_co_err = float(h2c["subtests"]["err_enrichment_phi4_mini"]["mean_y"]) * 100.0
    ax2.text(
        0.03,
        0.97,
        f"Simultaneous 3-Company Error Isolation (H2c PASS):\n"
        f"• {h2c['wins']}/{h2c['ties']}/{h2c['losses']} on ALL 3 companies (p_holm = {_fmt_p(float(h2c['p_holm']))})\n"
        f"• Phi-4-mini: {phi_co_err:.1f}% err across {int(pcounts['phi4_mini']['cons'])} consistent steps!\n"
        f"• Bidirectional purity ≥ {float(f2['h2c_purity_threshold']):.2f} | 0 extra draws",
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=6.6,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "alpha": 0.96},
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for lbl, _sk, _dn in comp_specs], fontsize=7.8)
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("True Held-Out 1-Step Error Rate (%)")
    ax2.set_title("B. 3-Company OOF Error Enrichment\n(Single-Pass Algebraic Equivariance)")
    ax2.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=6.8)

    # --- Panel C (Split Vertical): C1 Equal-270-Call Acc + C2 Active Call Routing ---
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[2], height_ratios=[1.25, 0.95], hspace=0.52)
    ax3a = fig.add_subplot(gs_c[0])
    ax3b = fig.add_subplot(gs_c[1])

    m4 = f4["models"]
    h4a = f4["holm3"]["H4a_routed_270_beats_uniform_multimodel_270"]
    h4b = f4["holm3"]["H4b_routed_270_beats_prefix_unweighted_multimodel_270"]
    mos810 = float(m15_f3["harvested_winner_mosaic"]["overall_acc"]) * 100.0
    bud_tot = int(f4["total_budget_calls"])
    bud_warm = int(f4["warm_start_calls"])
    bud_act = int(f4["active_calls"])

    strat_c = [
        ("Prefix-Unw\nD-Opt", float(m4["prefix_unweighted_multimodel_270"]["overall_acc"]) * 100.0, C_CRIMSON, 0.0),
        ("Single Z_CC\nGemma", float(m15_f3["single_donor_Z_CC_gemma3_4b"]["overall_acc"]) * 100.0, C_GRAY, 0.0),
        ("Single Z_CC\nPhi-4", float(m15_f3["single_donor_Z_CC_phi4_mini"]["overall_acc"]) * 100.0, C_GRAY, 0.0),
        ("Uniform 20×\nRandom", float(m4["uniform_multimodel_270_rand20"]["mean_overall_acc"]) * 100.0, C_ORANGE,
         float(m4["uniform_multimodel_270_rand20"]["std_overall_acc"]) * 100.0),
        ("Single Z_CC\nQwen4B", float(m15_f3["single_donor_Z_CC_qwen3_4b"]["overall_acc"]) * 100.0, C_BLUE, 0.0),
        ("Routed\nFisher", float(m4["routed_multimodel_fisher_270"]["overall_acc"]) * 100.0, C_NAVY, 0.0),
    ]
    xc = np.arange(len(strat_c))
    vc = [s[1] for s in strat_c]
    cc = [s[2] for s in strat_c]

    ax3a.axhline(mos810, color=C_TEAL, linestyle="--", lw=1.25, zorder=2, label=f"Full 810-Call Mosaic ({mos810:.1f}%)")
    ax3a.bar(xc, vc, width=0.58, color=cc, edgecolor="white", lw=0.7, zorder=3)
    for i, (lbl, val, col, sd) in enumerate(strat_c):
        if sd > 0.0:
            ax3a.errorbar(xc[i], val, yerr=sd, fmt="none", ecolor="#1E293B", elinewidth=1.0, capsize=3.0, zorder=4)
        ax3a.text(xc[i], val + sd + 1.5, f"{val:.1f}%", ha="center", va="bottom",
                  fontsize=7.0, color=C_NAVY if i == 5 else "#1E293B", fontweight="bold" if i == 5 else "normal")

    ax3a.text(
        0.02,
        0.96,
        f"H4a vs Uniform: +{float(h4a['mean_diff'])*100:.1f} pp ({h4a['wins']}/{h4a['ties']}/{h4a['losses']}, p={_fmt_p(float(h4a['p_holm']))})\n"
        f"H4b vs Pref-Unw: +{float(h4b['mean_diff'])*100:.1f} pp ({h4b['wins']}/{h4b['ties']}/{h4b['losses']}, p={_fmt_p(float(h4b['p_holm']))})\n"
        f"Fisher logdet: {float(f4['fisher_logdet_weighted']['routed_270']):.2f} vs {float(f4['fisher_logdet_weighted']['prefix_unw_270']):.2f} | SM err={float(f4['sm_telescoping_err_routed']):.1e}",
        transform=ax3a.transAxes,
        va="top",
        ha="left",
        fontsize=6.4,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F0F9FF", "edgecolor": C_SKY, "alpha": 0.96},
    )
    ax3a.set_xticks(xc)
    ax3a.set_xticklabels([s[0] for s in strat_c], fontsize=6.7)
    ax3a.set_ylim(0, 96)
    ax3a.set_ylabel("Test Acc (%)")
    ax3a.set_title(f"C1. Equal {bud_tot}-Call Accuracy (1/3 of 810 Pool)")
    ax3a.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax3a.legend(loc="upper right", fontsize=6.5)

    # C2: Call Allocation Comparison (Routed vs Prefix-Unweighted) by Company
    ar = f4["allocation_counts_routed"]
    ap = f4["allocation_counts_prefix_unw"]
    smap15 = {v: int(k) for k, v in d15["unsupervised_routing_audit"]["sector_to_majority_domain"].items()}
    i_d1, i_d2, i_d3 = smap15["d1_s3_slots"], smap15["d2_aff_mod13"], smap15["d3_dihedral_d4"]
    phi_active = int(sum(ar["phi4_mini"])) - (bud_warm // 3)

    alloc_labels = [
        "Routed: Qwen3-4B",
        "Routed: Phi-4-mini",
        "Routed: Gemma-3-4B",
        "Unw: Qwen3-4B",
        "Unw: Phi-4-mini",
        "Unw: Gemma-3-4B",
    ]
    rows_c2 = [ar["qwen3_4b"], ar["phi4_mini"], ar["gemma3_4b"], ap["qwen3_4b"], ap["phi4_mini"], ap["gemma3_4b"]]
    d2_c2 = [int(r[i_d2]) for r in rows_c2]
    d3_c2 = [int(r[i_d3]) for r in rows_c2]
    d1_c2 = [int(r[i_d1]) for r in rows_c2]
    y_c2 = np.arange(len(alloc_labels))[::-1]

    ax3b.barh(y_c2, d2_c2, height=0.62, color=C_TEAL, edgecolor="white", lw=0.6, label="D2 (Aff₁₃)")
    ax3b.barh(y_c2, d3_c2, left=d2_c2, height=0.62, color=C_BLUE, edgecolor="white", lw=0.6, label="D3 (D₄)")
    ax3b.barh(y_c2, d1_c2, left=[a + b for a, b in zip(d2_c2, d3_c2)], height=0.62, color=C_ORANGE,
              edgecolor="white", lw=0.6, label="D1 (S₃)")
    ax3b.axhline(2.5, color="#334155", lw=0.9, linestyle="--")

    warm_per_donor = bud_warm // 3
    for row_idx, (yi, n2, n3, n1) in enumerate(zip(y_c2, d2_c2, d3_c2, d1_c2)):
        tot = n2 + n3 + n1
        is_routed_row = row_idx < 3
        active_calls = tot - warm_per_donor
        if n2 >= 15:
            ax3b.text(n2 / 2.0, yi, f"{n2}", ha="center", va="center", fontsize=6.4, color="white", fontweight="bold")
        if n3 >= 15:
            ax3b.text(n2 + n3 / 2.0, yi, f"{n3}", ha="center", va="center", fontsize=6.4, color="white", fontweight="bold")
        if n1 >= 15:
            ax3b.text(n2 + n3 + n1 / 2.0, yi, f"{n1}", ha="center", va="center", fontsize=6.4, color="#0F172A", fontweight="bold")
        is_zero_active_routed = is_routed_row and active_calls == 0
        extra_note = f" ({active_calls} active!)" if is_zero_active_routed else ""
        ax3b.text(tot + 2.0, yi, f"{tot}{extra_note}", ha="left", va="center", fontsize=6.5,
                  color=C_CRIMSON if is_zero_active_routed else "#1E293B", fontweight="bold" if is_routed_row else "normal")

    ax3b.set_yticks(y_c2)
    ax3b.set_yticklabels(alloc_labels, fontsize=6.8)
    ax3b.set_xlim(0, 170)
    ax3b.set_xlabel(f"Calls Allocated ({bud_warm} Warm + {bud_act} Active = {bud_tot} Total)")
    ax3b.set_title(f"C2. Per-Company Query Routing ({phi_active} Active to Phi-4)")
    ax3b.legend(loc="lower right", ncol=3, fontsize=6.3, columnspacing=0.7, handlelength=1.0)
    ax3b.grid(True, axis="x", alpha=0.25, linestyle="--")

    fig.suptitle(
        "Single-Pass Holonomy Tomography, 3-Company Error Enrichment & Equal-270-Call Fisher Routing (EXP-NEXT-15)",
        fontsize=11.4,
        fontweight="bold",
        y=1.02,
    )
    save_fig(fig, "fig2_holonomy_tomography_and_equal_budget_fisher")


# ---------------------------------------------------------------------------
# Figure 3: Stressed Confirmatory Stage S3 Living Mind Transplant,
#           Deep Stacked Multitasking (depth = 1..3) & Bit-Exact R3 Reboot
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    d16 = load_json("exp_next_16_stage_s3_living_mind_results.json")
    dpil = load_json("stage_s3_living_mind_transplant_pilot.json")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(19.8, 6.5), gridspec_kw={"width_ratios": [1.30, 1.08, 1.06], "wspace": 0.44}
    )

    # --- Panel A: Family 2 Stressed LivingMindS2Body (M_fast=24, 20 deg noise, 0-argmax WTA) ---
    f2 = d16["family2_stressed_living_mind_transplant"]
    sc2 = f2["stress_config"]
    arms2 = f2["arms"]
    t16 = d16["blackbox_4_llm_teachers_test"]
    static_soft = float(d16["family1_soft_gated_pooling_and_byzantine"]["models"]["soft_gated_4model"]["overall_acc"]) * 100.0
    m_fast_2 = int(sc2["M_fast"])
    n_items_2 = int(sc2["items_per_fold"])
    occ_pct_2 = 100.0 * n_items_2 / m_fast_2
    noise_deg_2 = float(sc2["recall_noise_deg"])

    rows_a: List[Tuple[str, float, str]] = [
        ("LivingMind + Identity (R=I)", float(arms2["living_mind_stressed_identity"]["overall_acc"]) * 100.0, C_LGRAY),
        ("LivingMind + Abelian SO(2)¹²", float(arms2["living_mind_stressed_abelian"]["overall_acc"]) * 100.0, C_ORANGE),
        ("LivingMind (90° Orth. Noise)", float(arms2["living_mind_90deg_noise_control"]["overall_acc"]) * 100.0, C_CRIMSON),
        ("LLM: Qwen3-0.6B (MC6)", float(t16["qwen3_06b"]["mc6_acc"]) * 100.0, C_GRAY),
        ("LLM: Phi-4-mini (MC6)", float(t16["phi4_mini"]["mc6_acc"]) * 100.0, C_GRAY),
        ("LivingMind + Step-Shuffled", float(arms2["living_mind_stressed_step_shuffled"]["overall_acc"]) * 100.0, C_SLATE),
        ("LLM: Gemma-3-4B (MC6)", float(t16["gemma3_4b"]["mc6_acc"]) * 100.0, C_GRAY),
        ("LLM: Qwen3-4B (MC6)", float(t16["qwen3_4b"]["mc6_acc"]) * 100.0, C_TEAL),
        (f"LivingMind Soft-Gated ({noise_deg_2:.0f}°, WTA)", float(arms2["living_mind_stressed_soft_gated"]["overall_acc"]) * 100.0, C_NAVY),
    ]
    ya = np.arange(len(rows_a))
    ax1.axvline(100.0 / 6.0, color=C_CRIMSON, linestyle=":", lw=1.1, alpha=0.8, zorder=1)
    ax1.axvline(static_soft, color=C_BLUE, linestyle="--", lw=1.25, alpha=0.90, zorder=2)

    for yi, (lbl, val, col) in enumerate(rows_a):
        is_hero = yi == len(rows_a) - 1
        ax1.barh(yi, val, height=0.66, color=col, alpha=0.93, edgecolor="white", lw=0.7, zorder=3)
        pct_ret = 100.0 * val / static_soft
        txt = f"{val:.2f}% ({pct_ret:.1f}% of static)" if is_hero else f"{val:.2f}%"
        ax1.text(
            val + 1.5,
            yi,
            txt,
            va="center",
            ha="left",
            fontsize=6.9,
            color=C_NAVY if is_hero else "#1E293B",
            fontweight="bold" if is_hero else "normal",
        )

    # Place callout strictly to the RIGHT of the dashed static-argmax vertical line (x >= 78) so it NEVER obscures x = 75.56!
    oa2 = arms2["living_mind_stressed_soft_gated"]["oscillator_audit"]
    w2 = arms2["living_mind_stressed_soft_gated"]["wire_algebraic_identities"]
    h2a = f2["holm3"]["H2a_stressed_living_mind_wta_beats_all4_blackbox_llms_IUT"]
    ax1.text(
        78.5,
        0.15,
        f"Stressed C0 Body:\n"
        f"• M_fast={m_fast_2} ({occ_pct_2:.0f}% full), {noise_deg_2:.0f}° noise\n"
        f"• Recall 1-lit: {oa2['recall_single_lit_rate']*100:.1f}% ({oa2['recall_races']})\n"
        f"• 0-argmax WTA: {oa2['wta_single_lit_rate']*100:.1f}% ({oa2['wta_abstain_count']} abst.)\n"
        f"• {POSTHOC_FINDINGS_D16_WTA_EXACT_MATCH[0]}/{POSTHOC_FINDINGS_D16_WTA_EXACT_MATCH[1]} exact ({POSTHOC_FINDINGS_D16_WTA_NEAR_TIE_FLIPS} near-ties*)\n"
        f"• H2a/b/c PASS (p={_fmt_p(float(h2a['p_holm']))})\n"
        f"• Noether≤{float(arms2['living_mind_stressed_soft_gated']['max_noether_norm_err']):.1e}\n"
        f"• SO(64) det≤{float(w2['max_det_err']):.1e}",
        va="bottom",
        ha="left",
        fontsize=6.25,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F0F9FF", "edgecolor": C_SKY, "alpha": 0.96},
        zorder=4,
    )
    ax1.text(100.0 / 6.0 + 0.9, -0.68, "Chance (16.7%)", fontsize=6.4, color=C_CRIMSON, va="bottom")
    ax1.text(static_soft + 1.4, 6.85, f"Static argmax\n({static_soft:.2f}%)", fontsize=6.5, color=C_BLUE, va="center", fontweight="bold")
    ax1.set_yticks(ya)
    ax1.set_yticklabels([r[0] for r in rows_a], fontsize=7.5)
    ax1.set_xlim(0, 152)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylim(-0.78, len(rows_a) - 0.25)
    ax1.set_xlabel("Held-Out Test Accuracy (%, N = 180)")
    ax1.set_title("A. Stressed Living Mind Transplant\n(EXP-NEXT-16 F2: O(24)→SO(64), 0-argmax)")
    ax1.grid(True, axis="x", alpha=0.25, linestyle="--")

    # --- Panel B: Family 3 Deep Stacked Multitasking (depth = 1, 2, 3 & All) ---
    f3 = d16["family3_deep_stacked_multitasking"]
    bd = f3["by_depth_means"]
    ov3 = f3["overall_means"]
    h3a = f3["holm3"]["H3a_stacked_push_pop_beats_nopush_all_depths"]
    n_ep3 = int(f3["n_episodes"])
    fp_pct3 = float(f3["fp_outer_write_rate"]) * 100.0

    cats_b = ["Depth 1\n(D2→D3)", "Depth 2\n(D1,D2→D3)", "Depth 3\n(D1,D2,D3→D1)", "All Depths\n(H3a)"]
    s_pp = [float(bd["1"]["push_pop"]) * 100.0, float(bd["2"]["push_pop"]) * 100.0, float(bd["3"]["push_pop"]) * 100.0, float(ov3["push_pop"]) * 100.0]
    s_np = [float(bd["1"]["nopush"]) * 100.0, float(bd["2"]["nopush"]) * 100.0, float(bd["3"]["nopush"]) * 100.0, float(ov3["nopush"]) * 100.0]
    s_ab = [float(bd["1"]["abelian"]) * 100.0, float(bd["2"]["abelian"]) * 100.0, float(bd["3"]["abelian"]) * 100.0, float(ov3["abelian"]) * 100.0]
    s_id = [float(bd["1"]["identity"]) * 100.0, float(bd["2"]["identity"]) * 100.0, float(bd["3"]["identity"]) * 100.0, float(ov3["identity"]) * 100.0]

    xb = np.arange(len(cats_b))
    wb = 0.20
    ax2.bar(xb - 1.5 * wb, s_pp, width=wb, color=C_NAVY, edgecolor="white", lw=0.6, label="Live Push/Pop (Non-Abelian)", zorder=3)
    ax2.bar(xb - 0.5 * wb, s_np, width=wb, color=C_CRIMSON, edgecolor="white", lw=0.6, label="No-Push Ablation", zorder=3)
    ax2.bar(xb + 0.5 * wb, s_ab, width=wb, color=C_ORANGE, edgecolor="white", lw=0.6, label="Abelian SO(2)¹² Stacked", zorder=3)
    ax2.bar(xb + 1.5 * wb, s_id, width=wb, color=C_LGRAY, edgecolor=C_SLATE, lw=0.6, label="Identity (R=I) Stacked", zorder=3)

    for i in range(len(cats_b)):
        ax2.text(xb[i] - 1.5 * wb, s_pp[i] + 1.8, f"{s_pp[i]:.0f}%", ha="center", va="bottom",
                 fontsize=7.3, color=C_NAVY, fontweight="bold")
        ax2.text(xb[i] - 0.5 * wb + 0.04, s_np[i] + 2.0, f"{s_np[i]:.1f}%", ha="center", va="bottom",
                 fontsize=5.8, color=C_CRIMSON, fontweight="bold")

    ax2.text(
        0.50,
        0.97,
        f"{n_ep3} Cross-Sector Episodes | {fp_pct3:.0f}% FP Outer Writes | 0 Python Stack:\n"
        f"• H3a All Depths: {float(ov3['push_pop'])*100:.1f}% vs {float(ov3['nopush'])*100:.1f}% (+{float(h3a['mean_diff'])*100:.1f} pp, {h3a['wins']}/{h3a['ties']}/{h3a['losses']})\n"
        f"• H3b Deep d=2,3: {float(f3['deep_d23_means']['push_pop'])*100:.1f}% vs {float(f3['deep_d23_means']['nopush'])*100:.1f}% (No-Push) / {float(f3['deep_d23_means']['abelian'])*100:.1f}% (Ab.)\n"
        f"• p_holm = {_fmt_p(float(h3a['p_holm']))} | min pop cos = {float(f3['min_pop_outer_c0_restore_cos']):.6f}",
        transform=ax2.transAxes,
        va="top",
        ha="center",
        fontsize=6.35,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.23", "facecolor": "#ECFDF5", "edgecolor": C_TEAL, "alpha": 0.96},
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats_b, fontsize=7.3)
    ax2.set_ylim(0, 136)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Resumed Outer-Task Accuracy (%)")
    ax2.set_title("B. Deep Stacked Multitasking (d = 1..3)\n(Live metriplectic_push/pop_outer)")
    ax2.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=6.6)

    # --- Panel C: Clearly Delineated Confirmatory Dual-Task (seed=16000) | Exploratory Pilot (seed=15000) + R3 ---
    jd = f3["joint_dual_means"]
    p2_pil = dpil["pillar2_live_nested_interrupted_multitasking"]
    r3_16 = d16["r3_depth3_mid_thought_serialization"]
    r3_pil = dpil["pillar4_r3_mid_thought_serialization"]
    n_dist_pil = int(p2_pil["n_distractors_per_episode"])

    cats_c = [
        "H3c Joint Dual†\n(d=1..3, 25% FP)",
        "Distractor Surv.\n(3×Q_in/level)",
        f"Pilot Nested d=1\n({n_dist_pil} distractors)",
    ]
    xc = np.arange(len(cats_c))
    wc = 0.25
    hero_c = [float(jd["push_pop"]) * 100.0, float(f3["mean_episodic_distractor_survival"]) * 100.0, float(p2_pil["outer_task_nested_acc"]) * 100.0]
    np_c = [float(jd["nopush"]) * 100.0, np.nan, float(p2_pil["outer_task_nopush_ablation_acc"]) * 100.0]
    id_c = [float(jd["identity"]) * 100.0, np.nan, float(p2_pil["episodic_distractor_survival_rate_cos_gt_0_9"]) * 100.0]

    # Clear vertical divider separating Confirmatory EXP-NEXT-16 (left) from Exploratory Pilot (right)
    ax3.axvline(1.5, color="#64748B", linestyle="--", lw=1.1, zorder=1)
    ax3.text(0.50, 114.5, "Confirmatory\n(seed=16000)", ha="center", va="bottom", fontsize=6.6, color=C_NAVY, fontweight="bold")
    ax3.text(2.00, 114.5, "Exploratory Pilot\n(seed=15000)", ha="center", va="bottom", fontsize=6.6, color=C_SLATE, fontweight="bold")

    ax3.bar([xc[0] - wc, xc[1], xc[2] - wc], hero_c, width=wc, color=C_NAVY, edgecolor="white", lw=0.7, label="Live Push/Pop", zorder=3)
    ax3.bar([xc[0], xc[2]], [np_c[0], np_c[2]], width=wc, color=C_CRIMSON, edgecolor="white", lw=0.7, label="No-Push Ablation", zorder=3)
    ax3.bar([xc[0] + wc], [id_c[0]], width=wc, color=C_LGRAY, edgecolor=C_SLATE, lw=0.7, label="Identity (R=I)", zorder=3)
    ax3.bar([xc[2] + wc], [id_c[2]], width=wc, color=C_TEAL, edgecolor="white", lw=0.7, label="Pilot Dist. Surv.", zorder=3)

    ax3.text(xc[0] - wc, hero_c[0] + 1.8, f"{hero_c[0]:.1f}%", ha="center", va="bottom", fontsize=7.1, color=C_NAVY, fontweight="bold")
    ax3.text(xc[0], np_c[0] + 1.8, f"{np_c[0]:.1f}%", ha="center", va="bottom", fontsize=6.6, color=C_CRIMSON)
    ax3.text(xc[0] + wc, id_c[0] + 1.8, f"{id_c[0]:.1f}%", ha="center", va="bottom", fontsize=6.6, color=C_SLATE)

    ax3.text(xc[1], hero_c[1] + 1.8, f"{hero_c[1]:.1f}%", ha="center", va="bottom", fontsize=7.1, color=C_NAVY, fontweight="bold")
    ax3.text(xc[2] - wc, hero_c[2] + 1.8, f"{hero_c[2]:.1f}%", ha="center", va="bottom", fontsize=7.1, color=C_NAVY, fontweight="bold")
    ax3.text(xc[2], np_c[2] + 1.8, f"{np_c[2]:.1f}%", ha="center", va="bottom", fontsize=6.6, color=C_CRIMSON)
    ax3.text(xc[2] + wc, id_c[2] + 1.8, f"{id_c[2]:.1f}%", ha="center", va="bottom", fontsize=6.7, color=C_TEAL, fontweight="bold")

    oa3 = f3["oscillator_audit"]
    ax3.text(
        0.50,
        0.97,
        f"R3 Bit-Exact Depth-3 Mid-Thought Reboot (to_bytes/from_bytes):\n"
        f"• Confirmatory: {int(r3_16['n_depth3_mid_thought_reboots_verified'])}/20 folds @ depth-3 | {float(r3_16['serialized_mind_size_kb']):.1f} KB\n"
        f"• max|Δ state| = {float(r3_16['max_abs_state_diff_after_reboot']):.1f} | max|Δ post-pop| = {float(r3_16['max_abs_post_pop_readout_diff']):.1f}\n"
        f"• Pilot (d=1, unpinned): {int(r3_pil['n_mid_thought_reboots_verified'])}/20 | {float(r3_pil['serialized_mind_size_kb']):.2f} KB | {float(r3_pil['max_abs_state_diff_after_reboot']):.1f} diff\n"
        f"• F3 ODE: {int(oa3['primary_push_pop_total_ode_races']):,} races | {float(oa3['primary_push_pop_recall_single_lit_rate'])*100:.0f}% 1-lit ({int(oa3['primary_push_pop_wta_abstain_count'])} abst.)",
        transform=ax3.transAxes,
        va="top",
        ha="center",
        fontsize=6.2,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.23", "facecolor": "#FEFCE8", "edgecolor": C_ORANGE, "alpha": 0.96},
    )
    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats_c, fontsize=7.1)
    ax3.set_ylim(0, 162)
    ax3.set_yticks([0, 20, 40, 60, 80, 100])
    ax3.set_ylabel("Accuracy / Survival (%)")
    ax3.set_title("C. Dual-Task Score (H3c) &\nR3 Bit-Exact Depth-3 Reboot")
    ax3.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=6.5)

    fig.suptitle(
        "Confirmatory Stage S3 Living Mind Organ Transplant, Deep Stacked Multitasking & Bit-Exact R3 Serialization (EXP-NEXT-16)",
        fontsize=11.4,
        fontweight="bold",
        y=1.02,
    )
    wta_net_pp = float(arms2["living_mind_stressed_soft_gated"]["overall_acc"]) * 100.0 - static_soft
    surv_pct_3 = float(f3["mean_episodic_distractor_survival"]) * 100.0
    fig.text(
        0.5,
        -0.13,
        f"*Panel A WTA parity ({POSTHOC_FINDINGS_D16_WTA_EXACT_MATCH[0]}/{POSTHOC_FINDINGS_D16_WTA_EXACT_MATCH[1]} exact, "
        f"{POSTHOC_FINDINGS_D16_WTA_NEAR_TIE_FLIPS}/{POSTHOC_FINDINGS_D16_WTA_EXACT_MATCH[1]} near-tie flips, "
        f"margin {POSTHOC_FINDINGS_D16_WTA_MARGIN_RANGE[0]:.4f}–{POSTHOC_FINDINGS_D16_WTA_MARGIN_RANGE[1]:.4f}, "
        f"net {wta_net_pp:+.2f} pp) from FINDINGS_EXP_NEXT_16 v1.1.0 (R2 PASS). "
        f"†H3c = (H3a + survival)/2 (affine transform of H3a at {surv_pct_3:.0f}% survival).",
        ha="center",
        fontsize=7.15,
        color="#475569",
        style="italic",
    )
    save_fig(fig, "fig3_stressed_living_mind_transplant_and_stacked_r3")


# ---------------------------------------------------------------------------
# Figure 4: Clean (EXP-NEXT-15) vs. 25%-Noisy Action (EXP-NEXT-16) Raw-Prose
#           Ear Inside LivingMindS2Body & Native R_bg = I Transparency Scale
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    d15 = load_json("exp_next_15_multimodel_harvesting_results.json")
    dpil = load_json("stage_s3_living_mind_transplant_pilot.json")
    d16 = load_json("exp_next_16_stage_s3_living_mind_results.json")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(19.4, 6.2), gridspec_kw={"width_ratios": [1.16, 1.24, 0.96], "wspace": 0.48}
    )

    # --- Panel A: Clean Raw-Prose Discovery (EXP-NEXT-15 F1 + Pilot Pillar 3) ---
    f1_15 = d15["family1_raw_prose_operator_discovery"]
    m1_15 = f1_15["means"]
    inv1_15 = f1_15["invariants"]
    p3_pil = dpil["pillar3_raw_prose_ear_curing_d433_harness"]
    n_st15 = int(f1_15["n_unseen_stories_total"])
    n_st_pil = int(p3_pil["n_unseen_long_stories"])
    h1a_15 = f1_15["holm3"]["H1a_prose_gated_vs_ungated_and_f1"]

    arms_a: List[Tuple[str, float, float | None, str]] = [
        ("Identity (R = I)", float(m1_15["identity"]) * 100.0, float(m1_15["deep_identity"]) * 100.0, C_LGRAY),
        ("Coupled Base-Fiber (Thm 4b)", float(m1_15["coupled"]) * 100.0, None, C_PINK),
        ("Ungated Prose ZeroNN", float(m1_15["ungated"]) * 100.0, None, C_CRIMSON),
        ("Abelian Prose SO(2)⁸", float(m1_15["abelian"]) * 100.0, None, C_ORANGE),
        ("Order-Shuffled (same R_gated)", float(m1_15["order_shuf"]) * 100.0, float(m1_15["deep_order_shuf"]) * 100.0, C_SLATE),
        (f"Pilot LivingMind Ear (N={n_st_pil})", float(p3_pil["living_mind_filler_gated_acc"]) * 100.0, None, C_TEAL),
        (f"Gated Prose ZeroNN (N={n_st15})", float(m1_15["gated"]) * 100.0, float(m1_15["deep_gated"]) * 100.0, C_NAVY),
    ]
    ya = np.arange(len(arms_a))
    for yi, (lbl, va, vd, col) in enumerate(arms_a):
        is_hero = yi >= len(arms_a) - 2
        if vd is not None:
            ax1.barh(yi + 0.17, va, height=0.32, color=col, alpha=0.93, edgecolor="white", lw=0.6,
                     label="All (T=512–1,024)" if yi == len(arms_a) - 1 else None, zorder=3)
            ax1.barh(yi - 0.17, vd, height=0.32, color=col, alpha=0.38, edgecolor=col, lw=1.0, hatch="///",
                     label="Deep (T=1,024)" if yi == len(arms_a) - 1 else None, zorder=3)
            ax1.text(va + 1.5, yi + 0.17, f"{va:.1f}%", va="center", ha="left", fontsize=6.9,
                     color=C_NAVY if is_hero else "#1E293B", fontweight="bold" if is_hero else "normal")
            ax1.text(vd + 1.5, yi - 0.17, f"{vd:.1f}%", va="center", ha="left", fontsize=6.6,
                     color=C_NAVY if is_hero else C_SLATE, fontweight="bold" if is_hero else "normal")
        else:
            ax1.barh(yi, va, height=0.52, color=col, alpha=0.92, edgecolor="white", lw=0.6, zorder=3)
            ax1.text(va + 1.5, yi, f"{va:.1f}%", va="center", ha="left", fontsize=7.0,
                     color=C_TEAL if yi == len(arms_a) - 2 else "#1E293B", fontweight="bold" if is_hero else "normal")

    ax1.text(
        0.98,
        0.04,
        f"Clean Actions (η=0.0) + 90% Jittered Fillers:\n"
        f"• min F1 = {float(f1_15['min_fold_op_f1']):.4f} | all-filler FP = {int(f1_15['all_filler_fp'])}\n"
        f"• Gap ratio: S₃ {float(f1_15['mean_s3_disp_gap_ratio']):.1f}× | D₄ {float(f1_15['mean_d4_disp_gap_ratio']):.1f}×\n"
        f"• Base drift: {float(inv1_15['max_base_drift_gated']):.1e} (joint O(24): {float(inv1_15['joint_o24_diag_max_base_drift']):.2e})\n"
        f"• Pilot Body: {float(p3_pil['living_mind_filler_gated_acc'])*100:.0f}% vs Ung {float(p3_pil['living_mind_ungated_acc'])*100:.0f}% / Ab {float(p3_pil['living_mind_abelian_acc'])*100:.0f}%\n"
        f"• H1a/b/c ALL {h1a_15['wins']}/{h1a_15['ties']}/{h1a_15['losses']} (p_holm={_fmt_p(float(h1a_15['p_holm']))})",
        transform=ax1.transAxes,
        va="bottom",
        ha="right",
        fontsize=6.5,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F0F9FF", "edgecolor": C_SKY, "alpha": 0.96},
    )
    ax1.set_yticks(ya)
    ax1.set_yticklabels([a[0] for a in arms_a], fontsize=7.5)
    ax1.set_xlim(0, 126)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylim(-0.62, len(arms_a) - 0.30)
    ax1.set_xlabel("Unseen Paraphrased Story Accuracy (%)")
    ax1.set_title("A. Clean Raw-Prose Ear (η = 0.0)\n(EXP-NEXT-15 F1 & Pilot Pillar 3)")
    ax1.grid(True, axis="x", alpha=0.25, linestyle="--")
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=6.7)

    # --- Panel B: 25%-Noisy Raw-Prose Ear Live Inside LivingMindS2Body (EXP-NEXT-16 F4) ---
    f4_16 = d16["family4_noisy_prose_living_mind"]
    m4_16 = f4_16["means"]
    h4a = f4_16["holm3"]["H4a_noisy_prose_living_mind_gated_vs_ungated_and_f1"]
    h4b = f4_16["holm3"]["H4b_noisy_prose_living_mind_gated_vs_abelian_and_shuf_IUT"]
    h4c = f4_16["holm3"]["H4c_noisy_prose_deep_1024_vs_identity_and_ungated_IUT"]
    eta_f4 = float(f4_16["action_noise_eta"])
    fill_f4 = float(f4_16["filler_frac"]) * 100.0
    n_st16 = int(f4_16["n_unseen_stories"])
    n_fld16 = int(f4_16["n_folds"])

    arms_b: List[Tuple[str, float, float | None, str]] = [
        ("LivingMind + Identity (R=I)", float(m4_16["identity"]) * 100.0, float(m4_16["deep_identity"]) * 100.0, C_LGRAY),
        ("LivingMind + Abelian SO(2)⁸", float(m4_16["abelian"]) * 100.0, None, C_ORANGE),
        ("LivingMind + Ungated", float(m4_16["ungated"]) * 100.0, float(m4_16["deep_ungated"]) * 100.0, C_CRIMSON),
        ("LivingMind + Order-Shuffled", float(m4_16["order_shuf"]) * 100.0, None, C_SLATE),
        (f"LivingMind + Filler Gate\n({eta_f4*100:.0f}% Noisy Actions, WTA)", float(m4_16["gated"]) * 100.0, float(m4_16["deep_gated"]) * 100.0, C_NAVY),
    ]
    yb = np.arange(len(arms_b))
    for yi, (lbl, va, vd, col) in enumerate(arms_b):
        is_hero = yi == len(arms_b) - 1
        if vd is not None:
            ax2.barh(yi + 0.17, va, height=0.33, color=col, alpha=0.93, edgecolor="white", lw=0.6,
                     label=f"All {n_st16} Stories (T=512–1,024)" if is_hero else None, zorder=3)
            ax2.barh(yi - 0.17, vd, height=0.33, color=col, alpha=0.36, edgecolor=col, lw=1.0, hatch="///",
                     label=f"Deep {n_st16 // 2} Stories (T=1,024)" if is_hero else None, zorder=3)
            ax2.text(va + 1.5, yi + 0.17, f"{va:.2f}%", va="center", ha="left", fontsize=7.1,
                     color=C_NAVY if is_hero else "#1E293B", fontweight="bold" if is_hero else "normal")
            ax2.text(vd + 1.5, yi - 0.17, f"{vd:.2f}%", va="center", ha="left", fontsize=6.8,
                     color=C_NAVY if is_hero else C_SLATE, fontweight="bold" if is_hero else "normal")
        else:
            ax2.barh(yi, va, height=0.52, color=col, alpha=0.92, edgecolor="white", lw=0.6, zorder=3)
            ax2.text(va + 1.5, yi, f"{va:.2f}%", va="center", ha="left", fontsize=7.1, color="#1E293B")

    h4b_ab = float(h4b["subtests"]["gated_vs_abelian"]["mean_diff"]) * 100.0
    h4c_id = float(h4c["subtests"]["deep_gated_vs_identity"]["mean_diff"]) * 100.0
    n_f4_pass = sum(1 for h in f4_16["holm3"].values() if h["passed"])
    n_f4_tot = len(f4_16["holm3"])
    max_f4_pholm = max(float(h["p_holm"]) for h in f4_16["holm3"].values())
    ax2.text(
        0.98,
        0.04,
        f"{eta_f4*100:.0f}% Uniform Action Noise (η={eta_f4:.2f}) + {fill_f4:.0f}% Fillers:\n"
        f"• min_fold_op_F1 = {float(f4_16['min_fold_op_f1']):.4f} (S₃ & D₄, {n_fld16}/{n_fld16} folds)\n"
        f"• All-filler FP = {int(f4_16['all_filler_fp'])} (exact 0)\n"
        f"• H4a vs Ungated: +{float(h4a['mean_diff'])*100:.2f} pp ({h4a['wins']}/{h4a['ties']}/{h4a['losses']})\n"
        f"• H4b vs Shuf / Ab: +{float(h4b['mean_diff'])*100:.2f} / +{h4b_ab:.2f} pp\n"
        f"• H4c Deep 1024: +{float(h4c['mean_diff'])*100:.2f} Ung / +{h4c_id:.2f} ID\n"
        f"• {n_f4_pass}/{n_f4_tot} Holm-3 PASS (p_holm = {_fmt_p(max_f4_pholm)})",
        transform=ax2.transAxes,
        va="bottom",
        ha="right",
        fontsize=6.45,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ECFDF5", "edgecolor": C_TEAL, "alpha": 0.96},
    )
    ax2.set_yticks(yb)
    ax2.set_yticklabels([a[0] for a in arms_b], fontsize=7.5)
    ax2.set_xlim(0, 126)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(-0.62, len(arms_b) - 0.30)
    ax2.set_xlabel("Live LivingMindS2Body Zero-argmax WTA Accuracy (%)")
    ax2.set_title(f"B. {eta_f4*100:.0f}%-Noisy Raw-Prose Ear Live in Body\n(EXP-NEXT-16 F4, {n_st16} Unseen Stories)")
    ax2.grid(True, axis="x", alpha=0.25, linestyle="--")
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=6.6)

    # --- Panel C: Native R_bg = I Filler Transparency Scale & C0 Telemetry ---
    n_fill_16 = int(f4_16["total_native_r_bg_identity_filler_steps"])
    n_act_16 = int(f4_16["total_active_gauge_steps"])
    n_tot_16 = n_fill_16 + n_act_16
    n_fill_pil = int(p3_pil["total_native_r_bg_identity_filler_steps"])
    n_act_pil = int(p3_pil["total_active_gauge_steps"])
    n_tot_pil = n_fill_pil + n_act_pil

    xc = np.arange(2)
    wc = 0.34
    ax3.bar(xc - wc / 2, [n_fill_pil, n_fill_16], width=wc, color=C_SKY, edgecolor=C_BLUE, lw=0.9,
            label=r"Native $R_{\mathrm{bg}}=I$ Filler Steps", zorder=3)
    ax3.bar(xc + wc / 2, [n_act_pil, n_act_16], width=wc, color=C_NAVY, edgecolor="white", lw=0.7,
            label=r"Active $SO(64)$ Gauge Steps", zorder=3)
    ax3.set_yscale("log")

    ax3.text(xc[0] - wc / 2, n_fill_pil * 1.18, f"{n_fill_pil:,}\n({100*n_fill_pil/n_tot_pil:.2f}%)",
             ha="center", va="bottom", fontsize=6.7, color=C_BLUE, fontweight="bold")
    ax3.text(xc[0] + wc / 2, n_act_pil * 1.18, f"{n_act_pil:,}\n({100*n_act_pil/n_tot_pil:.2f}%)",
             ha="center", va="bottom", fontsize=6.7, color=C_NAVY, fontweight="bold")
    ax3.text(xc[1] - wc / 2, n_fill_16 * 1.18, f"{n_fill_16:,}\n({100*n_fill_16/n_tot_16:.2f}%)",
             ha="center", va="bottom", fontsize=6.7, color=C_BLUE, fontweight="bold")
    ax3.text(xc[1] + wc / 2, n_act_16 * 1.18, f"{n_act_16:,}\n({100*n_act_16/n_tot_16:.2f}%)",
             ha="center", va="bottom", fontsize=6.7, color=C_NAVY, fontweight="bold")

    oa4 = f4_16["oscillator_audit"]
    inv4 = f4_16["invariants"]
    ax3.text(
        0.50,
        0.97,
        f"Live LivingMindS2Body F4 Telemetry:\n"
        f"• Primary ODE races: {int(oa4['primary_gated_total_ode_races']):,}\n"
        f"• Recall 1-lit: {float(oa4['primary_gated_recall_single_lit_rate'])*100:.1f}% ({int(oa4['primary_gated_recall_races'])}/{n_st16})\n"
        f"• 0-argmax WTA 1-lit: {float(oa4['primary_gated_wta_single_lit_rate'])*100:.1f}% ({int(oa4['primary_gated_wta_abstain_count'])} abst.)\n"
        f"• SO(64) orth={float(inv4['max_orth_err']):.1e} | det={float(inv4['max_det_err']):.1e}\n"
        f"• Noether err={float(inv4['max_noether_norm_err']):.1e} | Ab={float(inv4['max_abelian_comm']):.1e}",
        transform=ax3.transAxes,
        va="top",
        ha="center",
        fontsize=6.35,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.23", "facecolor": "#FEFCE8", "edgecolor": C_ORANGE, "alpha": 0.96},
    )
    ax3.set_xticks(xc)
    ax3.set_xticklabels([f"Stage S3 Pilot\n({n_st_pil} Stories, η=0)", f"EXP-NEXT-16 F4\n({n_st16} Stories, η={eta_f4:.2f})"], fontsize=7.5)
    ax3.set_ylim(200, 1.5e7)
    ax3.set_ylabel("Transported Story Clauses (Log Scale)")
    ax3.set_title("C. Native R_bg = I Scale &\nPhysical C0 Oscillator Telemetry")
    ax3.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=6.8)

    fig.suptitle(
        "Zero-Backprop Raw-Prose Ear Curing d433: Clean (EXP-NEXT-15) to 25%-Noisy Live Oscillator Body (EXP-NEXT-16)",
        fontsize=11.4,
        fontweight="bold",
        y=1.02,
    )
    save_fig(fig, "fig4_noisy_raw_prose_living_mind_ear")


def main() -> None:
    configure_style()
    print("Generating Paper 6 (v1.2.0) publication figures (300-DPI PNG + SVG)...")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Done! All 4 figures saved in ./figures/.")


if __name__ == "__main__":
    main()
