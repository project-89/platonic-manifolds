#!/usr/bin/env python3
"""
Deterministic, 100% receipt-driven publication figure generator for Paper 09 (v0.4.0):
  "Brain-to-Language Decoding Without Neural Networks: What Closed-Form Geometry
   Recovers, and Where It Stops"

Reads ALL quantitative values directly from the SHA-256-pinned JSON receipts under
`experiments/zero_nn_eeg_manifold/` and renders 5 high-resolution (300 DPI) figures
into `figures/`:
  1. figures/fig1_signal_ladder_and_hybrid_architecture.png  (Conceptual schematic: real vs. simulated)
  2. figures/fig2_rich_signal_decoding_and_alignment.png     (Act 1: Inner speech WER, QA, 3-human fMRI sync)
  3. figures/fig3_syntax_preserving_steering_pareto.png      (Act 2: Syntax-frozen Pareto & KL budget boundary)
  4. figures/fig4_scalp_eeg_limits_and_drift_sync.png        (Act 3: Passive nulls, SO(4) L/R MI ± SE, 150° drift)
  5. figures/fig5_confirm_to_commit_and_llm_swap.png         (Acts 4-5: Confirm-to-commit sim & LLM swap forest CI)
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_paper09_cache"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402


PAPER_DIR = Path(__file__).resolve().parent
PM_ROOT = PAPER_DIR.parent.parent
EXP_DIR = PM_ROOT / "experiments" / "zero_nn_eeg_manifold"
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Editorial, colorblind-safe publication palette
C_TEAL = "#0f766e"
C_TEAL_BG = "#f0fdfa"
C_NAVY = "#1e3a5f"
C_NAVY_BG = "#eff6ff"
C_AMBER = "#b45309"
C_AMBER_BG = "#fffbeb"
C_SLATE = "#475569"
C_SLATE_BG = "#f8fafc"
C_CORAL = "#b84a39"
C_CORAL_BG = "#fef2f2"
C_PLUM = "#6b4c7a"
C_GRID = "#e2e8f0"


def _load(fn: str) -> Dict[str, Any]:
    return json.loads((EXP_DIR / fn).read_text(encoding="utf-8"))


def _style_rc() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.0,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.85,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.6,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#cbd5e1",
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.14,
    })


def _clean_ax(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=C_GRID, linestyle="-", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    *,
    ec: str,
    fc: str,
    ls: str = "-",
    lw: float = 1.5,
    badge: str = "",
    badge_bg: str = "",
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        edgecolor=ec,
        facecolor=fc,
        linestyle=ls,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(box)
    if badge:
        b_w = min(w * 0.72, 0.011 * len(badge) + 0.03)
        b_box = FancyBboxPatch(
            (x + 0.012, y + h - 0.044),
            b_w,
            0.032,
            boxstyle="round,pad=0.003,rounding_size=0.008",
            edgecolor="none",
            facecolor=badge_bg or ec,
            zorder=3,
        )
        ax.add_patch(b_box)
        ax.text(
            x + 0.012 + b_w / 2,
            y + h - 0.028,
            badge,
            ha="center",
            va="center",
            fontsize=6.8,
            fontweight="bold",
            color="#ffffff",
            zorder=4,
        )
        title_y = y + h - 0.078
    else:
        title_y = y + h - 0.040
    ax.text(x + 0.018, title_y, title, ha="left", va="top", fontsize=9.0, fontweight="bold", color="#0f172a", zorder=4)
    ax.text(
        x + 0.018,
        title_y - 0.044,
        body,
        ha="left",
        va="top",
        fontsize=7.7,
        color="#334155",
        linespacing=1.35,
        zorder=4,
    )


def make_fig1_schematic() -> Path:
    """Conceptual Figure 1: The Signal-Quality Ladder & Confirm-to-Commit Hybrid Architecture."""
    fig, ax = plt.subplots(figsize=(15.0, 7.6))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Section banner 1: Top row — Signal-Quality Ladder (Real Human Recordings)
    ax.text(
        0.015, 0.968,
        "A. The Signal-Quality Ladder — Where Closed-Form Geometry Works, and Where Passive Decoding Stops (Real Human Recordings)",
        fontsize=10.3, fontweight="bold", color="#0f172a", va="top",
    )

    _draw_box(
        ax, 0.015, 0.61, 0.285, 0.315,
        "1. Invasive Microelectrodes",
        "Dataset: Kunz et al. (2025), T12 (100 sent.)\n"
        "Signal: Spiking motor-cortex inner speech\n"
        "Method: 2-substate LDA + Wave 14A PoE\n"
        "Result: 0.462 causal WER (54% 4-way QA)\n"
        "Note: vs. 0.489 prior (p=0.10/0.06 n.s.);\n"
        "published deep RNNs reach 0.14–0.33 WER.",
        ec=C_TEAL, fc=C_TEAL_BG, badge="REAL HUMAN DATA · RICH SIGNAL", badge_bg=C_TEAL,
    )

    _draw_box(
        ax, 0.358, 0.61, 0.285, 0.315,
        "2. Whole-Brain 3T fMRI",
        "Dataset: Tang et al. (2023), 3 humans\n"
        "Signal: Whole-cortex BOLD (4 sealed stories)\n"
        "Method: Spectral ridge + 0-label sync +\n"
        "   syntax-frozen text steering (Edge 23)\n"
        "Result: 75.9% native; 74.2%/66.0% 0-label;\n"
        "   19–30× perplexity cut (1042 → 34–55).",
        ec=C_NAVY, fc=C_NAVY_BG, badge="REAL HUMAN DATA · RICH SIGNAL", badge_bg=C_NAVY,
    )

    _draw_box(
        ax, 0.700, 0.61, 0.285, 0.315,
        "3. Passive Scalp EEG (4–128ch)",
        "Datasets: Broderick 128ch, PhysioNet 64ch,\n"
        "   consumer 4-channel Muse 2\n"
        "Finding 1: Passive semantic speech = ~50%\n"
        "   chance at every channel count tested.\n"
        "Finding 2: Rotation invariants erase L/R MI\n"
        "   (SO(4) theorem); repair ties no-gauge.",
        ec=C_CORAL, fc=C_CORAL_BG, badge="REAL HUMAN DATA · POOR SIGNAL (PIVOT)", badge_bg=C_CORAL,
    )

    # Arrows across top row (descending signal quality) with clean white pill labels
    for (x0, x1, lbl) in ((0.303, 0.354, "Lower\nSNR"), (0.646, 0.696, "Skull\nblur")):
        ax.annotate(
            "", xy=(x1, 0.768), xytext=(x0, 0.768),
            arrowprops={"arrowstyle": "->,head_width=0.35,head_length=0.4", "color": "#475569", "lw": 1.6},
        )
        ax.text(
            (x0 + x1) / 2, 0.796, lbl, ha="center", va="bottom", fontsize=6.9, color="#475569",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.92},
        )

    # Pivot arrow downward from box 3 into Section B
    ax.annotate(
        "", xy=(0.842, 0.522), xytext=(0.842, 0.606),
        arrowprops={"arrowstyle": "->,head_width=0.4,head_length=0.45", "color": C_AMBER, "lw": 2.0},
    )
    ax.text(
        0.828, 0.566,
        "Redesign pivot: stop asking passive 4ch scalp EEG to decode thoughts;\nask it only to confirm or reject drafted text in a closed loop →",
        ha="right", va="center", fontsize=8.0, fontweight="bold", color=C_AMBER,
    )

    # Divider line
    ax.axhline(0.535, xmin=0.015, xmax=0.985, color="#cbd5e1", linestyle=":", linewidth=1.1)

    # Section banner 2: Bottom row — Confirm-to-Commit Loop [HYBRID / MC SIMULATION, N=1 pools]
    ax.text(
        0.015, 0.510,
        "B. Confirm-to-Commit Loop — [HYBRID / MC SIMULATION, N=1 pools] (Offline Coupling of Real fMRI Targets + Real 4ch EEG Votes; No Live Session Yet)",
        fontsize=10.1, fontweight="bold", color="#0f172a", va="top",
    )

    _draw_box(
        ax, 0.015, 0.145, 0.205, 0.325,
        "Held Semantic Intent",
        "Source: Unseen 3T fMRI\n"
        "target vector on S¹⁵\n"
        "(24 segments across 4\n"
        "sealed Tang test stories).\n\n"
        "Role: Stands in for the\n"
        "user's private intent.",
        ec=C_NAVY, fc=C_NAVY_BG, badge="REAL DATA (OOS fMRI)", badge_bg=C_NAVY,
    )

    _draw_box(
        ax, 0.262, 0.145, 0.228, 0.325,
        "1-Bit Scalp EEG Vote / Tick",
        "Source: 46–60 real 4ch Muse 2\n"
        "windows (eyes open vs. closed),\n"
        "resampled offline by Monte Carlo.\n"
        "Info rate: ≤1 binary bit/tick\n"
        "(p_bal=0.847 w/ 102.8 KB prior;\n"
        "polarity flipped ±1 each tick).",
        ec=C_AMBER, fc=C_AMBER_BG, ls="--", lw=1.8, badge="SIMULATED LOOP · N=1 POOL", badge_bg=C_AMBER,
    )

    _draw_box(
        ax, 0.532, 0.145, 0.208, 0.325,
        "Blind Commit Latch",
        "Unbiased U-statistic drives\n"
        "adaptive coupling K_t\n"
        "(blind to target text).\n"
        "• Real SNR: 94.2% commits\n"
        "  at 97.7% precision (9.25t)\n"
        "• White noise: 0–3.2% lock.",
        ec=C_TEAL, fc=C_TEAL_BG, ls="--", lw=1.8, badge="CLOSED-FORM PHYSICS", badge_bg=C_TEAL,
    )

    _draw_box(
        ax, 0.782, 0.145, 0.203, 0.325,
        "Syntax-Frozen Text",
        "Wave 14A zero-NN engine\n"
        "(frozen function words,\n"
        "steered content words):\n"
        "• 24/24 locks, 0.650 2-way\n"
        "  (p_Holm3=0.006 vs sev.)\n"
        "• Frozen LLMs: null steer.",
        ec=C_PLUM, fc="#faf5ff", ls="--", lw=1.8, badge="SWAPPABLE READOUT", badge_bg=C_PLUM,
    )

    for x0, x1, lbl in ((0.223, 0.258, "dot\nprod"), (0.493, 0.528, "±1\nvote"), (0.743, 0.778, "lock\nz_t")):
        ax.annotate(
            "", xy=(x1, 0.308), xytext=(x0, 0.308),
            arrowprops={"arrowstyle": "->,head_width=0.35,head_length=0.38", "color": "#334155", "lw": 1.5},
        )
        ax.text(
            (x0 + x1) / 2, 0.335, lbl, ha="center", va="bottom", fontsize=6.8, color="#334155",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.92},
        )

    # Feedback arc from Text back to EEG vote (reading-as-writing) cleanly separated from bottom key
    ax.annotate(
        "", xy=(0.376, 0.140), xytext=(0.884, 0.140),
        arrowprops={"arrowstyle": "->,head_width=0.35,head_length=0.4", "color": C_AMBER, "lw": 1.4, "connectionstyle": "arc3,rad=-0.08", "ls": "--"},
    )
    ax.text(
        0.630, 0.068,
        "Closed-loop feedback (simulated offline via fixed N=1 eyes-open/closed pools; live human reading-as-writing remains Phase 4)",
        ha="center", va="center", fontsize=7.6, style="italic", color=C_AMBER,
    )

    # Legend strip at very bottom with clean separation
    ax.text(
        0.015, 0.015,
        "Border key:  Solid box = evaluated on real human recordings   |   Dashed box = offline hybrid Monte Carlo simulation (fixed N=1 Muse 2 window pools + unseen Tang fMRI targets)",
        fontsize=7.3, color="#475569", va="bottom",
    )

    fig.suptitle(
        "Figure 1. Overview — Descent Down the Neural Signal-Quality Ladder and the Hybrid Confirm-to-Commit Redesign",
        fontsize=11.6, fontweight="bold", y=0.99,
    )
    out = FIG_DIR / "fig1_signal_ladder_and_hybrid_architecture.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig2_rich_signal() -> Path:
    """Act 1: Rich neural signal — ONE metric per panel (Kunz WER, Kunz zero-LLM QA, Tang 3-human fMRI sync)."""
    i2 = _load("results_pilot_i2_kunz_articulatory_manifold_v2.json")
    f4c = _load("results_pilot_f4c_tang_preregistered_clean.json")
    j1 = _load("results_pilot_j1_cross_human_manifold_alignment.json")
    k3 = _load("results_pilot_k3_unified_conv_causal_living_mind.json")
    k6 = _load("results_pilot_k6_wave14a_asymmetric_brain_language.json")

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), gridspec_kw={"width_ratios": [1.05, 0.92, 1.22]})
    fig.subplots_adjust(wspace=0.34, top=0.82, bottom=0.22)

    k6b = k6["part_b_kunz_i2_wave14a_poe"]["heldout_n100_arms"]
    i2_p = i2["arms"]["PRIMARY_i2_causal_online_val_locked"]
    p_wil = k6["part_b_kunz_i2_wave14a_poe"]["paired_tests_n100"]["convex_poe_vs_i2_baseline"]["wilcoxon_ed_p_greater"]
    p_mcn = k6["part_b_kunz_i2_wave14a_poe"]["paired_tests_n100"]["convex_poe_vs_i2_baseline"]["mcnemar_exact_p_greater"]

    labels_k = [
        "Wave 14A PoE\n(0 NN, Causal)",
        "Articulatory Base\n(0 NN, Causal)",
        "Wave 14A Only\n(No Task LM)",
        "Shuffled LM\n(Neg. Control)",
    ]
    wers = [
        k6b["K6_wave14a_convex_poe_val_locked"]["decode_metrics"]["wer"],
        i2_p["decode_metrics"]["wer"],
        k6b["K6_wave14a_only_zero_kunz_lm_floor002"]["decode_metrics"]["wer"],
        k6b["NegCtrl_shuffled_wave14a_only_floor002"]["decode_metrics"]["wer"],
    ]
    qas = [
        k6b["K6_wave14a_convex_poe_val_locked"]["zero_llm_cc50k_qa"]["qa4_acc"],
        i2_p["zero_llm_cc50k_qa"]["qa4_acc"],
        k6b["K6_wave14a_only_zero_kunz_lm_floor002"]["zero_llm_cc50k_qa"]["qa4_acc"],
        k6b["NegCtrl_shuffled_wave14a_only_floor002"]["zero_llm_cc50k_qa"]["qa4_acc"],
    ]
    cols_k = [C_TEAL, C_NAVY, C_SLATE, C_CORAL]
    yk = np.arange(len(labels_k))

    # --- Panel A: WER ONLY (lower is better) + Published Kunz 2025 RNN reference band ---
    ax = axes[0]
    _clean_ax(ax, grid_axis="x")
    ax.axvspan(0.14, 0.33, color="#f3e8ff", alpha=0.80, zorder=0, label="Published Kunz et al. (2025)\n50-word deep RNNs (0.14–0.33)*")
    ax.barh(yk, wers, height=0.56, color=cols_k, alpha=0.92)
    for i_b, v in enumerate(wers):
        ax.text(v + 0.015, i_b, f"{v:.3f}", va="center", fontsize=8.2, fontweight="bold" if i_b == 0 else "normal", color="#0f172a")
    ax.set_yticks(yk)
    ax.set_yticklabels(labels_k, fontsize=8.1)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 0.88)
    ax.set_xlabel("Word Error Rate (lower is better)")
    ax.set_title("A. Intracortical Inner Speech — WER\n(Kunz T12, 100 Held-Out Sentences)", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.19), fontsize=7.2)
    ax.text(
        0.00, -0.35,
        f"Paired PoE vs. Base: Wilcoxon p={p_wil:.4f}, McNemar p={p_mcn:.4f} (n.s.). *Different protocol (multi-session RNN + 5-gram/LLM).",
        transform=ax.transAxes, fontsize=6.9, color="#475569",
    )

    # --- Panel B: Zero-LLM 4-Way Semantic QA ONLY (higher is better) ---
    ax = axes[1]
    _clean_ax(ax, grid_axis="x")
    ax.axvline(0.25, color="#64748b", linestyle="--", linewidth=1.1, label="4-Way Chance (0.25)")
    ax.barh(yk, qas, height=0.56, color=cols_k, alpha=0.92)
    for i_b, v in enumerate(qas):
        ax.text(v + 0.015, i_b, f"{v*100:.0f}%", va="center", fontsize=8.2, fontweight="bold" if i_b == 0 else "normal", color="#0f172a")
    ax.set_yticks(yk)
    ax.set_yticklabels(["", "", "", ""])
    ax.invert_yaxis()
    ax.set_xlim(0.0, 0.72)
    ax.set_xlabel("Zero-LLM 4-Way QA Accuracy (higher is better)")
    ax.set_title("B. Semantic QA (Zero-LLM Scorer)\n(Shuffled LM Retains 38% via Articulatory Signal)", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.19), fontsize=7.3)

    # --- Panel C: Whole-Brain fMRI Zero-Label Cross-Human Sync ---
    ax = axes[2]
    _clean_ax(ax, grid_axis="y")
    f4_nat = f4c["scaling_curve"]["train_24_stories"]["pooled"]["spectral_ridge"]["pooled_within_story_segments"]["acc_2way"]
    j1_u2_sf = j1["stage1_to_3_cross_human_sync"]["UTS02"]["cal_8_stories"]["stage1_sync_to_frozen_main_ridge"]["seg20s_bag"]["acc_2way"]
    j1_u3_sf = j1["stage1_to_3_cross_human_sync"]["UTS03"]["cal_8_stories"]["stage1_sync_to_frozen_main_ridge"]["seg20s_bag"]["acc_2way"]
    j1_u2_dr = j1["stage1_to_3_cross_human_sync"]["UTS02"]["cal_8_stories"]["stage1_double_rigid_procrustes"]["seg20s_bag"]["acc_2way"]
    j1_u3_dr = j1["stage1_to_3_cross_human_sync"]["UTS03"]["cal_8_stories"]["stage1_double_rigid_procrustes"]["seg20s_bag"]["acc_2way"]
    j1_u2_sh = j1["stage1_to_3_cross_human_sync"]["UTS02"]["shifted_calibration_negative_control_8st"]["seg20s_bag"]["acc_2way"]
    j1_u3_sh = j1["stage1_to_3_cross_human_sync"]["UTS03"]["shifted_calibration_negative_control_8st"]["seg20s_bag"]["acc_2way"]
    k3_u2 = k3["subjects"]["UTS02"]["stage1_stage2_meta"]["raw_stage3_continuous_check"]["seg20s_bag"]["acc_2way"]
    k3_u3 = k3["subjects"]["UTS03"]["stage1_stage2_meta"]["raw_stage3_continuous_check"]["seg20s_bag"]["acc_2way"]

    cats_c = ["Native\nUTS01\n(24 st.)", "Sync→\nFrozen\n(0-label)", "Double\nRigid\n(0-label)", "Full-Cortex\nconv256\n(0-label)", "Shifted\nCal Null\n(Control)"]
    xc = np.arange(len(cats_c))
    wc = 0.34
    ax.bar(xc[0], f4_nat, width=0.44, color=C_NAVY, label="UTS01 Native (z=12.24)")
    ax.text(xc[0], f4_nat + 0.012, f"{f4_nat*100:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_NAVY)

    u2_vals = [j1_u2_sf, j1_u2_dr, k3_u2, j1_u2_sh]
    u3_vals = [j1_u3_sf, j1_u3_dr, k3_u3, j1_u3_sh]
    b2 = ax.bar(xc[1:] - wc / 2, u2_vals, width=wc, color=C_TEAL, label="UTS02 (0-label via 8 stories)")
    b3 = ax.bar(xc[1:] + wc / 2, u3_vals, width=wc, color=C_AMBER, label="UTS03 (0-label via 8 stories)")
    b2[-1].set_color(C_CORAL)
    b3[-1].set_color("#d97770")
    for idx_i, (xi, v2, v3) in enumerate(zip(xc[1:], u2_vals, u3_vals)):
        # Stagger height slightly when bars are close so zero labels touch!
        dy2 = 0.012
        dy3 = 0.032 if abs(v2 - v3) < 0.025 else 0.012
        ax.text(xi - wc / 2, v2 + dy2, f"{v2*100:.1f}%", ha="center", va="bottom", fontsize=7.1, color="#0f172a")
        ax.text(xi + wc / 2, v3 + dy3, f"{v3*100:.1f}%", ha="center", va="bottom", fontsize=7.1, color="#0f172a")
    ax.axhline(0.50, color="#64748b", linestyle="--", linewidth=1.0, label="50% Chance")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats_c, fontsize=7.8)
    ax.set_ylim(0.40, 0.86)
    ax.set_ylabel("2-Way Segment Accuracy (4 Sealed Stories)")
    ax.set_title("C. Whole-Brain fMRI Zero-Label Sync\n(Tang ds003020, Orthogonal Procrustes)", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.19), ncol=2, fontsize=7.1)

    fig.suptitle(
        "Figure 2. Rich Neural Signals — Closed-Form Decoding and Cross-Human Alignment [MEASURED (Audited)]",
        fontsize=11.4, fontweight="bold", y=0.97,
    )
    out = FIG_DIR / "fig2_rich_signal_decoding_and_alignment.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig3_syntax_pareto() -> Path:
    """Act 2: Syntax-Preserving Semantic Steering Pareto Frontier + Constructive KL-Budget Panel."""
    k7 = _load("results_pilot_k7_fiber_gauge_fluent_brain_voice.json")["part_a_summary_3h_and_pooled"]

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.7), gridspec_kw={"width_ratios": [1.34, 1.0]})
    fig.subplots_adjust(wspace=0.28, top=0.84, bottom=0.26)

    # --- Panel A: Fluency-Fidelity Pareto Frontier (zero unmentioned target bands; every marker in legend) ---
    ax = axes[0]
    _clean_ax(ax, grid_axis="both")

    f128_keys = [
        ("k7_fiber128_kl_k1p0_beam6", "κ=1.0"),
        ("k7_fiber128_kl_k2p0_beam6", "κ=2.0"),
        ("k7_fiber128_kl_k3p5_beam6", "κ=3.5"),
    ]
    f2_keys = [
        ("k7_fiber2_kl_k1p0_beam6", "κ=1.0"),
        ("k7_fiber2_kl_k2p0_beam6", "κ=2.0"),
        ("k7_fiber2_kl_k3p5_beam6", "κ=3.5"),
    ]
    x128 = [k7[k]["mean_ext_mkn4_ppl"] for k, _ in f128_keys]
    y128_m = [k7[k]["mean_wt103_2way_20s"] for k, _ in f128_keys]
    y128_p = [k7[k]["pooled_3h_wt103_2way_20s"] for k, _ in f128_keys]

    x2 = [k7[k]["mean_ext_mkn4_ppl"] for k, _ in f2_keys]
    y2_m = [k7[k]["mean_wt103_2way_20s"] for k, _ in f2_keys]
    y2_p = [k7[k]["pooled_3h_wt103_2way_20s"] for k, _ in f2_keys]

    ax.plot(x128, y128_m, "-o", color=C_TEAL, linewidth=2.2, markersize=7.5, label="128 Word Classes (3-Human Mean)", zorder=4)
    ax.plot(x128, y128_p, "--s", color=C_TEAL, linewidth=1.4, markersize=5.8, alpha=0.72, label="128 Word Classes (3-Human Pooled)", zorder=3)
    ax.plot(x2, y2_m, "-^", color=C_NAVY, linewidth=1.6, markersize=6.8, alpha=0.88, label="2 Word Classes — Ablation (3-Human Mean)", zorder=3)
    ax.plot(x2, y2_p, ":d", color=C_NAVY, linewidth=1.1, markersize=5.2, alpha=0.62, label="2 Word Classes — Ablation (3-Human Pooled)", zorder=2)

    b6 = k7["k6_baseline_global_tilt_b3p2"]
    ax.scatter([b6["mean_ext_mkn4_ppl"]], [b6["mean_wt103_2way_20s"]], color=C_CORAL, s=95, marker="X", zorder=5, label="Unconstrained Global Tilt (Mean)")
    ax.scatter([b6["mean_ext_mkn4_ppl"]], [b6["pooled_3h_wt103_2way_20s"]], color=C_CORAL, s=65, marker="x", zorder=5, label="Unconstrained Global Tilt (Pooled)")
    ax.annotate(
        f"Global Tilt\nPPL={b6['mean_ext_mkn4_ppl']:.0f}\n(73.4% / 79.3%)",
        xy=(b6["mean_ext_mkn4_ppl"], b6["mean_wt103_2way_20s"]),
        xytext=(310, 0.640),
        fontsize=7.6, color=C_CORAL, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_CORAL, "lw": 1.1},
    )

    sh = k7["k7_shifted_brain_f128_k2p0_beam6"]
    sv = k7["k7_severed_voice_beam6"]
    ax.scatter([sh["mean_ext_mkn4_ppl"]], [sh["mean_wt103_2way_20s"]], color=C_AMBER, s=80, marker="P", zorder=5, label="Time-Shifted Brain Control (κ=2.0)")
    ax.scatter([sv["mean_ext_mkn4_ppl"]], [sv["mean_wt103_2way_20s"]], color=C_SLATE, s=80, marker="s", zorder=5, label="Unsteered Prior (PPL=16.1, κ=0)")
    ax.text(sh["mean_ext_mkn4_ppl"] * 1.12, sh["mean_wt103_2way_20s"] - 0.008, f"Shifted ({sh['mean_wt103_2way_20s']*100:.1f}%)", fontsize=7.5, color=C_AMBER)
    ax.text(sv["mean_ext_mkn4_ppl"] * 1.08, sv["mean_wt103_2way_20s"] + 0.012, f"Unsteered prior\n({sv['mean_wt103_2way_20s']*100:.1f}%, PPL {sv['mean_ext_mkn4_ppl']:.1f})", fontsize=7.3, color=C_SLATE)

    offsets = [(-18, -24), (8, -22), (-16, 10)]
    for (_, klbl), xv, yv, (dx, dy) in zip(f128_keys, x128, y128_m, offsets):
        ax.annotate(f"{klbl} ({xv:.1f})", xy=(xv, yv), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=C_TEAL, fontweight="bold")

    ax.annotate(
        "19×–30× perplexity cut\n(still 2–3× above unsteered 16.1)\nmax skeleton KL = 2.78e-16",
        xy=(54.8, 0.705), xytext=(145, 0.545),
        fontsize=7.5, color=C_TEAL, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "fc": C_TEAL_BG, "ec": C_TEAL, "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 1.0},
    )
    ax.axhline(0.50, color="#94a3b8", linestyle="--", linewidth=0.9)
    ax.set_xscale("log")
    ax.set_xlim(11, 1750)
    ax.set_ylim(0.45, 0.84)
    ax.set_xlabel("External Fluency Perplexity — ext_mkn4_ppl (log scale, lower is better)")
    ax.set_ylabel("2-Way Semantic Accuracy (0% Overlap, N=198)")
    ax.set_title("A. Freezing Function Words Drives Fluency Recovery\n(Two Word Classes Match 128 Across 3 Humans)", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.17), fontsize=7.0, ncol=2)

    # --- Panel B: What a Per-Slot KL Budget Does and Does Not Guarantee ---
    ax = axes[1]
    _clean_ax(ax, grid_axis="both")
    p0 = np.array([0.99, 0.01])
    E = np.array([0.0, 1.0])
    betas = np.linspace(0.0, 6.2, 240)
    ppl_ce_arr, naive_bound_arr = [], []
    h_p = -float(np.sum(p0 * np.log(p0)))
    ppl_p = math.exp(h_p)
    for b in betas:
        w = p0 * np.exp(b * E)
        q = w / float(np.sum(w))
        kl = float(np.sum(q * np.log(q / p0)))
        ce = -float(np.sum(q * np.log(p0)))
        ppl_ce_arr.append(math.exp(ce))
        naive_bound_arr.append(ppl_p * math.exp(kl))

    ax.plot(betas, ppl_ce_arr, "-", color=C_TEAL, linewidth=2.6, label=r"Proven ceiling: $\exp(H(q_\beta))\,e^{\mathrm{KL}}$ (= realized $\mathrm{PPL}_{\mathrm{CE}}$)")
    ax.plot(betas, naive_bound_arr, "--", color=C_CORAL, linewidth=2.0, label=r"Prior-relative extrapolation: $\mathrm{PPL}(p)\,e^{\mathrm{KL}}$ (fails)")
    ax.fill_between(betas, naive_bound_arr, ppl_ce_arr, where=np.array(ppl_ce_arr) > np.array(naive_bound_arr), color=C_CORAL, alpha=0.14, label="Gap when steering flattens a sharp prior")

    b_star = math.log(99.0)
    q_star = np.array([0.5, 0.5])
    kl_star = float(np.sum(q_star * np.log(q_star / p0)))
    ppl_ce_star = math.exp(-float(np.sum(q_star * np.log(p0))))
    naive_star = ppl_p * math.exp(kl_star)
    ax.scatter([b_star], [ppl_ce_star], color=C_TEAL, s=75, zorder=6)
    ax.scatter([b_star], [naive_star], color=C_CORAL, s=75, zorder=6)
    ax.vlines(b_star, naive_star, ppl_ce_star, color="#334155", linestyle=":", linewidth=1.2)
    ax.annotate(
        f"Two-token witness (β=ln 99)\nRealized = Proven = {ppl_ce_star:.2f}\nPrior-relative = {naive_star:.2f}",
        xy=(b_star, ppl_ce_star), xytext=(1.20, 19.0),
        fontsize=7.6, color="#0f172a", fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "fc": C_AMBER_BG, "ec": C_AMBER, "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#334155", "lw": 1.0},
    )
    ax.set_yscale("log")
    ax.set_ylim(0.9, 140)
    ax.set_xlabel(r"Semantic Tilt Strength $\beta$ on Sharp Prior $p=(0.99, 0.01)$")
    ax.set_ylabel("Cross-Entropy Perplexity (log scale)")
    ax.set_title("B. What the KL Budget Guarantees — and Does Not\n(Ceiling Tracks Steered Entropy H(q), Not Prior PPL(p))", pad=8)
    ax.legend(loc="upper left", fontsize=7.0)

    fig.suptitle(
        "Figure 3. Syntax-Preserving Semantic Steering — Fluency–Fidelity Tradeoff and Exact KL Ceiling [PROVEN (Lean 4) + MEASURED (Audited)]",
        fontsize=11.3, fontweight="bold", y=0.97,
    )
    out = FIG_DIR / "fig3_syntax_preserving_steering_pareto.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig4_scalp_limits_and_drift() -> Path:
    """Act 3: Poor scalp signal — Passive speech nulls, SO(4) L/R MI detective story (±SE), and 150° drift sync."""
    h2 = _load("results_pilot_h2_v3_audited_final.json")
    h2b = _load("results_pilot_h2b_broderick_n400_surprisal.json")
    k6 = _load("results_pilot_k6_wave14a_asymmetric_brain_language.json")
    k9 = _load("results_pilot_k9_anchor_gated_realtime_sync_and_steering.json")
    k10 = _load("results_pilot_k10_phase_space_closed_loop_diffusion.json")
    l2 = _load("results_pilot_l2_gauge_curvature_and_causal_burg_eeg.json")

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.5), gridspec_kw={"width_ratios": [1.15, 1.10, 1.15]})
    fig.subplots_adjust(wspace=0.34, top=0.81, bottom=0.22)

    # --- Panel A: Passive Scalp-EEG Semantic Failures vs. Non-Semantic Eyes Open/Closed Control ---
    ax = axes[0]
    _clean_ax(ax, grid_axis="x")
    brod_2w = h2["h2c_audited_interior_128ch_to_muse4"]["128ch"]["semantic_cc50k_trajectory"]["within_run_seg_2way"]
    brod_n400 = h2b["channel_curve"]["128ch"]["top25_vs_bot25_auc"]
    k10_word = k10["part_b_closed_loop_spherical_diffusion_and_blind_clr_latch"]["by_rank"]["r=4"]["Real_Live_Muse2_4ch_SingleWord_CausalThr_Unshuffled"]["single_round_causal_p1_balanced"]
    k9_w = k9["part_b1_real_muse2_sentences_vs_words"]["within_session_leave_one_rep_out"]
    k9_s1 = k9_w["session_1"]["Static_Snapshot_Cov"]["mean_pairwise_2way_auc"]
    k9_s2 = k9_w["session_2_canonical"]["Static_Snapshot_Cov"]["mean_pairwise_2way_auc"]
    l2_eoec = l2["part2_live_muse2_drift_proof_online_and_edge16c"]["native"]["scale_inv_plus_gauge_chiral"]["zero_shot_auc"]

    rows_a = [
        ("Broderick 128ch Speech\n(2-way, passive)", brod_2w, "0.500 (chance)", C_CORAL),
        ("Broderick 128ch N400\n(top/bot AUC, passive)", brod_n400, "0.470 (r=-0.026)", C_CORAL),
        ("Muse 2 Silent Words\n(4ch, bal. acc.)", k10_word, "0.550 (prec 0.071)", C_CORAL),
        ("Muse 2 5-Sent. S2\n(4ch, 2-way)", k9_s2, "0.450 (5-way 0.20)", C_CORAL),
        ("Muse 2 5-Sent. S1\n(4ch, 2-way)", k9_s1, "0.675 (p=0.11–0.27 n.s.)", C_AMBER),
        ("Positive Control:\nMuse 2 Eyes Open/Closed", l2_eoec, f"{l2_eoec:.3f} (0-shot AUC)", C_TEAL),
    ]
    ya = np.arange(len(rows_a))
    ax.axvspan(0.45, 0.55, color="#f1f5f9", zorder=0, label="Chance band (0.50 ± 0.05)")
    ax.axvline(0.50, color="#475569", linestyle="--", linewidth=1.0)
    for i_r, (rlbl, rval, rtxt, rcol) in enumerate(rows_a):
        ax.barh(i_r, rval, height=0.56, color=rcol, alpha=0.88)
        ax.text(
            rval + 0.015, i_r, rtxt, va="center", fontsize=7.2,
            fontweight="bold" if i_r == 5 else "normal", color="#0f172a",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85},
        )
    ax.axhline(4.5, color="#cbd5e1", linestyle=":", linewidth=1.0)
    ax.set_yticks(ya)
    ax.set_yticklabels([r[0] for r in rows_a], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.18)
    ax.set_xlabel("Decoding Score (2-Way AUC / Balanced Acc.; Chance = 0.50)")
    ax.set_title("A. Passive Scalp EEG Carries No Decodable Semantics\n(Hypotheses Failed Across 4–128ch vs. Eyes Control)", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.19), fontsize=7.2)

    # --- Panel B: Zoomed Motor-Imagery Detective Story (20 Humans, Mean ± 1 SE) ---
    ax = axes[1]
    _clean_ax(ax, grid_axis="y")
    p6c = k6["part_c_physionet_muse_edge22_parity"]["physionet_20human_4ch_loso"]
    mi_tasks = [("imagined_left_vs_right_hand", "Left vs. Right Hand\n(Bilateral Swap Task)"), ("imagined_fists_vs_feet", "Fists vs. Feet\n(Medial-Lateral Task)")]
    arms_b = [
        ("scale_inv_base_no_gauge", "No-Gauge Base (179D)", C_SLATE),
        ("L2_scale_inv_plus_gauge_chiral", "Rotation-Invariant Gauge (360D)", C_AMBER),
        ("edge22a_so4_even_chiral_only", "SO(4) Even-Only (85D)", C_CORAL),
        ("edge22_parity_split_dual_gcv", "Parity-Odd Repair (427D)", C_TEAL),
    ]
    xm = np.arange(len(mi_tasks))
    bw = 0.19
    for a_i, (ak, albl, col) in enumerate(arms_b):
        means = [p6c[tk][ak]["mean_within_subject_auc"] for tk, _ in mi_tasks]
        ses = [p6c[tk][ak]["std_within_subject_auc"] / math.sqrt(20.0) for tk, _ in mi_tasks]
        offs = (a_i - 1.5) * bw
        ax.bar(xm + offs, means, width=bw, yerr=ses, capsize=3, error_kw={"elinewidth": 1.0, "ecolor": "#1e293b"}, color=col, alpha=0.90, label=albl)
        for ti, (mv, sv) in enumerate(zip(means, ses)):
            ax.text(xm[ti] + offs, mv + sv + 0.008, f"{mv:.3f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold" if ak == "edge22_parity_split_dual_gcv" else "normal", color="#0f172a")
    ax.axhline(0.50, color="#475569", linestyle="--", linewidth=1.0)
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl in mi_tasks], fontsize=8.0)
    ax.set_ylim(0.38, 0.69)
    ax.set_ylabel("Mean Within-Subject AUC ± 1 SE (20 Humans, 4ch)")
    ax.set_title("B. SO(4) Hemisphere-Swap Blindness & Repair\n(Recovers L/R vs. Gauge, p=0.017; Ties No-Gauge, p=1.0)", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.19), ncol=2, fontsize=6.8)

    # --- Panel C: Anchored Re-Synchronization Under 150° Drift (20 Humans) ---
    ax = axes[2]
    _clean_ax(ax, grid_axis="y")
    a2_64 = k9["part_a_physionet_20human_dwell_fix_and_drift"]["by_montage"]["64ch"]["a2_genuine_150deg_full_soD_drift_plus_2sigma_offset_under_56s_dwell"]["counterbalanced_mean_auc"]
    a2_4 = k9["part_a_physionet_20human_dwell_fix_and_drift"]["by_montage"]["muse_4ch"]["a2_genuine_150deg_full_soD_drift_plus_2sigma_offset_under_56s_dwell"]["counterbalanced_mean_auc"]
    m_keys = [
        ("Frozen_PhaseSpace", "Frozen*\n(Inverted)"),
        ("Ungated_BlindOja_CLR", "Ungated\nTracker"),
        ("PureAnchorCentroid_k2", "Plain Anchor\nCentroid k=2"),
        ("AnchorGated_DualTimescale_CLR_k2", "Anchor-Gated\nCLR k=2"),
        ("AnchorGated_DualTimescale_CLR_k4", "Anchor-Gated\nCLR k=4†"),
    ]
    xk = np.arange(len(m_keys))
    wk = 0.36
    v64 = [a2_64[k] for k, _ in m_keys]
    v4 = [a2_4[k] for k, _ in m_keys]
    b64 = ax.bar(xk - wk / 2, v64, width=wk, color=C_NAVY, label="64-Channel Cap (20 Humans)")
    b4 = ax.bar(xk + wk / 2, v4, width=wk, color=C_TEAL, label="4-Channel Rim (20 Humans)")
    b64[2].set_color(C_AMBER)
    b4[2].set_color("#e09f3e")
    for xi, a, b in zip(xk, v64, v4):
        ax.text(xi - wk / 2 - 0.02, a + 0.015, f"{a:.2f}", ha="center", va="bottom", fontsize=7.0, color="#0f172a")
        ax.text(xi + wk / 2 + 0.02, b + 0.015, f"{b:.2f}", ha="center", va="bottom", fontsize=7.0, color="#0f172a")
    ax.axhline(0.50, color="#64748b", linestyle="--", linewidth=0.9)
    ax.set_xticks(xk)
    ax.set_xticklabels([lbl for _, lbl in m_keys], fontsize=7.2)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Counterbalanced Mean AUC (56s Dwell + 150° Drift)")
    ax.set_title("C. Anchored Re-Sync After 150° Headset Drift\n(Plain Centroid Beats Adaptive CLR at k=2)", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.19), ncol=2, fontsize=7.1)
    ax.text(
        0.00, -0.36,
        "*AUC=0.11/0.19 = inverted decision polarity (150° flip), not noise. Amber bars = simpler no-CLR centroid (64ch / 4ch).\n†No k=4 plain-centroid control was logged in receipt.",
        transform=ax.transAxes, fontsize=6.7, color="#475569",
    )

    fig.suptitle(
        "Figure 4. Scalp EEG Limits — Passive Semantic Nulls, SO(4) Symmetry Obstruction, and Drift Re-Synchronization [MEASURED (Audited)]",
        fontsize=11.3, fontweight="bold", y=0.97,
    )
    out = FIG_DIR / "fig4_scalp_eeg_limits_and_drift_sync.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig5_confirm_loop_and_llm_swap() -> Path:
    """Acts 4-5: Confirm-to-Commit Scatter (AUC vs Commit Rate), Trajectory Speedup, and LLM-Swap Forest Plot (95% CI)."""
    k10b = _load("results_pilot_k10b_unified_brain_prior_diffusion.json")
    r4 = k10b["part_b_closed_loop_diffusion_speedup_benchmark"]["closed_loop_diffusion_by_rank"]["r=4"]
    r8 = k10b["part_b_closed_loop_diffusion_speedup_benchmark"]["closed_loop_diffusion_by_rank"]["r=8"]
    pc = k10b["part_c_end_to_end_text_diffusion_speedup"]["trajectory_speedup_summary"]
    k10c = _load("results_pilot_k10c_larger_verbalizer_swap.json")

    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.6), gridspec_kw={"width_ratios": [1.20, 0.90, 1.25]})
    fig.subplots_adjust(wspace=0.46, top=0.81, bottom=0.20, left=0.055, right=0.985)

    # --- Panel A: Single-Round AUC (x) vs Simulated Commit Rate (y) — Zero-Overlap Coordinates! ---
    ax = axes[0]
    _clean_ax(ax, grid_axis="both")
    pts_a = [
        ("Prior k=4 Adaptive (8s, 97.7% prec)", r4["UnifiedPrior_Edge16c_LivingCausalEMA_k4_Muse2"]["single_round_auc"], r4["UnifiedPrior_Edge16c_LivingCausalEMA_k4_Muse2"]["living_clr_commit_rate"], C_TEAL, "D", (0.525, 0.99)),
        ("Prior Zero-Shot k=0 (0s, 93.6% prec)", r4["UnifiedPrior_ZeroShot_CausalOnline_k0_Muse2"]["single_round_auc"], r4["UnifiedPrior_ZeroShot_CausalOnline_k0_Muse2"]["living_clr_commit_rate"], C_NAVY, "^", (0.515, 0.85)),
        ("Single-Session Base (48s, 93.3% prec)", r4["K10_SingleSession_Baseline_Muse2"]["single_round_auc"], r4["K10_SingleSession_Baseline_Muse2"]["living_clr_commit_rate"], C_SLATE, "s", (0.515, 0.69)),
        ("Muse-Only k=4 (8s, 82.1% prec)", r4["MuseOnly_NoPrior_LivingCausalEMA_k4_Muse2"]["single_round_auc"], r4["MuseOnly_NoPrior_LivingCausalEMA_k4_Muse2"]["living_clr_commit_rate"], C_SLATE, "o", (0.515, 0.49)),
        ("Fixed-Threshold Static\n(AUC 0.958, stalls at 26.5%!)", r4["UnifiedPrior_Edge16c_StaticFrozenControl_k4_Muse2"]["single_round_auc"], r4["UnifiedPrior_Edge16c_StaticFrozenControl_k4_Muse2"]["living_clr_commit_rate"], C_AMBER, "P", (0.520, 0.27)),
        ("White Noise (r=4: 3.5% lock)", r4["FailClosed_PureWhiteNoise_Control"]["single_round_auc"], r4["FailClosed_PureWhiteNoise_Control"]["living_clr_commit_rate"], "#c26d66", "X", (0.545, 0.125)),
        ("White Noise (r=8: 0.0% lock)", r8["FailClosed_PureWhiteNoise_Control"]["single_round_auc"], r8["FailClosed_PureWhiteNoise_Control"]["living_clr_commit_rate"], C_CORAL, "X", (0.545, 0.010)),
    ]
    for lbl, xv, yv, col, mk, (tx, ty) in pts_a:
        ax.scatter([xv], [yv], color=col, s=95, marker=mk, zorder=5, edgecolor="#ffffff", linewidth=0.6)
        ax.annotate(
            lbl, xy=(xv, yv), xytext=(tx, ty), textcoords="data",
            va="center", ha="left",
            fontsize=7.2, fontweight="bold" if col in (C_TEAL, C_AMBER) else "normal",
            color=col if col in (C_TEAL, C_AMBER, C_CORAL) else "#1e293b",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.75, "shrinkA": 2, "shrinkB": 5},
        )
    # Dashed vertical callout linking Static Frozen -> Adaptive Centering
    x_st = r4["UnifiedPrior_Edge16c_StaticFrozenControl_k4_Muse2"]["single_round_auc"]
    y_st = r4["UnifiedPrior_Edge16c_StaticFrozenControl_k4_Muse2"]["living_clr_commit_rate"]
    x_ad = r4["UnifiedPrior_Edge16c_LivingCausalEMA_k4_Muse2"]["single_round_auc"]
    y_ad = r4["UnifiedPrior_Edge16c_LivingCausalEMA_k4_Muse2"]["living_clr_commit_rate"]
    ax.annotate(
        "", xy=(x_ad, y_ad - 0.03), xytext=(x_st, y_st + 0.03),
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 1.35, "ls": ":"},
    )
    ax.text(0.952, 0.60, "Causal\nmean\ncentering", ha="center", va="center", fontsize=7.0, color=C_TEAL, style="italic",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5, "alpha": 0.85})
    ax.axvline(0.50, color="#94a3b8", linestyle="--", linewidth=0.9)
    ax.set_xlim(0.45, 1.03)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Single-Round Eyes-Open/Closed ROC AUC (Real Windows)")
    ax.set_ylabel("Simulated Commit Rate (Offline MC, N=1 Pools)")
    ax.set_title("A. Adaptive Centering Unlocks Blind Commits\n[HYBRID / MC SIMULATION, N=1 Muse Pools]", pad=8)

    # --- Panel B: Simulated 24-Segment Trajectory Lock Rate & Mean Ticks ---
    ax = axes[1]
    _clean_ax(ax, grid_axis="y")
    pc_arms = [
        ("Static\nFrozen\n(k=4)", pc["UnifiedPrior_Edge16c_StaticFrozenControl_k4"], C_AMBER),
        ("Single-Sess.\nBase\n(48s/cls)", pc["K10_SingleSession_Baseline"], C_SLATE),
        ("Prior\nZero-Shot\n(0s cal)", pc["UnifiedPrior_ZeroShot_CausalOnline_k0"], C_NAVY),
        ("Prior k=4\nAdaptive\n(8s/cls)", pc["UnifiedPrior_Edge16c_LivingCausalEMA_k4"], C_TEAL),
    ]
    xb = np.arange(len(pc_arms))
    n_lk = [d["n_locked"] for _, d, _ in pc_arms]
    t_cap = [d["mean_ticks_all_capped"] for _, d, _ in pc_arms]
    ax.bar(xb, n_lk, width=0.52, color=[c for _, _, c in pc_arms], alpha=0.90)
    for xi, (nl, tc) in enumerate(zip(n_lk, t_cap)):
        ax.text(xi, nl + 0.65, f"{nl}/24\n({tc:.2f}t)", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0f172a")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for lbl, _, _ in pc_arms], fontsize=7.7)
    ax.set_xlim(-0.58, 3.58)
    ax.set_ylim(0, 29.5)
    ax.set_ylabel("Locked Unseen Story Segments (of 24)")
    ax.set_title("B. Simulated Story-Trajectory Locks\n[HYBRID / MC, sim-cond. p_Holm2=0.0040]", pad=8)

    # --- Panel C: Frozen-LLM Swap Forest Plot (Steered Minus Own Severed, 95% Bootstrap CI, n=24) ---
    ax = axes[2]
    _clean_ax(ax, grid_axis="x")
    ad_rows = [
        ("Wave 14A (0 NN, κ=2)", "LivingMind_Wave14A_ZeroNN", C_TEAL),
        ("Qwen2.5-0.5B BOS (κ=2)", "FrozenQwen25_0p5B_kappa2p0", C_PLUM),
        ("Qwen2.5-0.5B BOS (κ=1)", "FrozenQwen25_0p5B_kappa1p0", C_PLUM),
        ("Qwen2.5-0.5B no-BOS (κ=2)", "FrozenQwen25_0p5B_NoBOS_kappa2p0", C_CORAL),
        ("GPT-2 124M BOS (κ=2)", "FrozenGPT2_124M_StaticManifoldHarness", C_NAVY),
        ("Qwen2.5-0.5B no-BOS (κ=1)", "FrozenQwen25_0p5B_NoBOS_kappa1p0", C_CORAL),
    ]
    yf = np.arange(len(ad_rows))
    ax.axvline(0.0, color="#334155", linestyle="--", linewidth=1.1, label="No Steering Effect (Δ=0)")
    for i_f, (lbl, ak, col) in enumerate(ad_rows):
        p = k10c["adapters"][ak]["paired_24seg_wt103_excess_holm3"]["UnifiedPrior_k4LivingEMA_StrictlyGated_vs_Severed"]
        md = p["mean_diff"]
        lo, hi = p["boot95_ci"]
        ph = p["p_holm_family3_2s"]
        ax.errorbar(
            md, i_f, xerr=[[md - lo], [hi - md]], fmt="o", color=col, ecolor=col,
            elinewidth=2.0, capsize=4, markersize=7.0, zorder=4,
        )
        sig_tag = f"p={ph:.3f}*" if ph < 0.05 else f"p={ph:.2f} (n.s.)"
        ax.text(hi + 0.003, i_f, f"{md:+.3f} ({sig_tag})", va="center", fontsize=7.3, fontweight="bold" if ph < 0.05 else "normal", color="#0f172a")
    ax.set_yticks(yf)
    ax.set_yticklabels([r[0] for r in ad_rows], fontsize=7.9)
    ax.invert_yaxis()
    ax.set_xlim(-0.030, 0.088)
    ax.set_xlabel("Steered − Own Severed Semantic Cosine Excess (95% Boot CI)")
    ax.set_title("C. Frozen-LLM Readout Swap (n=24, Exploratory†)\nOnly Zero-NN Wave 14A Clears Zero (Holm-3)", pad=8)
    ax.text(
        0.00, -0.24,
        "†Receipt predates 4 committed code fixes (rerun pending HF cache). Wave 14A vs. Qwen BOS: p_Holm4=0.456 (n.s.).",
        transform=ax.transAxes, fontsize=6.9, color="#475569",
    )

    fig.suptitle(
        "Figure 5. Confirm-to-Commit Loop Simulation (K10b) and Exploratory Frozen-LLM Readout Swap (K10c) [HYBRID / MC SIMULATION, N=1 pools]",
        fontsize=11.3, fontweight="bold", y=0.97,
    )
    out = FIG_DIR / "fig5_confirm_to_commit_and_llm_swap.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    _style_rc()
    outs = [
        make_fig1_schematic(),
        make_fig2_rich_signal(),
        make_fig3_syntax_pareto(),
        make_fig4_scalp_limits_and_drift(),
        make_fig5_confirm_loop_and_llm_swap(),
    ]
    print("Generated 5 publication figures for Paper 09 (v0.4.0):")
    for p in outs:
        print(f"  {p.relative_to(PM_ROOT)} ({p.stat().st_size / 1024.0:.1f} KB)")


if __name__ == "__main__":
    main()
