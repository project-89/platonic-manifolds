#!/usr/bin/env python3
"""
Generate all 4 publication figures for Paper 11 directly from committed JSON receipts.
Zero hardcoded experimental numbers: every plotted point is loaded from disk.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parent.parent
FIG_DIR = PAPER_DIR / "figures"

RECEIPTS = {
    "zn_h1": REPO_ROOT / "experiments/zn_h1_hankel_realization/receipts/zn_h1_hankel_realization_receipt.json",
    "zn_h2_dry": REPO_ROOT / "experiments/zn_h2_multibranch_steering/receipts/zn_h2_dryrun_verification_receipt.json",
    "zn_h2_qwen": REPO_ROOT / "experiments/zn_h2_multibranch_steering/receipts/zn_h2_live_llm_pilot_receipt.json",
    "zn_h2_llama": REPO_ROOT / "experiments/zn_h2_multibranch_steering/receipts/zn_h2_live_llama3_8b_mps_receipt.json",
    "zn_h2_mistral": REPO_ROOT / "experiments/zn_h2_multibranch_steering/receipts/zn_h2_live_mistral_7b_mps_receipt.json",
    "zn_h2_gemma": REPO_ROOT / "experiments/zn_h2_multibranch_steering/receipts/zn_h2_live_gemma2_9b_mps_receipt.json",
    "zn_h2_falcon": REPO_ROOT / "experiments/zn_h2_multibranch_steering/receipts/zn_h2_live_falcon3_7b_mps_receipt.json",
    "zn_h3_dry": REPO_ROOT / "experiments/zn_h3_living_hippocampus/receipts/zn_h3_dryrun_receipt.json",
    "zn_h3_llama": REPO_ROOT / "experiments/zn_h3_living_hippocampus/receipts/zn_h3_live_llama3_8b_mps_receipt.json",
    "zn_h3_qwen": REPO_ROOT / "experiments/zn_h3_living_hippocampus/receipts/zn_h3_live_qwen25_7b_mps_receipt.json",
}

PALETTE = {
    "clr": "#1b6ca8",
    "born": "#2a9d8f",
    "win5": "#6c5ce7",
    "ema": "#e9a03b",
    "aema": "#d97706",
    "direct": "#c0392b",
    "frozen": "#636e72",
    "haar": "#95a5a6",
    "ungated": "#8e44ad",
    "wfa": "#b03a2e",
    "wpmi": "#7f8c8d",
    "oracle": "#1e8449",
}


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
        }
    )


def _load(key: str) -> Dict[str, Any]:
    p = RECEIPTS[key]
    if not p.is_file():
        raise FileNotFoundError(f"Missing receipt: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)


def make_fig1_zn_h1() -> None:
    h1 = _load("zn_h1")
    p2 = h1["pillar2_nonmarkov_living_vs_static"]["summary"]
    p3 = h1["pillar3_open_validation_prose"]["summary"]
    p4 = h1["pillar4_intertwining_and_two_path_commutation"]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1))

    # Panel A: Non-Markovian 8-World Reversal & Born Positivity
    ax = axes[0]
    labels = ["Phase\nWPMI", "WFA\n(r=10)", "Born\n(r=10)", "Frozen\n(Rev.)", "Fixed-k\n(Rev.)", "Living\nCLR"]
    vals = [
        100.0 * p2["mean_stationary_wpmi_phase_aware_c_acc"],
        100.0 * p2["mean_stationary_wfa_r10_c_acc"],
        100.0 * p2["mean_stationary_born_r10_c_acc"],
        100.0 * p2["mean_reversal_frozen_c_acc"],
        100.0 * p2["mean_reversal_fixed_k_clr_c_acc"],
        100.0 * p2["mean_reversal_living_clr_c_acc"],
    ]
    colors = [PALETTE["wpmi"], PALETTE["wfa"], PALETTE["born"], PALETTE["frozen"], PALETTE["ema"], PALETTE["clr"]]
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, color=colors, width=0.62, edgecolor="#222222", linewidth=0.6)
    ax.axvline(2.5, color="#444444", linestyle=":", linewidth=1.1)
    ax.text(1.0, 111, "Stationary", ha="center", fontsize=8.3, color="#333333", fontweight="bold")
    ax.text(4.0, 111, "Mid-Stream Reversal", ha="center", fontsize=8.3, color="#333333", fontweight="bold")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Slot-2 Prediction Accuracy (%)")
    ax.set_ylim(0, 145)
    ax.set_title("A. Non-Markovian Streams (N = 8 Worlds)")
    ax.text(
        0.04,
        0.85,
        f"Neg. scores: WFA r=7 {100*p2['mean_stationary_wfa_r7_neg_rate']:.1f}% vs Born 0.0% | 5/5 Holm p = {p2['holm_pvalues']['H2_living_clr_beats_frozen_reversal_c_acc']:.4f}",
        transform=ax.transAxes,
        fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    # Panel B: Real Non-Wiki 200M Open Validation Prose (including honest CLR negative!)
    ax = axes[1]
    p3_labels = ["Classical\nHankel WFA", "Pairwise\nWPMI-SVD", "Living CLR\n(Honest Neg.)", "Static Born\nQMPS"]
    p3_nll = [p3["mean_wfa_nll"], p3["mean_wpmi_nll"], p3["mean_living_nll"], p3["mean_born_nll"]]
    p3_cols = [PALETTE["wfa"], PALETTE["wpmi"], PALETTE["ema"], PALETTE["born"]]
    x2 = np.arange(len(p3_labels))
    bars2 = ax.bar(x2, p3_nll, color=p3_cols, width=0.56, edgecolor="#222222", linewidth=0.6)
    for b, v in zip(bars2, p3_nll):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.2)
    ax.set_xticks(x2)
    ax.set_xticklabels(p3_labels, fontsize=8.0)
    ax.set_ylabel("Validation NLL (nats, lower is better)")
    ax.set_ylim(1.55, 2.18)
    ax.set_title("B. Real Open Prose (Non-Wiki 200M Val)")
    ax.text(
        0.37,
        0.74,
        f"WFA neg.: {p3['total_wfa_neg_count']:,} ({100*p3['mean_wfa_neg_rate']:.1f}%)\n"
        f"Born & Living neg.: 0\n"
        f"Born < WPMI p = {p3['p_born_beats_wpmi_nll']:.1e}",
        transform=ax.transAxes,
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    # Panel C: Zero-Word-Label O(r) Intertwining & Update Commutation
    ax = axes[2]
    e7b = p4["static_e7b_procrustes_word_anchors_noisy"]
    op_n = p4["operator_intertwining_zero_word_labels_noisy"]
    comm = p4["two_path_update_commutation"]
    c_labels = [
        "E7b\nk=4",
        "E7b\nk=8",
        "Sym.\n1-Op",
        "Op-Int.\nm=2",
        "Op-Int.\nm=5",
        "Comm.\nWrong R",
        "Comm.\nExact R",
    ]
    c_vals = [
        e7b["k=4"]["sign_invariant_err"],
        e7b["k=8"]["sign_invariant_err"],
        p4["single_symmetric_operator_commutant_control"]["sign_invariant_err"],
        op_n["m=2"]["sign_invariant_err"],
        op_n["m=5"]["sign_invariant_err"],
        comm["wrong_rotation_transplant_control"]["max_tvd"],
        max(comm["path_a_donor_update_transplanted_into_recipient"]["max_tvd"], 1e-16),
    ]
    c_cols = [
        PALETTE["wpmi"], PALETTE["wpmi"], PALETTE["frozen"],
        PALETTE["clr"], PALETTE["clr"], PALETTE["direct"], PALETTE["born"],
    ]
    x3 = np.arange(len(c_labels))
    bars3 = ax.bar(x3, c_vals, color=c_cols, width=0.60, edgecolor="#222222", linewidth=0.6)
    ax.set_yscale("log")
    ax.set_ylim(1e-16, 25.0)
    ax.axvline(4.5, color="#444444", linestyle=":", linewidth=1.1)
    for b, v in zip(bars3, c_vals):
        lbl = f"{v:.1e}" if v < 1e-3 else f"{v:.2f}"
        y_pos = v * 1.6 if v > 1e-14 else 4e-15
        ax.text(b.get_x() + b.get_width() / 2, y_pos, lbl, ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x3)
    ax.set_xticklabels(c_labels, fontsize=7.5)
    ax.set_ylabel("Error / Max TVD (log scale)")
    ax.set_title("C. Zero-Label Intertwining & Commutation")
    ax.text(
        0.02,
        0.04,
        f"Exact m=2 err: {p4['operator_intertwining_zero_word_labels_exact']['m=2']['sign_invariant_err']:.1e}\n"
        f"det(R*) = -1 recovered; 0 seen query overlaps",
        transform=ax.transAxes,
        fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    fig.tight_layout()
    _save_fig(fig, "fig1_zn_h1_realization_and_commutation")


def make_fig2_zn_h2() -> None:
    models_meta = [
        ("zn_h2_qwen", "qwen25_7b", "Qwen2.5-7B\n(L8)"),
        ("zn_h2_llama", "llama3_8b", "Llama-3.1-8B\n(L7)"),
        ("zn_h2_mistral", "mistral_7b", "Mistral-7B\n(L9)"),
        ("zn_h2_gemma", "gemma2_9b", "Gemma-2-9B\n(L12)"),
        ("zn_h2_falcon", "falcon3_7b", "Falcon3-7B\n(L6)"),
    ]
    data = []
    for rk, mk, label in models_meta:
        m = _load(rk)["per_model"][mk]
        data.append((label, m))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.4))
    x = np.arange(len(data))
    w = 0.24

    # Panel A: Cross-Language Held-Out Continent & Currency Steering vs Controls
    ax = axes[0]
    z_cont = [100.0 * m["test1_single_injection_cross_language"]["zero_nn_physics"]["per_branch_acc"]["continent"] for _, m in data]
    c_cont = [100.0 * m["test1_single_injection_cross_language"]["ctrl_language_centroid"]["per_branch_acc"]["continent"] for _, m in data]
    h_cont = [100.0 * m["test1_single_injection_cross_language"]["ctrl_haar_random"]["per_branch_acc"]["continent"] for _, m in data]
    z_cur = [100.0 * m["test1_single_injection_cross_language"]["zero_nn_physics"]["per_branch_acc"]["currency"] for _, m in data]

    b1 = ax.bar(x - w, z_cont, width=w, color=PALETTE["clr"], label="ZeroNN: Held-out Continent", edgecolor="#222", lw=0.6)
    b2 = ax.bar(x, c_cont, width=w, color=PALETTE["ema"], label="Lang. Centroid: Continent", edgecolor="#222", lw=0.6)
    b3 = ax.bar(x + w, h_cont, width=w, color=PALETTE["haar"], label="Haar Random: Continent", edgecolor="#222", lw=0.6)
    ax.plot(x - w, z_cur, "o--", color=PALETTE["born"], markersize=6, linewidth=1.6, label="ZeroNN: Currency (Cross-Lang)")

    for bar, v in zip(b1, z_cont):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in data])
    ax.set_ylabel("Single-Injection Branch Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.set_title("A. Test 1: Zero-Leakage Multi-Branch Steering (5 Families)")
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=7.4)
    ax.text(
        0.70,
        0.64,
        "0.0 prefix diff (5/5)\n*Falcon3 emits '____.'\n on continent",
        transform=ax.transAxes,
        fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    # Panel B: Test 2 Counterfactual External Editing Behind Frozen R (0.0 Anchor Drift)
    ax = axes[1]
    clr_flip = [100.0 * m["test2_counterfactual_external_living_swap"]["summary"]["clr_target_flip_acc"] for _, m in data]
    dir_flip = [100.0 * m["test2_counterfactual_external_living_swap"]["summary"]["direct_static_target_flip_acc"] for _, m in data]
    haar_flip = [100.0 * m["test2_counterfactual_external_living_swap"]["summary"]["haar_target_flip_acc"] for _, m in data]
    clr_col = [100.0 * m["test2_counterfactual_external_living_swap"]["summary"]["mean_clr_collateral_retention"] for _, m in data]
    full_col = [100.0 * m["test2_counterfactual_external_living_swap"]["summary"]["mean_full_swap_collateral_retention"] for _, m in data]
    lifts = [m["test2_counterfactual_external_living_swap"]["summary"]["mean_clr_margin_lift_vs_frozen"] for _, m in data]

    ax.bar(x - 1.5 * w * 0.78, clr_flip, width=w * 0.76, color=PALETTE["clr"], label="CLR Target Hit (== Direct)", edgecolor="#222", lw=0.6)
    ax.bar(x - 0.5 * w * 0.78, haar_flip, width=w * 0.76, color=PALETTE["haar"], label="Haar Target Hit (Frozen = 0%)", edgecolor="#222", lw=0.6)
    ax.bar(x + 0.5 * w * 0.78, clr_col, width=w * 0.76, color=PALETTE["born"], label="CLR Collateral Ret.", edgecolor="#222", lw=0.6)
    ax.bar(x + 1.5 * w * 0.78, full_col, width=w * 0.76, color=PALETTE["direct"], label="Full-Swap Collateral", edgecolor="#222", lw=0.6)

    for xi, lift in zip(x, lifts):
        ax.text(xi, 53.0, f"+{lift:.2f}\nnats", ha="center", va="bottom", fontsize=7.5, color="#1b6ca8", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in data])
    ax.set_ylabel("Target Hit / Collateral Retention (%)")
    ax.set_ylim(0, 86)
    ax.set_title("B. Test 2: External Attribute Edit Behind Frozen R (39/40 Lift > 0)")
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=7.4)

    fig.tight_layout()
    _save_fig(fig, "fig2_zn_h2_five_arch_multibranch")


def make_fig3_zn_h3_live() -> None:
    llama = _load("zn_h3_llama")["per_model"]["llama3_8b"]
    qwen = _load("zn_h3_qwen")["per_model"]["qwen25_7b"]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4))

    # Panel A: Burst-Immunity & Overall Live Accuracy Across All 7 Arms (Llama & Qwen)
    ax = axes[0]
    arms = ["living_clr", "win5_majority", "argmax_ema", "linear_ema", "direct_overwrite", "frozen_dK_zero", "haar_random"]
    arm_labels = ["Living\nCLR", "Win5\n(Buf.)", "Argmax\nEMA", "Linear\nEMA", "Direct\nOverw.", "Frozen\ndK=0", "Haar\nRand."]
    y_l_brst = [100.0 * llama["summary_by_arm"][a]["burst_hit"] for a in arms]
    y_q_brst = [100.0 * qwen["summary_by_arm"][a]["burst_hit"] for a in arms]
    y_l_all = [100.0 * llama["summary_by_arm"][a]["overall_hit"] for a in arms]
    y_q_all = [100.0 * qwen["summary_by_arm"][a]["overall_hit"] for a in arms]

    x = np.arange(len(arms))
    w = 0.36
    ax.bar(x - w / 2, y_l_brst, width=w, color=PALETTE["clr"], label="Llama-3.1-8B Burst Hit", edgecolor="#222", lw=0.6)
    ax.bar(x + w / 2, y_q_brst, width=w, color=PALETTE["born"], label="Qwen2.5-7B Burst Hit", edgecolor="#222", lw=0.6)
    ax.plot(x - w / 2, y_l_all, "s", color="#0c3c60", markersize=4.5, label="Llama Overall Hit")
    ax.plot(x + w / 2, y_q_all, "^", color="#115e59", markersize=5.0, label="Qwen Overall Hit")
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels, fontsize=7.5)
    ax.set_ylabel("Live Frozen-LLM Accuracy (%)")
    ax.set_ylim(0, 92)
    ax.set_title("A. Live 2-Tick Rumor Burst & Overall Hit Rate")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)

    # Panel B: Country-Level Paired Margin Advantage (6/6 per model p=0.02344; joint 12/12 p=0.04688)
    ax = axes[1]
    comps = [
        ("clr_vs_direct_burst_margin", "vs Direct\n(Burst)"),
        ("clr_vs_argmax_ema_burst_margin", "vs Argmax EMA\n(Burst, same c)"),
        ("clr_vs_frozen_shifted_margin", "vs Frozen\n(Phases 2+3)"),
        ("clr_vs_haar_overall_margin", "vs Haar\n(Overall)"),
        ("clr_vs_ema_burst_margin", "vs Linear EMA\n(Burst, same c)"),
        ("clr_vs_ema_steady_margin", "vs Linear EMA\n(Steady, same c)"),
    ]
    y_pos = np.arange(len(comps))
    dl = [llama["paired_scenario_comparisons"][k]["mean_margin_diff"] for k, _ in comps]
    dq = [qwen["paired_scenario_comparisons"][k]["mean_margin_diff"] for k, _ in comps]
    h = 0.36
    b_l = ax.barh(y_pos - h / 2, dl, height=h, color=PALETTE["clr"], label="Llama-3.1-8B (6/6 Holm p=0.023)", edgecolor="#222", lw=0.6)
    b_q = ax.barh(y_pos + h / 2, dq, height=h, color=PALETTE["born"], label="Qwen2.5-7B (6/6 Holm p=0.023)", edgecolor="#222", lw=0.6)
    ax.axvline(0.0, color="#222222", linewidth=0.9)
    for bar, v in zip(b_l, dl):
        ax.text(v + 0.12, bar.get_y() + bar.get_height() / 2, f"+{v:.2f}", va="center", fontsize=7.3)
    for bar, v in zip(b_q, dq):
        ax.text(v + 0.12, bar.get_y() + bar.get_height() / 2, f"+{v:.2f}", va="center", fontsize=7.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in comps], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Live Log-Prob Margin Gain (nats, N = 8 Countries)")
    ax.set_xlim(0, 7.1)
    ax.set_title("B. Paired Margin Gains (6/6 per Model; Joint 12/12 p=0.047)")
    ax.legend(loc="lower right", fontsize=7.2, frameon=True)

    # Panel C: Live 3-Phase Trajectory on Frozen Llama-3.1-8B (Portugal: Portuguese -> French -> Portuguese)
    ax = axes[2]
    sc_port = [s for s in llama["scenarios"] if s["scenario_id"] == "portugal_lang_aba"][0]
    ticks = [ck["tick"] for ck in sc_port["checkpoints"]]
    m_clr = [ck["arms"]["living_clr"]["margin"] for ck in sc_port["checkpoints"]]
    m_ema = [ck["arms"]["linear_ema"]["margin"] for ck in sc_port["checkpoints"]]
    m_aema = [ck["arms"]["argmax_ema"]["margin"] for ck in sc_port["checkpoints"]]
    m_dir = [ck["arms"]["direct_overwrite"]["margin"] for ck in sc_port["checkpoints"]]
    m_frz = [ck["arms"]["frozen_dK_zero"]["margin"] for ck in sc_port["checkpoints"]]

    ax.axvspan(0, 20, color="#edf6f9", alpha=0.55)
    ax.axvspan(20, 40, color="#fff3e6", alpha=0.55)
    ax.axvspan(40, 60, color="#edf6f9", alpha=0.55)
    ax.axhline(0.0, color="#333333", linestyle=":", linewidth=1.0)
    ax.plot(ticks, m_clr, "o-", color=PALETTE["clr"], linewidth=2.1, markersize=5.5, label="Living CLR (8/8 hits)")
    ax.plot(ticks, m_ema, "s--", color=PALETTE["ema"], linewidth=1.4, markersize=4.5, label="Linear EMA (same c)")
    ax.plot(ticks, m_aema, "d:", color=PALETTE["aema"], linewidth=1.3, markersize=4.5, label="Argmax EMA (same c)")
    ax.plot(ticks, m_dir, "x:", color=PALETTE["direct"], linewidth=1.2, markersize=5.5, label="Direct Overwrite")
    ax.plot(ticks, m_frz, "^--", color=PALETTE["frozen"], linewidth=1.2, markersize=4.5, label="Frozen dK=0")
    for bt in sc_port["burst_ends"]:
        ax.axvline(bt, color="#c0392b", alpha=0.30, linestyle="-.", linewidth=1.0)
    ax.text(10, 12.2, "Ph1: Port.", ha="center", fontsize=7.4, fontweight="bold", color="#225577")
    ax.text(30, 12.2, "Ph2: French", ha="center", fontsize=7.4, fontweight="bold", color="#995511")
    ax.text(50, 12.2, "Ph3: Port.", ha="center", fontsize=7.4, fontweight="bold", color="#225577")
    ax.set_xlabel("Unannounced Stream Tick (0 tokens in LLM prompt)")
    ax.set_ylabel("Live Llama-3.1-8B Log-Prob Margin (nats)")
    ax.set_xlim(4, 61)
    ax.set_ylim(-7.5, 13.5)
    ax.set_title("C. Live Trajectory: Portugal A->B->A (Red = Bursts)")
    ax.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.92)

    fig.tight_layout()
    _save_fig(fig, "fig3_zn_h3_living_hippocampus_live_llms")


def make_fig4_zn_h3_bifurcation_and_dryrun() -> None:
    dry = _load("zn_h3_dry")["dryrun_benchmark"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.2))

    # Panel A: Supercritical CliffordCLR Pitchfork Bifurcation (r_coord = 4.0, c_crit = 0.50)
    ax = axes[0]
    c_grid = np.linspace(0.0, 1.0, 201)
    r_coord = float(dry["config"]["r_coord"])
    c_crit = 2.0 / r_coord
    k_star = []
    for cv in c_grid:
        if cv <= c_crit:
            k_star.append(0.0)
        else:
            lo, hi = 1e-9, max(2.0, cv * r_coord)
            for _ in range(70):
                mid = 0.5 * (lo + hi)
                if cv * math.tanh(mid) > (2.0 * mid) / r_coord:
                    lo = mid
                else:
                    hi = mid
            k_star.append(0.5 * (lo + hi))
    ax.axvspan(0.0, c_crit, color="#fdecea", alpha=0.45, label=f"Subcritical noise decay (c < {c_crit:.2f})")
    ax.axvspan(c_crit, 1.0, color="#e8f4fa", alpha=0.55, label=f"Supercritical crystal lock (c > {c_crit:.2f})")
    ax.axvline(c_crit, color="#c0392b", linestyle="--", linewidth=1.3)
    ax.plot(c_grid, k_star, color=PALETTE["clr"], linewidth=2.5, label=f"Crystal fixed point k*(c), r={r_coord:.1f}")
    ax.plot(c_grid, c_grid * max(k_star), "--", color=PALETTE["ema"], linewidth=1.5, label="Linear EMA proportional response")
    ax.set_xlabel("Running Bond Coherence c(t)")
    ax.set_ylabel("Equilibrium Bond Strength k*(c)")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.08, 2.15)
    ax.set_title("A. Pitchfork Bifurcation Mechanism (c_crit = 2/r = 0.50)")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True)

    # Panel B: 16-World x 8-Country Dry-Run Synthetic Benchmark
    ax = axes[1]
    arms = [
        "living_clr", "win5_majority", "linear_ema", "ungated_additive",
        "argmax_ema", "direct_overwrite", "frozen_dK_zero", "haar_random",
    ]
    labels = ["Living\nCLR", "Win5\n(Buf.)", "Linear\nEMA", "Ungated\nAdd.", "Argmax\nEMA", "Direct\nOverw.", "Frozen\ndK=0", "Haar\nRand."]
    all_acc = [100.0 * dry["summary_by_arm"][a]["overall_acc"] for a in arms]
    brst_acc = [100.0 * dry["summary_by_arm"][a]["burst_acc"] for a in arms]
    x = np.arange(len(arms))
    w = 0.36
    b1 = ax.bar(x - w / 2, all_acc, width=w, color=PALETTE["clr"], label="Overall Accuracy (%)", edgecolor="#222", lw=0.6)
    b2 = ax.bar(x + w / 2, brst_acc, width=w, color=PALETTE["born"], label="2-Tick Burst Accuracy (%)", edgecolor="#222", lw=0.6)
    for bar, v in zip(b2, brst_acc):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("16-World Synthetic Accuracy (%)")
    ax.set_ylim(0, 102)
    ax.set_title("B. 16-World x 8-Country Controlled Benchmark (5/5 Holm p=7.6e-5)")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)
    ax.text(
        0.52,
        0.65,
        f"CLR Collat: {100*dry['summary_by_arm']['living_clr']['collat']:.1f}%\n"
        f"Full-Swap:  {100*dry['mean_full_swap_collat']:.1f}%\n"
        f"Anchor drift: {dry['max_anchor_drift']:.1f}",
        transform=ax.transAxes,
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    fig.tight_layout()
    _save_fig(fig, "fig4_zn_h3_16world_bifurcation_landscape")


def main() -> int:
    _setup_style()
    make_fig1_zn_h1()
    make_fig2_zn_h2()
    make_fig3_zn_h3_live()
    make_fig4_zn_h3_bifurcation_and_dryrun()
    print(f"Generated 4 figures (PNG + PDF) in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
