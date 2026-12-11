#!/usr/bin/env python3
"""
Generate Publication-Grade Figure 8 for 'The Platonic Manifold':
  fig8_zero_nn_scaling_laws.png
Strictly reads audited JSON receipts:
  - results/results_zero_nn_scaling_laws_300m.json
  - results/results_zero_nn_scaling_steering_5llm.json
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[1]
CPU_JSON = ROOT / "results" / "results_zero_nn_scaling_laws_300m.json"
GPU_JSON = ROOT / "results" / "results_zero_nn_scaling_steering_5llm.json"
OUT_PNG = ROOT / "papers" / "the_platonic_manifold" / "figures" / "fig8_zero_nn_scaling_laws.png"


def main() -> None:
    d_cpu = json.loads(CPU_JSON.read_text(encoding="utf-8"))
    d_gpu = json.loads(GPU_JSON.read_text(encoding="utf-8"))
    pooled = d_gpu["pooled"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig = plt.figure(figsize=(13.6, 8.8), dpi=300)
    # Give Row 2 right panel extra left room for horizontal bar labels (zero collision!)
    gs_top = GridSpec(1, 2, figure=fig, left=0.06, right=0.98, top=0.91, bottom=0.55, wspace=0.22)
    gs_bot = GridSpec(1, 2, figure=fig, left=0.06, right=0.98, top=0.44, bottom=0.08, wspace=0.50, width_ratios=[1.0, 1.05])

    axA = fig.add_subplot(gs_top[0, 0])
    axB = fig.add_subplot(gs_top[0, 1])
    axC = fig.add_subplot(gs_bot[0, 0])
    axD = fig.add_subplot(gs_bot[0, 1])

    C_TEAL = "#0f766e"
    C_BLUE = "#1d4ed8"
    C_AMBER = "#b45309"
    C_CORAL = "#be123c"
    C_SLATE = "#475569"
    C_PURPLE = "#6d28d9"
    C_LIGHT = "#94a3b8"

    # =========================================================================
    # PANEL A: Representation Alignment Scaling (T x D on GPT-2 & 5-LLM)
    # =========================================================================
    dims_cpu = [32, 64, 128, 256, 512, 768, 1024]
    x_pos = np.arange(len(dims_cpu))

    gpt_1m = [d_cpu["by_scale"]["1M"]["spectral_by_dim"][str(D)]["gpt2_wte"]["top10"] for D in dims_cpu]
    gpt_5m = [d_cpu["by_scale"]["5M"]["spectral_by_dim"][str(D)]["gpt2_wte"]["top10"] for D in dims_cpu]
    gpt_300m = [d_cpu["by_scale"]["300M"]["spectral_by_dim"][str(D)]["gpt2_wte"]["top10"] for D in dims_cpu]
    llm_u_300m = [d_cpu["by_scale"]["300M"]["spectral_by_dim"][str(D)]["llm5_unred_mean"]["top10"] for D in dims_cpu]
    llm_b_300m = [d_cpu["by_scale"]["300M"]["spectral_by_dim"][str(D)]["llm5_redacted_mean"]["top10"] for D in dims_cpu]

    axA.plot(x_pos, gpt_300m, "-o", color=C_TEAL, lw=2.3, ms=5, label="GPT-2 wte (T=300M, peak 99.7% @ D=768)")
    axA.plot(x_pos, gpt_5m, "--s", color="#14b8a6", lw=1.6, ms=4, alpha=0.85, label="GPT-2 wte (T=5M, peak 92.8%)")
    axA.plot(x_pos, gpt_1m, ":^", color=C_LIGHT, lw=1.5, ms=4, label="GPT-2 wte (T=1M, peak 70.8%)")
    axA.plot(x_pos, llm_u_300m, "-D", color=C_BLUE, lw=2.1, ms=4.5, label="5-LLM Unredacted (T=300M, 83.2%)")
    axA.plot(x_pos, llm_b_300m, "--v", color=C_AMBER, lw=1.8, ms=4.5, label="5-LLM Blindfolded (T=300M, 67.7%)")

    axA.axhline(80.4, color=C_SLATE, ls=":", lw=1.2, alpha=0.85)
    axA.text(6.05, 76.2, "E5-large (335M NN, 5-LLM d=192: 80.4%)", fontsize=7.2, color=C_SLATE, ha="right")

    axA.annotate("99.7% @ D=768\n(99.5% @ 1024)", xy=(5, 99.65), xytext=(2.6, 102.0),
                 fontsize=7.6, color=C_TEAL, fontweight="bold", va="center",
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))

    axA.set_xticks(x_pos)
    axA.set_xticklabels([str(D) for D in dims_cpu])
    axA.set_ylim(22, 109)
    axA.set_xlabel("Manifold Dimension $D$")
    axA.set_ylabel("Held-Out Rigid-Rotation Top-10 (%)")
    axA.set_title("A. Representation Alignment Scales With $T$ & $D$ (Zero NNs)")
    axA.grid(axis="y", ls="--", alpha=0.35)
    axA.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#e2e8f0")

    # =========================================================================
    # PANEL B: Live 5-LLM Causal Steering vs. Corpus Volume T (1M -> 300M)
    # =========================================================================
    t_labels = ["1M", "5M", "20M", "50M", "100M", "300M"]
    t_vals = np.array([1, 5, 20, 50, 100, 300], dtype=float)
    t_cc_red_labels = ["1M", "20M", "50M", "300M"]
    t_cc_red_vals = np.array([1, 20, 50, 300], dtype=float)

    sp_u = [pooled[f"spec_{t}_D256_unred"]["mean_acc"] * 100 for t in t_labels]
    cc_u = [pooled[f"cc_{t}_D256_unred"]["mean_acc"] * 100 for t in t_labels]
    sp_r = [pooled[f"spec_{t}_D256_red"]["mean_acc"] * 100 for t in t_labels]
    cc_r = [pooled[f"cc_{t}_D256_red"]["mean_acc"] * 100 for t in t_cc_red_labels]

    axB.plot(t_vals, cc_u, "-o", color=C_TEAL, lw=2.4, ms=5.5, label="Zero-SVD Coherence Capital (Unred., 38.6%)")
    axB.plot(t_vals, sp_u, "--s", color=C_BLUE, lw=1.8, ms=4.5, alpha=0.85, label="Spectral Equilibrium (Unred., 38.2%)")
    axB.plot(t_cc_red_vals, cc_r, "-^", color=C_AMBER, lw=2.2, ms=5.5, label="Zero-SVD Coherence Capital (Blind., 25.0%)")
    axB.plot(t_vals, sp_r, "--v", color="#d97706", lw=1.6, ms=4.5, alpha=0.85, label="Spectral Equilibrium (Blind., 24.9%)")

    axB.axhline(pooled["REF_E6v4_L3_blind_g20"]["mean_acc"] * 100, color=C_PURPLE, ls=":", lw=1.3)
    axB.text(1.05, 25.4, "E6 v4 Wikidata+Wiki Blind (24.3%)", fontsize=7.4, color=C_PURPLE)
    axB.axhline(pooled["spec_300M_D256_unred"]["mean_null_b"] * 100, color=C_CORAL, ls="-.", lw=1.2)
    axB.text(285, 1.8, "Same-Domain Null (b): 0.6–2.2%", fontsize=7.4, color=C_CORAL, ha="right")

    axB.annotate("+7.9 pp (p<0.001)", xy=(300, cc_u[-1]), xytext=(48, 43.2),
                 fontsize=7.6, color=C_TEAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))
    axB.annotate("+10.3 pp (p<0.001)", xy=(300, sp_r[-1]), xytext=(42, 16.5),
                 fontsize=7.6, color=C_AMBER, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.0))

    axB.set_xscale("log")
    axB.set_xticks(t_vals)
    axB.set_xticklabels(t_labels)
    axB.set_ylim(0, 48)
    axB.set_xlabel("English Corpus Volume $T$ (2:1 Non-Wiki/WT-103, Zero Wikidata)")
    axB.set_ylabel("Live 5-LLM Causal Steering Accuracy (%)")
    axB.set_title("B. Live 5-LLM Steering Scales With $T$ ($D=256$)")
    axB.grid(True, which="major", ls="--", alpha=0.35)
    axB.legend(loc="lower left", bbox_to_anchor=(0.01, 0.08), frameon=True, framealpha=0.95, edgecolor="#e2e8f0", fontsize=7.2)

    # =========================================================================
    # PANEL C: Live 5-LLM Causal Steering vs. Dimension D (32 -> 768) + T x D Synergy
    # =========================================================================
    dims_300 = [32, 64, 128, 256, 512, 768]
    dims_1m = [32, 64, 128, 256, 512]
    dims_cc = [64, 128, 256, 512]

    y_300u = [pooled[f"spec_300M_D{D}_unred"]["mean_acc"] * 100 for D in dims_300]
    y_300r = [pooled[f"spec_300M_D{D}_red"]["mean_acc"] * 100 for D in dims_300]
    y_1mu = [pooled[f"spec_1M_D{D}_unred"]["mean_acc"] * 100 for D in dims_1m]
    y_ccu = [pooled[f"cc_300M_D{D}_unred"]["mean_acc"] * 100 for D in dims_cc]

    axC.plot(dims_300, y_300u, "-o", color=C_BLUE, lw=2.3, ms=5.5, label="T=300M Unredacted (45.8% @ D=768)")
    axC.plot(dims_cc, y_ccu, "--D", color=C_TEAL, lw=2.1, ms=5.0, label="T=300M Zero-SVD CC (43.5% @ D=512)")
    axC.plot(dims_1m, y_1mu, ":s", color=C_SLATE, lw=2.0, ms=4.8, label="T=1M Unredacted (35.9% @ D=512)")
    axC.plot(dims_300, y_300r, "-^", color=C_AMBER, lw=2.0, ms=5.0, label="T=300M Blindfolded (saturates 28.3%)")

    axC.fill_between(dims_1m, y_1mu, y_300u[:5], color=C_BLUE, alpha=0.11)
    axC.annotate("Empirical $T\\times D$ Widening:\n300M − 1M gap grows\n+1.5 pp → +7.8 pp",
                 xy=(360, 38.0), xytext=(88, 10.8),
                 fontsize=7.4, color=C_BLUE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0))
    axC.annotate("Blindfolded saturates\n(28.3% @ D=512→768)", xy=(768, 28.33), xytext=(485, 19.2),
                 fontsize=7.3, color=C_AMBER, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.0))

    axC.set_xscale("log", base=2)
    axC.set_xticks(dims_300)
    axC.set_xticklabels([str(D) for D in dims_300])
    axC.set_ylim(8, 55)
    axC.set_xlabel("Effective Chart Dimension $D$ (Exact $O(D)$ Rotation, No Shrinkage)")
    axC.set_ylabel("Live 5-LLM Causal Steering Accuracy (%)")
    axC.set_title("C. Effective Dimension Scaling & $T \\times D$ Mode Unlocking")
    axC.grid(True, which="major", ls="--", alpha=0.35)
    axC.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#e2e8f0", fontsize=7.3)

    # =========================================================================
    # PANEL D: Approaching the Neural Donor Oracle & Breaking Class Quantization
    # =========================================================================
    bars = [
        ("Haar Random Null", pooled["CTRL_Haar_Random"]["mean_acc"] * 100, C_LIGHT),
        ("300M Blind K-Means", pooled["CTRL_Z_quant_300M_D256_red"]["mean_acc"] * 100, "#cbd5e1"),
        ("E6 v4 Blind (1.8K graph)", pooled["REF_E6v4_L3_blind_g20"]["mean_acc"] * 100, C_PURPLE),
        ("300M English Blind (D=256)", pooled["spec_300M_D256_red"]["mean_acc"] * 100, "#d97706"),
        ("300M Name-Only (no article)", pooled["CTRL_SubjOnly_300M_D256"]["mean_acc"] * 100, "#ea580c"),
        ("300M English Blind (D=768)", pooled["spec_300M_D768_red"]["mean_acc"] * 100, C_AMBER),
        ("300M Unred K-Means", pooled["CTRL_Z_quant_300M_D256_unred"]["mean_acc"] * 100, "#94a3b8"),
        ("300M English Unred (D=256)", pooled["spec_300M_D256_unred"]["mean_acc"] * 100, "#0d9488"),
        ("300M English Unred (D=768)", pooled["spec_300M_D768_unred"]["mean_acc"] * 100, C_BLUE),
        ("E6 v4 Unred (1.8K graph)", pooled["REF_E6v4_L0_unred_g10"]["mean_acc"] * 100, "#6366f1"),
        ("Exploratory Fused (300M+E6)", pooled["FUSED_300M_plus_E6v4_unred"]["mean_acc"] * 100, C_TEAL),
        ("Self-Swap Ref (Donor H_B)", pooled["ORACLE_donor_hidden"]["mean_acc"] * 100, "#1e293b"),
        ("ORACLE: Object Centroid", pooled["ORACLE_object_centroid"]["mean_acc"] * 100, "#475569"),
    ]

    y_idx = np.arange(len(bars))
    vals = [b[1] for b in bars]
    cols = [b[2] for b in bars]
    lbls = [b[0] for b in bars]

    axD.barh(y_idx, vals, color=cols, height=0.72, edgecolor="none")
    for yi, v in enumerate(vals):
        tag = f" {v:.1f}%"
        if yi == 10:
            tag += " (89.9% of self-swap)"
        elif yi == 8:
            tag += " (79.8%)"
        elif yi == 7:
            tag += " (+7.1pp vs K-Means)"
        elif yi == 3:
            tag += " (+5.8pp vs K-Means)"
        axD.text(v + 0.7, yi, tag, va="center", ha="left", fontsize=7.1,
                 fontweight="bold" if yi in (4, 7, 8, 10, 11) else "normal",
                 color="#0f172a")

    axD.set_yticks(y_idx)
    axD.set_yticklabels(lbls, fontsize=7.6)
    axD.set_xlim(0, 86)
    axD.set_xlabel("Pooled Live 5-LLM Causal Steering Accuracy (%, 2,185 obs/arm)")
    axD.set_title("D. Against Self-Swap Reference, Curated Graph & K-Means")
    axD.grid(axis="x", ls="--", alpha=0.35)

    fig.suptitle(
        "Zero-NN Platonic Manifold Scaling Laws: Corpus Volume (1M–300M) × Dimension (32–1024) → Live 5-LLM Steering",
        fontsize=11.8, fontweight="bold", y=0.972
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    print(f"Wrote {OUT_PNG} ({OUT_PNG.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
