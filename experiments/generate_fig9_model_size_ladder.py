#!/usr/bin/env python3
"""Generate Figure 9: Neural Model-Size Ladder vs. Fixed Zero-NN Platonic Manifolds."""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
REC_PATH = REPO_ROOT / "results" / "results_model_size_ladder_gpu.json"
OUT_PNG = REPO_ROOT / "papers" / "the_platonic_manifold" / "figures" / "fig9_model_size_ladder.png"


def main() -> None:
    d = json.loads(REC_PATH.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "legend.fontsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), dpi=300)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.92, bottom=0.08, wspace=0.22, hspace=0.32)

    py_keys = d["meta"]["pythia_models"]
    py_params = [d["static_e6_d192"][k]["meta"]["n_params"] / 1e9 for k in py_keys]
    py_labels = ["70M", "160M", "410M", "1B", "2.8B", "6.9B"]

    qw_keys = d["meta"]["qwen25_models"]
    qw_params = [d["static_e6_d192"][k]["meta"]["n_params"] / 1e9 for k in qw_keys]
    qw_labels = ["0.5B", "1.5B", "3B", "7B"]

    C_NAVY = "#1e3a5f"
    C_TEAL = "#0f766e"
    C_EMER = "#059669"
    C_GOLD = "#d97706"
    C_CORAL = "#c2410c"
    C_GRAY = "#6b7280"

    # ---------------- Panel A: Pythia E6 v4 Static Alignment ----------------
    ax = axes[0, 0]
    e6 = d["static_e6_d192"]
    ax.plot(py_params, [e6[k]["donors"]["NN_CrossFamily_Anchor"]["top10"] for k in py_keys],
            "--s", color=C_NAVY, lw=1.9, ms=5.2, label="Cross-Family NN (Qwen2.5-7B): +21.1 pp")
    ax.plot(py_params, [e6[k]["donors"]["ZeroNN_1B_D768_unred"]["top10"] for k in py_keys],
            "-o", color=C_TEAL, lw=2.2, ms=5.5, label="Zero-NN 1B Unred: +26.6 pp ($\\rho=0.94$)")
    ax.plot(py_params, [e6[k]["donors"]["ZeroNN_200M_0pctWiki_D768_unred"]["top10"] for k in py_keys],
            ":^", color=C_EMER, lw=1.8, ms=5.2, label="Zero-NN 200M 0%-Wiki: +26.8 pp ($\\rho=1.00$)")
    ax.plot(py_params, [e6[k]["donors"]["ZeroNN_1B_CC_D512_unred"]["top10"] for k in py_keys],
            "-.D", color=C_GOLD, lw=1.6, ms=4.5, label="Zero-NN 1B CC (0-SVD): +25.5 pp")
    ax.plot(py_params, [e6[k]["donors"]["ZeroNN_1B_D768_red"]["top10"] for k in py_keys],
            "-v", color=C_CORAL, lw=1.9, ms=5.2, label="Zero-NN 1B Blindfolded: +25.8 pp ($\\rho_{T1}=1.00$)")
    ax.plot(py_params, [e6[k]["donors"]["CTRL_Haar_Random"]["top10"] for k in py_keys],
            ":", color=C_GRAY, lw=1.4, label="Haar Random Null (1.6–4.4%)")
    ax.set_xscale("log")
    ax.set_xticks(py_params)
    ax.set_xticklabels(py_labels)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Pythia-deduped Parameters (0.3T Pile, fixed $d_{\\mathrm{proj}}=192$)")
    ax.set_ylabel("Held-Out Entity Top-10 Alignment (%)")
    ax.set_title("A. Pythia (70M$\\to$6.9B): Monotonic Convergence on E6 v4")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # ---------------- Panel B: Qwen2.5 E6 v4 Static Alignment ----------------
    ax = axes[0, 1]
    ax.plot(qw_params, [e6[k]["donors"]["NN_CrossFamily_Anchor"]["top10"] for k in qw_keys],
            "--s", color=C_NAVY, lw=1.9, ms=5.5, label="Cross-Family NN (Pythia-6.9B): 99.2–100%")
    ax.plot(qw_params, [e6[k]["donors"]["ZeroNN_1B_D768_unred"]["top10"] for k in qw_keys],
            "-o", color=C_TEAL, lw=2.2, ms=5.5, label="Zero-NN 1B Unred: 74.0$\\to$70.9% (flat)")
    ax.plot(qw_params, [e6[k]["donors"]["ZeroNN_200M_0pctWiki_D768_unred"]["top10"] for k in qw_keys],
            ":^", color=C_EMER, lw=1.8, ms=5.2, label="Zero-NN 200M 0%-Wiki: 71.4$\\to$69.1%")
    ax.plot(qw_params, [e6[k]["donors"]["ZeroNN_1B_CC_D512_unred"]["top10"] for k in qw_keys],
            "-.D", color=C_GOLD, lw=1.6, ms=4.5, label="Zero-NN 1B CC (0-SVD): 68.3$\\to$67.8%")
    ax.plot(qw_params, [e6[k]["donors"]["ZeroNN_1B_D768_red"]["top10"] for k in qw_keys],
            "-v", color=C_CORAL, lw=1.9, ms=5.2, label="Zero-NN 1B Blindfolded: 50.8$\\to$53.4%")
    ax.plot(qw_params, [e6[k]["donors"]["CTRL_Haar_Random"]["top10"] for k in qw_keys],
            ":", color=C_GRAY, lw=1.4, label="Haar Random Null (1.3–3.4%)")
    ax.set_xscale("log")
    ax.set_xticks(qw_params)
    ax.set_xticklabels(qw_labels)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Qwen2.5 Parameters (18T tokens, fixed $d_{\\mathrm{proj}}=192$)")
    ax.set_ylabel("Held-Out Entity Top-10 Alignment (%)")
    ax.set_title("B. Qwen2.5 (0.5B$\\to$7B): Pretraining-Saturated Plateau on E6 v4")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # ---------------- Panel C: Live Qwen2.5 Causal Steering Ladder ----------------
    ax = axes[1, 0]
    st = d["live_steering_qwen25"]["by_model"]
    ax.plot(qw_params, [st[k]["unanimous_all"]["ORACLE_object_centroid"]["acc"] for k in qw_keys],
            ":s", color="#374151", lw=1.7, ms=5.0, label="Oracle Object Centroid: 68.3$\\to$54.4% ($p=1.3\\!\\times\\!10^{-4}$)")
    ax.plot(qw_params, [st[k]["unanimous_all"]["ORACLE_donor_hidden"]["acc"] for k in qw_keys],
            "--k", lw=2.0, marker="s", ms=5.0, label="Oracle Self-Swap ($H_B$): 36.1$\\to$44.9% ($p=0.014$)")
    ax.plot(qw_params, [st[k]["unanimous_all"]["ZeroNN_1B_D768_unred"]["acc"] for k in qw_keys],
            "-o", color=C_TEAL, lw=2.2, ms=5.8, label="Zero-NN 1B Unred (100–133% of self-swap)")
    ax.plot(qw_params, [st[k]["unanimous_all"]["ZeroNN_200M_0pctWiki_D768_unred"]["acc"] for k in qw_keys],
            ":^", color=C_EMER, lw=1.9, ms=5.2, label="Zero-NN 0%-Wiki 200M Unred (4/4 $p<10^{-28}$)")
    ax.plot(qw_params, [st[k]["unanimous_all"]["ZeroNN_1B_D768_red"]["acc"] for k in qw_keys],
            "-v", color=C_CORAL, lw=2.2, ms=5.8, label="Zero-NN 1B Blindfolded: 18.3$\\to$27.4% ($p=2.5\\!\\times\\!10^{-4}$)")
    ax.plot(qw_params, [st[k]["unanimous_all"]["CTRL_Haar_Random"]["acc"] for k in qw_keys],
            ":", color=C_GRAY, lw=1.4, label="Haar Random Null (1.8–2.6%)")
    ax.set_xscale("log")
    ax.set_xticks(qw_params)
    ax.set_xticklabels(qw_labels)
    ax.set_ylim(0, 96)
    ax.set_xlabel("Qwen2.5 Recipient Size ($n=274$ unanimous pairs, $d_{\\mathrm{proj}}=192$)")
    ax.set_ylabel("Live Causal Steering Accuracy (%)")
    ax.set_title("C. Live Qwen2.5 Causal Steering: Blindfolded Rises, Centroid Falls")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.8, ncol=1)

    # ---------------- Panel D: S2K Pooling-Protocol Reversal (Pythia) ----------------
    ax = axes[1, 1]
    s2k_m = d["static_s2k_d192"]
    s2k_l = d["static_s2k_last_tok_d192"]
    ax.plot(py_params, [s2k_l[k]["NN_OpenAI_3_large"]["top10"] for k in py_keys],
            "--s", color=C_NAVY, lw=1.9, ms=5.2, label="Last-Token vs. OpenAI-3-large (74.2$\\to$99.8%)")
    ax.plot(py_params, [s2k_l[k]["ZeroNN_1B_D768"]["top10"] for k in py_keys],
            "-o", color=C_TEAL, lw=2.2, ms=5.5, label="Last-Token vs. Zero-NN 1B (72.5$\\to$95.8%)")
    ax.plot(py_params, [s2k_m[k]["donors"]["NN_OpenAI_3_large"]["top10"] for k in py_keys],
            ":s", color="#64748b", lw=1.6, ms=4.6, alpha=0.85, label="Mean-Pool vs. OpenAI-3-large (100$\\to$97.0%)")
    ax.plot(py_params, [s2k_m[k]["donors"]["ZeroNN_1B_D768"]["top10"] for k in py_keys],
            ":o", color=C_CORAL, lw=1.8, ms=4.8, alpha=0.9, label="Mean-Pool vs. Zero-NN 1B (99.7$\\to$90.5%)")
    ax.annotate("2.8B L8\nsink outlier", xy=(2.78, 55.8), xytext=(1.35, 42.0),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
                fontsize=7.3, color=C_TEAL, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xticks(py_params)
    ax.set_xticklabels(py_labels)
    ax.set_ylim(30, 105)
    ax.set_xlabel("Pythia-deduped Parameters ($\\ell=\\lfloor 0.25 L\\rfloor$, $d_{\\mathrm{proj}}=192$)")
    ax.set_ylabel("600 Held-Out Sentences Top-10 (%)")
    ax.set_title("D. S2K Pooling: Last-Token Rises vs. Mean-Pool Drops")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.0)

    fig.suptitle(
        "Neural Model-Size Ladder Against Fixed Zero-NN Platonic Manifolds & Neural Anchors ($d_{\\mathrm{proj}}=192$ Locked)",
        fontsize=11.5, fontweight="bold", y=0.975,
    )
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Wrote {OUT_PNG} ({OUT_PNG.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
