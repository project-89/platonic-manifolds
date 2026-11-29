#!/usr/bin/env python3
"""
Publication-Grade Figure Generator for Paper 3 (v1.0.1):
  "Dynamics on the Platonic Sphere: Frozen-Bath Online Insertion,
   Causal Sherman-Morrison Precision Updates, and Zero-NN Active Anchor Selection"

Generates 3 crisp 300-DPI PNG + vector SVG figures inside `./figures/`, loading
every plotted series, error bar, and numerical callout value directly from
`../../results/*.json`:
  1. `fig1_living_world_frozen_bath_vs_eigh.{png,svg}`
     - Panel A: 5-seed streaming knowledge acquisition (`30% -> 100%`) behind frozen R_0
       (`results_adiabatic_ablation_5seed.json`)
     - Panel B: Regime B cross-view homotopy (`K_wk -> K_wd`, `s = 0.10..0.90`)
       (`results_adiabatic_gauge_tracking_5llm.json`)
  2. `fig2_causal_huber_sherman_morrison_limit.{png,svg}`
     - Panel A: Small-ridge Burg failure (`eps0=0.5`) -> Large-ridge Huber SM convergence
       (`eps0=20..240`) to running-sum quadratic nematic on MQAR (`m=48, D=128`)
       (`results_causal_sherman_morrison_burg.json`)
     - Panel B: Honest wall-clock comparison (`causal_nem_run` vs. `huber_sm` vs. legacy `cumsum`
       across `m=16, 32, 48`, single-thread pinned BLAS)
       (`results_causal_sherman_morrison_burg.json`)
  3. `fig3_active_anchor_doptimal_and_logdet.{png,svg}`
     - Panel A: Protocol B1 5-LLM Top-10 (%) vs. labeled anchor budget `N in {16, 32, 64, 128, 256}`
       comparing D-optimal Sherman-Morrison selection against all 4 fair chart-matched baselines
       (`results_living_manifold_surprise_5llm.json`)
     - Panel B: Subset log-determinant volume `log det(I_64 + Z_{p,S}^T Z_{p,S})` vs. held-out
       5-LLM Top-10 (%) across all 12 selection methods at `N=64` (`Spearman rho = 0.9597`)
       (`results_living_manifold_surprise_5llm.json`)

Strictly relative repository paths; zero hardcoded machine paths; pure NumPy + Matplotlib.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = HERE / "figures"

# Colorblind-safe scientific palette (Okabe-Ito / Paul Tol inspired)
C_BLUE = "#0072B2"
C_COBALT = "#2563EB"
C_ORANGE = "#E69F00"
C_VERMILION = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_NAVY = "#1B365D"
C_SLATE = "#4A5568"
C_GRAY = "#9AA5B1"
C_CRIMSON = "#B91C1C"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.labelweight": "semibold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 7.8,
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
        raise FileNotFoundError(f"Required benchmark artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        out = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"  [saved] figures/{stem}.{{png,svg}}")


# ---------------------------------------------------------------------------
# Figure 1: Living-World Updating (dK/dt != 0) Behind Frozen Procrustes R_0
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    ab = load_json("results_adiabatic_ablation_5seed.json")
    gt = load_json("results_adiabatic_gauge_tracking_5llm.json")
    summ = ab["summary"]
    tests = ab["object_cluster_tests_holm9"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.4, 5.8), gridspec_kw={"width_ratios": [1.16, 1.04]}
    )

    # --- Panel A: 5-seed streaming 30% -> 100% bar chart with +/- SD ---
    arms: List[Tuple[str, str, str]] = [
        ("fresh_eigh_signfixed", "Fresh eigh (sign-fixed)", C_CRIMSON),
        ("nematic_g10_adiabatic", "Nematic γ=10 (adiabatic)", C_ORANGE),
        ("ctrl_tracked_burg_stale_rows", "Tracked Burg + stale rows", C_GRAY),
        ("frozen_res_t0_stale", "Frozen t=0 + stale rows", C_SLATE),
        ("eigh_chained_stitch", "eigh chained Procrustes", C_SKY),
        ("burg_a1_adiabatic", "Burg α=1 (adiabatic ODE)", C_PURPLE),
        ("eigh_direct_stitch_Z0", "eigh direct stitch to Z₀", C_VERMILION),
        ("ctrl_frozen_res_t0_fresh_rows", "Frozen Resolvent + fresh rows", C_TEAL),
        ("ctrl_frozen_nem_auto_t0_fresh", "Frozen Nem-Auto + fresh rows", C_COBALT),
        ("ctrl_frozen_burg_t0_fresh_rows", "Frozen Burg + fresh rows", C_BLUE),
        ("nematic_auto_adiabatic", "Nematic Auto-γ (adiabatic)", C_NAVY),
    ]

    y = np.arange(len(arms))
    means = [float(summ[k]["top10_mean"]) * 100.0 for k, _, _ in arms]
    sds = [float(summ[k]["top10_sd"]) * 100.0 for k, _, _ in arms]
    colors = [c for _, _, c in arms]
    labels = [lbl for _, lbl, _ in arms]
    ref_100 = float(summ["ref_refit_R_at_100pct"]["top10_mean"]) * 100.0

    ax1.barh(
        y,
        means,
        xerr=sds,
        height=0.68,
        color=colors,
        alpha=0.90,
        edgecolor="white",
        error_kw={"ecolor": "#1E293B", "elinewidth": 1.1, "capsize": 2.6, "capthick": 1.0},
        zorder=3,
    )
    ax1.axvline(ref_100, color=C_NAVY, linestyle="--", linewidth=1.25, zorder=2)
    ax1.text(
        ref_100,
        10.75,
        f"Full refit R at 100% ({ref_100:.2f}%)",
        ha="center",
        va="bottom",
        fontsize=7.6,
        color=C_NAVY,
        fontweight="semibold",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": C_NAVY, "alpha": 0.94},
    )

    # Place labels cleanly past ref_100 for top bars so text never crosses the dashed line
    for yi, m, sd in zip(y, means, sds):
        x_txt = max(m + sd + 0.95, ref_100 + 0.85) if m > 56.5 else m + sd + 0.90
        ax1.text(
            x_txt,
            yi,
            f"{m:.2f}% ± {sd:.2f}%",
            va="center",
            ha="left",
            fontsize=7.5,
            color="#1E293B",
            fontweight="semibold" if m > 57.1 or m < 5.0 else "normal",
            bbox={"boxstyle": "square,pad=0.06", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            zorder=4,
        )

    c_fresh = tests["ctrl_frozen_res_fresh_vs_stale"]
    c_burg = tests["burg_tracked_vs_ctrl_frozen_burg_fresh"]
    c_nem = tests["nem_auto_tracked_vs_ctrl_frozen_na_fresh"]
    n_cl = int(c_fresh["n_clusters"])
    ax1.text(
        18.0,
        -2.48,
        f"P0-1 Decomposition (Two-Sided Holm-9, C = {n_cl} objects):\n"
        f"• Fresh rows into frozen t=0 bath: {float(c_fresh['diff_pp']):+.2f} pp (p ≤ {float(c_fresh['p_holm_2s']):.4f})\n"
        f"• Moving Burg anchors cost: {float(c_burg['diff_pp']):+.2f} pp (p = {float(c_burg['p_holm_2s']):.4f}; rel ns)\n"
        f"• Nem-Auto tracked vs. frozen bath: {float(c_nem['diff_pp']):+.2f} pp (p = {float(c_nem['p_holm_2s']):.2f})",
        fontsize=7.3,
        color="#1E293B",
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F0F9FF", "edgecolor": C_SKY, "alpha": 0.96},
    )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(0, 77.5)
    ax1.set_ylim(-2.85, 11.65)
    ax1.set_xlabel("5-LLM Held-Out Top-10 Retrieval (%, 5-Seed Mean ± SD)")
    ax1.set_title(r"A. Streaming Knowledge Acquisition (30% $\rightarrow$ 100%, Frozen $R_0$)")
    ax1.grid(True, axis="x", alpha=0.25, linestyle="--")

    # --- Panel B: Regime B Cross-View Homotopy K_wk -> K_wd ---
    hist_b = gt["regime_B_view_homotopy"]["history"]
    s_vals = [float(h["label"].split("=")[1]) for h in hist_b]
    stale_pct = float(hist_b[0]["frozen_res_t0_stale"]["top10"]) * 100.0

    series_b = [
        ("frozen_res_t0_stale", f"Frozen stale (s = {s_vals[0]:.2f})", C_SLATE, "--", "None", 1.7),
        ("burg_lohe_adiabatic", "Burg α=1 adiabatic ODE", C_PURPLE, "-", "o", 2.1),
        ("ctrl_frozen_burg_t0_fresh_rows", "Frozen Burg + fresh rows", C_BLUE, "-", "s", 1.7),
        ("ctrl_frozen_res_t0_fresh_rows", "Frozen Resolvent + fresh rows", C_TEAL, "-.", "^", 1.7),
        ("eigh_chained_stitch", "eigh chained stitch", C_SKY, ":", "v", 1.6),
        ("eigh_direct_stitch_Z0", "eigh direct stitch to Z₀", C_ORANGE, "--", "D", 1.5),
        ("fresh_eigh_signfixed", "Fresh eigh (sign-fixed)", C_CRIMSON, "-", "x", 2.0),
    ]

    for key, lbl, col, ls, mk, lw in series_b:
        vals = [float(h[key]["top10"]) * 100.0 for h in hist_b]
        kw: Dict[str, Any] = {"color": col, "linestyle": ls, "linewidth": lw, "label": lbl}
        if mk != "None":
            kw["marker"] = mk
            kw["markersize"] = 5.0
        ax2.plot(s_vals, vals, **kw)

    ax2.axvspan(0.58, 0.92, color="#FEF2F2", alpha=0.55, zorder=0)
    ax2.text(
        0.75,
        29.5,
        r"$s \geq 0.60$: $K_{\mathrm{wd}}$-dominated"
        + "\nblends align more weakly\n"
        + r"to LLMs than $K_{\mathrm{wk}}$"
        + f"\n(stale stays {stale_pct:.2f}%)",
        ha="center",
        va="center",
        fontsize=7.5,
        color="#7F1D1D",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#FCA5A5", "alpha": 0.95},
    )

    f_s20 = float(hist_b[1]["fresh_eigh_signfixed"]["top10"]) * 100.0
    ax2.annotate(
        f"Fresh eigh collapses\nat s={s_vals[1]:.2f} ({f_s20:.2f}%)",
        xy=(s_vals[1], f_s20 + 0.5),
        xytext=(0.30, 14.5),
        fontsize=7.6,
        color=C_CRIMSON,
        fontweight="semibold",
        arrowprops={"arrowstyle": "->", "color": C_CRIMSON, "lw": 1.0},
    )

    ax2.set_title(r"B. Regime B Cross-View Homotopy ($K_{\mathrm{wk}} \rightarrow K_{\mathrm{wd}}$, Single Run)")
    ax2.set_xlabel(r"Homotopy Mixing Weight $s$   ($K(s) = (1 - s)\,K_{\mathrm{wk}} + s\,K_{\mathrm{wd}}$)")
    ax2.set_ylabel("5-LLM Held-Out Top-10 Retrieval (%)")
    ax2.set_xlim(0.08, 0.92)
    ax2.set_ylim(-2.5, 66.5)
    ax2.set_xticks(s_vals)
    ax2.grid(True, alpha=0.25, linestyle="--")
    ax2.legend(loc="center left", bbox_to_anchor=(0.08, 0.56), ncol=1, fontsize=7.4)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig1_living_world_frozen_bath_vs_eigh")


# ---------------------------------------------------------------------------
# Figure 2: Causal Huber Sherman-Morrison Limit & Honest Wall-Clock Scaling
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    cm = load_json("results_causal_sherman_morrison_burg.json")
    k48, k32, k16 = "mqar_m48_D128_S32", "mqar_m32_D64_S32", "mqar_m16_D32_S32"
    m48, m32, m16 = cm[k48], cm[k32], cm[k16]
    d48_match = re.search(r"D(\d+)", k48)
    d48 = int(d48_match.group(1)) if d48_match else 128

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.2), gridspec_kw={"width_ratios": [1.12, 1.0]}
    )

    # --- Panel A: Ridge sweep from Burg e=0.5 failure -> Huber e=20..240 -> Running-Sum Nematic ---
    sweep_keys = [
        ("causal_burg_a=1.0_e0.5", "Burg\nε₀=0.5"),
        ("huber_sm_g=8.0_e=20", "Huber\nε₀=20"),
        ("huber_sm_g=8.0_e=40", "Huber\nε₀=40"),
        ("huber_sm_g=8.0_e=80", "Huber\nε₀=80"),
        ("huber_sm_g=8.0_e=120", "Huber\nε₀=120"),
        ("huber_sm_g=8.0_e=240", "Huber\nε₀=240"),
    ]
    x_pos = np.arange(len(sweep_keys))
    s32_vals = [float(m48[k]["acc_S32"]) * 100.0 for k, _ in sweep_keys]
    s16_vals = [float(m48[k]["acc_S16"]) * 100.0 for k, _ in sweep_keys]
    nem_s32 = float(m48["causal_nem_run_g=8.0"]["acc_S32"]) * 100.0
    nem_s16 = float(m48["causal_nem_run_g=8.0"]["acc_S16"]) * 100.0
    burg_pr = float(m48["causal_burg_a=1.0_e0.5"]["PR_S32"])

    ax1.axvspan(-0.45, 0.50, color="#FEF2F2", alpha=0.70, zorder=0)
    ax1.axvline(0.50, color="#CBD5E1", linestyle=":", linewidth=1.2, zorder=1)

    ax1.plot(x_pos[1:], s32_vals[1:], "-o", color=C_BLUE, lw=2.3, ms=7.0, label="Huber SM (γ=8.0) @S32", zorder=4)
    ax1.plot(x_pos[1:], s16_vals[1:], "--s", color=C_ORANGE, lw=1.9, ms=6.2, label="Huber SM (γ=8.0) @S16", zorder=4)
    ax1.plot(x_pos[:2], s32_vals[:2], ":", color=C_CRIMSON, lw=1.3, zorder=3)
    ax1.plot(x_pos[:2], s16_vals[:2], ":", color=C_CRIMSON, lw=1.3, zorder=3)
    ax1.scatter([0], [s32_vals[0]], s=86, color=C_CRIMSON, marker="X", zorder=5, label="Small-ridge Burg (ε₀=0.5)")
    ax1.scatter([0], [s16_vals[0]], s=54, color=C_CRIMSON, marker="s", alpha=0.75, zorder=5)

    ax1.axhline(nem_s32, color=C_TEAL, linestyle="--", lw=1.7, label=f"Running-sum Nematic @S32 ({nem_s32:.2f}%)", zorder=2)
    ax1.axhline(nem_s16, color=C_SLATE, linestyle="-.", lw=1.4, label=f"Running-sum Nematic @S16 ({nem_s16:.2f}%)", zorder=2)

    label_y_offsets = {1: -7.5, 2: 3.2, 3: 5.2, 4: 4.3, 5: 3.5}
    for xi, v in zip(x_pos[1:], s32_vals[1:]):
        dy = label_y_offsets[int(xi)]
        ax1.text(xi, v + dy, f"{v:.1f}%", ha="center", va="bottom" if dy > 0 else "top", fontsize=7.8, color=C_NAVY, fontweight="semibold")

    ax1.annotate(
        f"Small-ridge failure:\n{s32_vals[0]:.2f}% @S32 despite\nhigh PR = {burg_pr:.1f}/{d48}",
        xy=(0.0, s32_vals[0] + 1.5),
        xytext=(0.75, 13.5),
        fontsize=7.6,
        color=C_CRIMSON,
        fontweight="semibold",
        arrowprops={"arrowstyle": "->", "color": C_CRIMSON, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "white", "edgecolor": "#FCA5A5", "alpha": 0.95},
    )

    m16_s16 = float(m16["causal_nem_run_g=8.0"]["acc_S16"]) * 100.0
    m16_s32 = float(m16["causal_nem_run_g=8.0"]["acc_S32"]) * 100.0
    ax1.text(
        2.95,
        6.5,
        f"Small-task over-deepening caveat (m=16, D=32):\n"
        f"Nematic γ=8 drops {m16_s16:.1f}% (@S16) → {m16_s32:.1f}% (@S32)",
        ha="center",
        va="bottom",
        fontsize=7.2,
        color=C_SLATE,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "alpha": 0.94},
    )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([lbl for _, lbl in sweep_keys])
    ax1.set_xlim(-0.45, 5.45)
    ax1.set_ylim(-2, 95)
    ax1.set_ylabel(f"Zero-NN MQAR Top-1 Recall (%, m=48, D={d48})")
    ax1.set_title(r"A. Huber SM $\rightarrow$ Quadratic Nematic Limit ($\varepsilon_0 \rightarrow \infty$)")
    ax1.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), fontsize=7.3)

    # --- Panel B: Honest Wall-Clock Scaling across m=16, 32, 48 ---
    tiers = [("m=16, D=32", m16), ("m=32, D=64", m32), ("m=48, D=128", m48)]
    huber_keys = [
        "huber_sm_g=8.0_e=20",
        "huber_sm_g=8.0_e=40",
        "huber_sm_g=8.0_e=80",
        "huber_sm_g=8.0_e=120",
        "huber_sm_g=8.0_e=240",
    ]

    t_nem = [float(blk["causal_nem_run_g=8.0"]["sec"]) for _, blk in tiers]
    t_hub_med = [float(np.median([float(blk[k]["sec"]) for k in huber_keys])) for _, blk in tiers]
    t_hub_lo = [t_hub_med[i] - min(float(blk[k]["sec"]) for k in huber_keys) for i, (_, blk) in enumerate(tiers)]
    t_hub_hi = [max(float(blk[k]["sec"]) for k in huber_keys) - t_hub_med[i] for i, (_, blk) in enumerate(tiers)]
    t_burg = [float(blk["causal_burg_a=1.0_e0.5"]["sec"]) for _, blk in tiers]
    t_cum = [float(blk["causal_nem_cumsum_g=8.0"]["sec"]) for _, blk in tiers]

    # Compute exact JSON-derived speed ratios for the callout box
    med_ratios = [t_hub_med[i] / t_nem[i] for i in range(len(tiers))]
    cum_vs_hub_min = t_cum[-1] / max(float(m48[k]["sec"]) for k in huber_keys)
    cum_vs_nem = t_cum[-1] / t_nem[-1]

    xg = np.arange(len(tiers))
    w = 0.20

    b1 = ax2.bar(xg - 1.5 * w, t_nem, width=w, color=C_TEAL, label="Fair running-sum Nematic (γ=8)", zorder=3)
    b2 = ax2.bar(
        xg - 0.5 * w,
        t_hub_med,
        width=w,
        color=C_BLUE,
        yerr=[t_hub_lo, t_hub_hi],
        capsize=3.0,
        error_kw={"ecolor": C_NAVY, "elinewidth": 1.0},
        label="Huber SM (median & range, ε₀=20..240)",
        zorder=3,
    )
    b3 = ax2.bar(xg + 0.5 * w, t_burg, width=w, color=C_PURPLE, label="Causal Burg SM (ε₀=0.5)", zorder=3)
    b4 = ax2.bar(xg + 1.5 * w, t_cum, width=w, color=C_CRIMSON, alpha=0.88, label="Legacy (T,D,D) cumsum Nematic", zorder=3)

    for bars, vals, col in [
        (b1, t_nem, C_TEAL),
        (b2, t_hub_med, C_NAVY),
        (b3, t_burg, C_SLATE),
        (b4, t_cum, C_CRIMSON),
    ]:
        for idx, (rect, v) in enumerate(zip(bars, vals)):
            y_top = v + (t_hub_hi[idx] if bars is b2 else 0.0)
            ax2.text(
                rect.get_x() + rect.get_width() / 2.0,
                y_top + 0.7,
                f"{v:.1f}s",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color=col,
                fontweight="semibold",
            )

    ax2.text(
        0.04,
        36.0,
        f"Honest P0-2 Speed Law (Single-Shot JSON):\n"
        f"• Running-sum Nematic beats Huber SM medians\n"
        f"  at every tier ({med_ratios[0]:.2f}× / {med_ratios[1]:.2f}× / {med_ratios[2]:.2f}×)\n"
        f"• Both beat legacy (T,D,D) cumsum at m=48\n"
        f"  by {cum_vs_hub_min:.1f}–{cum_vs_nem:.1f}×",
        fontsize=7.4,
        color="#1E293B",
        va="top",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#F0F9FF", "edgecolor": C_SKY, "alpha": 0.95},
    )

    ax2.set_xticks(xg)
    ax2.set_xticklabels([t for t, _ in tiers])
    ax2.set_ylim(0, 51.0)
    ax2.set_ylabel("Single-Thread Pinned Wall-Clock Time (s)")
    ax2.set_title("B. Honest Wall-Clock Scaling (P0-2 Reversal)")
    ax2.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), fontsize=7.2)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig2_causal_huber_sherman_morrison_limit")


# ---------------------------------------------------------------------------
# Figure 3: Zero-NN D-Optimal Active Anchor Selection & Log-Det Alignment
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    lm = load_json("results_living_manifold_surprise_5llm.json")
    eb = lm["experiment_b_active_anchors"]
    b1 = eb["protocol_b1_unpaired_pca64"]
    meta = eb["budget_metadata"]
    ref900 = float(eb["full_900_reference"]["protocol_b1_unpaired_pca64"]["top10"]) * 100.0
    tests_b1 = eb["object_cluster_tests_b1_primary_holm20"]
    d_proj = int(eb["d_proj"])
    n_pool = int(eb["n_train_pool"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.0, 5.4), gridspec_kw={"width_ratios": [1.10, 1.05]}
    )

    # --- Panel A: Protocol B1 Top-10 vs Anchor Budget N ---
    budgets = [int(b) for b in eb["budgets"]]
    x_log = np.log2(budgets)

    methods_a = [
        ("max_surprise_sm_eps10", "SM D-Optimal (ε₀=10, Zp64)", C_NAVY, "-", "D", 2.2, 0.04),
        ("max_surprise_sm_eps1", "SM D-Optimal (ε₀=1, Zp64)", C_BLUE, "-", "o", 2.2, -0.04),
        ("farthest_point_cosine", "Farthest-Point Cosine (Zp64)", C_ORANGE, "--", "^", 1.7, 0.02),
        ("leverage_sampling_zp64", "Leverage Sampling (Zp64)", C_TEAL, "-.", "s", 1.7, -0.02),
        ("kmeanspp_zp64", "k-means++ (Zp64)", C_PURPLE, ":", "p", 1.6, 0.03),
        ("random_uniform", "Uniform Random", C_SLATE, "--", "x", 1.6, -0.03),
    ]

    ax1.axvspan(np.log2(13.5), np.log2(52.0), color="#F1F5F9", alpha=0.80, zorder=0)
    ax1.axvline(np.log2(d_proj), color="#94A3B8", linestyle=":", lw=1.1, zorder=1)
    ax1.text(
        np.log2(24.0),
        44.5,
        "Underdetermined\n" + rf"($N < d_{{\mathrm{{proj}}}} = {d_proj}$)",
        ha="center",
        va="top",
        fontsize=7.5,
        color=C_SLATE,
        style="italic",
    )

    for key, lbl, col, ls, mk, lw, dx in methods_a:
        ys = [float(b1[str(n)][key]["top10_mean"]) * 100.0 for n in budgets]
        sds = [float(b1[str(n)][key]["top10_sd"]) * 100.0 for n in budgets]
        ax1.errorbar(
            x_log + dx,
            ys,
            yerr=sds,
            color=col,
            linestyle=ls,
            marker=mk,
            linewidth=lw,
            markersize=5.8,
            capsize=2.6,
            elinewidth=0.95,
            label=lbl,
            zorder=4 if "max_surprise" in key else 3,
        )

    ax1.axhline(ref900, color=C_NAVY, linestyle=":", lw=1.2, zorder=1)
    ax1.text(
        np.log2(256) + 0.12,
        ref900 - 0.7,
        f"Full N={n_pool} ref ({ref900:.2f}%)",
        ha="right",
        va="top",
        fontsize=7.5,
        color=C_NAVY,
        fontweight="semibold",
    )

    sm64_d = b1["64"]["max_surprise_sm_eps1"]
    sm128_d = b1["128"]["max_surprise_sm_eps1"]
    sm64 = float(sm64_d["top10_mean"]) * 100.0
    sm128 = float(sm128_d["top10_mean"]) * 100.0
    fair_keys = ("random_uniform", "leverage_sampling_zp64", "kmeanspp_zp64", "farthest_point_cosine")
    llms = list(sm64_d["per_llm_top10_mean"].keys())
    wins64 = sum(
        all(float(sm64_d["per_llm_top10_mean"][m]) > float(b1["64"][fk]["per_llm_top10_mean"][m]) for fk in fair_keys)
        for m in llms
    )
    wins128 = sum(
        all(float(sm128_d["per_llm_top10_mean"][m]) > float(b1["128"][fk]["per_llm_top10_mean"][m]) for fk in fair_keys)
        for m in llms
    )
    d64_r = float(tests_b1["N64_sm_eps1_vs_random"]["diff_pp"])
    p64_r = float(tests_b1["N64_sm_eps1_vs_random"]["p_holm_20"])
    d128_r = float(tests_b1["N128_sm_eps1_vs_random"]["diff_pp"])
    p128_max = max(
        float(tests_b1["N128_sm_eps1_vs_random"]["p_holm_20"]),
        float(tests_b1["N128_sm_eps1_vs_lev_sampling_zp64"]["p_holm_20"]),
        float(tests_b1["N128_sm_eps1_vs_kmeanspp_zp64"]["p_holm_20"]),
        float(tests_b1["N128_sm_eps1_vs_fps"]["p_holm_20"]),
    )

    ax1.annotate(
        f"N=64: {d64_r:+.2f} pp vs random\n" + rf"($p_{{\mathrm{{holm20}}}} \leq {p64_r:.4f}$, {wins64}/{len(llms)} LLMs)",
        xy=(np.log2(64), sm64 + 1.8),
        xytext=(np.log2(28.5), 33.8),
        fontsize=7.3,
        color=C_NAVY,
        fontweight="semibold",
        arrowprops={"arrowstyle": "->", "color": C_NAVY, "lw": 0.95},
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F0F9FF", "edgecolor": C_SKY, "alpha": 0.95},
    )
    ax1.annotate(
        f"N=128: sweeps ALL 4 baselines\n" + rf"({d128_r:+.2f} pp vs rnd, all $p \leq {p128_max:.4f}$, {wins128}/{len(llms)} LLMs)",
        xy=(np.log2(128), sm128 + 1.0),
        xytext=(np.log2(56.0), 41.2),
        fontsize=7.2,
        color=C_NAVY,
        fontweight="semibold",
        arrowprops={"arrowstyle": "->", "color": C_NAVY, "lw": 0.95},
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F0F9FF", "edgecolor": C_BLUE, "alpha": 0.95},
    )

    ax1.set_xticks(x_log)
    ax1.set_xticklabels([str(n) for n in budgets])
    ax1.set_xlim(np.log2(13.5), np.log2(295))
    ax1.set_ylim(5.0, 51.5)
    ax1.set_xlabel("Labeled Anchor Budget N (Zero LLM Labels Used During Selection)")
    ax1.set_ylabel("5-LLM Held-Out Top-10 Retrieval (%, Mean ± SD)")
    ax1.set_title("A. Protocol B1 Active Anchor Selection Across 5 Real LLMs")
    ax1.grid(True, alpha=0.25, linestyle="--")
    ax1.legend(loc="lower right", fontsize=7.2)

    # --- Panel B: Log-Det Volume vs Held-Out Top-10 Across All 12 Methods at N=64 ---
    blk64 = b1["64"]
    rho64 = float(meta["64"]["b1_logdet_top10_spearman_rho"])
    p64_rho = float(meta["64"]["b1_logdet_top10_spearman_p"])
    rho128 = float(meta["128"]["b1_logdet_top10_spearman_rho"])

    groups: List[Tuple[str, str, str, str, Tuple[float, float]]] = [
        ("leverage_spectral_topk_det", "Lev. Spec Top-k (det)", C_CRIMSON, "X", (8, -12)),
        ("leverage_ridge_topk_det", "Lev. Ridge Top-k (det)", C_CRIMSON, "X", (8, 4)),
        ("leverage_zp64_topk_det", "Lev. Zp64 Top-k (det)", C_CRIMSON, "X", (8, -4)),
        ("ablation_sm_eps1_Z256", "SM on Z256 (ablation)", C_PURPLE, "v", (-104, 4)),
        ("random_uniform", "Random Uniform", C_SLATE, "s", (-16, -20)),
        ("kmeanspp_zp64", "k-means++ (Zp64)", C_SLATE, "p", (14, -10)),
        ("leverage_sampling_zp64", "Leverage Samp. (Zp64)", C_TEAL, "s", (-102, 20)),
        ("ablation_fps_Z256", "FPS on Z256", C_PURPLE, "v", (16, -2)),
        ("farthest_point_cosine", "FPS Cosine (Zp64)", C_ORANGE, "^", (-54, -18)),
        ("max_surprise_sm_eps01", "SM (ε₀=0.1)", C_BLUE, "o", (-68, -14)),
        ("max_surprise_sm_eps1", "SM (ε₀=1.0)", C_BLUE, "o", (-72, 2)),
        ("max_surprise_sm_eps10", "SM (ε₀=10)", C_NAVY, "D", (-68, 12)),
    ]

    xs_all, ys_all = [], []
    for k, lbl, col, mk, (ox, oy) in groups:
        ld = float(blk64[k]["logdet_zp64_eps1_mean"])
        t10 = float(blk64[k]["top10_mean"]) * 100.0
        xs_all.append(ld)
        ys_all.append(t10)
        sz = 88 if "max_surprise" in k else 64
        ax2.scatter([ld], [t10], s=sz, color=col, marker=mk, edgecolor="white", linewidth=0.7, zorder=5)
        ax2.annotate(
            lbl,
            xy=(ld, t10),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=7.1,
            color=col if col != C_ORANGE else "#B45309",
            fontweight="semibold" if "max_surprise" in k else "normal",
            arrowprops={"arrowstyle": "-", "color": "#CBD5E1", "lw": 0.75} if abs(ox) > 12 or abs(oy) > 10 else None,
        )

    coef = np.polyfit(xs_all, ys_all, 1)
    x_line = np.linspace(min(xs_all) - 0.5, max(xs_all) + 0.5, 100)
    ax2.plot(x_line, np.polyval(coef, x_line), "--", color=C_SKY, lw=1.4, alpha=0.8, zorder=2)

    ax2.text(
        30.2,
        30.1,
        f"All {len(groups)} Method Means at N = 64:\n"
        f"Spearman ρ = {rho64:.4f}\n"
        f"(nominal p = {p64_rho:.1e})\n"
        f"At N = 128: ρ = {rho128:.4f}",
        ha="left",
        va="top",
        fontsize=8.0,
        color=C_NAVY,
        fontweight="semibold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F0F9FF", "edgecolor": C_BLUE, "alpha": 0.96},
    )

    ax2.set_xlim(29.6, 43.0)
    ax2.set_ylim(15.2, 31.2)
    ax2.set_xlabel(r"Subset Log-Det Volume  $\log\det(I_{64} + Z_{p,S}^{\top} Z_{p,S})$")
    ax2.set_ylabel("5-LLM Held-Out Top-10 Retrieval (%)")
    ax2.set_title("B. Log-Det Rank-Order Alignment Across All 12 Methods")
    ax2.grid(True, alpha=0.25, linestyle="--")

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig3_active_anchor_doptimal_and_logdet")


def main() -> None:
    configure_style()
    print("Generating Paper 3 publication figures from ../../results/*.json ...")
    make_fig1()
    make_fig2()
    make_fig3()
    print("Done.")


if __name__ == "__main__":
    main()
