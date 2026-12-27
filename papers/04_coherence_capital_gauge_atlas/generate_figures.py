#!/usr/bin/env python3
"""
Publication-Grade Figure Generator for Paper 4 (v1.0.1):
  "Coherence Capital and Non-Abelian Procrustes Gauge Transport on a
   50,257-Token English Atlas"

Generates 4 crisp 300-DPI PNG + vector SVG figures inside `./figures/`, loading
every plotted series, error bar, and primary numerical callout directly from
verified JSON receipts in `../../results/`, alongside a small set of
explicitly declared `POSTHOC_AUDIT_*` constants sourced from the archived
AI model-audit reports (`../../audits/`; not independent human peer review):
  1. `fig1_coherence_capital_scale_invariance_50k.{png,svg}` (`CONV-011`, `CONV-012`)
  2. `fig2_organ4_procrustes_50k_lm_and_relax.{png,svg}` (`CONV-013` Pillar 2)
  3. `fig3_r_super_npd_and_honest_english_tradeoff.{png,svg}` (`CONV-013` Pillars 1 & 3)
  4. `fig4_fiber_bundle_50k_and_compositional_closure.{png,svg}` (`CONV-014` Tracks A & B)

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
# Explicitly Scoped Post-Hoc Audit Reference Constants (NOT in primary JSONs)
# ---------------------------------------------------------------------------
# Source: audits/FABLE_AUDIT_ORGAN4_PROCRUSTES_50K_R2_2026-11-29.md (lines 60, 75):
# Basis-optimized commuting SO(2)^24 witness found with generator knowledge + gradient search
# on Round-2 seeds 42611..42630 decoding over all 32 nouns (different seed set from fresh 42711..42730).
POSTHOC_AUDIT_FABLE_R2_WITNESS_MEAN_PCT = 93.43
POSTHOC_AUDIT_FABLE_R2_WITNESS_MIN_PCT = 86.36
POSTHOC_AUDIT_FABLE_R2_WITNESS_SEEDS = "42611..42630"

# Source: audits/OPUS_AUDIT_FIBER_BUNDLE_50K_LM_R1_2026-11-30.md & R2:
# Post-hoc norm+re-beta control (gamma=0, beta=10.5), true recursive Chen-Goodman MKN-4,
# and chunk-0 first-occurrence vs repeat semantic base NLL gains.
POSTHOC_AUDIT_OPUS_R1_NORM_ONLY_PPL = 513.14
POSTHOC_AUDIT_OPUS_R1_TRUE_MKN4_PPL = 82.14
POSTHOC_AUDIT_OPUS_R1_CHUNK0_FIRST_NATS = 0.100
POSTHOC_AUDIT_OPUS_R1_CHUNK0_REPEAT_NATS = 0.091

# Source: audits/FABLE_AUDIT_TRACK_B_R1_2026-11-30.md & R2:
# Out-of-class commuting exceptions (position-indexed SO(2)^24 on B1-a; step-norm on B1-b).
POSTHOC_AUDIT_FABLE_R1_POS_INDEXED_B1A_PCT = 99.9
POSTHOC_AUDIT_FABLE_R1_STEP_NORM_B1B_PCT = 62.0

# Colorblind-safe scientific palette (Okabe-Ito / Paul Tol inspired, matching Papers 1 & 3)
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
            "axes.titlesize": 10.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "axes.labelweight": "semibold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 7.6,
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
# Figure 1: 10^6x Coherence Capital Scale Invariance & 50,257-Word English Atlas
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    d11 = load_json("results_coherence_capital_lohe_5llm.json")
    d12 = load_json("results_coherence_capital_50k_wikitext.json")

    sc = d11["part2_scale_and_size_stress"]["scale_invariance_1e6x"]
    wf = d11["water_filling_world_graph_5llm"]
    s_p05 = d11["part1_5llm"]["solvers"]["coherence_capital_p=0.5"]
    s_nys = d11["part1_5llm"]["solvers"]["nystrom_t=0.5"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.8, 5.9), gridspec_kw={"width_ratios": [1.02, 1.22]}
    )

    # --- Panel A: 10^6x Coupling Scale Invariance (CONV-011) ---
    scales = ["c=0.001", "c=1", "c=1000"]
    x_sc = np.arange(len(scales))

    series_a = [
        ("coherence_capital_p=0.5", "Coherence Capital p=0.5 (0 eigh)", C_NAVY, "-", "o", 2.5, 7.2),
        ("coherence_capital_p=1.0", "Coherence Capital p=1.0 (0 eigh)", C_BLUE, "--", "D", 2.0, 5.8),
        ("nematic_lohe_fixed_g=45.4", "Fixed-γ=45.4 Lohe (tuned at c=1)", C_ORANGE, "-.", "^", 2.0, 6.8),
        ("nematic_lohe_g=10", "Fixed-γ=10 Lohe (rank-starved)", C_CRIMSON, ":", "X", 2.1, 7.2),
    ]

    nys_t10 = float(s_nys["test_388"]["top10"]) * 100.0
    ax1.axhline(nys_t10, color=C_TEAL, linestyle=":", lw=1.25, alpha=0.85, zorder=1)
    ax1.annotate(
        f"Exact eigh Nyström t=0.5 ({nys_t10:.2f}%)",
        xy=(0.28, nys_t10),
        xytext=(-0.12, 74.8),
        fontsize=7.3,
        color=C_TEAL,
        fontweight="semibold",
        va="bottom",
        ha="left",
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 0.9},
    )

    for key, lbl, col, ls, mk, lw, ms in series_a:
        ys = [float(sc[key][c]["test_top10"]) * 100.0 for c in scales]
        ax1.plot(
            x_sc,
            ys,
            color=col,
            linestyle=ls,
            marker=mk,
            linewidth=lw,
            markersize=ms,
            label=lbl,
            zorder=4 if "coherence_capital" in key else 3,
        )

    y_cc05 = float(sc["coherence_capital_p=0.5"]["c=1"]["test_top10"]) * 100.0
    y_cc05_drift = max(
        abs(float(sc["coherence_capital_p=0.5"][c]["test_top10"]) * 100.0 - y_cc05) for c in scales
    )
    y_cc10 = float(sc["coherence_capital_p=1.0"]["c=1"]["test_top10"]) * 100.0
    y_g45_lo = float(sc["nematic_lohe_fixed_g=45.4"]["c=0.001"]["test_top10"]) * 100.0
    y_g45_hi = float(sc["nematic_lohe_fixed_g=45.4"]["c=1000"]["test_top10"]) * 100.0
    y_g10_hi = float(sc["nematic_lohe_g=10"]["c=1000"]["test_top10"]) * 100.0
    pr_g45_hi = float(sc["nematic_lohe_fixed_g=45.4"]["c=1000"]["PR_train"])

    ax1.text(1.42, y_cc05 + 2.3, f"{y_cc05:.2f}% ({y_cc05_drift:.2f} pp drift)", ha="center", va="bottom", fontsize=7.6, color=C_NAVY, fontweight="bold")
    ax1.text(2.0, y_cc10 - 2.8, f"{y_cc10:.2f}%", ha="center", va="top", fontsize=7.4, color=C_BLUE, fontweight="semibold")
    ax1.text(0.0, y_g45_lo - 2.8, f"{y_g45_lo:.2f}%", ha="center", va="top", fontsize=7.3, color="#B45309")

    ax1.annotate(
        f"Fixed-γ collapse at c=10³:\nγ=10 → {y_g10_hi:.2f}%\nγ=45.4 → {y_g45_hi:.2f}% (PR={pr_g45_hi:.2f})",
        xy=(1.96, y_g45_hi + 0.8),
        xytext=(0.74, 15.0),
        fontsize=7.3,
        color=C_CRIMSON,
        fontweight="semibold",
        arrowprops={"arrowstyle": "->", "color": C_CRIMSON, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "alpha": 0.96},
    )

    dz_p05 = max(
        float(sc["coherence_capital_p=0.5"]["c=0.001"]["max_abs_Z_diff_vs_c1"]),
        float(sc["coherence_capital_p=0.5"]["c=1000"]["max_abs_Z_diff_vs_c1"]),
    )
    dz_p10 = max(
        float(sc["coherence_capital_p=1.0"]["c=0.001"]["max_abs_Z_diff_vs_c1"]),
        float(sc["coherence_capital_p=1.0"]["c=1000"]["max_abs_Z_diff_vs_c1"]),
    )
    g_self = float(s_p05["gamma_self"])
    g_nys = float(wf["gamma_nys"])
    g_ratio = g_self / g_nys

    ax1.text(
        -0.12,
        29.0,
        f"p=0.5 Self-Tuning Fixed Point (0 eigh):\n"
        f"• γ_self = {g_self:.2f} vs. Tr(K_+) = {g_nys:.2f} ({g_ratio:.4f}×)\n"
        f"• 10⁶× max|ΔZ|: {dz_p05:.2e} (p=0.5), {dz_p10:.2e} (p=1.0)",
        fontsize=7.2,
        color="#1E293B",
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#F0F9FF", "edgecolor": C_SKY, "alpha": 0.96},
    )

    ax1.set_xticks(x_sc)
    ax1.set_xticklabels([r"$c = 10^{-3}$", r"$c = 10^{0}$ (natural)", r"$c = 10^{3}$"])
    ax1.set_xlim(-0.22, 2.28)
    ax1.set_ylim(-2.0, 82.0)
    ax1.set_xlabel(r"Coupling Rescaling Factor $c$   ($K \mapsto c\,K$, $10^{6}\times$ Span)")
    ax1.set_ylabel("5-LLM Held-Out test_388 Top-10 Retrieval (%)")
    ax1.set_title(r"A. $10^6\times$ Scale Invariance & $p = 1/2$ Self-Tuning (CONV-011)")
    ax1.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), fontsize=7.2)

    # --- Panel B: Full 50,257-Word English Atlas (CONV-012) ---
    w_arms = d12["part1_word_arms"]
    p1b = d12["part1b_inductive_unseen_words"]
    g_sym_auto = float(w_arms["CC_sym_p0.5"]["gamma_self"])

    order_b: List[Tuple[str, str, str]] = [
        ("fixed_gamma10_lohe", "Fixed-γ=10 Lohe (sym, 0 SVD)", C_CRIMSON),
        ("fixed_gamma_matched_lohe", f"Oracle γ={g_sym_auto:,.0f} Lohe (sym)", C_SLATE),
        ("CC_sym_p0.5", f"CC_sym p=0.5 (auto γ={g_sym_auto:,.0f})", C_ORANGE),
        ("G2_pmi_svd_unit", "Symmetric PMI-SVD (rand. SVD)", C_GRAY),
        ("CC_dirJW_p0.5", "CC_dirJW p=0.5 (dir JW, 0 SVD)", C_BLUE),
        ("CC_dirJW_p1.0", r"CC_dirJW p=1.0 ($I_\phi \cdot \mathrm{PR}$, 0 SVD)", C_NAVY),
        ("G3_dir_svd_unit", "Directed SVD (rand. SVD ref)", C_TEAL),
    ]

    yb = np.arange(len(order_b))
    t1_vals = [float(w_arms[k]["gpt2_wte_heldout"]["top1"]) * 100.0 for k, _, _ in order_b]
    t10_vals = [float(w_arms[k]["gpt2_wte_heldout"]["top10"]) * 100.0 for k, _, _ in order_b]
    cols_b = [c for _, _, c in order_b]
    lbls_b = [lbl for _, lbl, _ in order_b]

    ax2.barh(yb, t10_vals, height=0.66, color=cols_b, alpha=0.28, edgecolor=cols_b, linewidth=1.25, zorder=2)
    ax2.barh(yb, t1_vals, height=0.40, color=cols_b, alpha=0.92, edgecolor="white", linewidth=0.6, zorder=3)

    for yi, t1, t10, key in zip(yb, t1_vals, t10_vals, [k for k, _, _ in order_b]):
        is_hero = key in ("CC_dirJW_p1.0", "CC_dirJW_p0.5")
        ax2.text(
            t10 + 1.2,
            yi,
            f"{t1:.1f}% / {t10:.1f}%",
            va="center",
            ha="left",
            fontsize=7.6,
            color="#1E293B" if not is_hero else C_NAVY,
            fontweight="bold" if is_hero else "normal",
        )

    cc_ins = p1b["inductive_500way_gpt2"]
    svd_ins = p1b["svd_foldin_500way_gpt2"]
    ins_t1_gap_pp = (float(cc_ins["top1"]) - float(svd_ins["top1"])) * 100.0
    anc_d = float(p1b["anchor_drift"])
    iq_d = float(p1b["inter_query_drift"])
    ax2.text(
        18.0,
        -1.58,
        f"Part 1B Zero-Drift Inductive Insertion ({int(p1b['n_unseen_words'])} Masked Words, {anc_d:.1f} / {iq_d:.1f} Drift):\n"
        f"• CC_dirJW_p0.5 (0 SVD): {float(cc_ins['top1'])*100:.2f}% T1 / {float(cc_ins['top10'])*100:.2f}% T10 "
        f"({float(p1b['ms_per_word']):.3f} ms/word)\n"
        f"• Directed SVD Fold-In:   {float(svd_ins['top1'])*100:.2f}% T1 / {float(svd_ins['top10'])*100:.2f}% T10 "
        f"({float(p1b['svd_foldin_ms_per_word']):.3f} ms/word; honest {ins_t1_gap_pp:+.2f} pp T1 gap)",
        fontsize=7.15,
        color="#1E293B",
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8", "alpha": 0.96},
    )

    ax2.set_yticks(yb)
    ax2.set_yticklabels(lbls_b)
    ax2.set_xlim(0, 118.0)
    ax2.set_ylim(-1.90, 7.22)
    ax2.set_xlabel("2,000 Held-Out GPT-2 wte Words Behind One Rigid O(256) Map (T1 / T10 %)")
    ax2.set_title(f"B. Full V = {int(d12['vocab_size']):,}-Word English Atlas & Zero-Drift Insertion (CONV-012)")
    ax2.grid(True, axis="x", alpha=0.25, linestyle="--")

    leg_handles = [
        Patch(facecolor=C_NAVY, alpha=0.92, edgecolor="white", label="Top-1 Retrieval (solid inner)"),
        Patch(facecolor=C_NAVY, alpha=0.28, edgecolor=C_NAVY, lw=1.2, label="Top-10 Retrieval (shaded outer)"),
    ]
    ax2.legend(handles=leg_handles, loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=2, fontsize=7.2)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig1_coherence_capital_scale_invariance_50k")


# ---------------------------------------------------------------------------
# Figure 2: 50,257-Token WikiText-103 LM Perplexity & 20/20 Disjoint Chunks
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    d13 = load_json("results_organ4_procrustes_50k.json")
    p2 = d13["pillar2_wikitext103_50k_lm"]
    v13 = load_json("val_calibration_organ4_procrustes_50k.json")
    arms = p2["arms"]
    contrasts = p2["paired_contrasts_20chunks"]
    relax_diag = arms["procrustes_O128_plus_relax"]["relax_diagnostics"]
    relax_steps_13 = int(v13["locked_hyperparameters"]["relax_steps"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.0, 6.1), gridspec_kw={"width_ratios": [1.14, 1.06]}
    )

    arm_order: List[Tuple[str, str, str]] = [
        ("permuted_op_null", "Permuted O(128) Null", C_CRIMSON),
        ("identity_op_matched_alpha", "Identity Op (matched α=0.45)", C_GRAY),
        ("static_cc_atlas", "Static CC Atlas (lag-1)", C_SLATE),
        ("identity_op_val_alpha", "Identity Op (val α=0.30)", C_SLATE),
        ("ridge_linear_unit_rot", "Ridge Linear (unit-rot)", C_PURPLE),
        ("ridge_zero_prior_opt", "Ridge Zero-Prior (λ_rel=0.1)", C_PURPLE),
        ("ridge_linear_raw", "Ridge Linear Raw (λ=0.05)", C_PURPLE),
        ("abelian_torus_op", "Abelian Torus SO(2)^64", C_ORANGE),
        ("ridge_count_scaled_opt", "Ridge Count-Scaled (λ_rel=5)", C_VERMILION),
        ("procrustes_O128_gauge", "Procrustes O(128) Gauge (ρ=0)", C_BLUE),
        ("procrustes_O128_plus_relax", "Procrustes O(128) + Relax (γ=32)", C_NAVY),
    ]

    ya = np.arange(len(arm_order))
    ppls = [float(arms[k]["ppl_overall"]) for k, _, _ in arm_order]
    cols_a = [c for _, _, c in arm_order]
    lbls_a = [lbl for _, lbl, _ in arm_order]

    kn2_ppl = float(arms["symbolic_kn_bigram"]["ppl_overall"])
    tri_ppl = float(arms["symbolic_trigram_kn2_backoff"]["ppl_overall"])
    rel_ppl = float(arms["procrustes_O128_plus_relax"]["ppl_overall"])
    ratio_kn2 = rel_ppl / kn2_ppl
    ratio_tri = rel_ppl / tri_ppl

    d_rel_ppl = float(contrasts["procrustes_relax_vs_procrustes"]["delta_ppl"])
    d_rcs_ppl = float(contrasts["procrustes_vs_ridge_count_scaled"]["delta_ppl"])
    p_holm10_max = max(float(c["p_holm10"]) for c in contrasts.values())
    n_holm10 = len(contrasts)
    n_chunks = int(p2["n_disjoint_chunks"])

    ax1.axvspan(0, kn2_ppl, color="#F1F5F9", alpha=0.80, zorder=0)
    ax1.barh(ya, ppls, height=0.66, color=cols_a, alpha=0.90, edgecolor="white", zorder=3)

    ax1.axvline(tri_ppl, color=C_TEAL, linestyle="--", lw=1.45, zorder=4)
    ax1.axvline(kn2_ppl, color="#0F766E", linestyle="-.", lw=1.45, zorder=4)

    ax1.text(
        tri_ppl,
        10.72,
        f"KN-3\n{tri_ppl:.1f}",
        ha="center",
        va="bottom",
        fontsize=7.3,
        color=C_TEAL,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": C_TEAL, "alpha": 0.94},
    )
    ax1.text(
        kn2_ppl + 12.0,
        10.72,
        f"KN2 Bigram\n{kn2_ppl:.1f}",
        ha="left",
        va="bottom",
        fontsize=7.3,
        color="#0F766E",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#0F766E", "alpha": 0.94},
    )

    for yi, ppl, (k, _, _) in zip(ya, ppls, arm_order):
        is_top = k in ("procrustes_O128_plus_relax", "procrustes_O128_gauge")
        extra = ""
        if k == "procrustes_O128_plus_relax":
            extra = f"  ({d_rel_ppl:+.2f} vs gauge)"
        elif k == "procrustes_O128_gauge":
            extra = f"  ({d_rcs_ppl:+.2f} vs best Ridge)"
        ax1.text(
            ppl + 10.0,
            yi,
            f"{ppl:.2f}{extra}",
            va="center",
            ha="left",
            fontsize=7.5,
            color=C_NAVY if is_top else "#1E293B",
            fontweight="bold" if is_top else "normal",
        )

    ax1.text(
        210.0,
        -1.56,
        f"All {n_holm10} Holm-{n_holm10} contrasts win {n_chunks}/{n_chunks} disjoint chunks (p_holm10 = {p_holm10_max:.2e})\n"
        f"Honest ceiling: exact symbolic count models remain {ratio_kn2:.1f}×–{ratio_tri:.1f}× lower PPL",
        ha="left",
        va="bottom",
        fontsize=7.3,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F0F9FF", "edgecolor": C_SKY, "alpha": 0.96},
    )

    ax1.set_yticks(ya)
    ax1.set_yticklabels(lbls_a)
    ax1.set_xlim(0, 1005.0)
    ax1.set_ylim(-1.88, 12.05)
    ax1.set_xlabel("Held-Out WikiText-103 Test Perplexity (Lower Is Better; V = 50,257)")
    ax1.set_title("A. 50K WikiText-103 LM Perplexity Across All 11 Continuous Arms")
    ax1.grid(True, axis="x", alpha=0.25, linestyle="--")

    # --- Panel B: 20/20 Article-Disjoint Per-Chunk Paired NLL Reductions + Relax Telemetry ---
    chunks = np.arange(1, n_chunks + 1)
    nll_proc = np.asarray(arms["procrustes_O128_gauge"]["per_chunk_nll"], dtype=np.float64)
    nll_rel = np.asarray(arms["procrustes_O128_plus_relax"]["per_chunk_nll"], dtype=np.float64)
    nll_stat = np.asarray(arms["static_cc_atlas"]["per_chunk_nll"], dtype=np.float64)
    nll_abel = np.asarray(arms["abelian_torus_op"]["per_chunk_nll"], dtype=np.float64)
    nll_rcs = np.asarray(arms["ridge_count_scaled_opt"]["per_chunk_nll"], dtype=np.float64)

    d_stat = nll_stat - nll_proc
    d_abel = nll_abel - nll_proc
    d_rcs = nll_rcs - nll_proc
    d_rel = nll_proc - nll_rel
    n_base_better = int(np.sum(d_stat <= 0) + np.sum(d_abel <= 0) + np.sum(d_rcs <= 0) + np.sum(d_rel <= 0))
    n_total_pairs = 4 * n_chunks

    ax2.axhspan(-0.045, 0.0, color="#FEF2F2", alpha=0.75, zorder=0)
    ax2.axhline(0.0, color=C_CRIMSON, linestyle="--", lw=1.1, zorder=1)

    ax2.plot(chunks, d_stat, "-o", color=C_SLATE, lw=1.8, ms=4.8, label=f"Procrustes vs Static CC (+{float(contrasts['procrustes_vs_static_cc']['delta_nll_reduction']):.4f}, {int(contrasts['procrustes_vs_static_cc']['wins_a_better'])}/{n_chunks})", zorder=3)
    ax2.plot(chunks, d_abel, "-s", color=C_ORANGE, lw=1.8, ms=4.6, label=f"Procrustes vs Abelian SO(2)^64 (+{float(contrasts['procrustes_vs_abelian_torus']['delta_nll_reduction']):.4f}, {int(contrasts['procrustes_vs_abelian_torus']['wins_a_better'])}/{n_chunks})", zorder=3)
    ax2.plot(chunks, d_rcs, "-^", color=C_VERMILION, lw=1.8, ms=4.8, label=f"Procrustes vs Best Ridge (+{float(contrasts['procrustes_vs_ridge_count_scaled']['delta_nll_reduction']):.4f}, {int(contrasts['procrustes_vs_ridge_count_scaled']['wins_a_better'])}/{n_chunks})", zorder=3)
    ax2.plot(chunks, d_rel, "-D", color=C_NAVY, lw=2.2, ms=5.0, label=f"Procrustes+Relax vs Procrustes (+{float(contrasts['procrustes_relax_vs_procrustes']['delta_nll_reduction']):.4f}, {int(contrasts['procrustes_relax_vs_procrustes']['wins_a_better'])}/{n_chunks})", zorder=4)

    ax2.text(10.5, -0.023, f"Baseline Better ({n_base_better} / {n_total_pairs} chunk-arm pairs)", ha="center", va="center", fontsize=7.3, color=C_CRIMSON, style="italic")

    g_init = float(relax_diag["mean_grad_norm_init"])
    g_fin = float(relax_diag["mean_grad_norm_final"])
    e_drop = float(relax_diag["mean_energy_drop"])
    f_mov = float(relax_diag["frac_rows_moved"]) * 100.0
    ratio_g = g_init / g_fin
    g_nem_val = float(arms["procrustes_O128_plus_relax"]["gamma_nem"])

    inset = ax2.inset_axes([0.57, 0.64, 0.41, 0.30])
    inset.bar([0, 1], [g_init, g_fin], width=0.50, color=[C_BLUE, C_TEAL], edgecolor="white", zorder=3)
    inset.set_xticks([0, 1])
    inset.set_xticklabels(["Init", f"After {relax_steps_13} steps"], fontsize=7.0)
    inset.set_ylim(0, g_init * 1.38)
    inset.set_ylabel(r"$\|\nabla_S E\|$", fontsize=7.2, labelpad=2)
    inset.set_title(f"Relax Grad Collapse (ΔE={e_drop:.4f})", fontsize=7.2, fontweight="bold", pad=3)
    inset.set_xlabel(f"γ_nem={g_nem_val:.0f} | {f_mov:.4f}% active rows moved", fontsize=6.6, labelpad=2, color=C_SLATE)
    inset.tick_params(axis="y", labelsize=6.8)
    inset.grid(True, axis="y", alpha=0.25, linestyle="--")
    inset.text(0, g_init + 0.008, f"{g_init:.4f}", ha="center", va="bottom", fontsize=6.9, color=C_NAVY, fontweight="semibold")
    inset.text(1, g_fin + 0.014, f"{g_fin:.4f} ({ratio_g:.0f}×↓)", ha="center", va="bottom", fontsize=6.8, color=C_TEAL, fontweight="bold")
    inset.set_facecolor("#F8FAFC")

    ax2.set_xticks([1, 4, 8, 12, 16, 20])
    ax2.set_xlim(0.4, 20.6)
    ax2.set_ylim(-0.045, 0.59)
    ax2.set_xlabel(f"Article-Disjoint WikiText-103 Test Chunk Index ({int(p2['n_articles_test'])} Complete Articles, 0 Split)")
    ax2.set_ylabel("Paired NLL Reduction ΔNLL (nats, > 0 Favours Hero)")
    ax2.set_title("B. Unanimous 20/20 Chunk NLL Reductions & Relaxation Telemetry")
    ax2.grid(True, alpha=0.25, linestyle="--")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.995), fontsize=7.05)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig2_organ4_procrustes_50k_lm_and_relax")


# ---------------------------------------------------------------------------
# Figure 3: Pillar 1 R_super NPD Folding & Pillar 3 Honest English Trade-Off
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    d13 = load_json("results_organ4_procrustes_50k.json")
    p1_comb = d13["pillar1_r_super_npd_folding"]["summary"]["combined"]
    p1_con = d13["pillar1_r_super_npd_folding"]["paired_contrasts"]
    p3_arms = d13["pillar3_sentence_alignment_33articles"]["arms"]

    fig = plt.figure(figsize=(15.4, 5.9))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.18, 1.15], wspace=0.22)
    ax1 = fig.add_subplot(outer[0, 0])
    inner_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], wspace=0.10)
    ax2a = fig.add_subplot(inner_b[0, 0])
    ax2b = fig.add_subplot(inner_b[0, 1], sharey=ax2a)

    metrics = [
        ("outer_role_acc", "Outer\nRole"),
        ("outer_polarity_acc", "Outer\nPolarity"),
        ("inner_role_acc", "Inner\nSRC/ORC"),
        ("joint_all_exact_acc", "Joint ALL\nExact"),
    ]
    arms_p1 = [
        ("npd_r_super_applied", "NPD R_super Applied (O(48))", C_NAVY),
        ("npd_span_deletion_with_z_super", "Span-Del + z_super (no R_super)", C_TEAL),
        ("flat_unfolded_gauge", "Flat Unfolded Gauge", C_SLATE),
        ("abelian_commuting_signed", "Abelian Signed (fixed heuristic Q)", C_ORANGE),
    ]

    xg = np.arange(len(metrics))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    for (arm_k, lbl, col), off in zip(arms_p1, offsets):
        means = [float(p1_comb[arm_k][mk]["mean"]) * 100.0 for mk, _ in metrics]
        sds = [float(p1_comb[arm_k][mk]["std"]) * 100.0 for mk, _ in metrics]
        bars = ax1.bar(
            xg + off,
            means,
            width=w,
            yerr=sds,
            capsize=2.4,
            color=col,
            alpha=0.90,
            edgecolor="white",
            error_kw={"ecolor": "#1E293B", "elinewidth": 0.95},
            label=lbl,
            zorder=3,
        )
        for idx, (rect, m, sd) in enumerate(zip(bars, means, sds)):
            if arm_k == "npd_r_super_applied" or (arm_k == "npd_span_deletion_with_z_super" and idx in (1, 3)) or (arm_k == "abelian_commuting_signed" and idx in (1, 2)):
                y_txt = m + sd + 1.4
                if arm_k == "npd_r_super_applied" and idx == 2:
                    y_txt = m + sd + 2.2
                is_narrow_sd = arm_k == "npd_span_deletion_with_z_super" and idx in (1, 3)
                ax1.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    y_txt,
                    f"{m:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.2 if is_narrow_sd else 6.85,
                    color=col if col != C_ORANGE else "#B45309",
                    fontweight="bold" if arm_k == "npd_r_super_applied" else "semibold",
                    zorder=7,
                    bbox={"boxstyle": "round,pad=0.06", "facecolor": "white", "edgecolor": "none", "alpha": 0.85} if is_narrow_sd else None,
                )

    # Explicitly scoped Fable R2 existence witness (seeds 42611..42630; generator knowledge + gradient search)
    x_ab_inner = xg[2] + offsets[3]
    ab_inner_pct = float(p1_comb["abelian_commuting_signed"]["inner_role_acc"]["mean"]) * 100.0
    ax1.plot(
        [x_ab_inner, x_ab_inner],
        [POSTHOC_AUDIT_FABLE_R2_WITNESS_MIN_PCT, POSTHOC_AUDIT_FABLE_R2_WITNESS_MEAN_PCT],
        color=C_CRIMSON,
        lw=1.6,
        zorder=5,
    )
    ax1.scatter(
        [x_ab_inner],
        [POSTHOC_AUDIT_FABLE_R2_WITNESS_MEAN_PCT],
        s=76,
        color=C_CRIMSON,
        marker="D",
        edgecolor="white",
        lw=0.8,
        zorder=6,
        label=f"Fable R2 witness (seeds {POSTHOC_AUDIT_FABLE_R2_WITNESS_SEEDS})",
    )
    ax1.scatter([x_ab_inner], [POSTHOC_AUDIT_FABLE_R2_WITNESS_MIN_PCT], s=26, color=C_CRIMSON, marker="_", lw=1.8, zorder=6)
    ax1.annotate(
        f"Fable R2 witness: {POSTHOC_AUDIT_FABLE_R2_WITNESS_MEAN_PCT:.2f}% (min {POSTHOC_AUDIT_FABLE_R2_WITNESS_MIN_PCT:.2f}%)\n"
        f"seeds {POSTHOC_AUDIT_FABLE_R2_WITNESS_SEEDS}; gen-knowl.+grad\n"
        f"SO(2)²⁴ ({ab_inner_pct:.2f}% = fixed heur. Q only)",
        xy=(x_ab_inner + 0.03, POSTHOC_AUDIT_FABLE_R2_WITNESS_MEAN_PCT),
        xytext=(2.46, 91.5),
        fontsize=6.25,
        color=C_CRIMSON,
        fontweight="semibold",
        ha="left",
        va="bottom",
        arrowprops={"arrowstyle": "->", "color": C_CRIMSON, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "alpha": 0.96},
    )

    d_or = float(p1_con["r_super_vs_span_del_with_z_outer_role"]["delta_mean"]) * 100.0
    p_or = float(p1_con["r_super_vs_span_del_with_z_outer_role"]["p_holm6"])
    or_top = (
        float(p1_comb["npd_r_super_applied"]["outer_role_acc"]["mean"])
        + float(p1_comb["npd_r_super_applied"]["outer_role_acc"]["std"])
    ) * 100.0
    ax1.annotate(
        f"Honest outer-role trade-off:\n{d_or:+.2f} pp (p_holm6 = {p_or:.1e})",
        xy=(xg[0] + offsets[0], or_top + 6.8),
        xytext=(-0.38, 112.5),
        fontsize=6.85,
        color="#1E293B",
        ha="left",
        arrowprops={"arrowstyle": "->", "color": C_SLATE, "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "alpha": 0.95},
    )

    ax1.set_xticks(xg)
    ax1.set_xticklabels([lbl for _, lbl in metrics])
    ax1.set_xlim(-0.48, 4.05)
    ax1.set_ylim(0, 136.0)
    ax1.set_ylabel("Zero-Shot Combined Depth-2/3 Accuracy (%, 20 Fresh Seeds)")
    ax1.set_title("A. Pillar 1: Associative R_super NPD Folding (Seeds 42711..42730)")
    ax1.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="upper right", bbox_to_anchor=(0.995, 0.995), fontsize=6.65, ncol=2)

    composer_specs = [
        ("cc_procrustes_gauge", "Procrustes O(128)", C_NAVY, "D", 92),
        ("cc_identity_recurrent", "Identity Recurrent (R=I)", C_TEAL, "*", 130),
        ("cc_ordered_uv_unif", "UV Phase (CONV-012)", C_BLUE, "^", 76),
        ("cc_abelian_gauge", "Abelian SO(2)^64", C_ORANGE, "s", 70),
        ("cc_ridge_linear_raw", "Ridge Raw", C_PURPLE, "o", 68),
        ("cc_ridge_linear_unit_rot", "Ridge Unit-Rot", C_VERMILION, "P", 74),
        ("cc_mean", "Mean BOW", C_SLATE, "v", 68),
        ("cc_permuted_gauge_null", "Permuted Null", C_CRIMSON, "X", 78),
    ]

    offsets_g12: Dict[str, Tuple[float, float]] = {
        "cc_procrustes_gauge": (-14, 9),
        "cc_identity_recurrent": (-58, -26),
        "cc_ordered_uv_unif": (-18, -15),
        "cc_abelian_gauge": (7, -3),
        "cc_ridge_linear_raw": (7, -6),
        "cc_ridge_linear_unit_rot": (7, 5),
        "cc_mean": (7, 6),
        "cc_permuted_gauge_null": (7, 3),
    }
    offsets_q14: Dict[str, Tuple[float, float]] = {
        "cc_procrustes_gauge": (6, 5),
        "cc_identity_recurrent": (-76, 7),
        "cc_ordered_uv_unif": (-64, -14),
        "cc_abelian_gauge": (6, -3),
        "cc_ridge_linear_raw": (-52, -3),
        "cc_ridge_linear_unit_rot": (-66, 2),
        "cc_mean": (-18, 9),
        "cc_permuted_gauge_null": (6, 3),
    }

    for idx_b, (ax, llm_key, order_key, off_map, title_b, xlim_b) in enumerate([
        (ax2a, "gpt2_L12", "order_rev_shift_removed_2x2_gpt2_L12", offsets_g12, "B1. GPT-2 L12 (33 Articles)", (51.8, 65.2)),
        (ax2b, "qwen_L14", "order_rev_shift_removed_2x2_qwen_L14", offsets_q14, "B2. Qwen2.5-1.5B L14 (33 Articles)", (90.4, 98.4)),
    ]):
        ax.axhline(50.0, color=C_SLATE, linestyle=":", lw=1.1, zorder=1)
        if idx_b == 0:
            ax.text(xlim_b[0] + 0.25, 48.6, "BOW / Chance (50%)", fontsize=6.8, color=C_SLATE, va="top", style="italic")

        for ck, lbl, col, mk, sz in composer_specs:
            x_ret = float(p3_arms[ck][llm_key]["top1"]) * 100.0
            y_ord = float(p3_arms[ck][order_key]) * 100.0
            ax.scatter([x_ret], [y_ord], s=sz, color=col, marker=mk, edgecolor="white", lw=0.7, zorder=5)
            ox, oy = off_map[ck]
            short_lbl = {
                "cc_procrustes_gauge": f"Procrustes\n({x_ret:.2f}%, {y_ord:.2f}%)",
                "cc_identity_recurrent": f"Identity R=I\n({x_ret:.2f}%, {y_ord:.2f}%)",
                "cc_ordered_uv_unif": "UV Phase",
                "cc_abelian_gauge": "Abelian",
                "cc_ridge_linear_raw": "Ridge Raw",
                "cc_ridge_linear_unit_rot": "Ridge Unit",
                "cc_mean": "Mean BOW",
                "cc_permuted_gauge_null": "Permuted",
            }[ck]
            ax.annotate(
                short_lbl,
                xy=(x_ret, y_ord),
                xytext=(ox, oy),
                textcoords="offset points",
                fontsize=6.9,
                color=col if col != C_ORANGE else "#B45309",
                fontweight="bold" if ck in ("cc_procrustes_gauge", "cc_identity_recurrent") else "normal",
                arrowprops={"arrowstyle": "-", "color": "#CBD5E1", "lw": 0.7} if abs(ox) > 10 or abs(oy) > 10 else None,
            )

        ax.set_xlim(*xlim_b)
        ax.set_ylim(45.5, 88.5)
        ax.set_xlabel("Sentence Retrieval Top-1 (%)")
        ax.set_title(title_b, fontsize=9.8)
        ax.grid(True, alpha=0.25, linestyle="--")

    ax2a.set_ylabel("LOO Shift-Removed Fwd-vs-Rev Order 2×2 (%)")
    plt.setp(ax2b.get_yticklabels(), visible=False)

    ax2b.text(
        90.7,
        46.6,
        "Honest Pillar 3 trade-off:\nIdentity wins retrieval;\nProcrustes preserves order\nwhile other ops degrade it",
        fontsize=6.85,
        color="#1E293B",
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F0F9FF", "edgecolor": C_SKY, "alpha": 0.95},
    )

    fig.subplots_adjust(left=0.05, right=0.985, bottom=0.12, top=0.90)
    save_fig(fig, "fig3_r_super_npd_and_honest_english_tradeoff")


# ---------------------------------------------------------------------------
# Figure 4: CONV-014 Fiber-Bundle 50K Hybrid LM (Track A) & Compositional Closure (Track B)
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    d_fb = load_json("results_fiber_bundle_50k_lm.json")
    v_fb = load_json("val_calibration_fiber_bundle_50k.json")
    d_tb = load_json("results_track_b_compositional_algebra.json")

    fb_arms = d_fb["arms"]
    fb_con = d_fb["preregistered_contrasts_12"]
    relax_steps_14 = int(v_fb["locked_hyperparameters"]["sa_fb_relax_steps"])
    relax_gamma_14 = float(v_fb["locked_hyperparameters"]["sa_fb_relax_gamma_nem"])
    b1_blk = d_tb["part_b1_non_commutativity_closure"]
    b1_sum = b1_blk["summary"]
    b1_con = b1_blk["paired_contrasts_holm6"]
    b2_t2 = d_tb["part_b2_ii_intrinsic_zero_llm_role_binding"]["tier2_real_english_50k_gauge"]
    b2_t2_d1 = b2_t2["test_d1_unseen_nouns_verbs"]
    b2_t2_d2 = b2_t2["test_d2_zero_shot_doubly_nested"]
    b2_t2_con = b2_t2["paired_contrasts_holm6"]

    fig = plt.figure(figsize=(15.4, 10.0))
    gs = gridspec.GridSpec(2, 2, height_ratios=[0.90, 1.12], width_ratios=[1.12, 1.08], hspace=0.45, wspace=0.26)
    ax_a1 = fig.add_subplot(gs[0, 0])
    ax_a2 = fig.add_subplot(gs[1, 0])
    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b2 = fig.add_subplot(gs[1, 1])

    # --- Panel A1: Track A Tier 1 Standalone Zero-Count 50K LM ---
    sa_fb_ppl = float(fb_arms["sa_fiber_bundle"]["ppl_overall"])
    sa_rel_ppl = float(fb_arms["sa_fiber_bundle_plus_relax"]["ppl_overall"])
    t1_specs: List[Tuple[str, float, str, bool]] = [
        ("Fiber Bundle (uncentered β=0.5)", float(fb_arms["sa_fiber_bundle_uncentered"]["ppl_overall"]), C_GRAY, False),
        ("Procrustes O(128) Fiber (CONV-013)", float(fb_arms["sa_procrustes_fiber"]["ppl_overall"]), C_SLATE, False),
        ("Procrustes + Relax (CONV-013)", float(fb_arms["sa_procrustes_fiber_relax"]["ppl_overall"]), C_SKY, False),
        ("Fiber Bundle (centered base+fiber)", sa_fb_ppl, C_BLUE, False),
        ("Norm+re-β only (Opus R1 post-hoc)", POSTHOC_AUDIT_OPUS_R1_NORM_ONLY_PPL, C_ORANGE, True),
        (f"Fiber Bundle + Relax (γ={relax_gamma_14:.0f}, {relax_steps_14} st)", sa_rel_ppl, C_NAVY, False),
    ]
    y1 = np.arange(len(t1_specs))
    for yi, (lbl, val, col, is_posthoc) in zip(y1, t1_specs):
        ax_a1.barh(
            yi,
            val,
            height=0.64,
            color=col,
            alpha=0.55 if is_posthoc else 0.90,
            edgecolor=col if is_posthoc else "white",
            hatch="///" if is_posthoc else None,
            lw=1.1 if is_posthoc else 0.6,
            zorder=3,
        )
        suffix = ""
        if "centered base+fiber" in lbl:
            suffix = f"  (H1: {float(fb_con['H1_sa_fb_vs_sa_proc']['delta_ppl']):+.2f})"
        elif "Relax (γ=16" in lbl:
            suffix = f"  (H3: {float(fb_con['H3_sa_fb_relax_vs_sa_fb']['delta_ppl']):+.2f})"
        ax_a1.text(
            val + 8.0,
            yi,
            f"{val:.2f}{suffix}",
            va="center",
            ha="left",
            fontsize=7.4,
            color=C_NAVY if "Relax (γ=16" in lbl or "centered base+fiber" in lbl else "#1E293B",
            fontweight="bold" if "Relax (γ=16" in lbl or "centered base+fiber" in lbl else "normal",
        )

    renorm_part = sa_fb_ppl - POSTHOC_AUDIT_OPUS_R1_NORM_ONLY_PPL
    relax_part = POSTHOC_AUDIT_OPUS_R1_NORM_ONLY_PPL - sa_rel_ppl
    tot_h3 = sa_fb_ppl - sa_rel_ppl
    renorm_pct = 100.0 * renorm_part / tot_h3
    relax_pct = 100.0 * relax_part / tot_h3
    h1_h3_keys = ("H1_sa_fb_vs_sa_proc", "H2_sa_fb_vs_sa_fb_uncentered", "H3_sa_fb_relax_vs_sa_fb")
    h1_h3_min_w = min(int(fb_con[k]["wins_a_better"]) for k in h1_h3_keys)
    n_chunks_14 = len(fb_arms["sa_fiber_bundle"]["per_chunk_nll"])
    p_h1_h3 = max(float(fb_con[k]["p_holm12"]) for k in h1_h3_keys)
    ax_a1.text(
        16.0,
        -1.36,
        f"H1–H3 all {h1_h3_min_w}/{n_chunks_14} chunks (p_holm12 = {p_h1_h3:.2e}) | H3 split: -{renorm_part:.2f} renorm/re-β ({renorm_pct:.0f}%) + -{relax_part:.2f} relax ({relax_pct:.0f}%)",
        fontsize=7.0,
        color="#1E293B",
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F0F9FF", "edgecolor": C_SKY, "alpha": 0.96},
    )
    ax_a1.set_yticks(y1)
    ax_a1.set_yticklabels([s[0] for s in t1_specs], fontsize=8.0)
    ax_a1.set_xlim(0, 770.0)
    ax_a1.set_ylim(-1.62, 5.75)
    ax_a1.set_xlabel("WikiText-103 Test PPL (Zero Count Tables; Lower Is Better)")
    ax_a1.set_title("A1. Track A Tier 1: Standalone Zero-Count 50K LM (CONV-014A)")
    ax_a1.grid(True, axis="x", alpha=0.25, linestyle="--")

    # --- Panel A2: Track A Tier 2 Exact 50K Gibbs Hybrids (tau = 1.0) ---
    mkn3_ppl = float(fb_arms["symbolic_mkn_trigram"]["ppl_overall"])
    mkn3_nll = float(fb_arms["symbolic_mkn_trigram"]["nll_overall"])
    base_ppl = float(fb_arms["hybrid_mkn3_sem_base_only"]["ppl_overall"])
    base_nll = float(fb_arms["hybrid_mkn3_sem_base_only"]["nll_overall"])
    full3_ppl = float(fb_arms["hybrid_mkn3_full_fiber_bundle"]["ppl_overall"])
    full3_nll = float(fb_arms["hybrid_mkn3_full_fiber_bundle"]["nll_overall"])

    base_ppl_share = 100.0 * (mkn3_ppl - base_ppl) / (mkn3_ppl - full3_ppl)
    base_nll_share = 100.0 * (mkn3_nll - base_nll) / (mkn3_nll - full3_nll)
    h8 = fb_con["H8_hyb_mkn3_fb_vs_sem_base_only"]
    n_pass_h12 = sum(1 for c in fb_con.values() if float(c["p_holm12"]) < 0.05)

    t2_specs: List[Tuple[str, float, str, bool]] = [
        ("KN-3 (single D=0.75, CONV-013)", float(fb_arms["symbolic_kn_trigram_d075"]["ppl_overall"]), C_GRAY, False),
        ("Exact Chen–Goodman MKN-3", mkn3_ppl, C_SLATE, False),
        ("MKN-3 + Procrustes Fiber (γ₃)", float(fb_arms["hybrid_mkn3_procrustes_fiber_gated"]["ppl_overall"]), C_SKY, False),
        ("MKN-3 + Semantic Base Only", base_ppl, C_BLUE, False),
        ("MKN-3 + Full Fiber Bundle", full3_ppl, C_COBALT, False),
        ("4-gram MKN → raw MKN-3 (non-std)", float(fb_arms["symbolic_mkn_4gram"]["ppl_overall"]), C_SLATE, False),
        ("True Recursive MKN-4 (Opus R1)", POSTHOC_AUDIT_OPUS_R1_TRUE_MKN4_PPL, C_ORANGE, True),
        ("Order-4 + Full Fiber Bundle", float(fb_arms["hybrid_mkn4_full_fiber_bundle"]["ppl_overall"]), C_NAVY, False),
    ]
    y2 = np.arange(len(t2_specs))
    for yi, (lbl, val, col, is_posthoc) in zip(y2, t2_specs):
        ax_a2.barh(
            yi,
            val,
            height=0.65,
            color=col,
            alpha=0.55 if is_posthoc else 0.90,
            edgecolor=col if is_posthoc else "white",
            hatch="///" if is_posthoc else None,
            lw=1.1 if is_posthoc else 0.6,
            zorder=3,
        )
        suffix = ""
        if lbl == "MKN-3 + Full Fiber Bundle":
            suffix = f"  (H5: {float(fb_con['H5_hyb_mkn3_fb_vs_mkn3']['delta_ppl']):+.2f}; H8: {float(h8['delta_ppl']):+.2f})"
        elif lbl == "Order-4 + Full Fiber Bundle":
            diff_true = val - POSTHOC_AUDIT_OPUS_R1_TRUE_MKN4_PPL
            suffix = f"  (H12: {float(fb_con['H12_hyb_mkn4_fb_vs_mkn4']['delta_ppl']):+.2f} | {diff_true:+.2f} vs true MKN-4)"
        ax_a2.text(
            val + 1.4,
            yi,
            f"{val:.2f}{suffix}",
            va="center",
            ha="left",
            fontsize=7.3,
            color=C_NAVY if "Full Fiber Bundle" in lbl else "#1E293B",
            fontweight="bold" if "Full Fiber Bundle" in lbl else "normal",
        )

    ax_a2.text(
        2.5,
        -1.52,
        f"MKN-3 hybrid attribution: Base = {base_ppl_share:.1f}% of PPL drop ({base_nll_share:.1f}% NLL) | "
        f"H8 = {float(h8['delta_ppl']):+.2f} PPL ({int(h8['wins_a_better'])}/{int(h8['ties'])}/{int(h8['losses_b_better'])}, p={float(h8['p_holm12']):.2e})\n"
        f"All {n_pass_h12}/{len(fb_con)} Holm-12 PASS | Opus R1 chunk-0 base gain: +{POSTHOC_AUDIT_OPUS_R1_CHUNK0_FIRST_NATS:.3f} first-occ vs +{POSTHOC_AUDIT_OPUS_R1_CHUNK0_REPEAT_NATS:.3f} repeat",
        fontsize=6.9,
        color="#1E293B",
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F0F9FF", "edgecolor": C_SKY, "alpha": 0.96},
    )
    ax_a2.set_yticks(y2)
    ax_a2.set_yticklabels([s[0] for s in t2_specs], fontsize=8.0)
    ax_a2.set_xlim(0, 148.0)
    ax_a2.set_ylim(-1.82, 7.80)
    ax_a2.set_xlabel("WikiText-103 Test PPL (Exact 50,257-Way Gibbs, τ = 1.0)")
    ax_a2.set_title("A2. Track A Tier 2: Exact Full-50K Gibbs Fiber-Bundle Hybrids")
    ax_a2.grid(True, axis="x", alpha=0.25, linestyle="--")

    # --- Panel B1: Track B Part B1 DOF-Matched Non-Commutativity Closure ---
    b1_metrics = [
        ("b1a_2step_order_2x2", "B1-a 2-Step\nOrder 2×2"),
        ("b1a_3step_6perm_acc", "B1-a 3-Step\n6-Perm"),
        ("b1b_raw_order_2x2", "B1-b Raw\nOrder (loophole)"),
        ("b1b_interaction_2x2", "B1-b Noun×Order\nInteraction 2×2"),
    ]
    b1_arms = [
        ("nonab_block_O4x4_dof24", "Zero-NN O(4)⁴ (24c DOF)", C_NAVY),
        ("nonab_procrustes_O16", "Zero-NN O(16) (120c)", C_BLUE),
        ("comm_oracle_grad_O48_dof24", "Adam Comm. O(48) (24c)", C_ORANGE),
        ("comm_oracle_grad_O56_dof32", "Adam Comm. O(56) (24c+8b)", C_CRIMSON),
    ]
    xb1 = np.arange(len(b1_metrics))
    wb1 = 0.19
    offs_b1 = [-1.5 * wb1, -0.5 * wb1, 0.5 * wb1, 1.5 * wb1]

    for (ak, lbl, col), off in zip(b1_arms, offs_b1):
        vals = [float(b1_sum[ak][mk]["mean"]) * 100.0 for mk, _ in b1_metrics]
        bars = ax_b1.bar(xb1 + off, vals, width=wb1, color=col, alpha=0.90, edgecolor="white", label=lbl, zorder=3)
        for idx, (rect, v) in enumerate(zip(bars, vals)):
            if ak in ("nonab_block_O4x4_dof24", "comm_oracle_grad_O56_dof32"):
                ax_b1.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    v + 1.8,
                    f"{v:.1f}%" if v < 99.95 else "100%",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color=col,
                    fontweight="bold",
                )

    n_b1_pass = sum(1 for c in b1_con.values() if float(c["p_holm6"]) < 0.05)
    p_b1_max = max(float(c["p_holm6"]) for c in b1_con.values())
    b1_w = min(int(c["wins"]) for c in b1_con.values())
    b1_t = max(int(c["ties"]) for c in b1_con.values())
    b1_l = max(int(c["losses"]) for c in b1_con.values())
    ax_b1.text(
        1.5,
        -25.5,
        f"Scope (Token-tied linear recurrence, shared readout): {n_b1_pass}/{len(b1_con)} Holm-6 PASS ({b1_w}/{b1_t}/{b1_l}, p={p_b1_max:.2e})\n"
        f"Fable R1 out-of-class exceptions: pos-indexed SO(2)²⁴ → {POSTHOC_AUDIT_FABLE_R1_POS_INDEXED_B1A_PCT:.1f}% B1-a; step-norm → {POSTHOC_AUDIT_FABLE_R1_STEP_NORM_B1B_PCT:.1f}% B1-b",
        ha="center",
        va="top",
        fontsize=6.85,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "alpha": 0.95},
    )
    ax_b1.set_xticks(xb1)
    ax_b1.set_xticklabels([m[1] for m in b1_metrics], fontsize=7.8)
    ax_b1.set_xlim(-0.48, 3.48)
    ax_b1.set_ylim(0, 128.0)
    ax_b1.set_ylabel("Unseen-Noun Accuracy (%, 20 Fresh Seeds)")
    ax_b1.set_title("B1. Track B Part B1: Non-Commutativity Closure vs. Adam Oracles")
    ax_b1.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax_b1.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=2, fontsize=6.75)

    # --- Panel B2: Track B Part B2-(ii) Tier 2 Zero-Shot Depth-2 Intrinsic Role-Binding ---
    b2_metrics = [
        ("mat_subj_in_sent", "Matrix\nSubject"),
        ("emb_subj_in_sent", "Embedded\nSubject"),
        ("joint_mat_emb_subj_in_sent", "Joint In-Sent\n(Confirmatory)"),
    ]
    b2_arms = [
        ("real_en_npd_folded_O64", "Real-En NPD Folded O(64) [3 banks]", C_NAVY),
        ("real_en_flat_procrustes_O64", "Flat Procrustes O(64) [1 bank]", C_BLUE),
        ("real_en_abelian_commuting_O64", "Abelian O(64) [fixed Schur Q]", C_ORANGE),
        ("real_en_identity_recurrent", "Identity Recurrent", C_TEAL),
        ("real_en_bow_mean", "Mean BOW", C_SLATE),
    ]
    xb2 = np.arange(len(b2_metrics))
    wb2 = 0.155
    offs_b2 = [-2.0 * wb2, -1.0 * wb2, 0.0, 1.0 * wb2, 2.0 * wb2]

    for (ak, lbl, col), off in zip(b2_arms, offs_b2):
        vals = [float(b2_t2_d2[ak][mk]) * 100.0 for mk, _ in b2_metrics]
        bars = ax_b2.bar(xb2 + off, vals, width=wb2, color=col, alpha=0.90, edgecolor="white", label=lbl, zorder=3)
        for idx, (rect, v) in enumerate(zip(bars, vals)):
            if idx == 2 or ak == "real_en_npd_folded_O64":
                dy_b2 = 3.2 if (idx == 2 and ak == "real_en_bow_mean") else 1.3
                ax_b2.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    v + dy_b2,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.55,
                    color=col if col != C_ORANGE else "#B45309",
                    fontweight="bold" if ak == "real_en_npd_folded_O64" else "normal",
                )

    npd_d2_j = float(b2_t2_d2["real_en_npd_folded_O64"]["joint_mat_emb_subj_in_sent"]) * 100.0
    flt_d2_j = float(b2_t2_d2["real_en_flat_procrustes_O64"]["joint_mat_emb_subj_in_sent"]) * 100.0
    ab_d2_j = float(b2_t2_d2["real_en_abelian_commuting_O64"]["joint_mat_emb_subj_in_sent"]) * 100.0
    bow_d2_j = float(b2_t2_d2["real_en_bow_mean"]["joint_mat_emb_subj_in_sent"]) * 100.0
    d2_con_keys = ("d2_npd_vs_flat", "d2_npd_vs_abelian", "d2_npd_vs_bow")
    n_d2_pass = sum(1 for k in d2_con_keys if float(b2_t2_con[k]["p_holm6"]) < 0.05)
    p_d2_max = max(float(b2_t2_con[k]["p_holm6"]) for k in d2_con_keys)
    j40_d2 = float(b2_t2_d2["real_en_npd_folded_O64"]["joint_mat_emb_subj_40way_top1"]) * 100.0
    j40_d1 = float(b2_t2_d1["real_en_npd_folded_O64"]["joint_mat_emb_subj_40way_top1"]) * 100.0
    ax_b2.text(
        1.0,
        -22.0,
        f"Zero-shot D2 Joint (unseen 40 nouns & 16 verbs): {npd_d2_j:.1f}% vs {flt_d2_j:.1f}/{ab_d2_j:.1f}/{bow_d2_j:.1f}% ({n_d2_pass}/{len(d2_con_keys)} p_holm6={p_d2_max:.4f})\n"
        f"Honest caveats: 40-way Joint = {j40_d2:.1f}% D2 ({j40_d1:.1f}% D1); 3 banks vs 1 & no span-deletion-only control",
        ha="center",
        va="top",
        fontsize=6.85,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8", "alpha": 0.96},
    )
    ax_b2.set_xticks(xb2)
    ax_b2.set_xticklabels([m[1] for m in b2_metrics], fontsize=8.0)
    ax_b2.set_xlim(-0.48, 2.48)
    ax_b2.set_ylim(0, 96.0)
    ax_b2.set_ylabel("Zero-Shot Depth-2 In-Sentence Accuracy (%)")
    ax_b2.set_title("B2. Track B Part B2-(ii): Intrinsic Role-Binding on Real 50K Atlas")
    ax_b2.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax_b2.legend(loc="upper right", bbox_to_anchor=(0.995, 0.995), ncol=1, fontsize=6.65)

    fig.subplots_adjust(left=0.14, right=0.985, top=0.95, bottom=0.11)
    save_fig(fig, "fig4_fiber_bundle_50k_and_compositional_closure")


def main() -> None:
    configure_style()
    print("Generating Paper 4 publication figures from ../../results/*.json ...")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Done.")


if __name__ == "__main__":
    main()
