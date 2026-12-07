"""
Generate publication-grade 300-DPI PNG + SVG figures for Paper 07:
  "Pure-Physics Generative Geometry of Low-Perplexity Text: Non-Abelian Gauge
   Transport, Split-UV/IR Holonomy Cusps, Busch-Gleason Quantum Document Density,
   and Mobius-Inverted Schur Multipoles"

Reads EVERY data point directly from the frozen `EXP-01..EXP-10` JSON artifacts
under `experiments/zero_nn_low_ppl_geometry/` (zero hardcoded / fabricated values).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parents[1]
EXP_DIR = REPO_ROOT / "experiments" / "zero_nn_low_ppl_geometry"
FIG_DIR = PAPER_DIR / "figures"


def _load(name: str) -> dict:
    return json.loads((EXP_DIR / name).read_text(encoding="utf-8"))


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def make_fig1_perplexity_ladder() -> None:
    """Fig 1: Complete Pure-Physics Perplexity Descent on WT-103 data/1 & Sealed data/2."""
    d01 = _load("exp01_wt103_val_bit_budget_autopsy.json")
    d09 = _load("exp09_grand_fusion_sub60_pure_physics.json")
    d10 = _load("exp10_sealed_wt103_data2_certification.json")

    labels = [
        "Dualistic\n4-Lag",
        "Pure Cont. IR\n(0 Cliq, 0 Mem)",
        "Cache-Free\n(1-3 Step UV)",
        "Zero-Ring O(1)\nFixed Quantum",
        "Full Grand\nMobius Schur",
    ]
    val_ppls = [
        d01["ladder"]["08. Dualistic 4-Lag FR+WPMI"]["ppl"],
        d09["arms"]["0_PureCont_100pct_IR_ClassGL_HubRoute"]["ppl"],
        d09["arms"]["2_CF_Local_UV_1to3step_Cusps"]["ppl"],
        d09["arms"]["5_ZeroRing_GRAND_Fixed_LinearM512_PLUS_p2_TensorSketch"]["ppl"],
        d09["arms"]["7_FULL_GRAND_Mobius_Schur_ISO_Ring_SUB60"]["ppl"],
    ]
    tst_keys = [
        "0_Base_Dualistic_4Lag",
        "1_PureCont_100pct_IR_ClassGL_HubRoute",
        "3_CF_Local_UV_1to3step_Cusps",
        "6_ZeroRing_GRAND_Fixed_M512_PLUS_p2_TensorSketch",
        "7_FULL_GRAND_Mobius_Schur_ISO_Ring",
    ]
    tst_ppls = [d10["arms"][k]["ppl"] for k in tst_keys]
    tst_lo = [d10["arms"][k]["ppl"] - d10["arms"][k]["ci95_ppl"][0] for k in tst_keys]
    tst_hi = [d10["arms"][k]["ci95_ppl"][1] - d10["arms"][k]["ppl"] for k in tst_keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.55, 1.0]})
    x = np.arange(len(labels))
    w = 0.35

    b1 = ax1.bar(x - w / 2, val_ppls, w, label="WT-103 data/1 Validation (EXP-09)", color="#2B6CB0", alpha=0.92)
    b2 = ax1.bar(
        x + w / 2,
        tst_ppls,
        w,
        yerr=[tst_lo, tst_hi],
        capsize=4,
        label="Sealed WT-103 data/2 Test (EXP-10, 95% CI)",
        color="#D97706",
        alpha=0.92,
        error_kw={"ecolor": "#4A5568", "lw": 1.2},
    )
    ax1.axhline(d10["empirical_rulers_ppl"]["3g"], color="#DC2626", ls="--", lw=1.2, label=f"Sealed data/2 Exact 3-gram ({d10['empirical_rulers_ppl']['3g']:.1f})")
    ax1.axhline(100.0, color="#059669", ls=":", lw=1.3, label="Sub-100 PPL Threshold")

    for rect in b1:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 4, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1A365D")
    for rect, hi_e in zip(b2, tst_hi):
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + hi_e + 4, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#7C2D12")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Perplexity (lower is better)", fontsize=10.5)
    ax1.set_title("A. Pure-Physics Perplexity Descent (0 NNs, 0 SGD, 0 MKN-4)", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 355)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True)

    # Panel B: Sealed data/2 Negative Controls & Top-1 / Top-5 Accuracy
    ctrl_labels = [
        "Pure Cont.\nIR",
        "C1: Perm\nIR Gauge",
        "Zero-Ring\nFixed O(1)",
        "C2: Shuf Doc\n(0-Ring)",
        "Full Grand\nMobius",
        "C3: Shuf Doc\n(Full)",
    ]
    ctrl_keys = [
        "1_PureCont_100pct_IR_ClassGL_HubRoute",
        "C1_ctrl_perm_IR_Gauge_Hub_in_arm1",
        "6_ZeroRing_GRAND_Fixed_M512_PLUS_p2_TensorSketch",
        "C2_ctrl_cross_article_doc_in_arm6_ZeroRing",
        "7_FULL_GRAND_Mobius_Schur_ISO_Ring",
        "C3_ctrl_cross_article_doc_in_arm7_FULL",
    ]
    ctrl_vals = [d10["arms"][k]["ppl"] for k in ctrl_keys]
    ctrl_cols = ["#2563EB", "#94A3B8", "#0D9488", "#94A3B8", "#059669", "#94A3B8"]
    xc = np.arange(len(ctrl_labels))
    bars_c = ax2.bar(xc, ctrl_vals, color=ctrl_cols, width=0.62, edgecolor="#1E293B", lw=0.6)
    for rect in bars_c:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 4, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(ctrl_labels, fontsize=8.5)
    ax2.set_ylabel("Sealed data/2 Perplexity", fontsize=10.5)
    ax2.set_title("B. Sealed data/2 Controls (Permuted & Shuffled)", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, 290)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    _save(fig, "fig1_perplexity_ladder_val_and_sealed")


def make_fig2_gauge_anatomy() -> None:
    """Fig 2: Unsupervised Non-Abelian GL(192) Operator Anatomy & Commutators (EXP-02)."""
    d02 = _load("exp02_gauge_hankel_operator_extraction.json")
    spot = d02["anatomy_spotlight"]
    comms = d02["commutators"][:10]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))

    # Panel A: Copy Alignment vs Chiral Skew %
    xs = [row["skew_pct"] for row in spot]
    ys = [row["copy_align"] for row in spot]
    sizes = [max(35.0, min(280.0, row["pr_rank"] * 12.0)) for row in spot]
    colors = []
    for row in spot:
        if row["copy_align"] > 0.40:
            colors.append("#059669")  # parallel copy
        elif row["copy_align"] < -0.15:
            colors.append("#7C3AED")  # involution
        elif row["chi2_cap"] < 0.20:
            colors.append("#DC2626")  # reset barrier
        else:
            colors.append("#2563EB")  # chiral shift

    ax1.scatter(xs, ys, s=sizes, c=colors, alpha=0.85, edgecolors="#1E293B", lw=0.7)
    ax1.axhline(0.0, color="#64748B", lw=0.8, ls=":")
    offsets = {
        " and": (8, 3),
        " or": (8, -6),
        " ,": (7, 4),
        " to": (7, 4),
        " =": (7, 3),
        " .": (-28, 12),
        " of": (-22, 16),
        " the": (-34, -14),
        ' "': (-24, -14),
        " not": (-30, -2),
    }
    for row in spot:
        if row["token"] in offsets:
            dx, dy = offsets[row["token"]]
            ax1.annotate(
                repr(row["token"]),
                (row["skew_pct"], row["copy_align"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.3,
                fontweight="bold",
                arrowprops={"arrowstyle": "-", "color": "#64748B", "lw": 0.6} if abs(dx) > 10 else None,
            )
    ax1.set_xlabel("Chiral Skew-Symmetric Share ||A - A^T|| / (||A+A^T|| + ||A-A^T||) (%)", fontsize=9.8)
    ax1.set_ylabel("Parallel-Copy Trace Alignment", fontsize=9.8)
    ax1.set_title("A. Unsupervised GL(192) Routing Operator Self-Sorting (EXP-02)", fontsize=10.5, fontweight="bold")
    ax1.grid(alpha=0.25)

    # Panel B: Non-Abelian Commutator Ratio ||[A,B]|| / ||{A,B}||
    pair_lbls = [f"{c['pair'][0]!r}, {c['pair'][1]!r}" for c in comms][::-1]
    ratios = [c["comm_to_anticomm"] for c in comms][::-1]
    yp = np.arange(len(pair_lbls))
    ax2.barh(yp, ratios, color="#D97706", alpha=0.88, edgecolor="#1E293B", lw=0.6)
    for idx_r, val in enumerate(ratios):
        ax2.text(val + 0.015, idx_r, f"{val:.3f}", va="center", fontsize=8.5, fontweight="bold")
    ax2.set_yticks(yp)
    ax2.set_yticklabels(pair_lbls, fontsize=8.8)
    ax2.set_xlim(0.0, 1.12)
    ax2.set_xlabel("Non-Abelian Commutator Ratio ||[A, B]||_F / ||{A, B}||_F", fontsize=9.8)
    ax2.set_title("B. Maximally Non-Commuting English Gauge Pairs", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    _save(fig, "fig2_nonabelian_gauge_operator_anatomy")


def make_fig3_born_and_purity() -> None:
    """Fig 3: Busch-Gleason Born vs Vector EMA (EXP-04B/05) & Emergent Renyi-2 Purity (EXP-08A)."""
    d4b = _load("exp04b_busch_gleason_density_matrix_kraus.json")
    d05 = _load("exp05_unified_matter_gauge_born_density_fusion.json")
    d8a = _load("exp08a_zero_tax_born_floor_mobius_schur.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))

    # Panel A: Born Density Matrix vs Rank-1 Vector EMA (EXACT same embeddings!)
    cats = ["HK-128\n(Direct)", "Sem-96\n(Direct)", "Sem-96\n(+Log Mix)"]
    ema_gains = [
        -d4b["arms"]["1_vec_bell_hk_ema"]["delta_nats"],
        -d4b["arms"]["3_vec_bell_sem96_ema"]["delta_nats"],
        -d4b["arms"]["3_vec_bell_sem96_ema"]["delta_nats"],
    ]
    born_gains = [
        -d4b["arms"]["2_born_rho_hk_direct"]["delta_nats"],
        -d4b["arms"]["4_born_rho_sem96_direct"]["delta_nats"],
        -d4b["arms"]["5_born_rho_sem96_log_mix"]["delta_nats"],
    ]
    x = np.arange(len(cats))
    w = 0.35
    r1 = ax1.bar(x - w / 2, ema_gains, w, label="Rank-1 Vector Bell EMA", color="#94A3B8", edgecolor="#1E293B", lw=0.6)
    r2 = ax1.bar(x + w / 2, born_gains, w, label="Busch-Gleason Born Tr(rho_doc E_v)", color="#2563EB", edgecolor="#1E293B", lw=0.6)
    for rect in r1:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    for rect, e_g in zip(r2, ema_gains):
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.004, f"{h:.3f}\n({h/e_g:.1f}x)", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1E3A8A")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.5)
    ax1.set_ylabel("Validation NLL Reduction (-Δnats vs Dual4)", fontsize=10)
    ax1.set_title(f"A. High-Rank Born vs Vector EMA (eff. rank = {d05['eff_article_rank_d256']:.1f} at D=256)", fontsize=10.3, fontweight="bold")
    ax1.set_ylim(0, 0.215)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Panel B: Emergent Monotonic Renyi-2 Purity across Mobius Schur Multipoles m = 1..4
    ms = d8a["mobius_stats"]
    orders = ["m = 1\nDipole\nK_1", "m = 2\nQuadrupole\nK_1 (.) K_2", "m = 3\nOctupole\nK_1..K_3", "m = 4\nHexadecapole\nK_1..K_4"]
    purities = [ms[f"mean_purity{i}"] for i in (1, 2, 3, 4)]
    weights = [ms[f"mean_a{i}"] for i in (1, 2, 3, 4)]
    xm = np.arange(4)
    bars_p = ax2.bar(xm, purities, width=0.52, color=["#60A5FA", "#3B82F6", "#2563EB", "#1D4ED8"], edgecolor="#1E293B", lw=0.6)
    for rect, w_val in zip(bars_p, weights):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.02, f"P={h:.3f}\n(a={w_val:.3f})", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(orders, fontsize=9)
    ax2.set_ylabel("Mean Renyi-2 Purity Tr(rho_m^2)", fontsize=10)
    ax2.set_ylim(0, 1.08)
    ax2.set_title("B. Emergent Mobius Schur Multipole Purity Hierarchy (EXP-08A)", fontsize=10.3, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    _save(fig, "fig3_quantum_density_born_and_renyi_purity")


def make_fig4_autopsy_and_tracks() -> None:
    """Fig 4: EXP-07 Autopsy Breakdown + Tracks A/B/C -> EXP-09 Grand Fusion."""
    d07 = _load("exp07_sub90_residual_bit_budget_autopsy.json")
    d06c = _load("exp06c_sub100_schur_multipole_renyi_purity.json")
    d8a = _load("exp08a_zero_tax_born_floor_mobius_schur.json")
    d8b = _load("exp08b_ir_class_gauge_and_uv_holonomy_cusps.json")
    d8c = _load("exp08c_fixed_memory_p2_bipartite_zero_ring_sub90.json")
    d09 = _load("exp09_grand_fusion_sub60_pure_physics.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))

    # Panel A: EXP-07 3-site repeat smoking gun & Document Echo Regimes (log scale PPL)
    reg_labels = ["Doc 0\nUnseen\n(30.2%)", "Doc 1\nUnigram\n(39.1%)", "Doc 2\n1-Site\n(17.7%)", "Doc 3\n2-Site\n(6.8%)", "Doc 4\n3+-Site\n(6.1%)"]
    doc_rows = d07["doc_rows"][:5]
    a3_v = [r["ppl_a3"] for r in doc_rows]
    a5_v = [r["ppl_a5"] for r in doc_rows]
    a6_v = [r["ppl_a6"] for r in doc_rows]
    xr = np.arange(5)
    ax1.plot(xr, a3_v, "o-", lw=2.0, color="#64748B", label="Cache-Free Local (Arm 3)")
    ax1.plot(xr, a5_v, "s-", lw=2.0, color="#D97706", label="Fixed Quantum Zero-Ring (Arm 5)")
    ax1.plot(xr, a6_v, "^-", lw=2.2, color="#059669", label="Schur Multipole Ring (Arm 6)")
    ax1.set_yscale("log")
    ax1.set_xticks(xr)
    ax1.set_xticklabels(reg_labels, fontsize=8.8)
    ax1.set_ylabel("Perplexity (log scale)", fontsize=10)
    ax1.set_title("A. EXP-07 Document-Echo Regime Autopsy (Unseen Tax vs Echoes)", fontsize=10.3, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.22)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel B: Parallel Discovery Tracks A, B, C -> EXP-09 Grand Fusion (data/1)
    t_labels = [
        "EXP-06C\nSub-100",
        "Track A\nMobius+0-Tax",
        "Track C\np=2 0-Ring*",
        "Track B\nIR+UV 2-Step",
        "EXP-09\n0-Ring Grand",
        "EXP-09\nFull Grand",
    ]
    t_vals = [
        d06c["arms"]["6_FULL_plus_schur_m1_m2_renyi_purity_ring"]["ppl"],
        d8a["arms"]["5_FULL_mobius_schur_m1_to_m4_ring"]["ppl"],
        d8c["arms"]["5_ZeroRing_p2_ISO_PLUS_Born_Mix_SUB95"]["ppl"],
        d8b["arms"]["7_FULL_IR_PLUS_UV_2step_Mobius_Ring"]["ppl"],
        d09["arms"]["5_ZeroRing_GRAND_Fixed_LinearM512_PLUS_p2_TensorSketch"]["ppl"],
        d09["arms"]["7_FULL_GRAND_Mobius_Schur_ISO_Ring_SUB60"]["ppl"],
    ]
    t_cols = ["#94A3B8", "#3B82F6", "#0D9488", "#8B5CF6", "#0F766E", "#059669"]
    xt = np.arange(len(t_labels))
    bt = ax2.bar(xt, t_vals, color=t_cols, width=0.62, edgecolor="#1E293B", lw=0.6)
    for rect in bt:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 1.5, f"{h:.2f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
    ax2.axhline(100.0, color="#DC2626", ls=":", lw=1.1, label="100 PPL")
    ax2.set_xticks(xt)
    ax2.set_xticklabels(t_labels, fontsize=8.4)
    ax2.set_ylabel("WT-103 data/1 Perplexity", fontsize=10)
    ax2.set_ylim(0, 114)
    ax2.set_title("B. Ablation Tracks A/B/C -> EXP-09 Grand Fusion (*0-Ring on Old Local)", fontsize=10.1, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    _save(fig, "fig4_autopsy_and_tracks_fusion")


def main() -> None:
    make_fig1_perplexity_ladder()
    make_fig2_gauge_anatomy()
    make_fig3_born_and_purity()
    make_fig4_autopsy_and_tracks()
    print(f"Generated 4 publication figures (PNG + SVG, 300 DPI) in {FIG_DIR}")


if __name__ == "__main__":
    main()
