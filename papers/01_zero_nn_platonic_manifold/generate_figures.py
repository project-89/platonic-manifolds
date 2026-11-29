#!/usr/bin/env python3
"""
Publication-Grade Figure Generator for Paper 1 (v2.1.0):
  "The Analytical Shape of Shared Representations: Coupled-Oscillator Physics,
   Spectral Unification, and Zero-NN Steering of Five LLMs"

Generates 3 crisp, zero-chemistry, zero-dynamics 300-DPI PNG + vector SVG
figures inside `./figures/`:
  1. `fig1_pareto_spectral_unification.{png,svg}`
     - Panel A: 3-family continuous 5-LLM Pareto curve (`results_boltzmann_nematic_pareto.json`)
     - Panel B: 5-family val-selected 5-LLM plateau & unreg vs. reg whitening (`results_pareto_burg_resolvent_5llm.json`)
  2. `fig2_e6_v4_live_5llm_steering.{png,svg}`
     - Panel A: E6 v4 complete zero-NN solver & control decomposition (read from `./MANUSCRIPT.md` §5.1)
     - Panel B: Per-LLM E6 v4 confirmatory breakdown across all 5 flagship 7B-9B LLMs (read from `./MANUSCRIPT.md` §5.1)
  3. `fig3_e7b_symmetry_and_waterfilling.{png,svg}`
     - Panel A: E7b O(d) / S_K symmetry-breaking curve (`N = 0..900`, parsed directly from `../../audits/FINDINGS_E7.md`)
     - Panel B: Synthetic 5-cluster graph (`N = 120`, seed 7) full-spectrahedron water-filling phase transition
       (`gamma <= mu_F` rank-1 Fiedler collapse -> `gamma_Nys = Tr(K_+)` exact Nyström coincidence vs. full-rank cures
       on the same `N = 120` spectrahedron, plus actual `zero_nn.solve_nystrom` S^{D-1} embedding PR)

Strictly relative repository paths; zero hardcoded machine paths; pure NumPy + SciPy + Matplotlib.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib as mpl
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
RESULTS_DIR = REPO_ROOT / "results"
AUDITS_DIR = REPO_ROOT / "audits"
FIG_DIR = HERE / "figures"

if (REPO_ROOT / "zero_nn").is_dir() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zero_nn import (
    build_sym_knn_coupling,
    participation_ratio,
    row_l2_normalize,
    solve_nystrom,
)

# Colorblind-safe scientific palette (Okabe-Ito / Paul Tol inspired)
C_BLUE = "#0072B2"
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
            "legend.framealpha": 0.93,
            "legend.edgecolor": "#CBD5E1",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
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
# Figure 1: Five-LLM Pareto Convergence & 5-Family Val-Selected Plateau
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    pareto = load_json("results_boltzmann_nematic_pareto.json")
    pareto5 = load_json("results_pareto_burg_resolvent_5llm.json")
    sol5 = pareto5["solvers"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.08, 1.15]})

    # --- Panel A: 3-Family Continuous 5-LLM Pareto Curve + Unreg vs. Reg Whitening ---
    def _extract_series(prefix: str) -> Tuple[np.ndarray, np.ndarray]:
        pts = [
            (float(v["PR_train"]), float(v["mean_5llm_top10"]) * 100.0)
            for k, v in pareto.items()
            if k.startswith(prefix)
        ]
        pts.sort(key=lambda x: x[0])
        return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])

    pr_n, t10_n = _extract_series("nematic_lohe_")
    pr_b, t10_b = _extract_series("boltzmann_lohe_")
    pr_y, t10_y = _extract_series("nystrom_")

    ax1.plot(pr_b, t10_b, "-s", color=C_ORANGE, lw=1.8, ms=6.0, label="Full-Order Boltzmann-Lohe (β, λ; PR≤68)", zorder=3)
    ax1.plot(pr_n, t10_n, "-o", color=C_BLUE, lw=2.1, ms=6.5, label="2nd-Order Nematic Lohe (γ = 2..40)", zorder=4)
    ax1.plot(pr_y, t10_y, "--^", color=C_TEAL, lw=1.9, ms=6.5, label="Unregularized Nyström (t = 1.0 → 0.0)", zorder=4)

    burg_keys = [
        "burg_logdet_lohe_a=0.25",
        "burg_logdet_lohe_a=0.5",
        "burg_logdet_lohe_a=1.0",
        "burg_logdet_lohe_a=2.0",
        "burg_logdet_lohe_a=3.0",
        "burg_logdet_lohe_a=5.0",
    ]
    pr_burg = [float(sol5[k]["PR_train"]) for k in burg_keys]
    t10_burg = [float(sol5[k]["combined_629"]["top10"]) * 100.0 for k in burg_keys]
    ax1.plot(pr_burg, t10_burg, ":d", color=C_CRIMSON, alpha=0.60, lw=1.4, ms=4.8, label="Burg Log-Det Lohe (α = 0.25..5)", zorder=2)

    # Regularized whitening point (tikh_nys_t=0.0, eta=0.05)
    tn0_pr = float(sol5["tikh_nys_t=0.0"]["PR_train"])
    tn0_t10 = float(sol5["tikh_nys_t=0.0"]["combined_629"]["top10"]) * 100.0
    ax1.scatter([tn0_pr], [tn0_t10], s=78, color=C_SKY, marker="v", edgecolor=C_NAVY, linewidth=0.9, zorder=6, label="Reg. whitened Nyström (η=0.05, t=0)")

    # Auto-gamma Nematic Lohe highlight
    ag_pr = float(sol5["nematic_lohe_auto_g=45.4"]["PR_train"])
    ag_t10 = float(sol5["nematic_lohe_auto_g=45.4"]["combined_629"]["top10"]) * 100.0
    ax1.scatter([ag_pr], [ag_t10], s=74, color=C_NAVY, marker="D", edgecolor="white", linewidth=0.8, zorder=6)

    ax1.annotate(
        f"Auto-γ Lohe (γ=45.4)\n({ag_t10:.1f}%)",
        xy=(ag_pr, ag_t10),
        xytext=(-14, 24),
        textcoords="offset points",
        fontsize=7.2,
        color=C_NAVY,
        fontweight="semibold",
        arrowprops={"arrowstyle": "->", "color": C_NAVY, "lw": 0.85},
    )
    ax1.annotate(
        f"Reg. whitened t=0\n(η=0.05: {tn0_t10:.1f}%)",
        xy=(tn0_pr, tn0_t10),
        xytext=(-18, 25),
        textcoords="offset points",
        fontsize=7.1,
        color=C_NAVY,
        fontweight="semibold",
        arrowprops={"arrowstyle": "->", "color": C_NAVY, "lw": 0.8},
    )

    nys05_pr = float(pareto["nystrom_t=0.5"]["PR_train"])
    nys05_t10 = float(pareto["nystrom_t=0.5"]["mean_5llm_top10"]) * 100.0
    nys05_sec = float(pareto["nystrom_t=0.5"]["solve_sec"])
    ax1.annotate(
        f"Nyström t=0.5\n({nys05_t10:.1f}%, {nys05_sec:.2f}s)",
        xy=(nys05_pr, nys05_t10),
        xytext=(-78, -32),
        textcoords="offset points",
        fontsize=7.2,
        color=C_TEAL,
        fontweight="semibold",
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 0.8},
    )

    nys00_pr = float(pareto["nystrom_t=0.0"]["PR_train"])
    nys00_t10 = float(pareto["nystrom_t=0.0"]["mean_5llm_top10"]) * 100.0
    ax1.annotate(
        f"Unreg. whitened t=0\nPR={nys00_pr:.1f} → {nys00_t10:.1f}%\n(floor 1e-6 SNR drop)",
        xy=(nys00_pr, nys00_t10),
        xytext=(-105, -40),
        textcoords="offset points",
        fontsize=7.2,
        color=C_SLATE,
        arrowprops={"arrowstyle": "->", "color": C_SLATE, "lw": 0.85},
    )

    # Plateau band computed from val_selected_per_family
    sel_keys = list(pareto5["val_selected_per_family"].values())
    comb_min = min(float(sol5[k]["combined_629"]["top10"]) * 100.0 for k in sel_keys)
    comb_max = max(float(sol5[k]["combined_629"]["top10"]) * 100.0 for k in sel_keys)
    ax1.axhspan(comb_min, comb_max, color=C_SKY, alpha=0.14, zorder=1)
    llm_ref = float(pareto["reference_LLM_to_LLM_20pairs"]["mean_5llm_top10"]) * 100.0
    ax1.text(
        4,
        66.8,
        f"Val-selected 5-family band:\n{comb_min:.2f}%–{comb_max:.2f}% comb-629 (~63% of {llm_ref:.1f}% LLM ceiling)",
        fontsize=7.0,
        color=C_NAVY,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#F0F9FF", "edgecolor": C_SKY, "alpha": 0.95},
    )

    ax1.set_title("A. Continuous 5-LLM Pareto Convergence (comb-629)")
    ax1.set_xlabel("Train Participation Ratio (Effective Rank, PR)")
    ax1.set_ylabel("5-LLM Held-Out Top-10 Retrieval (%, comb-629)")
    ax1.set_xlim(0, 240)
    ax1.set_ylim(16, 74.0)
    ax1.grid(True, alpha=0.25, linestyle="--")
    ax1.legend(loc="lower right", frameon=True, fontsize=7.3)

    # --- Panel B: 5-Family Val-Selected Test-388 Plateau & Spectral Contrasts ---
    arms_b = [
        ("burg_logdet_lohe_a=0.25", "Burg α=0.25\n(ridge collapse)", C_CRIMSON),
        ("nematic_lohe_g=10", "Nematic γ=10\n(rank-starved)", C_ORANGE),
        ("tikh_nys_t=0.0", "Reg. Whit. t=0\n(η=0.05)", C_SKY),
        ("burg_logdet_lohe_a=2.0", "Burg Lohe α=2\n(val-sel)", C_PURPLE),
        ("tikh_resolvent_d=1.0", "Resolvent δ=1\n(val-sel)", C_VERMILION),
        ("tikh_heat_kernel_b=2.0", "Heat β=2\n(val-sel)", C_TEAL),
        ("nystrom_t=0.5", "Nyström t=0.5\n(val-sel)", C_BLUE),
        ("product_sphere_wk_x_wd_burg_a1", "Prod. Sphere\nS¹²⁷×S¹²⁷", C_SLATE),
        ("nematic_lohe_auto_g=45.4", "Auto-γ Lohe\n(γ=Tr(K+), val-sel)", C_NAVY),
    ]
    y_pos = np.arange(len(arms_b))
    test_vals = [float(sol5[k]["test_388"]["top10"]) * 100.0 for k, _, _ in arms_b]
    pr_vals = [float(sol5[k]["PR_train"]) for k, _, _ in arms_b]
    colors_b = [c for _, _, c in arms_b]
    labels_b = [l for _, l, _ in arms_b]

    bars = ax2.barh(y_pos, test_vals, height=0.66, color=colors_b, alpha=0.90, edgecolor="white", zorder=3)
    for bar, tv, pv in zip(bars, test_vals, pr_vals):
        ax2.text(
            tv + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{tv:.2f}% (PR {pv:.0f})",
            va="center",
            ha="left",
            fontsize=7.4,
            fontweight="semibold",
            color="#1E293B",
            bbox={"boxstyle": "square,pad=0.06", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            zorder=5,
        )

    test_min = min(float(sol5[k]["test_388"]["top10"]) * 100.0 for k in sel_keys)
    test_max = max(float(sol5[k]["test_388"]["top10"]) * 100.0 for k in sel_keys)
    ax2.axvspan(test_min, test_max, color=C_SKY, alpha=0.14, zorder=0)

    bge_t10 = float(sol5["REF_neural_emb_bge_large_E_context"]["test_388"]["top10"]) * 100.0
    e5_t10 = float(sol5["REF_neural_emb_e5_large_E_context"]["test_388"]["top10"]) * 100.0
    ax2.axvline(bge_t10, color=C_SLATE, ls="--", lw=1.1, alpha=0.55, zorder=2)
    ax2.axvline(e5_t10, color=C_NAVY, ls=":", lw=1.1, alpha=0.55, zorder=2)
    ax2.text(bge_t10 - 0.8, 0.20, f"bge-large\n({bge_t10:.1f}%)", ha="right", va="bottom", fontsize=7.0, color=C_SLATE)
    ax2.text(e5_t10 + 0.8, 0.20, f"e5-large\n({e5_t10:.1f}%)", ha="left", va="bottom", fontsize=7.0, color=C_NAVY)

    ax2.set_title(f"B. Val-Selected 5-Family Plateau on test-388 ({test_min:.2f}%–{test_max:.2f}%)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_b, fontsize=7.8)
    ax2.set_xlabel("5-LLM Held-Out test-388 Top-10 Retrieval (%)")
    ax2.set_xlim(0, 99.0)
    ax2.grid(True, axis="x", alpha=0.25, linestyle="--")

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig1_pareto_spectral_unification")


# ---------------------------------------------------------------------------
# Figure 2: Live 5-LLM Causal Steering in E6 v4 (Solvers + Per-LLM Breakdown)
# ---------------------------------------------------------------------------
def _parse_e6_tables_from_manuscript() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Read E6 v4 solver decomposition & per-LLM tables directly from ./MANUSCRIPT.md §5.1."""
    ms_path = HERE / "MANUSCRIPT.md"
    if not ms_path.exists():
        raise FileNotFoundError(f"Required manuscript missing for E6 v4 figure parsing: {ms_path}")
    txt = ms_path.read_text(encoding="utf-8")

    # Parse solver table rows: | arm | acc% | null% | lift pp ...
    solver_specs = [
        ("Z_NULL_haar_random", "Haar Random\n(matched dim)", C_GRAY),
        ("Z_CTRL_coarse_9d", "Coarse 9-D\n(domain+type)", C_GRAY),
        ("Z_CTRL_name_g10", "Name Control\n(3-5-grams)", C_ORANGE),
        ("Z_L4_fc_wd_lohe_g10", "WD-Only Lohe\n(ZERO text)", C_SKY),
        ("Z_L3_fc_nystrom_t05", "Fenichel Nyström\n(closed-form)", C_TEAL),
        ("Z_L3_fc_lohe_g20", "PRIMARY Lohe\n(γ=20, val-sel)", C_BLUE),
        ("Z_L3_fc_lohe_g10", "Matched Lohe\n(γ=10)", C_NAVY),
        ("Z_CTRL_quant_g20", "k-means Quant\n(class tie)", C_PURPLE),
        ("L0_unred_lohe_g10", "Unredacted Lohe\n(upper bound)", C_SLATE),
    ]
    solvers_out: List[Dict[str, Any]] = []
    for key, label, col in solver_specs:
        pat = rf"`{re.escape(key)}`[^|\n]*\|\s*\*?\*?([0-9.]+)%\*?\*?\s*\|\s*([0-9.]+)%"
        m = re.search(pat, txt)
        if not m:
            raise ValueError(f"Failed to parse E6 v4 solver row '{key}' from MANUSCRIPT.md")
        solvers_out.append({"key": key, "label": label, "color": col, "acc": float(m.group(1)), "null_b": float(m.group(2))})

    # Parse per-LLM rows: | `falcon3_7b` | L6 (21.4%) | 192 | **29.91%** | 4.11% | `4.24e-29` | 31.25%
    llm_specs = [
        ("falcon3_7b", "Falcon3-7B\n(L6 / 28)"),
        ("gemma2_9b", "Gemma-2-9B\n(L12 / 42)"),
        ("llama3_8b", "Llama-3.1-8B\n(L7 / 32)"),
        ("mistral_7b", "Mistral-7B\n(L9 / 32)"),
        ("qwen25_7b", "Qwen2.5-7B\n(L8 / 28)"),
    ]
    llms_out: List[Dict[str, Any]] = []
    for key, label in llm_specs:
        pat = (
            rf"\|\s*`{re.escape(key)}`\s*\|[^|\n]*\|[^|\n]*\|\s*\*?\*?([0-9.]+)%\*?\*?\s*\|\s*([0-9.]+)%\s*\|\s*"
            rf"`([^`]+)`\s*\|\s*([0-9.]+)%\s*\*\(([0-9.]+)%\)\*"
        )
        m = re.search(pat, txt)
        if not m:
            raise ValueError(f"Failed to parse E6 v4 per-LLM row '{key}' from MANUSCRIPT.md")
        llms_out.append(
            {
                "key": key,
                "label": label,
                "primary": float(m.group(1)),
                "null_b": float(m.group(2)),
                "mcnemar_p": m.group(3),
                "null_c": float(m.group(4)),
                "primary_sub": float(m.group(5)),
            }
        )

    return solvers_out, llms_out


def make_fig2() -> None:
    solvers, llms = _parse_e6_tables_from_manuscript()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # --- Panel A: E6 v4 Complete Solver & Control Comparison ---
    y_pos = np.arange(len(solvers))
    h = 0.36
    accs = [s["acc"] for s in solvers]
    nulls = [s["null_b"] for s in solvers]
    cols = [s["color"] for s in solvers]
    lbls = [s["label"] for s in solvers]

    b_acc = ax1.barh(y_pos + h / 2, accs, height=h, color=cols, alpha=0.92, edgecolor="white", label="Causal Steering Accuracy (%)")
    b_nul = ax1.barh(y_pos - h / 2, nulls, height=h, color="#CBD5E1", edgecolor="#64748B", linewidth=0.5, label="Same-Domain Null (b) (%)")

    for bar, a, n in zip(b_acc, accs, nulls):
        lift = a - n
        ax1.text(
            a + 0.7,
            bar.get_y() + bar.get_height() / 2,
            f"{a:.2f}% (net {lift:+.2f} pp)",
            va="center",
            ha="left",
            fontsize=7.3,
            fontweight="semibold",
            color="#1E293B",
        )

    ax1.text(
        28.5,
        0.35,
        "E6 v4 Confirmatory Scope (438 pairs × 5 LLMs):\n"
        "• PRIMARY Lohe: 24.61% vs 2.92% (+21.69 pp, p≤0.0002)\n"
        "• Beats Name (+10.78 pp, p_holm=0.0014)\n"
        "  & Coarse 9-D (+13.56 pp, p_holm=0.0014)\n"
        "• Ties k-means Quant (24.84%, p_holm=0.828)\n"
        "  → strictly answer-class-level steering",
        fontsize=7.1,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8", "alpha": 0.96},
    )

    ax1.set_title("A. E6 v4 Live 5-LLM Causal Steering Across Analytical Solvers")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(lbls, fontsize=7.8)
    ax1.set_xlabel("Pooled 5-LLM Causal Target Flip Accuracy (%)")
    ax1.set_xlim(0, 68.5)
    ax1.grid(True, axis="x", alpha=0.25, linestyle="--")
    leg_handles = [
        Patch(facecolor=C_BLUE, edgecolor="white", label="Causal Steering Accuracy (%)"),
        Patch(facecolor="#CBD5E1", edgecolor="#64748B", linewidth=0.5, label="Same-Domain Null (b) (%)"),
    ]
    ax1.legend(handles=leg_handles, loc="lower right", bbox_to_anchor=(0.99, 0.36), fontsize=7.3)

    # --- Panel B: Per-LLM Breakdown Across All 5 Flagship 7B-9B LLMs (Matched Denominators) ---
    x = np.arange(len(llms))
    w = 0.20
    p_vals = [m["primary"] for m in llms]
    b_vals = [m["null_b"] for m in llms]
    ps_vals = [m["primary_sub"] for m in llms]
    c_vals = [m["null_c"] for m in llms]

    bp = ax2.bar(x - 1.5 * w, p_vals, width=w, color=C_BLUE, edgecolor="white", label="PRIMARY (n=438)")
    bb = ax2.bar(x - 0.5 * w, b_vals, width=w, color=C_GRAY, edgecolor="white", label="Same-Domain Null (b) (n=438)")
    bps = ax2.bar(x + 0.5 * w, ps_vals, width=w, color=C_SKY, edgecolor=C_NAVY, linewidth=0.55, label="PRIMARY matched sub (n=384)")
    bc = ax2.bar(x + 1.5 * w, c_vals, width=w, color=C_PURPLE, alpha=0.88, edgecolor="white", label="Same-Obj Peer Null (c) (n=384)")

    for bar, v in zip(bp, p_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.2f}", ha="center", va="bottom", fontsize=5.3, color=C_NAVY, fontweight="bold")
    for bar, v in zip(bb, b_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.2f}", ha="center", va="bottom", fontsize=5.3, color=C_SLATE)
    for bar, v in zip(bps, ps_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.2f}", ha="center", va="bottom", fontsize=5.3, color=C_BLUE, fontweight="semibold")
    for bar, v in zip(bc, c_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.2f}", ha="center", va="bottom", fontsize=5.3, color="#6B21A8")

    # Exact McNemar p badges above each LLM cluster (PRIMARY vs Null (b) on n=438)
    for xi, m in enumerate(llms):
        top_y = max(m["primary"], m["primary_sub"], m["null_c"]) + 3.0
        ax2.text(
            xi,
            top_y,
            f"p={m['mcnemar_p']}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color=C_BLUE,
            bbox={"boxstyle": "round,pad=0.16", "facecolor": "#F0F9FF", "edgecolor": C_SKY, "alpha": 0.92},
        )

    ax2.set_title("B. Per-LLM Confirmatory Replication (Matched n=438 & n=384)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([m["label"] for m in llms], fontsize=7.9)
    ax2.set_ylabel("Causal Target Flip Accuracy (%)")
    ax2.set_ylim(0, 44.5)
    ax2.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax2.legend(loc="upper right", fontsize=6.7)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig2_e6_v4_live_5llm_steering")


# ---------------------------------------------------------------------------
# Figure 3: E7b O(d)/S_K Symmetry Breaking + Analytical Water-Filling Transition
# ---------------------------------------------------------------------------
def _parse_e7b_from_audit() -> Dict[str, Any]:
    """Parse all E7b rows directly from ../../audits/FINDINGS_E7.md (fails loudly if missing)."""
    audit_path = AUDITS_DIR / "FINDINGS_E7.md"
    if not audit_path.exists():
        raise FileNotFoundError(f"Required audited E7 report missing: {audit_path}")
    txt = audit_path.read_text(encoding="utf-8")

    def _parse_row(n_str: str, mode_token: str) -> Tuple[float, float, float, float | None, List[float]]:
        pat = (
            rf"\|\s*\*?\*?`N = {n_str}`\*?\*?\s*\|\s*\*?\*?`{re.escape(mode_token)}`[^|]*\|\s*"
            rf"\*?\*?([0-9.]+)%\*?\*?\s*\|\s*([0-9.]+)%\s*\|\s*([^|]+)\|\s*[^|]*\|\s*([^|]+)\|\s*[^|]*\|\s*[^|]*\|\s*([^\n|]+)"
        )
        m = re.search(pat, txt)
        if not m:
            raise ValueError(f"Failed to parse E7b row N={n_str} ({mode_token}) from FINDINGS_E7.md")
        acc = float(m.group(1))
        null_b = float(m.group(2))
        m_net = re.search(r"([+-]?[0-9.]+)\s*pp", m.group(3))
        if not m_net:
            raise ValueError(f"Failed to parse net lift for N={n_str} ({mode_token})")
        net_pp = float(m_net.group(1))
        m_vs = re.search(r"([+-]?[0-9.]+)\s*pp", m.group(4))
        vs_pp = float(m_vs.group(1)) if m_vs else None
        draws = [float(x) for x in re.findall(r"([0-9.]+)%", m.group(5))]
        return acc, null_b, net_pp, vs_pp, draws

    n0_acc, n0_null, n0_net, _, _ = _parse_row("0", "N0_gw_zero")
    n900_acc, n900_null, n900_net, _, _ = _parse_row("900", "N900_full_900")
    raw_rows = [_parse_row(ns, "raw_Dmatched") for ns in ("16", "32", "64", "128")]
    icp_rows = [_parse_row(ns, "csls_icp") for ns in ("16", "32", "64", "128")]
    return {
        "n0_acc": n0_acc,
        "n0_null": n0_null,
        "n0_net": n0_net,
        "n900_acc": n900_acc,
        "n900_null": n900_null,
        "n900_net": n900_net,
        "raw": raw_rows,
        "icp": icp_rows,
    }


def make_fig3() -> None:
    eb = _parse_e7b_from_audit()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # --- Panel A: E7b O(d) & S_K Symmetry-Breaking Curve ---
    x_idx = np.arange(6)
    n_labels = ["N=0\n(GW zero)", "N=16\n(1.8%)", "N=32\n(3.6%)", "N=64\n(7.1%)", "N=128\n(14.2%)", "N=900\n(100%)"]

    all_nulls = [eb["n0_null"], eb["n900_null"]] + [r[1] for r in eb["raw"]] + [r[1] for r in eb["icp"]]
    null_lo, null_hi = min(all_nulls), max(all_nulls)
    ax1.axhspan(null_lo, null_hi, color=C_GRAY, alpha=0.22, label=f"Same-Domain Null (b) band ({null_lo:.2f}%–{null_hi:.2f}%)")

    ax1.scatter([0], [eb["n0_acc"]], s=85, marker="X", color=C_CRIMSON, zorder=6, label=f"N=0 Unsupervised GW ({eb['n0_acc']:.2f}%, net {eb['n0_net']:+.2f} pp)")

    x_mid = np.array([1, 2, 3, 4])
    raw_acc = np.array([r[0] for r in eb["raw"]])
    raw_lo = raw_acc - np.array([min(r[4]) for r in eb["raw"]])
    raw_hi = np.array([max(r[4]) for r in eb["raw"]]) - raw_acc

    icp_acc = np.array([r[0] for r in eb["icp"]])
    icp_lo = icp_acc - np.array([min(r[4]) for r in eb["icp"]])
    icp_hi = np.array([max(r[4]) for r in eb["icp"]]) - icp_acc

    ax1.errorbar(x_mid - 0.05, raw_acc, yerr=[raw_lo, raw_hi], fmt="--s", color=C_ORANGE, lw=1.9, ms=6, capsize=3, label="raw_Dmatched Procrustes (3-draw range)", zorder=4)
    ax1.errorbar(x_mid + 0.05, icp_acc, yerr=[icp_lo, icp_hi], fmt="-o", color=C_BLUE, lw=2.1, ms=6.5, capsize=3, label="CSLS-ICP semi-supervised (D=64, 3-draw range)", zorder=5)

    ax1.plot([4 + 0.05, 5], [icp_acc[-1], eb["n900_acc"]], ":", color=C_BLUE, lw=1.3, alpha=0.7)
    ax1.scatter([5], [eb["n900_acc"]], s=90, marker="*", color=C_NAVY, zorder=6, label=f"N=900 Full-Anchor Map ({eb['n900_acc']:.2f}%, net +{eb['n900_net']:.2f} pp)")

    ax1.annotate(
        "H-E7b.2 PASS:\nCI upper +0.69% << 5%\n(K! domain barrier)",
        xy=(0, eb["n0_acc"]),
        xytext=(0.15, 13.0),
        fontsize=7.4,
        color=C_CRIMSON,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": C_CRIMSON, "lw": 0.9},
    )
    ax1.annotate(
        f"N=16 breaks symmetry\n(+{eb['icp'][0][2]:.2f} pp net)",
        xy=(1.05, icp_acc[0]),
        xytext=(1.32, 4.7),
        fontsize=7.1,
        color=C_NAVY,
        arrowprops={"arrowstyle": "->", "color": C_NAVY, "lw": 0.8},
    )
    ax1.annotate(
        f"N=32 tie ({eb['icp'][1][3]:+.2f} pp)\n→ H-E7b.1 FAIL",
        xy=(2.0, icp_acc[1]),
        xytext=(1.55, 16.5),
        fontsize=7.3,
        color="#92400E",
        arrowprops={"arrowstyle": "->", "color": "#92400E", "lw": 0.85},
    )
    ax1.annotate(
        f"N=64 PASS\n(+{eb['icp'][2][3]:.2f} pp, p_holm=0.0004)",
        xy=(3.05, icp_acc[2]),
        xytext=(3.10, 6.2),
        fontsize=7.2,
        color=C_BLUE,
        fontweight="semibold",
        arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 0.85},
    )
    pct_rec = 100.0 * eb["icp"][3][2] / eb["n900_net"]
    ax1.annotate(
        f"{pct_rec:.1f}% of N=900\nnet lift ({icp_acc[3]:.2f}%)",
        xy=(4.05, icp_acc[3]),
        xytext=(3.28, 19.6),
        fontsize=7.3,
        color=C_NAVY,
        fontweight="semibold",
        arrowprops={"arrowstyle": "->", "color": C_NAVY, "lw": 0.85},
    )

    ax1.set_title("A. E7b: $O(d)$ & $S_K$ Symmetry-Breaking Minimal-Anchor Curve")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(n_labels, fontsize=8.0)
    ax1.set_ylabel("Pooled 5-LLM Causal Steering Accuracy (%)")
    ax1.set_ylim(0, 26.5)
    ax1.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="upper left", fontsize=7.0)

    # --- Panel B: Synthetic 5-Cluster Graph Full-Spectrahedron Phase Transition (N=120) ---
    # All operators are evaluated on the EXACT SAME full N=120 spectrahedron spectrum
    # (including stationary mode lambda_0 = 1.0, matching Theorems 3.1-3.2 verbatim),
    # with an additional marker for the actual zero_nn.solve_nystrom S^{D-1} embedding PR.
    rng = np.random.default_rng(7)
    n_syn = 120
    centers = row_l2_normalize(rng.standard_normal((5, 32)))
    labels = np.arange(n_syn) % 5
    X = row_l2_normalize(centers[labels] + 0.50 * rng.standard_normal((n_syn, 32)))
    K_raw = np.exp(-np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2) / 0.55)
    Kt, _ = build_sym_knn_coupling(K_raw, n_train=n_syn, knn_k=16)

    ev = np.linalg.eigvalsh(0.5 * (Kt + Kt.T))[::-1]
    mu_f = float(ev[0] - ev[1])  # exact Fiedler rank-1 collapse threshold gamma_crit(1)
    pos_ev = ev[ev > 0.0]
    gamma_nys = float(np.sum(pos_ev))  # exact full-spectrum Tr(K_+)

    def _pr_from_eigs(sig: np.ndarray) -> float:
        p = sig / max(float(np.sum(sig)), 1e-12)
        return float(1.0 / np.sum(p * p))

    # Exact spectrahedron water-filling PR(gamma) directly from Theorem 3.1
    def _wf_full_spectrum(lam: np.ndarray, gamma: float) -> Tuple[int, float]:
        csum = np.cumsum(lam)
        k_star = 1
        tau = float(lam[0]) - float(gamma)
        for k in range(1, len(lam) + 1):
            cand = (float(csum[k - 1]) - float(gamma)) / float(k)
            if cand < float(lam[k - 1]) and (k == len(lam) or cand >= float(lam[k])):
                k_star = k
                tau = cand
                break
        sig = np.maximum(lam - tau, 0.0)
        return k_star, _pr_from_eigs(sig)

    gammas = np.geomspace(max(mu_f * 0.15, 1e-3), gamma_nys * 2.2, 160)
    wf_prs = np.array([_wf_full_spectrum(ev, float(g))[1] for g in gammas])
    _, pr_wf_at_nys = _wf_full_spectrum(ev, gamma_nys)

    # Independent positive-spectral Diffusion Nyström (t=1/2) spectrahedron PR from K_+ directly
    pr_nys_exact = _pr_from_eigs(np.maximum(ev, 0.0))
    assert abs(pr_nys_exact - pr_wf_at_nys) < 1e-12, "Theorem 3.1 coincidence failed"

    # Actual zero_nn.solve_nystrom S^{D-1} embedding PR (row-normalized, drops stationary mode)
    Z_nys_emb, _ = solve_nystrom(Kt, None, dim=64, diffusion_t=0.5)
    pr_nys_embed = participation_ratio(Z_nys_emb)

    # Verify Fiedler collapse matches Lean theorem exactly
    k_below, pr_below = _wf_full_spectrum(ev, 0.9 * mu_f)
    assert k_below == 1 and abs(pr_below - 1.0) < 1e-12

    # Strictly full-rank cures evaluated on the EXACT SAME N=120 spectrahedron (Theorem 3.2)
    # 1) Graph Heat Kernel: sigma_m propto exp(beta * lambda_m)
    pr_heat_spec = _pr_from_eigs(np.exp(2.0 * ev))
    # 2) Burg Log-Det Resolvent (alpha=1.25): exact pole-safe tau > lambda_0 solving sum alpha/(tau-lam) = N
    tau_burg = brentq(lambda t: float(np.sum(1.25 / (t - ev))) - float(n_syn), float(ev[0]) + 1e-9, float(ev[0]) + 200.0)
    pr_burg_spec = _pr_from_eigs(1.25 / (tau_burg - ev))
    # 3) Graph Laplacian Resolvent (delta=1.0, L = I - Kt): sigma_m propto (delta + 1 - lambda_m)^{-1}
    pr_res_spec = _pr_from_eigs(1.0 / (1.0 + (1.0 - ev)))

    # Shaded rank-1 collapse zone (0 < gamma <= mu_F)
    ax2.axvspan(gammas[0], mu_f, color=C_CRIMSON, alpha=0.11, label=f"Fiedler collapse zone (γ ≤ μ_F = {mu_f:.3f})")
    ax2.axvline(mu_f, color=C_CRIMSON, ls="--", lw=1.2)
    ax2.axvline(gamma_nys, color=C_TEAL, ls=":", lw=1.4)

    ax2.plot(gammas, wf_prs, "-", color=C_BLUE, lw=2.3, label="Nematic Lohe exact water-filling PR(γ) (N=120)", zorder=4)
    ax2.scatter([gamma_nys], [pr_nys_exact], s=85, color=C_TEAL, marker="D", edgecolor="white", linewidth=0.9, zorder=6, label=f"Exact Nyström $K_+$ spectrahedron (PR={pr_nys_exact:.1f}, $\\gamma_{{\\mathrm{{Nys}}}}$={gamma_nys:.1f})")
    ax2.scatter([gamma_nys], [pr_nys_embed], s=66, facecolors="white", edgecolors=C_NAVY, marker="o", linewidth=1.4, zorder=7, label=f"Actual solve_nystrom $S^{{D-1}}$ (D=64, PR={pr_nys_embed:.1f})")

    # Strictly full-rank cures on the exact same N=120 spectrahedron (unclipped, strictly above WF)
    ax2.axhline(pr_res_spec, color=C_VERMILION, ls="--", lw=1.45, alpha=0.90, label=f"Laplacian Resolvent δ=1.0 (full-rank, PR={pr_res_spec:.1f}/120)")
    ax2.axhline(pr_burg_spec, color=C_NAVY, ls="-.", lw=1.50, alpha=0.88, label=f"Burg Log-Det Resolvent α=1.25 (PR={pr_burg_spec:.1f}/120)")
    ax2.axhline(pr_heat_spec, color=C_PURPLE, ls=":", lw=1.70, alpha=0.92, label=f"Graph Heat Kernel β=2.0 (PR={pr_heat_spec:.1f}/120)")

    ax2.annotate(
        "Strict rank-1\nconsensus\n(PR = 1.0)",
        xy=(mu_f * 0.5, 1.0),
        xytext=(mu_f * 0.18, 25.0),
        fontsize=7.2,
        color=C_CRIMSON,
        fontweight="semibold",
        arrowprops={"arrowstyle": "->", "color": C_CRIMSON, "lw": 0.9},
    )
    ax2.annotate(
        f"Exact $K_+$ coincidence (τ=0)\nPR={pr_nys_exact:.1f} ($S^{{D-1}}$={pr_nys_embed:.1f})",
        xy=(gamma_nys, pr_nys_exact),
        xytext=(gamma_nys * 0.085, 53.0),
        fontsize=7.1,
        color="#065F46",
        fontweight="semibold",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#ECFDF5", "edgecolor": C_TEAL, "alpha": 0.96},
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 0.95, "connectionstyle": "arc3,rad=-0.10"},
    )

    ax2.set_xscale("log")
    ax2.set_title("B. Water-Filling vs. Full-Rank Cures (Synthetic Graph, N=120)")
    ax2.set_xlabel("Quadrupole Repulsion Coupling γ  (log scale)")
    ax2.set_ylabel("Spectrahedron Effective Rank (PR / 120)")
    ax2.set_xlim(gammas[0], gammas[-1])
    ax2.set_ylim(0, 165.0)
    ax2.set_yticks([0, 20, 40, 60, 80, 100, 120])
    ax2.grid(True, which="both", alpha=0.22, linestyle="--")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), fontsize=6.4, framealpha=0.95)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig3_e7b_symmetry_and_waterfilling")


def main() -> None:
    configure_style()
    print("Generating Paper 1 (v2.1.0) zero-chemistry publication figures ...")
    make_fig1()
    make_fig2()
    make_fig3()
    print("All 3 Paper 1 (v2.1.0) figures (PNG + SVG) generated successfully.")


if __name__ == "__main__":
    main()
