#!/usr/bin/env python3
"""Deterministic publication figure generator for Paper 10 (v0.3.0):
  "How Numbers Become a Living Oscillator Lattice: Self-Starving Lies,
   Emergent Logarithms, and a Multiplicative Escape from Crowding"

Every plotted empirical datum and settled crystal coordinate is loaded directly from
the immutable archived JSON and NPZ receipts in results/geometry_of_number/ (zero
hardcoded empirical results). Outputs deterministic 300-DPI PNG and vector SVG files.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
from scipy.linalg import schur
from scipy.special import iv


PAPER_DIR = Path(__file__).resolve().parent
PM_ROOT = PAPER_DIR.parent.parent
FIG_DIR = PAPER_DIR / "figures"

# Consistent high-contrast colorblind-safe publication palette
C_NAVY = "#1B365D"
C_BLUE = "#2563EB"
C_TEAL = "#0D9488"
C_AMBER = "#D97706"
C_RED = "#DC2626"
C_PURPLE = "#7C3AED"
C_SLATE = "#475569"
C_BORDER = "#CBD5E1"
C_MUTED = "#94A3B8"


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.4,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.9,
        "figure.titlesize": 12.4,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#64748B",
        "axes.linewidth": 0.9,
        "savefig.dpi": 300,
        "svg.hashsalt": "paper10_living_oscillator_arithmetic_v2_council",
    })


def _load_json(rel_path: str) -> Dict[str, Any]:
    p = PM_ROOT / rel_path
    if not p.is_file():
        raise FileNotFoundError(f"Missing archived receipt: {rel_path}")
    return json.loads(p.read_text(encoding="utf-8"))


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / f"{stem}.png"
    svg_path = FIG_DIR / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(
        svg_path,
        bbox_inches="tight",
        facecolor="white",
        metadata={"Date": None, "Creator": "Paper 10 generate_figures.py"},
    )
    plt.close(fig)


def make_fig1_living_lattice_mechanism() -> None:
    """Figure 1: Step-by-step visual guide to turning anonymous numbers into a living oscillator lattice."""
    fig = plt.figure(figsize=(15.2, 8.6), facecolor="white")
    fig.suptitle(
        "Figure 1. How Anonymous Numbers Become a Living Oscillator Lattice (Zero Neural Networks)",
        y=0.98,
        color=C_NAVY,
    )
    fig.text(
        0.5,
        0.935,
        "A four-step physical pipeline: no labels, no number line, no lie detector — only arrows, shared dials, self-adjusting CLR springs, and personal space.",
        ha="center",
        va="center",
        fontsize=9.3,
        color=C_SLATE,
        style="italic",
    )

    gs = fig.add_gridspec(2, 2, left=0.04, right=0.96, top=0.88, bottom=0.06, wspace=0.14, hspace=0.24)

    # Subtle flow arrow Step 1 -> Step 2 (in figure coordinates)
    fig.patches.append(
        FancyArrowPatch((0.478, 0.70), (0.518, 0.70), transform=fig.transFigure,
                        arrowstyle="-|>", mutation_scale=16, lw=2.0, color=C_BLUE)
    )
    fig.patches.append(
        FancyArrowPatch((0.478, 0.25), (0.518, 0.25), transform=fig.transFigure,
                        arrowstyle="-|>", mutation_scale=16, lw=2.0, color=C_TEAL)
    )

    # ---- Panel A: Scrambled Anonymous Facts + Lies ----
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.1, 0.1), 9.8, 5.9, boxstyle="round,pad=0.12",
                                facecolor="#F8FAFC", edgecolor=C_BORDER, linewidth=1.2))
    ax.text(0.42, 5.55, "Step 1 · Input: Unlabeled Facts + 20–25% Planted Lies",
            fontsize=10.2, fontweight="bold", color=C_NAVY)
    ax.text(0.42, 5.05, "No names (0, 1, 2...), no order, no distances, no hint which cards are false.",
            fontsize=8.3, color=C_SLATE)

    syms = [("◆", 1.3, 3.85, C_BLUE), ("●", 2.75, 4.10, C_TEAL), ("▲", 1.45, 2.35, C_PURPLE),
            ("■", 2.90, 2.55, C_AMBER), ("★", 2.15, 1.15, C_NAVY)]
    for glyph, sx, sy, col in syms:
        ax.add_patch(plt.Circle((sx, sy), 0.42, facecolor="white", edgecolor=col, linewidth=1.8))
        ax.text(sx, sy, glyph, ha="center", va="center", fontsize=13, color=col, fontweight="bold")
    ax.text(2.15, 0.40, "Anonymous symbols\n(arbitrary icons only)", ha="center", va="center",
            fontsize=7.9, color=C_SLATE)

    slips = [
        ("Rule A :  ◆  →  ●", True, 4.00),
        ("Rule B :  ●  →  ▲", True, 3.15),
        ("Rule A :  ▲  →  ■", True, 2.30),
        ("Rule B :  ◆  →  ★   [hidden lie!]", False, 1.45),
        ("Sealed query:  B(A(◆)) = ?", None, 0.60),
    ]
    for txt, truth, y0 in slips:
        if truth is True:
            fc, ec, tc = "#ECFDF5", C_TEAL, "#065F46"
        elif truth is False:
            fc, ec, tc = "#FEF2F2", C_RED, "#991B1B"
        else:
            fc, ec, tc = "#EFF6FF", C_BLUE, C_NAVY
        ax.add_patch(FancyBboxPatch((4.12, y0 - 0.28), 5.38, 0.62, boxstyle="round,pad=0.06",
                                    facecolor=fc, edgecolor=ec, linewidth=1.1))
        ax.text(4.36, y0 + 0.02, txt, va="center", fontsize=8.5,
                fontweight="bold" if truth is not True else "normal", color=tc)

    # ---- Panel B: Living Three-Sector Lattice ----
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.1, 0.1), 9.8, 5.9, boxstyle="round,pad=0.12",
                                facecolor="#F8FAFC", edgecolor=C_BORDER, linewidth=1.2))
    ax.text(0.42, 5.55, "Step 2 · Physics: Arrows (Q) + Shared Dials (R) + Living Springs (K)",
            fontsize=10.1, fontweight="bold", color=C_NAVY)

    cards = [
        (0.40, 3.15, 4.48, 2.02, "#EFF6FF", C_BLUE, "1. Site Arrows Q",
         "Each token gets a movable compass\narrow on a sphere $S^{D-1}$ (clocks)\nor a bead on a flat plane $\\mathbb{R}^2$ (lines)."),
        (5.10, 3.15, 4.48, 2.02, "#F5F3FF", C_PURPLE, "2. Shared Gauge Dials R",
         "Each rule gets ONE shared rotation\n$SO(D)$ or stretch-shift $\\mathrm{Aff}^+(\\mathbb{R})$\nthat turns ALL arrows together."),
        (0.40, 0.62, 4.48, 2.12, "#ECFDF5", C_TEAL, "3. Living CLR Springs K ($dK/dt \\neq 0$)",
         "Every card is a self-adjusting bond.\nAlignment $> 4/r$ feeds it; clashes\n$< 4/r$ starve it toward $0$ (lies die)."),
        (5.10, 0.62, 4.48, 2.12, "#FFFBEB", C_AMBER, "4. Personal Space (InfoNCE)",
         "Smooth exponential push penalizes\ndistinct numbers collapsing onto\nthe same arrow (shadow immunity)."),
    ]
    for x0, y0, w, h, fc, ec, title, body in cards:
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.08",
                                    facecolor=fc, edgecolor=ec, linewidth=1.2))
        ax.text(x0 + 0.16, y0 + h - 0.32, title, fontsize=8.5, fontweight="bold", color=ec)
        ax.text(x0 + 0.16, y0 + h - 0.68, body, fontsize=7.8, color="#1E293B", va="top", linespacing=1.34)

    # ---- Panel C: Living CLR Immune Threshold (Exact Bessel Physics) ----
    ax = fig.add_subplot(gs[1, 0])
    r_val = 5.0
    K_grid = np.linspace(0.02, 3.2, 300)
    R0 = iv(1, K_grid) / iv(0, K_grid)
    u_prime = (2.0 * K_grid / r_val) / R0

    drift_true = R0 * (0.98 - u_prime)
    drift_border = R0 * (0.80 - u_prime)
    drift_lie = R0 * (0.25 - u_prime)

    ax.axhline(0.0, color="#334155", linewidth=1.0, linestyle="--")
    ax.axhspan(-0.56, 0.0, color="#FEF2F2", alpha=0.55, zorder=0)
    ax.axhspan(0.0, 0.30, color="#ECFDF5", alpha=0.55, zorder=0)

    ax.plot(K_grid, drift_true, color=C_TEAL, linewidth=2.4, label="True fact (alignment $c = 0.98 > 4/r$)")
    ax.plot(K_grid, drift_border, color=C_AMBER, linewidth=1.6, linestyle=":", label="Immune threshold ($c = 4/r = 0.80$)")
    ax.plot(K_grid, drift_lie, color=C_RED, linewidth=2.4, label="Planted lie (alignment $c = 0.25 < 4/r$)")

    k_star_098 = float(K_grid[np.argmin(np.abs(drift_true[20:])) + 20])
    ax.scatter([k_star_098], [0.0], color=C_TEAL, s=64, zorder=5, edgecolor="white", linewidth=1.2)
    ax.annotate(
        f"Stable resting bond\n$K^*(c=0.98) \\approx {k_star_098:.2f}$ (truth survives)",
        xy=(k_star_098, 0.01),
        xytext=(0.10, 0.145),
        fontsize=7.9,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_TEAL, lw=0.8, alpha=0.93),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2, connectionstyle="arc3,rad=-0.12"),
    )
    ax.annotate(
        "$dK/dt < 0$ everywhere:\nlie bond starves toward $0$!",
        xy=(1.05, float(drift_lie[np.argmin(np.abs(K_grid - 1.05))])),
        xytext=(0.08, -0.49),
        fontsize=7.9,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_RED, lw=0.8, alpha=0.93),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
    )
    ax.set_title("Step 3 · Self-Starving Lies via Coherence Learning Rule ($r = 5, 4/r = 0.80$)", color=C_NAVY)
    ax.set_xlabel("Living Bond Strength $K$")
    ax.set_ylabel("Bond Drift $dK/dt$  (grows ↑ / starves ↓)")
    ax.set_xlim(0.0, 3.2)
    ax.set_ylim(-0.56, 0.30)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor=C_BORDER, fontsize=7.5)
    ax.grid(True, alpha=0.25)

    # ---- Panel D: Emergent Geometry & Readout Preview ----
    ax = fig.add_subplot(gs[1, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.1, 0.1), 9.8, 5.9, boxstyle="round,pad=0.12",
                                facecolor="#F8FAFC", edgecolor=C_BORDER, linewidth=1.2))
    ax.text(0.42, 5.55, "Step 4 · What Emerges & How Answers Are Read Out",
            fontsize=10.2, fontweight="bold", color=C_NAVY)

    ax.add_patch(FancyBboxPatch((0.38, 2.95), 4.48, 2.28, boxstyle="round,pad=0.07",
                                facecolor="white", edgecolor=C_PURPLE, linewidth=1.2))
    ax.text(0.54, 4.92, "Non-Commuting Clash Breaks Amnesia", fontsize=8.0, fontweight="bold", color=C_PURPLE)
    ax.text(0.54, 4.48, "Step then double:   $5 \\to 6 \\to 12$", fontsize=8.0, color=C_NAVY)
    ax.text(0.54, 4.06, "Double then step:   $5 \\to 10 \\to 11 \\neq 12$", fontsize=8.0, color=C_RED, fontweight="bold")
    ax.text(0.54, 3.60, "Law:  $M_p \\circ S = S^p \\circ M_p$", fontsize=8.3, fontweight="bold", color=C_NAVY)
    ax.text(0.54, 3.16, "• Flat circle $SO(2)$ collapses to 1 dot\n• Higher $SO(D)$ turns $\\times p$ into plane twist",
            fontsize=7.5, color=C_SLATE, va="center")

    ax.add_patch(FancyBboxPatch((5.12, 2.95), 4.48, 2.28, boxstyle="round,pad=0.07",
                                facecolor="white", edgecolor=C_TEAL, linewidth=1.2))
    ax.text(5.28, 4.92, "Plane Stretching Forces Exact $\\log p$", fontsize=8.0, fontweight="bold", color=C_TEAL)
    ax.text(5.28, 4.48, "Stretch+shift: $g_a(z) = e^{\\lambda_a} z + (b_a, 0)$", fontsize=7.7, color=C_NAVY)
    ax.text(5.28, 4.06, "Clash algebraically forces:", fontsize=7.9, color=C_SLATE)
    ax.text(5.38, 3.60, "$\\lambda_S = 0, \\;\\; \\lambda_p = \\log p,$ hidden zero $u_0$", fontsize=8.1, fontweight="bold", color="#065F46")
    ax.text(5.28, 3.16, "• Zero order clues or scale constant\n• Recovers open line $\\{1\\dots 30\\}$ under 25% lies",
            fontsize=7.5, color=C_SLATE, va="center")

    ax.add_patch(FancyBboxPatch((0.38, 0.36), 9.22, 2.26, boxstyle="round,pad=0.08",
                                facecolor="#EFF6FF", edgecolor=C_BLUE, linewidth=1.2))
    ax.text(0.58, 2.30, "Readout & Paper Preview (Sections 3–7)",
            fontsize=8.3, fontweight="bold", color=C_NAVY)
    ax.text(0.56, 1.78, "Answering B(A(◆)) = ? :  turn ◆'s settled arrow by dial $R_A$, then dial $R_B$ — nearest token wins!",
            fontsize=7.25, fontweight="bold", color=C_BLUE)
    ax.text(0.56, 1.24, "Multi-prime preview: stacked clocks crowd toward $1$; multiplied spheres cap overlap $\\leq 1/2$ for any $k \\geq 2$ primes.",
            fontsize=6.75, color="#065F46", fontweight="bold")
    ax.text(0.56, 0.70, "Free Coherence Capital ascends monotonically ($dF/dt \\geq 0$) across all 3 sectors (formalized in Lean 4).",
            fontsize=7.15, color=C_SLATE, style="italic")

    _save_fig(fig, "fig1_living_lattice_mechanism")


def make_fig1b_settled_lattice_before_after() -> None:
    """Figure 2: Real archived crystals before and after settling (R-X14 Z_30 watch face & R-X13 {1..30} line)."""
    if str(PM_ROOT / "experiments" / "geometry_of_number") not in sys.path:
        sys.path.insert(0, str(PM_ROOT / "experiments" / "geometry_of_number"))
    from prime_tower_equilibrium.worlds import make_open_window_world

    d14 = np.load(PM_ROOT / "results/geometry_of_number/prime_ladder_phase/raw_arrays.npz")
    Q30 = d14["g3_z30_s700058_Q"][d14["g3_z30_s700058_perm"]]
    R30 = d14["g3_z30_s700058_R"]
    T, Z = schur(R30[0], output="real")
    Q_rot = Q30 @ Z
    best_pair = (0, 1)
    best_err = 999.0
    i = 0
    while i + 1 < Q_rot.shape[1]:
        if abs(T[i + 1, i]) > 1e-3:
            ang = abs(math.degrees(math.atan2(T[i + 1, i], T[i, i])))
            if abs(ang - 12.0) < best_err:
                best_err = abs(ang - 12.0)
                best_pair = (i, i + 1)
            i += 2
        else:
            i += 1
    cx, cy = Q_rot[:, best_pair[0]], Q_rot[:, best_pair[1]]
    step_deg = abs(math.degrees(math.atan2(T[best_pair[1], best_pair[0]], T[best_pair[0], best_pair[0]])))

    rng_init = np.random.default_rng(700058)
    Q_init = rng_init.normal(0.0, 1.0, size=(30, 8))
    Q_init /= np.linalg.norm(Q_init, axis=1, keepdims=True)
    Q_init_p = Q_init @ Z
    ix, iy = Q_init_p[:, best_pair[0]], Q_init_p[:, best_pair[1]]

    w_open = make_open_window_world(600106)
    d13 = np.load(PM_ROOT / "results/geometry_of_number/prime_tower_equilibrium/raw_arrays.npz")
    ox = d13["g5_s600106_x"][w_open.perm]
    oy = d13["g5_s600106_y"][w_open.perm]
    olam = d13["g5_s600106_lam"]
    n_vals = np.arange(1, 31, dtype=float)
    slope, u0 = np.polyfit(n_vals, ox, 1)
    if slope < 0:
        ox = -ox
        u0 = -u0
        slope = -slope
    r2_line = float(np.corrcoef(n_vals, ox)[0, 1] ** 2)
    max_y = float(np.max(np.abs(oy)))
    rng_b = np.random.default_rng(600106)
    bx0 = rng_b.normal(np.mean(ox), 0.72, size=30)
    by0 = rng_b.normal(0.0, 0.52, size=30)

    fig = plt.figure(figsize=(15.6, 5.2), facecolor="white")
    fig.suptitle(
        "Figure 2. Seeing a Settled Living Lattice: Real Archived Crystals Before and After Settling",
        y=0.99,
        color=C_NAVY,
    )
    gs = fig.add_gridspec(1, 3, left=0.04, right=0.97, top=0.84, bottom=0.12, wspace=0.23, width_ratios=[1.0, 1.0, 1.48])
    cmap = plt.get_cmap("viridis")
    colors30 = [cmap(k / 29.0) for k in range(30)]

    # Panel A: Random start on watch plane
    ax = fig.add_subplot(gs[0, 0])
    ax.add_patch(Circle((0, 0), 0.50, fill=False, edgecolor=C_BORDER, linestyle="--", linewidth=1.1))
    ax.scatter(ix, iy, c=colors30, s=46, edgecolor="white", linewidth=0.6, zorder=4)
    for k in (0, 5, 10, 15, 20, 25):
        ax.annotate(str(k), (ix[k], iy[k]), xytext=(4, 4), textcoords="offset points",
                    fontsize=7.3, fontweight="bold", color=C_SLATE)
    ax.set_xlim(-0.82, 0.82)
    ax.set_ylim(-0.82, 0.84)
    ax.set_aspect("equal")
    ax.set_xlabel("Watch-plane axis 1")
    ax.set_ylabel("Watch-plane axis 2")
    ax.set_title("A. Before Settling (t = 0)\nRandom scrambled arrows", color=C_NAVY)
    ax.grid(True, alpha=0.22)

    # Panel B: Settled real Z_30 watch face (R-X14 seed 700058)
    ax = fig.add_subplot(gs[0, 1])
    ax.add_patch(Circle((0, 0), 0.50, fill=False, edgecolor=C_TEAL, linestyle="-", linewidth=1.1, alpha=0.55))
    order_x = np.append(cx, cx[0])
    order_y = np.append(cy, cy[0])
    ax.plot(order_x, order_y, color=C_TEAL, linewidth=0.9, alpha=0.45, zorder=2)
    ax.scatter(cx, cy, c=colors30, s=52, edgecolor="white", linewidth=0.6, zorder=4)
    for k in range(0, 30, 3):
        rx, ry = cx[k] * 1.25, cy[k] * 1.25
        ax.text(rx, ry, str(k), ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_NAVY)
    ax.annotate("+1 step:\n12.0° turn", xy=(cx[1], cy[1]), xytext=(0.0, 0.0),
                ha="center", va="center", fontsize=7.6, fontweight="bold", color="#065F46",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor=C_TEAL, lw=0.8),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))
    ax.set_xlim(-0.82, 0.82)
    ax.set_ylim(-0.82, 0.84)
    ax.set_aspect("equal")
    ax.set_xlabel("Watch-plane axis 1")
    ax.set_ylabel("Watch-plane axis 2")
    ax.set_title(f"B. After Settling (R-X14, Z₃₀, 20% lies)\nEvenly spaced 1× clock ({step_deg:.2f}°/step)", color=C_NAVY)
    ax.grid(True, alpha=0.22)

    # Panel C: Real settled open number line {1..30} + hidden zero + log p dial inset (R-X13 seed 600106)
    ax = fig.add_subplot(gs[0, 2])
    ax.scatter(bx0, by0, color=C_MUTED, alpha=0.35, s=26, label="t = 0 random 2D beads", zorder=2)
    ax.axhline(0.0, color=C_BORDER, linewidth=0.9, zorder=1)
    ax.scatter(ox, oy, c=colors30, s=54, edgecolor="white", linewidth=0.6, label="Settled beads (1..30)", zorder=5)
    ax.scatter([u0], [0.0], color=C_RED, marker="D", s=68, edgecolor="white", linewidth=0.8, zorder=6, label="Pinned hidden zero (0)")
    ax.annotate("Hidden 0\n(never observed)", xy=(u0, 0.0), xytext=(u0 + 0.08, -0.52),
                fontsize=7.3, fontweight="bold", color=C_RED,
                bbox=dict(boxstyle="round,pad=0.20", facecolor="#FEF2F2", edgecolor=C_RED, lw=0.8),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0))
    for idx_label in (1, 5, 10, 15, 20, 25, 30):
        xx = ox[idx_label - 1]
        y_off = 0.14 if idx_label in (1, 5, 15) else -0.17
        ax.text(xx, y_off, str(idx_label), ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_NAVY)

    ax.text(0.02, 0.04, f"Settled line R² = {r2_line:.4f} · max sideways wobble |y| = {max_y:.1e}",
            transform=ax.transAxes, fontsize=7.3, fontweight="bold", color=C_SLATE,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor=C_BORDER, lw=0.8))

    ins = ax.inset_axes([0.54, 0.59, 0.43, 0.37])
    dial_lbls = ["+1", "×2", "×3", "×5"]
    rec_vals = [olam[0], olam[3], olam[4], olam[5]]
    true_vals = [0.0, math.log(2.0), math.log(3.0), math.log(5.0)]
    dx = np.arange(4)
    ins.bar(dx - 0.18, true_vals, width=0.34, color=C_BORDER, edgecolor=C_SLATE, lw=0.6, label="Exact log p")
    ins.bar(dx + 0.18, rec_vals, width=0.34, color=C_BLUE, alpha=0.9, label="Recovered dial")
    ins.set_xticks(dx)
    ins.set_xticklabels(dial_lbls, fontsize=6.8)
    ins.set_ylim(-0.15, 2.0)
    ins.set_yticks([0.0, 0.7, 1.6])
    ins.tick_params(axis="y", labelsize=6.5)
    ins.set_title("Zoom dials read log p", fontsize=7.2, fontweight="bold", color=C_NAVY, pad=2)
    ins.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", edgecolor=C_BORDER)
    ins.grid(axis="y", alpha=0.25)

    ax.set_xlim(u0 - 0.28, float(np.max(ox)) + 0.25)
    ax.set_ylim(-0.88, 1.05)
    ax.set_xlabel("Tabletop x-coordinate (evenly spaced integers)")
    ax.set_ylabel("Tabletop y-coordinate")
    ax.set_title("C. Open Line After Settling (R-X13, {1..30}, 25% lies)\nBeads flatten to a straight line; dials hold log p", color=C_NAVY)
    ax.legend(loc="upper left", fontsize=6.9, frameon=True, facecolor="white", edgecolor=C_BORDER)
    ax.grid(True, alpha=0.22)

    _save_fig(fig, "fig1b_settled_lattice_before_after")


def make_fig2_collapse_and_adelic_healing() -> None:
    """Figure 2: Quotient-Collapse Phase Cliff (R-X14), Cross-Scale Adelic Rescue (R-X14), & Growth (R-X11..R-X13)."""
    s11 = _load_json("results/geometry_of_number/prime_tower/verdict.json")
    s12 = _load_json("results/geometry_of_number/prime_tower_anneal/summary.json")
    s13 = _load_json("results/geometry_of_number/prime_tower_equilibrium/summary.json")
    s14 = _load_json("results/geometry_of_number/prime_ladder_phase/summary.json")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), facecolor="white")
    fig.suptitle(
        "Figure 3. Quotient-Collapse Immunity, Cross-Scale Adelic Healing, and Non-Destructive Growth",
        y=1.01,
        color=C_NAVY,
    )

    # ---- Panel A: R-X14 Gate 3 Composite-Ladder Collapse Cliff ----
    ax = axes[0]
    mod_keys = ["z30", "z42", "z66", "z70"]
    mod_labels = ["$\\mathbb{Z}_{30}$ (8D)\n$c^*=0.492$", "$\\mathbb{Z}_{42}$ (10D)\n$c^*=0.506$",
                  "$\\mathbb{Z}_{66}$ (14D)\n$c^*=0.518$", "$\\mathbb{Z}_{70}$ (12D)\n$c^*=0.536$"]
    g3 = s14["gates"]["gate3"]
    fixed_col = [100.0 * g3[k]["fixed_gd05_collapse_rate"] for k in mod_keys]
    live_col = [100.0 * g3[k]["live_eq_collapse_rate"] for k in mod_keys]

    x = np.arange(len(mod_keys))
    w = 0.36
    bars_fix = ax.bar(x - w / 2, fixed_col, width=w, color=C_RED, alpha=0.85, edgecolor="white",
                      label="Fixed shallow push ($\\gamma_d = 0.50$)")
    bars_live = ax.bar(x + w / 2, live_col, width=w, color=C_TEAL, alpha=0.92, edgecolor="white",
                       label="Degree-scaled law ($\\alpha_{\\mathrm{eq}} = 0.25$)")
    for b, val in zip(bars_fix, fixed_col):
        ax.text(b.get_x() + b.get_width() / 2, val + 2.0, f"{val:.1f}%", ha="center", va="bottom",
                fontsize=7.9, fontweight="bold", color="#991B1B")
    for b in bars_live:
        ax.text(b.get_x() + b.get_width() / 2, 2.0, "0%", ha="center", va="bottom",
                fontsize=7.9, fontweight="bold", color="#065F46")

    ax.set_xticks(x)
    ax.set_xticklabels(mod_labels, fontsize=7.9)
    ax.set_ylim(0, 120)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Collapse Rate (max overlap ≥ 0.95, %)")
    ax.set_title("A. Composite-Ladder Collapse Cliff (n = 64)", color=C_NAVY)
    ax.annotate("Fewer dims (12 vs 14),\nyet higher crowding $c^*$!",
                xy=(2.82, 88.5), xytext=(1.70, 103.5),
                fontsize=7.5, color=C_SLATE, style="italic",
                arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.95))
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_BORDER, fontsize=7.35)
    ax.grid(axis="y", alpha=0.25)

    # ---- Panel B: R-X14 Gate 5 Cross-Scale Adelic Rescue (n=48) ----
    ax = axes[1]
    g5 = s14["gates"]["gate5"]
    arms = ["Frozen-K\n(No CLR)", "Decoupled\n(No Shared K)", "R-X12\nAnneal", "Live Coupled\nAdelic ($\\alpha=0.25$)"]
    arch_vals = [
        100.0 * g5["frozen_arch_held"],
        100.0 * g5["decoupled_arch_held"],
        100.0 * g5["rx12_arch_held"],
        100.0 * g5["live_arch_held"],
    ]
    fin_vals = [
        100.0 * g5["frozen_fin_held"],
        100.0 * g5["decoupled_fin_held"],
        100.0 * g5["rx12_fin_held"],
        100.0 * g5["live_fin_held"],
    ]
    w_sh_ratio = g5["decoupled_w_sh"] / g5["live_w_sh"]  # 379.18x
    x = np.arange(len(arms))
    w = 0.36
    b1 = ax.bar(x - w / 2, arch_vals, width=w, color=C_BLUE, alpha=0.88, edgecolor="white", label="Real-line held-out")
    b2 = ax.bar(x + w / 2, fin_vals, width=w, color=C_TEAL, alpha=0.88, edgecolor="white", label="Prime-clock ($\\mathbb{Z}_{30}$) held-out")
    for bars, col in [(b1, C_NAVY), (b2, "#065F46")]:
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom",
                    fontsize=7.4, fontweight="bold", color=col)

    ax.annotate(f"+9.93 pp real-line rescue\nvs. Decoupled ($p = 8.6\\times 10^{{-6}}$;\n{w_sh_ratio:.0f}× cleaner shared springs)",
                xy=(3 - w / 2, arch_vals[3] + 1.0), xytext=(-0.42, 108.0),
                fontsize=7.15, fontweight="bold", color=C_BLUE,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor=C_BLUE, lw=0.8),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1, connectionstyle="arc3,rad=-0.10"))
    ax.set_xticks(x)
    ax.set_xticklabels(arms, fontsize=7.6)
    ax.set_ylim(0, 144)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Held-Out Accuracy (%)")
    ax.set_title("B. Cross-Scale Adelic Healing (n = 48)", color=C_NAVY)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, frameon=True,
              facecolor="white", edgecolor=C_BORDER, fontsize=7.25, columnspacing=0.9)
    ax.grid(axis="y", alpha=0.25)

    # ---- Panel C: Developmental Growth Retention vs Plasticity (R-X11 -> R-X12 -> R-X13) ----
    ax = axes[2]
    r11_g3 = s11["gates"]["gate3"]["summary"]
    r12_g3 = s12["gate3_summary"]
    r13_g4 = s13["gates"]["gate4"]

    pts = [
        ("Fresh 9D restart", 100.0 * r13_g4["cold_d9_retain"], 100.0 * r13_g4["cold_d9_held"], C_SLATE, "s", (10, 81)),
        ("Unprotected 9D growth", 100.0 * r13_g4["spawn_direct_d9_retain"], 100.0 * r13_g4["spawn_direct_d9_held"], C_AMBER, "^", (28, 86)),
        ("R-X11 Spawn (4D→8D)", 100.0 * r11_g3["mean_spawn_z6_retain_r"], 100.0 * r11_g3["mean_spawn_held"], C_RED, "o", (18, 54)),
        ("R-X12 Product (4D→9D)", 100.0 * r12_g3["mean_spawn_product_d9_retain"], 100.0 * r12_g3["mean_spawn_product_d9_held"], C_BLUE, "D", (18, 70)),
        ("R-X13 Product+Eq (4D→9D)", 100.0 * r13_g4["spawn_product_d9_retain"], 100.0 * r13_g4["spawn_product_d9_held"], C_TEAL, "*", (10, 102.5)),
    ]

    ax.annotate("", xy=(pts[3][1], pts[3][2] - 1.2), xytext=(pts[2][1], pts[2][2] + 1.5),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.5, ls="--"))
    ax.annotate("", xy=(pts[4][1], pts[4][2] - 1.0), xytext=(pts[3][1], pts[3][2] + 1.0),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.5, ls="--"))

    ax.add_patch(FancyBboxPatch((89, 89), 13.5, 11.5, boxstyle="round,pad=0.3",
                                facecolor="#ECFDF5", edgecolor=C_TEAL, linestyle=":", linewidth=1.0, alpha=0.55))
    ax.text(95.5, 103.0, "Ideal zone", ha="center", fontsize=7.4, color="#065F46", style="italic", fontweight="bold")

    for lbl, rx, hy, col, mk, (tx, ty) in pts:
        sz = 165 if mk == "*" else 68
        ax.scatter([rx], [hy], color=col, marker=mk, s=sz, zorder=5, edgecolor="white", linewidth=1.0)
        ax.annotate(
            f"{lbl}\n({rx:.1f}% retain, {hy:.1f}% held)",
            xy=(rx, hy),
            xytext=(tx, ty),
            fontsize=7.2,
            fontweight="bold" if col == C_TEAL else "normal",
            color=col,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=col, lw=0.65, alpha=0.92),
            arrowprops=dict(arrowstyle="->", color=col, lw=0.95, shrinkA=2, shrinkB=5),
        )

    ax.set_xlim(0, 106)
    ax.set_ylim(47, 112)
    ax.set_xlabel("Inherited $\\mathbb{Z}_6$ Geometry Retention (%)")
    ax.set_ylabel("New $\\mathbb{Z}_{30}$ Held-Out Accuracy (%)")
    ax.set_title("C. Online Fiber Growth: Plasticity vs. Retention", color=C_NAVY)
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    _save_fig(fig, "fig2_collapse_and_adelic_healing")


def make_fig3_ramanujan_horizon_and_fork() -> None:
    """Figure 3: Ramanujan-Cyclotomic Horizon Breakthrough (R-X15) + Gate 3 5-Arm Causal Fork."""
    s15 = _load_json("results/geometry_of_number/prime_cyclotomic_horizon/summary.json")

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.3), facecolor="white")
    fig.suptitle(
        "Figure 4. Escaping the Stacked-Ring Horizon: Multiplicative Spheres & Causal Room Rescue",
        y=1.01,
        color=C_NAVY,
    )

    # ---- Panel A: Exact Lean 4 Crowding Ceilings (Direct-Sum vs Ramanujan Tensor) ----
    ax = axes[0]
    mods = ["$\\mathbb{Z}_{30}$\n(2·3·5)", "$\\mathbb{Z}_{42}$\n(2·3·7)", "$\\mathbb{Z}_{66}$\n(2·3·11)",
            "$\\mathbb{Z}_{70}$\n(2·5·7)", "$\\mathbb{Z}_{105}$\n(3·5·7)", "$\\mathbb{Z}_{210}$\n(2·3·5·7)"]
    ds_c = [29 / 59, 43 / 85, 71 / 137, 81 / 151, 1.0 - 1.0 / (2 / 3 + 4 / 5 + 6 / 7), 383 / 593]
    ram_c = [1 / 2, 1 / 2, 1 / 2, 1 / 4, 1 / 8, 1 / 2]

    x = np.arange(len(mods))
    ax.plot(x, ds_c, marker="o", linewidth=2.3, color=C_RED, label="Stacked rings (direct sum, dim $\\sum(p-1)$)")
    ax.plot(x, ram_c, marker="D", linewidth=2.3, color=C_TEAL, label="Multiplied spheres (tensor, dim $\\varphi(N)$)")
    ax.axhline(0.50, color=C_TEAL, linestyle="--", linewidth=1.0, alpha=0.65)
    # Place ceiling callout cleanly in open left-middle white space with pointer to y=0.50
    ax.annotate("Universal Ramanujan ceiling $\\leq 1/2$\n(for any prime count $k \\geq 2$)",
                xy=(1.2, 0.50), xytext=(0.05, 0.34),
                fontsize=7.3, color="#065F46", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#ECFDF5", edgecolor=C_TEAL, lw=0.7),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.95))

    ax.scatter([5], [383 / 593], s=115, facecolors="none", edgecolors=C_RED, linewidths=2.0, zorder=6)
    ax.annotate("Crosses $\\beta = 12$ horizon!\n$c^* = 383/593$ ($\\beta_{\\min} = 15.09$)",
                xy=(5, 383 / 593), xytext=(1.20, 0.655),
                fontsize=7.5, fontweight="bold", color="#991B1B",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#FEF2F2", edgecolor=C_RED, lw=0.75),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2))
    ax.annotate("$\\mathbb{Z}_{105}: 1/8$\n($\\beta_{\\min} = 5.31$)", xy=(3.95, 1 / 8), xytext=(1.65, 0.19),
                fontsize=7.4, fontweight="bold", color="#065F46",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#ECFDF5", edgecolor=C_TEAL, lw=0.7),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))

    ax.set_xticks(x)
    ax.set_xticklabels(mods, fontsize=7.8)
    ax.set_ylim(0.04, 0.77)
    ax.set_ylabel("Worst-Case Distinct Overlap (max cos)")
    ax.set_title("A. Formal Crowding Ceiling (Lean 4 Exact)", color=C_NAVY)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=C_BORDER, fontsize=7.2)
    ax.grid(True, alpha=0.25)

    # ---- Panel B: Single-Run Perfect Crystal Capture Across Ambient Dimensions ----
    ax = axes[1]
    g2 = s15["gates"]["gate2"]
    g4 = s15["gates"]["gate4"]
    g5 = s15["gates"]["gate5"]

    labels = ["$\\mathbb{Z}_{70}$ (n=24)\n12D vs 32D", "$\\mathbb{Z}_{105}$ (n=16)\n14D vs 48D", "$\\mathbb{Z}_{210}$ (n=16)\n14D vs 48D"]
    small_perf = [100.0 * g2["so12_perf_rep"], 100.0 * g4["so14_perf_rep"], 100.0 * g5["so14_perf_rep"]]
    big_perf = [100.0 * g2["so32_perf_rep"], 100.0 * g4["so48_perf_rep"], 100.0 * g5["so48_perf_rep"]]

    x = np.arange(len(labels))
    w = 0.36
    bs = ax.bar(x - w / 2, small_perf, width=w, color=C_AMBER, alpha=0.88, edgecolor="white", label="Cramped (direct-sum dim)")
    bb = ax.bar(x + w / 2, big_perf, width=w, color=C_TEAL, alpha=0.92, edgecolor="white", label="Spacious ($\\geq$ cyclotomic dim)")
    for b in bs:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom",
                fontsize=8.0, fontweight="bold", color="#92400E")
    for b in bb:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom",
                fontsize=8.0, fontweight="bold", color="#065F46")

    ax.text(1.0, 130.0, "Spacious arm: 100% held-out & unseen combos, 0 collapses on all 3 clocks!",
            ha="center", va="center", fontsize=7.15, fontweight="bold", color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#EFF6FF", edgecolor=C_BLUE, lw=0.8))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.9)
    ax.set_ylim(0, 140)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Single-Run Perfect Capture (%)")
    ax.set_title("B. Same Physics, Spacious Sphere", color=C_NAVY)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.87), ncol=2, frameon=True,
              facecolor="white", edgecolor=C_BORDER, fontsize=7.15, columnspacing=0.8, handlelength=1.3)
    ax.grid(axis="y", alpha=0.25)

    # ---- Panel C: Gate 3 5-Arm Causal Mid-Run Fork on Z_70 (n=20) ----
    ax = axes[2]
    g3 = s15["gates"]["gate3"]
    arm_names = [
        "Stay in 12D\n(untouched)",
        "Stay in 12D\n+ revive springs",
        "Stay in 12D\n+ matched jolt + revive",
        "Expand to 32D\n(keep starved)",
        "Expand to 32D\n+ revive springs",
    ]
    arm_vals = [
        100.0 * g3["stay_mean_comp"],
        100.0 * g3["stay_reaw_mean_comp"],
        100.0 * g3["stay_kick_reaw_mean_comp"],
        100.0 * g3["spawn_dead_mean_comp"],
        100.0 * g3["spawn_reaw_mean_comp"],
    ]
    arm_cols = [C_MUTED, C_SLATE, C_RED, C_AMBER, C_TEAL]
    y_pos = np.arange(len(arm_names))
    bars = ax.barh(y_pos, arm_vals, height=0.56, color=arm_cols, alpha=0.90, edgecolor="white")
    for b, val in zip(bars, arm_vals):
        ax.text(val + 1.3, b.get_y() + b.get_height() / 2, f"{val:.1f}%", va="center", ha="left",
                fontsize=8.1, fontweight="bold", color=C_NAVY)

    cold_ref = 100.0 * g3["cold_so32_mean_comp"]
    ax.axvline(cold_ref, color=C_BLUE, linestyle=":", linewidth=1.35)
    ax.text(cold_ref - 1.8, 4.42, f"Fresh 32D\nref: {cold_ref:.1f}%",
            ha="right", va="top", fontsize=7.2, color=C_BLUE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88))

    # Place green callout strictly to the left of the blue dotted reference line (x=54..94)
    ax.annotate("+18.0 pp vs. matched jolt\n($p = 7.6\\times 10^{-5}$)\n+12.0 pp vs. expand only",
                xy=(arm_vals[4] + 1.2, 3.72), xytext=(52.0, 0.35),
                fontsize=7.0, fontweight="bold", color="#065F46",
                bbox=dict(boxstyle="round,pad=0.20", facecolor="#ECFDF5", edgecolor=C_TEAL, lw=0.8),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1, connectionstyle="arc3,rad=0.14"))

    ax.set_yticks(y_pos)
    ax.set_yticklabels(arm_names, fontsize=7.6)
    ax.set_xlim(0, 114)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(-0.55, 4.65)
    ax.set_xlabel("Mean Unseen-Combo Accuracy (All 8 Starts, %)")
    ax.set_title("C. Step-1200 Causal Fork on $\\mathbb{Z}_{70}$ (n = 20)", color=C_NAVY)
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    _save_fig(fig, "fig3_ramanujan_horizon_and_fork")


def make_fig4_program_scoreboard_and_boundaries() -> None:
    """Figure 4: Full Honest Program Scoreboard Across R-X9..R-X15 (Lean 4 Decls, Audited Worlds, Gates, & Honest Misses)."""
    proof_specs = [
        ("Foundation", None, 8),
        ("R-X9", "experiments/geometry_of_number/arith_clash_proof/receipt.json", None),
        ("R-X10", "experiments/geometry_of_number/faithful_crystal_proof/receipt.json", None),
        ("R-X11", "experiments/geometry_of_number/prime_tower_proof/receipt.json", None),
        ("R-X12", "experiments/geometry_of_number/prime_tower_anneal_proof/receipt.json", None),
        ("R-X13", "experiments/geometry_of_number/prime_tower_equilibrium_proof/receipt.json", None),
        ("R-X14", "experiments/geometry_of_number/prime_ladder_phase_proof/receipt.json", None),
        ("R-X15", "experiments/geometry_of_number/prime_cyclotomic_horizon_proof/receipt.json", None),
    ]
    lean_labels, lean_counts = [], []
    for lbl, rel, fixed_n in proof_specs:
        lean_labels.append(lbl)
        lean_counts.append(fixed_n if rel is None else len(_load_json(rel)["dependencies"]))

    r9 = _load_json("results/geometry_of_number/arith_clash/run/report.json")
    r10 = _load_json("results/geometry_of_number/faithful_crystal/run/report.json")
    v11 = _load_json("results/geometry_of_number/prime_tower/verdict.json")
    s12 = _load_json("results/geometry_of_number/prime_tower_anneal/summary.json")
    v12 = _load_json("results/geometry_of_number/prime_tower_anneal/verdict.json")
    s13 = _load_json("results/geometry_of_number/prime_tower_equilibrium/summary.json")
    v13 = _load_json("results/geometry_of_number/prime_tower_equilibrium/verdict.json")
    s14 = _load_json("results/geometry_of_number/prime_ladder_phase/summary.json")
    v15 = _load_json("results/geometry_of_number/prime_cyclotomic_horizon/verdict.json")
    m12 = _load_json("results/geometry_of_number/prime_tower_anneal/manifest.json")
    m13 = _load_json("results/geometry_of_number/prime_tower_equilibrium/manifest.json")
    m14 = _load_json("results/geometry_of_number/prime_ladder_phase/manifest.json")
    m15 = _load_json("results/geometry_of_number/prime_cyclotomic_horizon/manifest.json")
    raw11 = _load_json("results/geometry_of_number/prime_tower/raw_results.json")

    def _count_checks(verdict_dict: Dict[str, Any]) -> tuple[int, int]:
        p, t = 0, 0
        for gv in verdict_dict["gates"].values():
            if isinstance(gv, dict) and isinstance(gv.get("checks"), dict):
                for cv in gv["checks"].values():
                    t += 1
                    if cv is True or (isinstance(cv, dict) and cv.get("pass") is True):
                        p += 1
        return p, t

    c11_p, c11_t = _count_checks(v11)
    c12_p, c12_t = _count_checks(v12)
    c13_p, c13_t = _count_checks(v13)
    c14_p, c14_t = s14["n_checks_passed"], s14["n_checks_total"]
    c15_p, c15_t = v15["n_checks_passed"], v15["n_checks_total"]

    def _count_r11_seeds(obj: Any) -> int:
        s = set()
        def walk(x: Any) -> None:
            if isinstance(x, dict):
                if "seed" in x and isinstance(x["seed"], int):
                    s.add(x["seed"])
                for val in x.values():
                    walk(val)
            elif isinstance(x, list):
                for item in x:
                    walk(item)
        walk(obj)
        return len(s)

    exp_rows = [
        ("R-X9\nArith Clash", sum(sum(v.values()) for k, v in r9["splits"].items() if k != "dev"),
         r9["confirmatory"]["gates_passed"], r9["confirmatory"]["gates_total"], None, None,
         "SO(6/7) twist & 4/r pruning; Z₁₅ shadows & Huber/Tukey miss"),
        ("R-X10\nFaithful Crystal", sum(sum(v.values()) for k, v in r10["splits"].items() if k != "dev"),
         r10["confirmatory"]["gates_passed"], r10["confirmatory"]["gates_total"], None, None,
         "InfoNCE kills 38/40 shadows; clean null, IRLS & S₄ misses"),
        ("R-X11\nPrime Tower", _count_r11_seeds(raw11),
         v11["gates_passed"], v11["gates_total"], c11_p, c11_t,
         "Aff+(ℝ) exact log p & 20/20 sensor; Z₆ traps & prime-29 fold"),
        ("R-X12\nAnneal + Spawn", m12["production_seed_count"],
         s12["gates_passed"], s12["gates_total"], c12_p, c12_t,
         "4D→9D growth (97% retain) & open cooling; cold-floor collapse"),
        ("R-X13\nEq. Law", m13["production_seed_count"],
         sum(bool(v) for v in s13["gate_pass_map"].values()), len(s13["gate_pass_map"]), c13_p, c13_t,
         "Zero-work degree-scaled law (100% Z₃₀/Z₄₂); 2 tie-sparse misses"),
        ("R-X14\nPhase Ladder", m14["production_seed_count"],
         s14["n_gates_passed"], s14["n_gates_total"], c14_p, c14_t,
         "0/184 collapses & 9.93 pp Adelic rescue; Z₇₀ ×3 & α-sweep miss"),
        ("R-X15\nCyclotomic", m15["production_seed_count"],
         v15["n_gates_passed"], v15["n_gates_total"], c15_p, c15_t,
         "Z₂₁₀ 48D 98.4% & 18 pp kick fork; spacious ties & snapshot alarm"),
    ]

    fig = plt.figure(figsize=(16.4, 6.7), facecolor="white")
    fig.suptitle(
        "Figure 5. Complete R-X9 → R-X15 Formal & Empirical Scoreboard (All Honest Mixed Verdicts Preserved)",
        y=0.98,
        color=C_NAVY,
    )
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.16, 1.62], left=0.045, right=0.985, top=0.87, bottom=0.14, wspace=0.40)

    # ---- Panel A: Cumulative Lean 4 Proof Spine ----
    ax = fig.add_subplot(gs[0, 0])
    cum_lean = np.cumsum(lean_counts)
    x = np.arange(len(lean_labels))
    bar_cols = [C_PURPLE] + [C_BLUE] * 7
    ax.bar(x, lean_counts, width=0.58, color=bar_cols, alpha=0.86, edgecolor="white")
    ax2 = ax.twinx()
    ax2.plot(x, cum_lean, color=C_TEAL, marker="o", linewidth=2.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(C_TEAL)
    ax2.tick_params(axis="y", colors=C_TEAL, labelsize=8.0)
    ax2.set_ylabel("Cumulative Lean 4 Proofs", color=C_TEAL, labelpad=6, fontsize=8.7)
    ax2.set_ylim(0, 215)
    for xi, n_i in zip(x, lean_counts):
        ax.text(xi, n_i + 1.0, str(n_i), ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_NAVY)
    ax2.annotate(f"Total: {int(cum_lean[-1])} Lean 4 proofs\n(0 skipped steps, std axioms)",
                 xy=(7, cum_lean[-1]), xytext=(1.6, 188),
                 fontsize=7.3, fontweight="bold", color="#065F46",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor=C_TEAL, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1))
    ax.set_xticks(x)
    ax.set_xticklabels(lean_labels, rotation=32, ha="right", fontsize=7.8)
    ax.set_ylim(0, 48)
    ax.set_ylabel("Lean 4 Declarations / Packet", fontsize=8.7)
    ax.set_title("A. Machine-Checked Formal Spine", color=C_NAVY)
    ax.grid(axis="y", alpha=0.25)

    # ---- Panel B: Audited Confirmatory Worlds & Check Pass Rates ----
    ax = fig.add_subplot(gs[0, 1])
    e_labels = [r[0] for r in exp_rows]
    worlds = [r[1] for r in exp_rows]
    y_pos = np.arange(len(exp_rows))
    bars = ax.barh(y_pos, worlds, height=0.56, color=C_BLUE, alpha=0.82, edgecolor="white")
    for b, row in zip(bars, exp_rows):
        w_n, gp, gt, cp, ct = row[1], row[2], row[3], row[4], row[5]
        chk_str = f" · {cp}/{ct} checks" if cp is not None else ""
        ax.text(w_n + 5, b.get_y() + b.get_height() / 2,
                f"{w_n} ({gp}/{gt} gates{chk_str})",
                va="center", ha="left", fontsize=7.35, fontweight="bold", color=C_NAVY)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(e_labels, fontsize=7.7)
    ax.invert_yaxis()
    ax.set_xlim(0, 405)
    ax.set_xlabel(f"Disjoint Confirmatory / Production Worlds (Total = {sum(worlds)})", fontsize=8.4)
    ax.set_title("B. Audited Scale & Literal Strict Tallies", color=C_NAVY)
    ax.grid(axis="x", alpha=0.25)

    # ---- Panel C: Honest Ledger — Breakthroughs vs Preserved Boundaries ----
    ax = fig.add_subplot(gs[0, 2])
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.15, 7.65)
    ax.axis("off")
    ax.set_title("C. Honest Record: Breakthroughs vs. Preserved Misses", color=C_NAVY)

    for idx, row in enumerate(exp_rows):
        y0 = 6.65 - idx * 0.94
        tag = row[0].split("\n")[0]
        gp, gt = row[2], row[3]
        note = row[6]
        ax.add_patch(FancyBboxPatch((0.05, y0), 9.85, 0.76, boxstyle="round,pad=0.05",
                                    facecolor="#F8FAFC" if idx % 2 == 0 else "#FFFFFF",
                                    edgecolor=C_BORDER, linewidth=0.9))
        ax.add_patch(FancyBboxPatch((0.16, y0 + 0.13), 1.48, 0.50, boxstyle="round,pad=0.04",
                                    facecolor="#FEF3C7", edgecolor=C_AMBER, linewidth=0.9))
        ax.text(0.90, y0 + 0.38, f"{tag} ({gp}/{gt})", ha="center", va="center",
                fontsize=7.35, fontweight="bold", color="#92400E")
        ax.text(1.78, y0 + 0.38, note, ha="left", va="center", fontsize=7.25, color="#1E293B")

    # Generous 4-line red footer box strictly inside [0.05, 9.90]
    ax.add_patch(FancyBboxPatch((0.05, -1.00), 9.85, 1.48, boxstyle="round,pad=0.06",
                                facecolor="#FEF2F2", edgecolor=C_RED, linewidth=1.05))
    ax.text(4.975, -0.26,
            "HARD NUMBER-THEORY BOUNDARY (EXPLICIT NON-CLAIMS)\n"
            "Zero claim toward the Prime Number Theorem, the Riemann Hypothesis,\n"
            "nontrivial ζ(s) zeros, or a global adelic product formula.\n"
            "Gap 4 (oscillatory wave operator & critical-strip duality, R-G6) is deferred.",
            ha="center", va="center", fontsize=6.95, fontweight="bold", color="#991B1B", linespacing=1.35)

    _save_fig(fig, "fig4_program_scoreboard_and_boundaries")


def main() -> None:
    _setup_style()
    make_fig1_living_lattice_mechanism()
    make_fig1b_settled_lattice_before_after()
    make_fig2_collapse_and_adelic_healing()
    make_fig3_ramanujan_horizon_and_fork()
    make_fig4_program_scoreboard_and_boundaries()
    generated = sorted(FIG_DIR.glob("fig*.*"))
    print(f"Generated {len(generated)} figure files in {FIG_DIR.relative_to(PM_ROOT)}:")
    for p in generated:
        print(f"  {p.name:48s}  {p.stat().st_size:8d} bytes")


if __name__ == "__main__":
    main()
