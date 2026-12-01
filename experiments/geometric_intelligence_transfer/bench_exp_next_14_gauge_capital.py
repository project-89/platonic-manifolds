#!/usr/bin/env python3
"""
EXP-NEXT-14 Process 2: Pure Zero-NN Unified Space ⊕ Gauge Coherence Capital,
Zero-Backprop Filler-vs-Operator Discovery & Zero-Extra-Draw Algebraic Equivariance Suite
=========================================================================================
HARD ZERO-NN & BLACK-BOX CONTRACT:
  - ZERO torch, ZERO mlx, ZERO transformers, ZERO neural networks, ZERO backprop, ZERO SGD.
  - ZERO white-box teacher weights/logits/hidden states.
  - ZERO symbolic rule/simulator execution inside the student.
  - ZERO token-type labels in Family 2; ZERO hand-built state coordinate frames in Families 2-4.
  - ZERO extra `temp > 0` LLM draws in Families 3-4 (strict equal total LLM calls: 135 vs. 135!).
  - ZERO ground-truth `train` step labels ever used for fitting, filtering, or hyperparameter
    selection (post-hoc single-step grading is computed strictly for `H4a` error-enrichment
    evaluation only).
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata
import tokenizers

ROOT = Path(__file__).resolve().parent
WAYFARING_ROOT = ROOT.parents[3]
PLATONIC_ROOT = ROOT.parents[4] / "coherence-lattice" / "platonic-manifolds"
FOUNDATION_ROOT = ROOT.parents[4] / "coherence-lattice" / "foundation"
if str(PLATONIC_ROOT) not in sys.path:
    sys.path.insert(0, str(PLATONIC_ROOT))

from zero_nn.gauge_coherence_capital import (
    apply_subspace_factored_gauge_fold,
    chirality_index_so4,
    discover_gauge_operators_from_stream,
    estimate_algebraic_equivariance_precision,
    filter_transitions_by_equivariance,
    gauge_spherical_grad,
    normalized_gauge_capital,
    riemannian_hessian_su2_crystal,
    solve_unified_metriplectic_ascent,
)
from zero_nn.nematic_lohe import row_l2_normalize
from zero_nn.trace_manifold_transfer import (
    _deterministic_kmeans_sphere,
    _polar_orth_canonical,
    fit_abelian_step_bank,
    fit_sector_step_procrustes_bank,
    rollout_associative_step_chain,
    select_d_optimal_prompt_subset,
)
from zero_nn.unsupervised_fiber_transfer import (
    discover_unsupervised_transition_fiber,
    select_precision_weighted_fisher_subset,
)

CACHE_DIR = ROOT / "cache"
PREREG_MD = ROOT / "PREREGISTRATION_EXP_NEXT_14_EXEC.md"
CC_ATLAS_PATH = ROOT.parent / "zero_nn_e7_frontier" / "cache" / "cc_dirjw_p05_80st_s911.npz"
GPT2_TOK_JSON = (
    Path.home()
    / ".cache/huggingface/hub/models--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json"
)
OUT_JSON = ROOT / "exp_next_14_gauge_capital_results.json"

FIBER_DIM = 24
FISHER_EPS_REG = 1.0
FISHER_MIN_TAU = 0.01
FAM3_SHRINK_LAMBDA = 0.0
FAM3_ALG_POWER = 4.0
FAM3_ALG_FLOOR = 0.0
FAM3_PRIOR_STRENGTH = 2.0
D3_DIRS = ["North", "East", "South", "West"]
D3_SIDES = ["up", "down"]
ALL_D3_STATES = [(d, s) for d in D3_DIRS for s in D3_SIDES]
ALL_S3_PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
STEP_LINE_RE = re.compile(r"^\s*(?:[-*•#]+\s*)?(?:\*\*)?\s*step\s*(\d+)\b", flags=re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_rev_parse(repo_dir: Path, ref: str = "HEAD") -> str:
    return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", ref], text=True).strip()


def git_is_dirty(repo_dir: Path) -> bool:
    out = subprocess.check_output(["git", "-C", str(repo_dir), "status", "--porcelain"], text=True)
    return bool(out.strip())


# ---------------------------------------------------------------------------
# Exact 2^N Paired Wilcoxon Signed-Rank + Holm-Bonferroni Statistics
# ---------------------------------------------------------------------------
def exact_paired_wilcoxon(x: Sequence[float], y: Sequence[float], seed: int = 14901) -> Dict[str, Any]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    diffs = xa - ya
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    wins = int(np.sum(diffs > 1e-12))
    losses = int(np.sum(diffs < -1e-12))
    ties = int(len(diffs) - wins - losses)

    nz_mask = np.abs(diffs) > 1e-12
    nz = diffs[nz_mask]
    m = len(nz)
    if m == 0:
        p_two = 1.0
        w_plus = 0.0
        sum_ranks = 0.0
    else:
        assert m <= 24, f"Exact 2^m enumeration too large for m={m}"
        ranks = rankdata(np.round(np.abs(nz), 12), method="average").astype(np.float64)
        sum_ranks = float(np.sum(ranks))
        w_plus = float(np.sum(ranks[nz > 0]))
        mean_w = 0.5 * sum_ranks
        dev_obs = abs(w_plus - mean_w)
        total = 1 << m
        chunk = min(total, 1 << 16)
        ge_cnt = 0
        bit_shifts = np.arange(m, dtype=np.uint32)
        for start in range(0, total, chunk):
            end = min(total, start + chunk)
            idx = np.arange(start, end, dtype=np.uint32)[:, None]
            bits = ((idx >> bit_shifts[None, :]) & 1).astype(np.float64)
            w_vals = bits @ ranks
            ge_cnt += int(np.sum(np.abs(w_vals - mean_w) >= dev_obs - 1e-12))
        p_two = float(ge_cnt / float(total))

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, len(diffs), size=(10000, len(diffs)))
    boot_means = np.mean(diffs[boot_idx], axis=1)
    ci_lo, ci_hi = float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))
    return {
        "n_folds": int(len(diffs)),
        "mean_x": float(np.mean(xa)),
        "mean_y": float(np.mean(ya)),
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "w_plus": w_plus,
        "sum_ranks": sum_ranks,
        "m_nonzero": m,
        "p_exact_two_sided": p_two,
    }


def _is_positive_wilcoxon(w: Dict[str, Any]) -> bool:
    return bool(float(w["mean_diff"]) > 0.0 and float(w["w_plus"]) > 0.5 * float(w.get("sum_ranks", 0.0)))


def _directional_p(w: Dict[str, Any]) -> float:
    """Directional effective p-value: exact two-sided p when strictly positive, else 1.0 (prevents wrong-sign Holm rank stealing)."""
    if "p_directional" in w:
        return float(w["p_directional"])
    return float(w["p_exact_two_sided"]) if _is_positive_wilcoxon(w) else 1.0


def apply_holm_bonferroni(family_tests: Dict[str, Dict[str, Any]], alpha: float = 0.05) -> Dict[str, Dict[str, Any]]:
    keys = list(family_tests.keys())
    m = len(keys)
    order = sorted(keys, key=lambda k: _directional_p(family_tests[k]))
    running_max = 0.0
    out: Dict[str, Dict[str, Any]] = {}
    for rank_idx, k in enumerate(order):
        p_dir = _directional_p(family_tests[k])
        p_adj = min(1.0, max(running_max, p_dir * float(m - rank_idx)))
        running_max = p_adj
        rec = dict(family_tests[k])
        rec["p_directional"] = p_dir
        rec["p_holm"] = p_adj
        rec["holm_reject_05"] = bool(p_adj < alpha)
        out[k] = rec
    return {k: out[k] for k in keys}


def make_iut(w1: Dict[str, Any], name1: str, w2: Dict[str, Any], name2: str) -> Dict[str, Any]:
    p1 = _directional_p(w1)
    p2 = _directional_p(w2)
    use_1 = p1 >= p2
    out = dict(w1 if use_1 else w2)
    out["p_directional"] = max(p1, p2)
    out["binding_subtest"] = name1 if use_1 else name2
    out[f"subtest_{name1}"] = dict(w1, p_directional=p1)
    out[f"subtest_{name2}"] = dict(w2, p_directional=p2)
    return out


# ---------------------------------------------------------------------------
# Family 1 — Module 25/26 Unified Space ⊕ Gauge Metriplectic Ascent & Chiral Crystal
# ---------------------------------------------------------------------------
def run_family1_unified_space_gauge_physics() -> Dict[str, Any]:
    print("\n[Family 1] Running Module 25/26 Unified Space ⊕ Gauge Metriplectic Ascent & 20-Seed Chiral Crystal...", flush=True)
    N, M, D = 6, 3, 4
    # Balanced symmetric spatial coupling K (ring + self-coupling -> I_hat ~ O(1))
    K = np.eye(N, dtype=np.float64)
    for i in range(N):
        K[i, (i + 1) % N] = 0.35
        K[(i + 1) % N, i] = 0.35

    c_uni_asc, c_uni_tr = [], []
    c_g_l05, c_g_l00 = [], []
    c_s_l05, c_s_l10 = [], []
    max_jn_err = 0.0
    all_monotone = True
    max_move_tr = 0.0

    for s_idx in range(20):
        rng = np.random.default_rng(14101 + s_idx)
        # Collapsed spatial cluster around a random direction on S^3
        u0 = rng.standard_normal(D)
        u0 /= np.linalg.norm(u0)
        z0 = row_l2_normalize(u0[None, :] + 0.14 * rng.standard_normal((N, D)))
        # Near-Abelian Cartan torus in so(4)^3 with tiny non-Abelian seed perturbation
        C1 = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.float64)
        C2 = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]], dtype=np.float64)
        Om0 = np.zeros((M, D, D), dtype=np.float64)
        base_ab = [C1, C2, 0.7 * C1 + 0.7 * C2]
        for a in range(M):
            noise = rng.standard_normal((D, D))
            skew_n = 0.5 * (noise - noise.T)
            X = base_ab[a] + 0.06 * skew_n
            Om0[a] = X * (2.0 / math.sqrt(float(np.sum(X * X))))

        A_raw = rng.standard_normal((D, D))
        A_tr = 0.5 * (A_raw - A_raw.T)
        A_tr *= 1.5 / max(math.sqrt(float(np.sum(A_tr * A_tr))), 1e-12)

        r_asc = solve_unified_metriplectic_ascent(K, z0, Om0, lam=0.5, p=1.0, eta=1.0, A_transport=A_tr, dt=0.05, n_steps=140)
        r_tr = solve_unified_metriplectic_ascent(K, z0, Om0, lam=0.5, p=1.0, eta=0.0, A_transport=A_tr, dt=0.05, n_steps=140)
        r_l0 = solve_unified_metriplectic_ascent(K, z0, Om0, lam=0.0, p=1.0, eta=1.0, A_transport=A_tr, dt=0.05, n_steps=140)
        r_l1 = solve_unified_metriplectic_ascent(K, z0, Om0, lam=1.0, p=1.0, eta=1.0, A_transport=A_tr, dt=0.05, n_steps=140)

        jn_err = abs(r_tr["obs_final"]["C_uni"] - r_tr["obs_init"]["C_uni"])
        max_jn_err = max(max_jn_err, jn_err)
        max_move_tr = max(max_move_tr, float(np.linalg.norm(r_tr["z_final"] - z0)))
        all_monotone = all_monotone and bool(r_asc["monotone_legal"])

        c_uni_asc.append(r_asc["obs_final"]["C_uni"])
        c_uni_tr.append(r_tr["obs_final"]["C_uni"])
        c_g_l05.append(r_asc["obs_final"]["C_G"])
        c_g_l00.append(r_l0["obs_final"]["C_G"])
        c_s_l05.append(r_asc["obs_final"]["C_S"])
        c_s_l10.append(r_l1["obs_final"]["C_S"])

    # 20-seed spontaneous chiral symmetry breaking in so(4)^3
    chi_fin, chi_rnd = [], []
    cg_fin, cg_rnd = [], []
    fhat_fin, prg_fin = [], []
    n_left, n_right = 0, 0
    for s_idx in range(20):
        rng = np.random.default_rng(14151 + s_idx)
        Om = np.zeros((3, 4, 4), dtype=np.float64)
        for a in range(3):
            X = rng.standard_normal((4, 4))
            S = 0.5 * (X - X.T)
            Om[a] = S * (2.0 / math.sqrt(float(np.sum(S * S))))
        obs0 = normalized_gauge_capital(Om, p=1.0)
        chi_rnd.append(abs(chirality_index_so4(Om)))
        cg_rnd.append(obs0["C_G"])

        Om_cur = Om.copy()
        dt_g = 0.08
        for _ in range(260):
            g1 = gauge_spherical_grad(Om_cur, p=1.0)
            Om_next = Om_cur + dt_g * g1
            for a in range(3):
                sk = 0.5 * (Om_next[a] - Om_next[a].T)
                Om_next[a] = sk * (2.0 / math.sqrt(max(float(np.sum(sk * sk)), 1e-30)))
            Om_cur = Om_next
        obs_f = normalized_gauge_capital(Om_cur, p=1.0)
        ch = chirality_index_so4(Om_cur)
        if ch > 0.0:
            n_left += 1
        else:
            n_right += 1
        chi_fin.append(abs(ch))
        cg_fin.append(obs_f["C_G"])
        fhat_fin.append(obs_f["F_hat"])
        prg_fin.append(obs_f["PR_G"])

    hessians = {f"p{pv}": riemannian_hessian_su2_crystal(p=pv) for pv in (0.5, 1.0, 2.0)}
    max_hess_err = max(h["max_abs_err"] for h in hessians.values())
    hess_all_stable = all(h["n_positive"] == 0 and h["n_zero"] == 3 and h["n_negative"] == 12 for h in hessians.values())

    w_h1a = exact_paired_wilcoxon(c_uni_asc, c_uni_tr, seed=14911)
    w_h1b_chi = exact_paired_wilcoxon(chi_fin, chi_rnd, seed=14912)
    w_h1b_cg = exact_paired_wilcoxon(cg_fin, cg_rnd, seed=14913)
    h1b_iut = make_iut(w_h1b_chi, "chirality", w_h1b_cg, "gauge_capital")

    w_h1c_g = exact_paired_wilcoxon(c_g_l05, c_g_l00, seed=14914)
    w_h1c_s = exact_paired_wilcoxon(c_s_l05, c_s_l10, seed=14915)
    h1c_iut = make_iut(w_h1c_g, "vs_spatial_only_on_CG", w_h1c_s, "vs_gauge_only_on_CS")

    fam1 = apply_holm_bonferroni({
        "H1a_unified_metriplectic_ascent_vs_pure_transport": w_h1a,
        "H1b_chiral_su2_crystal_vs_random_so4": h1b_iut,
        "H1c_unified_zero_free_riding_both_sectors": h1c_iut,
    })
    print(
        f"  [Family 1 DONE] C_uni: {np.mean(c_uni_tr):.3f} -> {np.mean(c_uni_asc):.3f} (JN err={max_jn_err:.2e}, mono={all_monotone}); "
        f"20-seed crystal: mean|chi|={np.mean(chi_fin):.6f} ({n_left}L/{n_right}R), mean F_hat={np.mean(fhat_fin):.6f}, "
        f"PR_G={np.mean(prg_fin):.6f}, Hessian max_err={max_hess_err:.2e}",
        flush=True,
    )
    return {
        "holm3": fam1,
        "max_jacobi_noether_err": float(max_jn_err),
        "max_transport_displacement": float(max_move_tr),
        "all_monotone_legal": bool(all_monotone),
        "chiral_crystal_summary": {
            "n_seeds": 20,
            "n_left_su2L": int(n_left),
            "n_right_su2R": int(n_right),
            "min_abs_chi": float(np.min(chi_fin)),
            "mean_abs_chi": float(np.mean(chi_fin)),
            "mean_F_hat": float(np.mean(fhat_fin)),
            "mean_PR_G": float(np.mean(prg_fin)),
            "mean_C_G_final": float(np.mean(cg_fin)),
            "mean_C_G_random": float(np.mean(cg_rnd)),
        },
        "hessian_audit": {
            "max_abs_err": float(max_hess_err),
            "all_stable_0pos_3zero_12neg": bool(hess_all_stable),
            "per_p": {
                k: {
                    "n_positive": v["n_positive"],
                    "n_zero": v["n_zero"],
                    "n_negative": v["n_negative"],
                    "max_abs_err": v["max_abs_err"],
                }
                for k, v in hessians.items()
            },
        },
    }


# ---------------------------------------------------------------------------
# Family 2 — Zero-Backprop Unsupervised Filler (R=I) vs. Non-Abelian Operator Discovery
# ---------------------------------------------------------------------------
def _s3_apply(s: Tuple[int, int, int], op: str) -> Tuple[int, int, int]:
    a, b, c = s
    return {"swap_01": (b, a, c), "swap_12": (a, c, b), "swap_02": (c, b, a), "rotate_fwd": (c, a, b)}[op]


def _d4_apply(s: Tuple[str, str], op: str) -> Tuple[str, str]:
    d, sd = s
    di = D3_DIRS.index(d)
    oth = "down" if sd == "up" else "up"
    if op == "turn_cw":
        return (D3_DIRS[(di + 1) % 4], sd)
    if op == "turn_ccw":
        return (D3_DIRS[(di - 1) % 4], sd)
    if op == "flip_h":
        return ({"North": "North", "South": "South", "East": "West", "West": "East"}[d], oth)
    return ({"North": "South", "South": "North", "East": "East", "West": "West"}[d], oth)


def run_family2_unsupervised_filler_operator_discovery() -> Dict[str, Any]:
    print("\n[Family 2] Running Zero-Backprop Unsupervised Filler (R=I) vs. Non-Abelian Operator Discovery (90%-filler S_3 + D_4, m=5..20, T=512..2048)...", flush=True)
    D_f = 16
    D_b = 8
    n_fillers = 20
    filler_toks = [f"bg_{i:02d}" for i in range(n_fillers)]
    rng_rad = np.random.default_rng(14200)
    radar_anchors, _ = np.linalg.qr(rng_rad.standard_normal((D_b, D_b)))  # 8 exact orthonormal base radar vectors

    dom_specs = [
        ("s3", ALL_S3_PERMS, ["swap_01", "swap_12", "swap_02", "rotate_fwd"], _s3_apply, 14201),
        ("d4", ALL_D3_STATES, ["turn_cw", "turn_ccw", "flip_h", "flip_v"], _d4_apply, 14202),
    ]

    # Build Haar-random SO(D_b + D_f) base-fiber mixer (exact Exp 24A ablation violating Module 25 Thm 4b I_base ⊕ Q_fiber:
    # preserves exact group isomorphism, orthogonality, and filler transparency, violating ONLY subspace factorization!)
    rng_coup = np.random.default_rng(14250)
    U_mix, _ = np.linalg.qr(rng_coup.standard_normal((D_b + D_f, D_b + D_f)))
    if np.linalg.det(U_mix) < 0.0:
        U_mix[:, 0] *= -1.0

    models_fold_all: Dict[str, Dict[int, List[float]]] = {
        k: {f: [] for f in range(20)}
        for k in ("gated_zero_nn", "ungated_zero_nn", "abelian_so2", "coupled_base_fiber", "step_shuffled", "identity")
    }
    models_fold_deep: Dict[str, Dict[int, List[float]]] = {
        k: {f: [] for f in range(20)}
        for k in ("gated_zero_nn", "ungated_zero_nn", "abelian_so2", "coupled_base_fiber", "step_shuffled", "identity")
    }

    dom_discovery_diag: Dict[str, Any] = {}
    joint_o24_diag_acc: List[float] = []
    joint_o24_diag_drifts: List[float] = []
    max_orth_f2 = 0.0
    max_assoc_f2 = 0.0
    max_base_drift_f2 = 0.0
    max_abel_comm_f2 = 0.0
    I_Df = np.eye(D_f, dtype=np.float64)

    for dom_name, states_list, op_toks, apply_fn, seed_d in dom_specs:
        rng = np.random.default_rng(seed_d)
        all_toks = list(op_toks) + list(filler_toks)
        # 1. Generate raw interleaved training stream (2,400 transitions, 90% fillers with 3% realistic observation jitter, 10% ops)
        #    Also attach an episode radar anchor b_t (disjoint train entities 0..3) strictly for the data-fitted joint O(24) diagnostic!
        tr_stream = []
        tr_base_vecs = []
        cur = states_list[0]
        ep_b = radar_anchors[0]
        for step_idx in range(2400):
            if step_idx % 30 == 0:
                ep_b = radar_anchors[int(rng.integers(0, D_b // 2))]
            if rng.random() < 0.90:
                tok = filler_toks[int(rng.integers(0, n_fillers))]
                nxt = states_list[int(rng.integers(0, len(states_list)))] if rng.random() < 0.03 else cur
            else:
                tok = op_toks[int(rng.integers(0, len(op_toks)))]
                nxt = apply_fn(cur, tok)
            tr_stream.append((tok, cur, nxt))
            tr_base_vecs.append(ep_b)
            cur = nxt

        # 2. Pure Zero-NN unsupervised discovery (ZERO token-type labels, ZERO hand-built state frames!)
        disc = discover_gauge_operators_from_stream(
            tr_stream, states_list, all_toks, dim=D_f, cc_steps=80, shrink_lambda=0.0, seed=seed_d, min_disp_floor=0.12
        )
        max_orth_f2 = max(
            max_orth_f2,
            float(disc["max_orth_err"]),
            *(float(np.linalg.norm(disc["R_raw"][i].T @ disc["R_raw"][i] - I_Df, ord="fro")) for i in range(len(all_toks))),
        )
        pred_ops = set(disc["discovered_operators"])
        true_ops = set(op_toks)
        tp = len(pred_ops & true_ops)
        fp = len(pred_ops - true_ops)
        fn = len(true_ops - pred_ops)
        f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
        dom_discovery_diag[dom_name] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "operator_f1": float(f1),
            "discovered_operators": sorted(pred_ops),
            "threshold_used": float(disc["threshold_used"]),
            "max_filler_disp": float(np.max([disc["disp_scores"][disc["token_to_idx"][t]] for t in filler_toks])),
            "min_op_disp": float(np.min([disc["disp_scores"][disc["token_to_idx"][t]] for t in op_toks])),
            "mean_group_commutator_frob": float(disc["mean_group_commutator_frob"]),
            "monotone_legal": bool(disc["fiber"]["monotone_legal"]),
        }

        Z_f = disc["fiber"]["Z_fiber"]
        s2i = disc["fiber"]["state_to_idx"]
        t2i = disc["token_to_idx"]
        R_gated = disc["R_gated"]
        R_raw = disc["R_raw"]
        R_id = np.broadcast_to(I_Df, R_gated.shape).copy()

        # Fit commuting Abelian SO(2)^{D_f/2} on exact same discovered fiber & active operators (fillers at I).
        # CRITICAL P0-2: fit_abelian_step_bank uses row-vector convention (z_next ≈ z_prev @ R), whereas
        # apply_subspace_factored_gauge_fold uses column-vector convention (z_next = R @ z_prev), so transpose `.T`!
        Zp_ab, Zn_ab, M_ab = [], [], []
        active_tids = [t2i[t] for t in disc["discovered_operators"]]
        active_map = {tid: idx for idx, tid in enumerate(active_tids)}
        for tok, src, dst in tr_stream:
            tid = t2i[tok]
            if tid in active_map:
                Zp_ab.append(Z_f[s2i[src]])
                Zn_ab.append(Z_f[s2i[dst]])
                M_ab.append(active_map[tid])
        R_abel = np.broadcast_to(I_Df, R_gated.shape).copy()
        if Zp_ab and len(active_tids) > 0:
            bk_ab = fit_abelian_step_bank(
                np.stack(Zp_ab), np.stack(Zn_ab), np.asarray(M_ab, dtype=np.int64),
                n_moves=len(active_tids), n_sectors=1, seed=seed_d + 50,
            )
            for tid, mid in active_map.items():
                R_abel[tid] = bk_ab["R_sectors"][0, mid].T
        abel_orth_err = max(float(np.linalg.norm(R_abel[i].T @ R_abel[i] - I_Df, ord="fro")) for i in range(len(all_toks)))
        abel_comm_err = max(
            (
                float(np.linalg.norm(R_abel[a] @ R_abel[b] - R_abel[b] @ R_abel[a], ord="fro"))
                for ia, a in enumerate(active_tids)
                for b in active_tids[ia + 1 :]
            ),
            default=0.0,
        )
        assert abel_orth_err < 1e-13, f"Abelian orthogonality error: {abel_orth_err}"
        assert abel_comm_err < 1e-13, f"Abelian non-commutativity error: {abel_comm_err}"
        max_orth_f2 = max(max_orth_f2, abel_orth_err)
        max_abel_comm_f2 = max(max_abel_comm_f2, abel_comm_err)

        # Data-fitted unfactored joint O(D_b + D_f) Procrustes diagnostic (P1-5 transparency alongside Exp 24A Thm 4b ablation)
        R_joint_diag = np.broadcast_to(np.eye(D_b + D_f, dtype=np.float64), (len(all_toks), D_b + D_f, D_b + D_f)).copy()
        for tid in active_tids:
            vp_l, vn_l = [], []
            for (tok, src, dst), b_ep in zip(tr_stream, tr_base_vecs):
                if t2i[tok] == tid:
                    vp_l.append(np.concatenate([b_ep, Z_f[s2i[src]]]))
                    vn_l.append(np.concatenate([b_ep, Z_f[s2i[dst]]]))
            if vp_l:
                R_joint_diag[tid] = _polar_orth_canonical(np.stack(vn_l).T @ np.stack(vp_l))

        # 3. Evaluate on 200 strictly unseen deep test streams (20 folds x 10 streams per domain: 5 medium m=5..9 T=512 + 5 deep m=10..20 T=2048)
        def _tie_hit(scores: np.ndarray, gt_i: int) -> float:
            mx = float(np.max(scores))
            tied = np.where(scores >= mx - 1e-12)[0]
            return (1.0 / float(len(tied))) if gt_i in tied else 0.0

        rng_ord = np.random.default_rng(seed_d + 77)
        for fold_id in range(20):
            for local_j in range(10):
                is_deep = local_j >= 5
                T_len = 2048 if is_deep else 512
                m_ops = int(rng.integers(10, 21)) if is_deep else int(rng.integers(5, 10))
                # Place m_ops active operators randomly inside T_len (98.2%-99.5% transparent fillers!)
                op_positions = sorted(int(x) for x in rng.choice(T_len, size=m_ops, replace=False))
                op_pos_set = set(op_positions)
                seq_toks: List[str] = []
                active_seq_toks: List[str] = []
                st0 = states_list[int(rng.integers(0, len(states_list)))]
                gt_st = st0
                for t_pos in range(T_len):
                    if t_pos in op_pos_set:
                        tk = op_toks[int(rng.integers(0, len(op_toks)))]
                        gt_st = apply_fn(gt_st, tk)
                        active_seq_toks.append(tk)
                    else:
                        tk = filler_toks[int(rng.integers(0, n_fillers))]
                    seq_toks.append(tk)

                radar_idx = int(rng.integers(0, D_b))
                b0 = radar_anchors[radar_idx]
                tids = [t2i[tk] for tk in seq_toks]
                gt_si = s2i[gt_st]

                # (a) Gated Zero-NN (Module 25 Thm 4a + 4b)
                ro_g = apply_subspace_factored_gauge_fold(b0, Z_f[s2i[st0]], tids, R_gated)
                max_assoc_f2 = max(max_assoc_f2, float(ro_g["associativity_err"]))
                max_base_drift_f2 = max(max_base_drift_f2, float(ro_g["base_drift"]))
                h_g = _tie_hit(radar_anchors @ ro_g["base_final"], radar_idx) * _tie_hit(Z_f @ ro_g["fiber_final"], gt_si)

                # (b) Ungated Zero-NN (fillers NOT gated to I -> tiny jittered filler rotations accumulate across T=512..2048!)
                ro_u = apply_subspace_factored_gauge_fold(b0, Z_f[s2i[st0]], tids, R_raw)
                max_assoc_f2 = max(max_assoc_f2, float(ro_u["associativity_err"]))
                h_u = _tie_hit(radar_anchors @ ro_u["base_final"], radar_idx) * _tie_hit(Z_f @ ro_u["fiber_final"], gt_si)

                # (c) Commuting Abelian SO(2)^8 (properly transposed to column-vector convention!)
                ro_a = apply_subspace_factored_gauge_fold(b0, Z_f[s2i[st0]], tids, R_abel)
                max_assoc_f2 = max(max_assoc_f2, float(ro_a["associativity_err"]))
                h_a = _tie_hit(radar_anchors @ ro_a["base_final"], radar_idx) * _tie_hit(Z_f @ ro_a["fiber_final"], gt_si)

                # (d) Coupled Base-Fiber (Exp 24A isolated algebraic Thm 4b ablation: exact group isomorphism,
                #     orthogonality, and filler transparency preserved; ONLY I_base ⊕ Q_fiber alignment violated via U_mix ∈ SO(24))
                v_bf = np.concatenate([b0, Z_f[s2i[st0]]])
                for tid in tids:
                    if disc["is_operator"][tid]:
                        blk = np.eye(D_b + D_f, dtype=np.float64)
                        blk[D_b:, D_b:] = R_gated[tid]
                        v_bf = (U_mix @ blk @ U_mix.T) @ v_bf
                h_c = _tie_hit(radar_anchors @ v_bf[:D_b], radar_idx) * _tie_hit(Z_f @ v_bf[D_b:], gt_si)

                # Diagnostic: data-fitted unfactored joint O(24) Procrustes (tracks finite-sample base drift > 0!)
                v_jd = np.concatenate([b0, Z_f[s2i[st0]]])
                for tid in tids:
                    if disc["is_operator"][tid]:
                        v_jd = R_joint_diag[tid] @ v_jd
                joint_o24_diag_drifts.append(float(np.linalg.norm(v_jd[:D_b] - b0)))
                joint_o24_diag_acc.append(
                    _tie_hit(radar_anchors @ v_jd[:D_b], radar_idx) * _tie_hit(Z_f @ v_jd[D_b:], gt_si)
                )

                # (e) Active-Operator Order-Shuffled Control (identical discovered R_gated + identical active-op multiset,
                #     randomly permuting ONLY the non-Abelian composition order of the m_ops active operators!)
                perm_ops = list(active_seq_toks)
                if len(set(perm_ops)) >= 2:
                    for _ in range(16):
                        cand_ops = [active_seq_toks[int(i)] for i in rng_ord.permutation(len(active_seq_toks))]
                        if cand_ops != active_seq_toks:
                            perm_ops = cand_ops
                            break
                tids_sh = list(tids)
                for p_i, tk_sh in zip(op_positions, perm_ops):
                    tids_sh[p_i] = t2i[tk_sh]
                ro_s = apply_subspace_factored_gauge_fold(b0, Z_f[s2i[st0]], tids_sh, R_gated)
                max_assoc_f2 = max(max_assoc_f2, float(ro_s["associativity_err"]))
                h_s = _tie_hit(radar_anchors @ ro_s["base_final"], radar_idx) * _tie_hit(Z_f @ ro_s["fiber_final"], gt_si)

                # (f) Identity
                ro_i = apply_subspace_factored_gauge_fold(b0, Z_f[s2i[st0]], tids, R_id)
                h_i = _tie_hit(radar_anchors @ ro_i["base_final"], radar_idx) * _tie_hit(Z_f @ ro_i["fiber_final"], gt_si)

                for k_m, val_h in [
                    ("gated_zero_nn", h_g),
                    ("ungated_zero_nn", h_u),
                    ("abelian_so2", h_a),
                    ("coupled_base_fiber", h_c),
                    ("step_shuffled", h_s),
                    ("identity", h_i),
                ]:
                    models_fold_all[k_m][fold_id].append(val_h)
                    if is_deep:
                        models_fold_deep[k_m][fold_id].append(val_h)

    f_all = {k: [float(np.mean(v[f])) for f in range(20)] for k, v in models_fold_all.items()}
    f_deep = {k: [float(np.mean(v[f])) for f in range(20)] for k, v in models_fold_deep.items()}
    mean_op_f1 = float(np.mean([d["operator_f1"] for d in dom_discovery_diag.values()]))
    min_op_f1 = float(np.min([d["operator_f1"] for d in dom_discovery_diag.values()]))

    w_h2a = exact_paired_wilcoxon(f_all["gated_zero_nn"], f_all["ungated_zero_nn"], seed=14921)
    w_h2a["mean_operator_f1"] = mean_op_f1
    w_h2a["min_operator_f1"] = min_op_f1
    w_h2b_ab = exact_paired_wilcoxon(f_all["gated_zero_nn"], f_all["abelian_so2"], seed=14922)
    w_h2b_cp = exact_paired_wilcoxon(f_all["gated_zero_nn"], f_all["coupled_base_fiber"], seed=14923)
    h2b_iut = make_iut(w_h2b_ab, "vs_abelian", w_h2b_cp, "vs_coupled_base_fiber")

    w_h2c_sh = exact_paired_wilcoxon(f_deep["gated_zero_nn"], f_deep["step_shuffled"], seed=14924)
    w_h2c_id = exact_paired_wilcoxon(f_deep["gated_zero_nn"], f_deep["identity"], seed=14925)
    h2c_iut = make_iut(w_h2c_sh, "deep_vs_step_shuffled", w_h2c_id, "deep_vs_identity")

    fam2 = apply_holm_bonferroni({
        "H2a_gauge_gated_vs_ungated_90pct_fillers": w_h2a,
        "H2b_gauge_gated_vs_abelian_and_coupled": h2b_iut,
        "H2c_deep_m10_20_T2048_vs_shuf_and_id": h2c_iut,
    })
    print(
        f"  [Family 2 DONE] op_F1={mean_op_f1:.4f} (min={min_op_f1:.4f}) | all(m=5..20): gated={np.mean(f_all['gated_zero_nn']):.4f} "
        f"vs ungated={np.mean(f_all['ungated_zero_nn']):.4f}, abel={np.mean(f_all['abelian_so2']):.4f}, "
        f"coupled={np.mean(f_all['coupled_base_fiber']):.4f} | deep(m=10..20, T=2048): gated={np.mean(f_deep['gated_zero_nn']):.4f} "
        f"vs order_shuf={np.mean(f_deep['step_shuffled']):.4f}, id={np.mean(f_deep['identity']):.4f} | "
        f"diag joint_O24: acc={np.mean(joint_o24_diag_acc):.4f}, max_drift={np.max(joint_o24_diag_drifts):.4e}",
        flush=True,
    )
    return {
        "holm3": fam2,
        "domain_discovery": dom_discovery_diag,
        "mean_operator_f1": mean_op_f1,
        "min_operator_f1": min_op_f1,
        "all_m5_20_acc": {k: float(np.mean(v)) for k, v in f_all.items()},
        "deep_m10_20_T2048_acc": {k: float(np.mean(v)) for k, v in f_deep.items()},
        "joint_o24_procrustes_diag": {
            "acc": float(np.mean(joint_o24_diag_acc)),
            "mean_base_drift": float(np.mean(joint_o24_diag_drifts)),
            "max_base_drift": float(np.max(joint_o24_diag_drifts)),
        },
        "max_orth_err": float(max_orth_f2),
        "max_assoc_err": float(max_assoc_f2),
        "max_base_radar_drift": float(max_base_drift_f2),
        "max_abelian_commutator": float(max_abel_comm_f2),
    }


# ---------------------------------------------------------------------------
# Pure Regex Text Parsers (Byte-for-Byte Parity with Process 1)
# ---------------------------------------------------------------------------
def parse_d1_state_from_line(line: str, names: Sequence[str], objs: Sequence[str]) -> Optional[List[int]]:
    low = re.sub(r"[*`]+", "", line).lower()
    obj_pat = "|".join(re.escape(ob.lower()) for ob in objs)
    obj_lut = {ob.lower(): oi for oi, ob in enumerate(objs)}
    assigned: List[Optional[int]] = [None, None, None]
    for ni, nm in enumerate(names):
        pat = (
            rf"\b{re.escape(nm.lower())}\b\s*"
            rf"(?:=|:|->|→|(?:now\s+)?(?:holds|has|gets|receives|keeps)|is\s+holding)?\s*"
            rf"(?:the\s+)?\b({obj_pat})\b"
        )
        matches = list(re.finditer(pat, low))
        if matches:
            assigned[ni] = obj_lut[matches[-1].group(1)]
    if all(x is not None for x in assigned) and len(set(assigned)) == 3:
        return [int(x) for x in assigned]  # type: ignore[arg-type]
    return None


def parse_d2_int_from_line(line: str) -> Optional[int]:
    clean = re.sub(r"[*`]+", "", line)
    clean = clean.replace("−", "-").replace("–", "-")
    clean = re.sub(r"^\s*(?:[-*•#]+\s*)?(?:step\s*\d+|final(?:\s*value)?)\s*[:\-]\s*", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"(^|[=→>:(,\s])-\s+(\d+)", r"\1-\2", clean)
    best_pos, best_sep_len = -1, 0
    for sep in ("=", "→", "->"):
        pos = clean.rfind(sep)
        if pos > best_pos:
            best_pos, best_sep_len = pos, len(sep)
    if best_pos >= 0:
        rhs = clean[best_pos + best_sep_len :]
        nums = re.findall(r"(?<![a-zA-Z0-9_])-?\d+", rhs)
        if nums:
            return int(nums[0])
    nums = re.findall(r"(?<![a-zA-Z0-9_])-?\d+", clean)
    if nums:
        return int(nums[-1])
    return None


D3_ECHO_PAREN_RE = re.compile(
    r"\([^)]*(?:up\s*/\s*down|down\s*/\s*up|north\s*/\s*south|east\s*/\s*west|"
    r"east\s+and\s+west|north\s+and\s+south|clockwise|counterclockwise)[^)]*\)",
    flags=re.IGNORECASE,
)
D3_SLASH_SIDE_RE = re.compile(r"\b(?:up|down)\s*/\s*(?:up|down)\b", flags=re.IGNORECASE)
D3_SLASH_DIR_RE = re.compile(r"\b(?:north|east|south|west)\s*/\s*(?:north|east|south|west)\b", flags=re.IGNORECASE)


def _extract_d3_from_segment(seg: str) -> Optional[List[str]]:
    clean = D3_SLASH_SIDE_RE.sub(" ", D3_SLASH_DIR_RE.sub(" ", seg))
    m_dir = list(re.finditer(r"\b(?:facing|direction)\s*(?:=|:|is|->|→|-)?\s*(north|east|south|west)\b", clean))
    m_side = list(re.finditer(r"\b(?:side|face)\s*(?:=|:|is|->|→|-)?\s*(?:face[\-\s]*)?(up|down)\b", clean))
    d_val = m_dir[-1].group(1) if m_dir else None
    s_val = m_side[-1].group(1) if m_side else None
    if d_val is None:
        all_d = list(re.finditer(r"\b(north|east|south|west)\b", clean))
        if all_d:
            d_val = all_d[-1].group(1)
    if s_val is None:
        all_s = list(re.finditer(r"\b(?:face[\-\s]*)?(up|down)\b", clean))
        if all_s:
            s_val = all_s[-1].group(1)
    if d_val is not None and s_val is not None:
        return [d_val.capitalize(), s_val]
    return None


def parse_d3_state_from_line(line: str) -> Optional[List[str]]:
    low = re.sub(r"[*`]+", "", line).lower()
    low = D3_ECHO_PAREN_RE.sub(" ", low)
    best_pos, best_len = -1, 0
    for sep in ("->", "→"):
        pos = low.rfind(sep)
        if pos > best_pos:
            best_pos, best_len = pos, len(sep)
    if best_pos >= 0:
        rhs_res = _extract_d3_from_segment(low[best_pos + best_len :])
        if rhs_res is not None:
            return rhs_res
    return _extract_d3_from_segment(low)


def parse_trace_states_only(prob: Dict[str, Any], raw_text: str) -> List[Optional[Any]]:
    L = len(prob["step_norm_texts"])
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    step_states: List[Optional[Any]] = [None] * L
    explicit_final_state: Optional[Any] = None
    dom = prob["domain"]

    def _parse_ln(ln: str) -> Optional[Any]:
        if dom == "d1_s3_swap":
            return parse_d1_state_from_line(ln, prob["names"], prob["objects"])
        if dom == "d2_affine_neg":
            iv = parse_d2_int_from_line(ln)
            return iv if (iv is not None and -15 <= iv <= 15) else None
        return parse_d3_state_from_line(ln)

    for ln in lines:
        m_step = STEP_LINE_RE.match(ln)
        if m_step:
            k = int(m_step.group(1))
            st = _parse_ln(ln)
            if 1 <= k <= L and st is not None:
                step_states[k - 1] = st
        elif re.search(r"\bfinal\b", ln, flags=re.IGNORECASE):
            st = _parse_ln(ln)
            if st is not None:
                explicit_final_state = st
    if step_states[-1] is None and explicit_final_state is not None:
        step_states[-1] = explicit_final_state
    return step_states


def state_to_opaque_symbol(domain: str, state: Any) -> str:
    if domain == "d1_s3_swap":
        return f"d1:{int(state[0])},{int(state[1])},{int(state[2])}"
    if domain == "d2_affine_neg":
        return f"d2:{int(state)}"
    return f"d3:{str(state[0])},{str(state[1])}"


def init_opaque_symbol(prob: Dict[str, Any]) -> str:
    dom = prob["domain"]
    if dom == "d1_s3_swap":
        return state_to_opaque_symbol(dom, [0, 1, 2])
    if dom == "d2_affine_neg":
        return state_to_opaque_symbol(dom, int(prob["start_val"]))
    return state_to_opaque_symbol(dom, prob["start_state"])


def audit_split_disjointness(problems: List[Dict[str, Any]]) -> Dict[str, bool]:
    d1_names = {sp: set() for sp in ("train", "val", "test")}
    d1_objs = {sp: set() for sp in ("train", "val", "test")}
    d1_ops = {sp: set() for sp in ("train", "val", "test")}
    d1_phr = {sp: set() for sp in ("train", "val", "test")}
    d2_starts = {sp: set() for sp in ("train", "val", "test")}
    d2_ops = {sp: set() for sp in ("train", "val", "test")}
    d2_phr = {sp: set() for sp in ("train", "val", "test")}
    d3_starts = {sp: set() for sp in ("train", "val", "test")}
    d3_ops = {sp: set() for sp in ("train", "val", "test")}
    d3_phr = {sp: set() for sp in ("train", "val", "test")}

    for p in problems:
        sp, dom = p["split"], p["domain"]
        if dom == "d1_s3_swap":
            d1_names[sp].update(p["names"])
            d1_objs[sp].update(p["objects"])
            d1_ops[sp].add(tuple(p["ops"]))
            d1_phr[sp].update(p["step_norm_texts"])
        elif dom == "d2_affine_neg":
            d2_starts[sp].add(int(p["start_val"]))
            d2_ops[sp].add(tuple(p["ops"]))
            d2_phr[sp].update(p["step_norm_texts"])
        else:
            d3_starts[sp].add(tuple(p["start_state"]))
            d3_ops[sp].add(tuple(p["ops"]))
            d3_phr[sp].update(p["step_norm_texts"])

    def _3disj(d: Dict[str, set]) -> bool:
        return not (d["train"] & d["val"]) and not (d["train"] & d["test"]) and not (d["val"] & d["test"])

    checks = {
        "d1_names_disjoint": _3disj(d1_names),
        "d1_objects_disjoint": _3disj(d1_objs),
        "d1_op_tuples_disjoint": _3disj(d1_ops),
        "d1_test_phrasing_disjoint": len((d1_phr["train"] | d1_phr["val"]) & d1_phr["test"]) == 0,
        "d2_starts_disjoint": _3disj(d2_starts),
        "d2_op_tuples_disjoint": _3disj(d2_ops),
        "d2_test_phrasing_disjoint": len((d2_phr["train"] | d2_phr["val"]) & d2_phr["test"]) == 0,
        "d3_starts_disjoint": _3disj(d3_starts),
        "d3_op_tuples_disjoint": _3disj(d3_ops),
        "d3_test_phrasing_disjoint": len((d3_phr["train"] | d3_phr["val"]) & d3_phr["test"]) == 0,
    }
    assert all(checks.values()), f"Disjointness audit FAILED: {checks}"
    return checks


# ---------------------------------------------------------------------------
# Track B Helpers (Base Manifold, Unsupervised Fiber, Bank Fit & Fair Scoring)
# ---------------------------------------------------------------------------
class BaseTextEncoder:
    def __init__(self, tok: tokenizers.Tokenizer, Z_concat: np.ndarray) -> None:
        self.tok = tok
        Z64 = np.asarray(Z_concat, dtype=np.float64)
        self.Z_c = row_l2_normalize(Z64 - np.mean(Z64, axis=0, keepdims=True))
        self.pca_mean: Optional[np.ndarray] = None
        self.pca_proj: Optional[np.ndarray] = None
        self.step_pca_mean: Optional[np.ndarray] = None
        self.step_pca_proj: Optional[np.ndarray] = None

    def embed_text_256(self, text: str) -> np.ndarray:
        ids = self.tok.encode(" " + text).ids
        if not ids:
            v = np.zeros(self.Z_c.shape[1], dtype=np.float64)
            v[0] = 1.0
            return v
        v = np.mean(self.Z_c[ids], axis=0)
        nrm = float(np.linalg.norm(v))
        return v / nrm if nrm > 1e-12 else v

    def fit_train_only_pcas(self, train_problems: Sequence[Dict[str, Any]], dim: int = 32) -> None:
        E_pr = np.stack([self.embed_text_256(p["prompt"]) for p in train_problems], axis=0)
        self.pca_mean = np.mean(E_pr, axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(E_pr - self.pca_mean, full_matrices=False)
        self.pca_proj = Vt[:dim].T

        E_st = np.stack(
            [np.mean([self.embed_text_256(st) for st in p["step_norm_texts"]], axis=0) for p in train_problems],
            axis=0,
        )
        self.step_pca_mean = np.mean(E_st, axis=0, keepdims=True)
        _, _, Vt_s = np.linalg.svd(E_st - self.step_pca_mean, full_matrices=False)
        self.step_pca_proj = Vt_s[:dim].T

    def encode_base_b32(self, prompt_text: str) -> np.ndarray:
        assert self.pca_mean is not None and self.pca_proj is not None
        b = ((self.embed_text_256(prompt_text)[None, :] - self.pca_mean) @ self.pca_proj)[0]
        nrm = float(np.linalg.norm(b))
        return b / nrm if nrm > 1e-12 else b

    def encode_step_bag_32(self, step_norm_texts: Sequence[str]) -> np.ndarray:
        assert self.step_pca_mean is not None and self.step_pca_proj is not None
        e = np.mean([self.embed_text_256(st) for st in step_norm_texts], axis=0, keepdims=True)
        v = ((e - self.step_pca_mean) @ self.step_pca_proj)[0]
        nrm = float(np.linalg.norm(v))
        return v / nrm if nrm > 1e-12 else v


class UnsupervisedCCFiberEncoder:
    def __init__(self, sector_fibers: Dict[int, Dict[str, Any]], dim: int = FIBER_DIM) -> None:
        self.sector_fibers = sector_fibers
        self.dim = int(dim)
        self.fallback_vec = np.zeros(self.dim, dtype=np.float64)
        self.fallback_vec[-1] = 1.0

    def has_symbol(self, sector_id: int, sym: str) -> bool:
        return sym in self.sector_fibers[int(sector_id)]["state_to_idx"]

    def encode_symbol(self, sector_id: int, sym: str) -> np.ndarray:
        sf = self.sector_fibers[int(sector_id)]
        idx = sf["state_to_idx"].get(sym)
        if idx is None:
            return self.fallback_vec.copy()
        return sf["Z_fiber"][idx].copy()


def fit_unsupervised_clusters_multistart(
    X: np.ndarray, n_clusters: int, n_restarts: int = 20, base_seed: int = 14010
) -> Tuple[np.ndarray, np.ndarray]:
    X_u = row_l2_normalize(X)
    best_obj = -1e18
    best_res: Optional[Tuple[np.ndarray, np.ndarray]] = None
    for r in range(n_restarts):
        cents, labels = _deterministic_kmeans_sphere(X_u, n_clusters=n_clusters, n_iter=40, seed=base_seed + r)
        obj = float(np.sum(np.max(X_u @ cents.T, axis=1))) + 1000.0 * float(len(set(labels.tolist())))
        if obj > best_obj:
            best_obj = obj
            best_res = (cents, labels)
    assert best_res is not None
    return best_res


def extract_opaque_transitions_from_states(
    problems_sub: List[Dict[str, Any]],
    states_by_pid: Dict[int, List[Optional[Any]]],
    sec_by_pid: Dict[int, int],
    b32_by_pid: Dict[int, np.ndarray],
    move_ids_by_pid: Dict[int, List[int]],
) -> List[Tuple[int, int, np.ndarray, int, str, str, int]]:
    """Return (pid, sec, b_vec, move_id, src_sym, dst_sym, step_idx_k)."""
    out: List[Tuple[int, int, np.ndarray, int, str, str, int]] = []
    for p in problems_sub:
        pid = p["problem_id"]
        emitted = states_by_pid.get(pid)
        if not emitted:
            continue
        dom = p["domain"]
        sec = sec_by_pid[pid]
        b_vec = b32_by_pid[pid]
        mids = move_ids_by_pid[pid]
        prev_sym: Optional[str] = init_opaque_symbol(p)
        for k, st_k in enumerate(emitted):
            if st_k is None:
                prev_sym = None
                continue
            next_sym = state_to_opaque_symbol(dom, st_k)
            if prev_sym is not None:
                out.append((pid, sec, b_vec, int(mids[k]), prev_sym, next_sym, k))
            prev_sym = next_sym
    return out


def filter_in_vocab_transitions(
    trans_records: Sequence[Tuple[int, int, np.ndarray, int, str, str, int]],
    fiber_enc: UnsupervisedCCFiberEncoder,
) -> Tuple[List[Tuple[int, int, np.ndarray, int, str, str, int]], int]:
    kept, dropped = [], 0
    for rec in trans_records:
        lut = fiber_enc.sector_fibers[int(rec[1])]["state_to_idx"]
        if rec[4] in lut and rec[5] in lut:
            kept.append(rec)
        else:
            dropped += 1
    return kept, dropped


def encode_transitions_on_fiber(
    trans_records: Sequence[Tuple[int, int, np.ndarray, int, str, str, int]],
    fiber_enc: UnsupervisedCCFiberEncoder,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    D_f = fiber_enc.dim
    kept, _ = filter_in_vocab_transitions(trans_records, fiber_enc)
    if not kept:
        return np.zeros((0, 32)), np.zeros((0, D_f)), np.zeros((0, D_f)), np.zeros((0,), dtype=np.int64)
    B_l, Zp_l, Zn_l, M_l = [], [], [], []
    for _pid, sec, b_vec, mid, src_sym, dst_sym, _k in kept:
        B_l.append(b_vec)
        Zp_l.append(fiber_enc.encode_symbol(sec, src_sym))
        Zn_l.append(fiber_enc.encode_symbol(sec, dst_sym))
        M_l.append(int(mid))
    return np.stack(B_l), np.stack(Zp_l), np.stack(Zn_l), np.asarray(M_l, dtype=np.int64)


def build_unsupervised_cc_encoder_from_transitions(
    problems_sub: List[Dict[str, Any]],
    trans_records: Sequence[Tuple[int, int, np.ndarray, int, str, str, int]],
    sec_by_pid: Dict[int, int],
    n_sectors: int = 3,
    dim: int = FIBER_DIM,
) -> Tuple[UnsupervisedCCFiberEncoder, Dict[int, Dict[str, Any]]]:
    """
    Build 100% unsupervised Coherence Capital fibers strictly from the selected problems' initial
    prompt states (`init_opaque_symbol`) and observed black-box trace transitions (`trans_records`).
    Zero candidate lists and zero unselected-problem states are ever touched (P1-2 hardening!).
    """
    sector_fibers: Dict[int, Dict[str, Any]] = {}
    sector_diag: Dict[int, Dict[str, Any]] = {}
    for s in range(n_sectors):
        syms_s: List[str] = []
        for p in problems_sub:
            if sec_by_pid[p["problem_id"]] != s:
                continue
            syms_s.append(init_opaque_symbol(p))
        obs_pairs_s: List[Tuple[str, str]] = []
        for _pid, sec, _b, _m, src, dst, _k in trans_records:
            if sec == s:
                obs_pairs_s.append((src, dst))
                syms_s.append(src)
                syms_s.append(dst)
        vocab_s = sorted(set(syms_s))
        if len(vocab_s) < 2:
            z_triv = np.zeros((len(vocab_s), dim), dtype=np.float64)
            if len(vocab_s) == 1:
                z_triv[0, 0] = 1.0
            disc = {
                "Z_fiber": z_triv,
                "state_to_idx": {st: idx for idx, st in enumerate(vocab_s)},
                "n_states": len(vocab_s),
                "n_observed_states": len(vocab_s),
                "n_transitions_used": len(obs_pairs_s),
                "d_eff_pr": float(len(vocab_s)),
                "max_off_diag_cos": 0.0,
                "monotone_legal": True,
            }
        else:
            disc = discover_unsupervised_transition_fiber(
                obs_pairs_s, vocab_s, dim=dim, p=1.0, n_steps=80, self_loop=0.5, seed=14001 + s
            )
        sector_fibers[s] = disc
        sector_diag[s] = {
            "n_states_vocab": int(disc["n_states"]),
            "n_observed_states": int(disc["n_observed_states"]),
            "n_transitions_used": int(disc["n_transitions_used"]),
            "d_eff_pr": float(disc["d_eff_pr"]),
            "max_off_diag_cos": float(disc["max_off_diag_cos"]),
            "monotone_legal": bool(disc["monotone_legal"]),
        }
    return UnsupervisedCCFiberEncoder(sector_fibers, dim=dim), sector_diag


def fit_bank(
    B_ctx: np.ndarray,
    Zp: np.ndarray,
    Zn: np.ndarray,
    mids: np.ndarray,
    n_moves: int,
    n_sectors: int,
    mode: str,
    shrink_lambda: float = 0.0,
    centroids_override: Optional[np.ndarray] = None,
    seed: int = 14002,
    fiber_dim: int = FIBER_DIM,
) -> Dict[str, Any]:
    D_f = int(Zp.shape[1]) if len(Zp) > 0 else int(fiber_dim)
    if len(Zp) == 0:
        K = centroids_override.shape[0] if centroids_override is not None else max(1, n_sectors)
        cents = centroids_override.copy() if centroids_override is not None else np.eye(K, 32, dtype=np.float64)
        return {
            "mode": f"{mode}_empty_fallback",
            "n_sectors": K,
            "n_moves": n_moves,
            "dim": D_f,
            "centroids": cents,
            "R_sectors": np.broadcast_to(np.eye(D_f, dtype=np.float64), (K, n_moves, D_f, D_f)).copy(),
            "max_orth_err": 0.0,
            "mean_commutator_frob": 0.0,
            "max_commutator_frob": 0.0,
            "n_transitions": 0,
        }
    sec_ov = None
    if centroids_override is not None:
        sec_ov = np.argmax(row_l2_normalize(B_ctx) @ centroids_override.T, axis=1).astype(np.int64)
    if mode == "procrustes":
        bank = fit_sector_step_procrustes_bank(
            Zp, Zn, mids, n_moves=n_moves, n_sectors=n_sectors, shrink_lambda=shrink_lambda,
            seed=seed, B_ctx=B_ctx, centroids_override=centroids_override, sector_labels_override=sec_ov,
        )
    elif mode == "abelian":
        bank = fit_abelian_step_bank(
            Zp, Zn, mids, n_moves=n_moves, n_sectors=n_sectors,
            seed=seed, B_ctx=B_ctx, centroids_override=centroids_override, sector_labels_override=sec_ov,
        )
    else:
        raise ValueError(mode)
    bank["n_transitions"] = int(len(Zp))
    return bank


def evaluate_bank_on_split(
    problems_sub: List[Dict[str, Any]],
    bank: Dict[str, Any],
    fiber_enc: UnsupervisedCCFiberEncoder,
    sec_by_pid: Dict[int, int],
    b32_by_pid: Dict[int, np.ndarray],
    move_ids_by_pid: Dict[int, List[int]],
    s_best_filter: Optional[int] = None,
) -> Dict[str, Any]:
    hits: List[float] = []
    dom_buckets: Dict[str, List[float]] = {"d1_s3_swap": [], "d2_affine_neg": [], "d3_dihedral_d4": []}
    fold_all: Dict[int, List[float]] = {f: [] for f in range(20)}
    fold_best: Dict[int, List[float]] = {f: [] for f in range(20)}
    max_assoc_err = 0.0
    oov_init_lookups = 0
    oov_cand_lookups = 0

    for p in problems_sub:
        pid = p["problem_id"]
        dom = p["domain"]
        sec = sec_by_pid[pid]
        init_sym = init_opaque_symbol(p)
        if not fiber_enc.has_symbol(sec, init_sym):
            oov_init_lookups += 1
        f0 = fiber_enc.encode_symbol(sec, init_sym)
        ro = rollout_associative_step_chain(
            f0, move_ids_by_pid[pid], bank, base_vec=b32_by_pid[pid], renorm_each_step=True
        )
        zf = ro["z_final"]
        max_assoc_err = max(max_assoc_err, float(ro["associativity_err"]))
        c_syms = [state_to_opaque_symbol(dom, c) for c in p["candidates"]]
        for cs in c_syms:
            if not fiber_enc.has_symbol(sec, cs):
                oov_cand_lookups += 1
        cvecs = np.stack([fiber_enc.encode_symbol(sec, cs) for cs in c_syms], axis=0)
        scores = cvecs @ zf
        max_s = float(np.max(scores))
        tied = np.where(scores >= max_s - 1e-12)[0]
        hit = (1.0 / float(len(tied))) if int(p["gt_cand_idx"]) in tied else 0.0
        hits.append(hit)
        dom_buckets[dom].append(hit)
        fid = int(p["fold_id"])
        if fid >= 0:
            fold_all[fid].append(hit)
            if s_best_filter is not None and sec == s_best_filter:
                fold_best[fid].append(hit)

    has_folds = any(fold_all.values())
    if has_folds:
        assert all(len(fold_all[f]) > 0 for f in range(20)), "Empty fold in fold_all!"
    if has_folds and s_best_filter is not None:
        assert all(len(fold_best[f]) > 0 for f in range(20)), f"Empty fold in s_best_filter={s_best_filter}!"

    return {
        "acc": float(np.mean(hits)) if hits else 0.0,
        "d1_acc": float(np.mean(dom_buckets["d1_s3_swap"])) if dom_buckets["d1_s3_swap"] else 0.0,
        "d2_acc": float(np.mean(dom_buckets["d2_affine_neg"])) if dom_buckets["d2_affine_neg"] else 0.0,
        "d3_acc": float(np.mean(dom_buckets["d3_dihedral_d4"])) if dom_buckets["d3_dihedral_d4"] else 0.0,
        "fold_accs": [float(np.mean(fold_all[f])) for f in range(20)] if has_folds else [],
        "s_best_fold_accs": [float(np.mean(fold_best[f])) for f in range(20)] if (has_folds and s_best_filter is not None) else [],
        "s_best_acc": float(np.mean([float(np.mean(fold_best[f])) for f in range(20)])) if (has_folds and s_best_filter is not None) else 0.0,
        "max_associativity_err": float(max_assoc_err),
        "oov_init_lookups": int(oov_init_lookups),
        "oov_cand_lookups": int(oov_cand_lookups),
    }


def score_teacher_mc6(prob: Dict[str, Any], rec: Dict[str, Any]) -> Tuple[float, str]:
    pf = rec.get("parsed_final")
    if pf == prob["gt_final"]:
        return 1.0, "correct"
    if pf is not None and pf in prob["candidates"]:
        return 0.0, "wrong_candidate"
    floor = 1.0 / float(len(prob["candidates"]))
    return (floor, "parse_fail") if pf is None else (floor, "out_of_candidates")


def eval_candidate_structure_baseline(test_problems: List[Dict[str, Any]]) -> Dict[str, Any]:
    dom_hits: Dict[str, List[float]] = {"d1_s3_swap": [], "d2_affine_neg": [], "d3_dihedral_d4": []}
    for p in test_problems:
        dom, cands, gti = p["domain"], p["candidates"], int(p["gt_cand_idx"])
        if dom == "d1_s3_swap":
            h = 1.0 / float(len(cands))
        elif dom == "d2_affine_neg":
            cset = set(cands)
            sc = [int((c - 1) in cset) + int((c + 1) in cset) for c in cands]
            mx = max(sc)
            tied = [i for i, v in enumerate(sc) if v == mx]
            h = (1.0 / float(len(tied))) if gti in tied else 0.0
        else:
            cset = set((d, s) for d, s in cands)
            sc = [int((d, "down" if s == "up" else "up") in cset) for d, s in cands]
            mx = max(sc)
            tied = [i for i, v in enumerate(sc) if v == mx]
            h = (1.0 / float(len(tied))) if gti in tied else 0.0
        dom_hits[dom].append(h)
    all_h = dom_hits["d1_s3_swap"] + dom_hits["d2_affine_neg"] + dom_hits["d3_dihedral_d4"]
    return {
        "acc": float(np.mean(all_h)) if all_h else 0.0,
        "d1_acc": float(np.mean(dom_hits["d1_s3_swap"])) if dom_hits["d1_s3_swap"] else 0.0,
        "d2_acc": float(np.mean(dom_hits["d2_affine_neg"])) if dom_hits["d2_affine_neg"] else 0.0,
        "d3_acc": float(np.mean(dom_hits["d3_dihedral_d4"])) if dom_hits["d3_dihedral_d4"] else 0.0,
    }


def build_step_shuffled_states(
    train_problems: List[Dict[str, Any]], orig_states_by_pid: Dict[int, List[Optional[Any]]]
) -> Dict[int, List[Optional[Any]]]:
    rng = np.random.default_rng(14032)
    out: Dict[int, List[Optional[Any]]] = {}
    for p in train_problems:
        pid = p["problem_id"]
        st = orig_states_by_pid[pid]
        L = len(st)
        perm = np.arange(L)
        if L >= 2:
            for _ in range(16):
                cand = rng.permutation(L)
                if not np.array_equal(cand, np.arange(L)):
                    perm = cand
                    break
        out[pid] = [st[int(i)] for i in perm]
    return out


def load_jsonl_by_pid(path: Path) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        out[int(rec["problem_id"])] = rec
    return out


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    print(f"[EXP-NEXT-14 Pure Zero-NN Space ⊕ Gauge Capital & Algebraic Equivariance Suite] Starting (UTC {datetime.now(timezone.utc).isoformat()})", flush=True)

    # Track A: Families 1 & 2 (Pure analytical CPU float64!)
    fam1_res = run_family1_unified_space_gauge_physics()
    fam2_res = run_family2_unsupervised_filler_operator_discovery()

    # Track B: Families 3 & 4 (Strictly fresh seed=14000 single-draw real Qwen3-4B traces!)
    probs_path = CACHE_DIR / "exp_next_14_problems.json"
    man_path = CACHE_DIR / "exp_next_14_traces_manifest.json"
    problems: List[Dict[str, Any]] = json.loads(probs_path.read_text(encoding="utf-8"))
    collector_manifest = json.loads(man_path.read_text(encoding="utf-8"))

    # Cross-process provenance integrity guard (P2-5: zero post-collection drift in prereg or bench!)
    live_prereg_sha = sha256_file(PREREG_MD)
    live_bench_sha = sha256_file(Path(__file__))
    man_prov = collector_manifest.get("provenance", {})
    assert man_prov.get("preregistration_exec_sha256") == live_prereg_sha, (
        f"Preregistration SHA-256 drift between Process 1 and Process 2: {man_prov.get('preregistration_exec_sha256')} != {live_prereg_sha}"
    )
    assert man_prov.get("bench_script_sha256") == live_bench_sha, (
        f"Bench script SHA-256 drift between Process 1 and Process 2: {man_prov.get('bench_script_sha256')} != {live_bench_sha}"
    )

    disjoint_audit = audit_split_disjointness(problems)
    print(f"\n  [Track B Audit] Split disjointness 10/10 PASS: {disjoint_audit}", flush=True)

    train_problems = [p for p in problems if p["split"] == "train"]
    val_problems = [p for p in problems if p["split"] == "val"]
    test_problems = [p for p in problems if p["split"] == "test"]
    assert len(train_problems) == 270 and len(val_problems) == 90 and len(test_problems) == 180

    q4_traces = load_jsonl_by_pid(CACHE_DIR / "exp_next_14_traces_qwen3_4b.jsonl")

    # Fair MC6 teacher parity + raw EM + candidate-structure baseline
    q4_folds_mc6: Dict[int, List[float]] = {f: [] for f in range(20)}
    q4_folds_raw: Dict[int, List[float]] = {f: [] for f in range(20)}
    q4_outcomes: Counter = Counter()
    for p in test_problems:
        rec_p = q4_traces[p["problem_id"]]
        sc_mc6, tag = score_teacher_mc6(p, rec_p)
        q4_folds_mc6[int(p["fold_id"])].append(sc_mc6)
        q4_folds_raw[int(p["fold_id"])].append(1.0 if rec_p["final_correct"] else 0.0)
        q4_outcomes[tag] += 1
    q4_mc6_fold_accs = [float(np.mean(q4_folds_mc6[f])) for f in range(20)]
    q4_raw_fold_accs = [float(np.mean(q4_folds_raw[f])) for f in range(20)]
    cand_struct_diag = eval_candidate_structure_baseline(test_problems)
    print(
        f"  [Track B Baselines] Qwen3-4B test: MC6={np.mean(q4_mc6_fold_accs):.4f} (raw_EM={np.mean(q4_raw_fold_accs):.4f}, "
        f"outcomes={dict(q4_outcomes)}); cand_struct_only={cand_struct_diag['acc']:.4f}",
        flush=True,
    )

    # Load neutral GPT-2 BPE tokenizer & frozen CC_dirJW_p0.5 atlas
    gpt2_tok = tokenizers.Tokenizer.from_file(str(GPT2_TOK_JSON))
    Z_concat = np.load(CC_ATLAS_PATH, allow_pickle=False)["Z_concat"]
    base_enc = BaseTextEncoder(gpt2_tok, Z_concat)
    base_enc.fit_train_only_pcas(train_problems, dim=32)

    b32_by_pid = {p["problem_id"]: base_enc.encode_base_b32(p["prompt"]) for p in problems}
    B_tr_mat = np.stack([b32_by_pid[p["problem_id"]] for p in train_problems], axis=0)

    centroids_k3, _ = fit_unsupervised_clusters_multistart(B_tr_mat, n_clusters=3, n_restarts=25, base_seed=14002)
    centroids_k1, _ = _deterministic_kmeans_sphere(B_tr_mat, n_clusters=1, n_iter=35, seed=14002)
    sec_by_pid = {p["problem_id"]: int(np.argmax(b32_by_pid[p["problem_id"]] @ centroids_k3.T)) for p in problems}
    sec_k1_by_pid = {p["problem_id"]: 0 for p in problems}

    sec_to_dom_train = {
        s: Counter(p["domain"] for p in train_problems if sec_by_pid[p["problem_id"]] == s).most_common(1)[0][0]
        for s in range(3)
    }
    sec_purity = {
        sp: float(np.mean([sec_to_dom_train[sec_by_pid[p["problem_id"]]] == p["domain"] for p in sp_p]))
        for sp, sp_p in [("train", train_problems), ("val", val_problems), ("test", test_problems)]
    }

    move_cents_by_sec = {}
    for s in range(3):
        embs_s = [base_enc.embed_text_256(st) for p in train_problems if sec_by_pid[p["problem_id"]] == s for st in p["step_norm_texts"]]
        move_cents_by_sec[s], _ = fit_unsupervised_clusters_multistart(np.stack(embs_s), n_clusters=4, n_restarts=20, base_seed=14010 + 100 * s)
    move_ids_by_pid = {
        p["problem_id"]: [int(np.argmax(base_enc.embed_text_256(st) @ move_cents_by_sec[sec_by_pid[p["problem_id"]]].T)) for st in p["step_norm_texts"]]
        for p in problems
    }

    # Fair standalone pooled K=1 global move clustering (M=12)
    embs_all_tr = np.stack([base_enc.embed_text_256(st) for p in train_problems for st in p["step_norm_texts"]], axis=0)
    move_cents_k1_m12, _ = fit_unsupervised_clusters_multistart(embs_all_tr, n_clusters=12, n_restarts=30, base_seed=14099)
    move_ids_k1_m12 = {
        p["problem_id"]: [int(np.argmax(base_enc.embed_text_256(st) @ move_cents_k1_m12.T)) for st in p["step_norm_texts"]]
        for p in problems
    }

    op_votes: Dict[Tuple[str, str], Counter] = {}
    for p in train_problems:
        for op, mid in zip(p["ops"], move_ids_by_pid[p["problem_id"]]):
            op_votes.setdefault((p["domain"], op), Counter())[mid] += 1
    op_to_cl = {k: c.most_common(1)[0][0] for k, c in op_votes.items()}
    move_consistency = {
        sp: float(np.mean([mid == op_to_cl[(p["domain"], op)] for p in sp_p for op, mid in zip(p["ops"], move_ids_by_pid[p["problem_id"]])]))
        for sp, sp_p in [("train", train_problems), ("val", val_problems), ("test", test_problems)]
    }
    print(f"  [Track B Bundle] K=3 purity={sec_purity}; M=4 consistency={move_consistency}", flush=True)

    # Parse single-draw raw Qwen3-4B train traces & discover 100% unsupervised Z_CC (K=3 and pooled K=1)
    q4_tr_states = {p["problem_id"]: parse_trace_states_only(p, q4_traces[p["problem_id"]]["raw_text"]) for p in train_problems}
    shuf_tr_states = build_step_shuffled_states(train_problems, q4_tr_states)

    q4_trans = extract_opaque_transitions_from_states(train_problems, q4_tr_states, sec_by_pid, b32_by_pid, move_ids_by_pid)
    q4_trans_k1 = extract_opaque_transitions_from_states(train_problems, q4_tr_states, sec_k1_by_pid, b32_by_pid, move_ids_k1_m12)
    shuf_trans = extract_opaque_transitions_from_states(train_problems, shuf_tr_states, sec_by_pid, b32_by_pid, move_ids_by_pid)

    cc_fiber_enc, cc_fiber_diag = build_unsupervised_cc_encoder_from_transitions(train_problems, q4_trans, sec_by_pid, n_sectors=3, dim=FIBER_DIM)
    cc_fiber_k1, cc_fiber_k1_diag = build_unsupervised_cc_encoder_from_transitions(train_problems, q4_trans_k1, sec_k1_by_pid, n_sectors=1, dim=FIBER_DIM)
    cc_monotone_all = (
        bool(fam1_res["all_monotone_legal"])
        and all(v["monotone_legal"] for v in cc_fiber_diag.values())
        and all(v["monotone_legal"] for v in cc_fiber_k1_diag.values())
        and all(v["monotone_legal"] for v in fam2_res["domain_discovery"].values())
    )

    oov_counts: Dict[str, int] = {}
    _, oov_counts["q4_trans_k3"] = filter_in_vocab_transitions(q4_trans, cc_fiber_enc)
    _, oov_counts["q4_trans_k1"] = filter_in_vocab_transitions(q4_trans_k1, cc_fiber_k1)
    _, oov_counts["shuf_trans"] = filter_in_vocab_transitions(shuf_trans, cc_fiber_enc)

    # Lock shrink_lambda on val (for Family 4 full-270-trace models ONLY — Family 3 NEVER touches this!)
    Bq4, Zpq4, Znq4, Mq4 = encode_transitions_on_fiber(q4_trans, cc_fiber_enc)
    val_grid_k3: Dict[str, float] = {}
    best_v_k3, locked_lam = -1.0, 0.0
    for lam_c in (0.0, 0.1, 1.0, 5.0):
        bc = fit_bank(Bq4, Zpq4, Znq4, Mq4, 4, 3, "procrustes", shrink_lambda=lam_c, centroids_override=centroids_k3)
        ev_v = evaluate_bank_on_split(val_problems, bc, cc_fiber_enc, sec_by_pid, b32_by_pid, move_ids_by_pid)
        val_grid_k3[f"lam{lam_c}"] = float(ev_v["acc"])
        if ev_v["acc"] > best_v_k3 + 1e-12:
            best_v_k3, locked_lam = float(ev_v["acc"]), lam_c

    Bq4_k1, Zpq4_k1, Znq4_k1, Mq4_k1 = encode_transitions_on_fiber(q4_trans_k1, cc_fiber_k1)
    val_grid_k1: Dict[str, float] = {}
    best_v_k1, locked_lam_k1 = -1.0, 0.0
    for lam_c in (0.0, 0.1, 1.0, 5.0):
        bc1 = fit_bank(Bq4_k1, Zpq4_k1, Znq4_k1, Mq4_k1, 12, 1, "procrustes", shrink_lambda=lam_c, centroids_override=centroids_k1)
        ev_v1 = evaluate_bank_on_split(val_problems, bc1, cc_fiber_k1, sec_k1_by_pid, b32_by_pid, move_ids_k1_m12)
        val_grid_k1[f"lam{lam_c}"] = float(ev_v1["acc"])
        if ev_v1["acc"] > best_v_k1 + 1e-12:
            best_v_k1, locked_lam_k1 = float(ev_v1["acc"]), lam_c

    bank_zcc_o24 = fit_bank(Bq4, Zpq4, Znq4, Mq4, 4, 3, "procrustes", shrink_lambda=locked_lam, centroids_override=centroids_k3)
    bank_zcc_k1 = fit_bank(Bq4_k1, Zpq4_k1, Znq4_k1, Mq4_k1, 12, 1, "procrustes", shrink_lambda=locked_lam_k1, centroids_override=centroids_k1)
    bank_zcc_ab = fit_bank(Bq4, Zpq4, Znq4, Mq4, 4, 3, "abelian", centroids_override=centroids_k3)
    Bsh, Zpsh, Znsh, Msh = encode_transitions_on_fiber(shuf_trans, cc_fiber_enc)
    bank_zcc_shuf = fit_bank(Bsh, Zpsh, Znsh, Msh, 4, 3, "procrustes", shrink_lambda=locked_lam, centroids_override=centroids_k3)

    # -----------------------------------------------------------------------
    # Family 3 (H3a, H3b, H3c) — Zero-Extra-Draw Algebraic Equivariance Precision!
    # -----------------------------------------------------------------------
    print("\n[Family 3] Running Zero-Extra-Draw Algebraic Equivariance Precision Fisher Suite (Strict Zero-Leakage Equal 135 Calls)...", flush=True)
    # Assign 20 disjoint 3-domain-stratified train folds for H3a & H4a
    rng_trf = np.random.default_rng(14055)
    tr_fold_of_pid: Dict[int, int] = {}
    for dom_k in ("d1_s3_swap", "d2_affine_neg", "d3_dihedral_d4"):
        pids_d = [p["problem_id"] for p in train_problems if p["domain"] == dom_k]
        rng_trf.shuffle(pids_d)
        for i_d, pid in enumerate(pids_d):
            tr_fold_of_pid[pid] = i_d % 20

    # H3a: Strictly out-of-fold (train \ f) cross-prompt algebraic equivariance on 20 disjoint train folds
    #      Equal-weighted across D1 and D3: 0.5*(mean(d1_sc) + mean(d3_sc)) (P2-3 hardening; ZERO extra draws, ZERO labels!)
    p_lut = {p["problem_id"]: p for p in problems}
    fold_eq_d2, fold_eq_d13 = [], []
    for f in range(20):
        ref_ms: Dict[Tuple[int, int, str], Counter] = {}
        ref_md: Dict[Tuple[int, int, str], Counter] = {}
        for pid, sec, _b, mid, src, dst, _k in q4_trans:
            if tr_fold_of_pid[pid] == f:
                continue
            ref_ms.setdefault((sec, mid, src), Counter())[dst] += 1
            ref_md.setdefault((sec, mid, dst), Counter())[src] += 1
        d1_sc, d2_sc, d3_sc = [], [], []
        for pid, sec, _b, mid, src, dst, _k in q4_trans:
            if tr_fold_of_pid[pid] != f:
                continue
            dom = p_lut[pid]["domain"]
            vals = []
            cms = ref_ms.get((sec, mid, src))
            if cms:
                vals.append(float(cms[dst]) / float(sum(cms.values())))
            cmd = ref_md.get((sec, mid, dst))
            if cmd:
                vals.append(float(cmd[src]) / float(sum(cmd.values())))
            if vals:
                sc_t = float(np.mean(vals))
                if dom == "d1_s3_swap":
                    d1_sc.append(sc_t)
                elif dom == "d2_affine_neg":
                    d2_sc.append(sc_t)
                else:
                    d3_sc.append(sc_t)
        assert d2_sc and d1_sc and d3_sc, f"H3a empty domain bucket on fold {f}: d1={len(d1_sc)}, d2={len(d2_sc)}, d3={len(d3_sc)}"
        fold_eq_d2.append(float(np.mean(d2_sc)))
        fold_eq_d13.append(0.5 * (float(np.mean(d1_sc)) + float(np.mean(d3_sc))))
    w_h3a = exact_paired_wilcoxon(fold_eq_d2, fold_eq_d13, seed=14931)

    # Pure prompt-only feature matrix X_prompts (270 x 68), ZERO teacher trace features!
    X_rows = []
    for p in train_problems:
        pid = p["problem_id"]
        mh = np.zeros(4, dtype=np.float64)
        for m in move_ids_by_pid[pid]:
            mh[int(m)] += 1.0
        mh /= max(float(np.linalg.norm(mh)), 1e-12)
        feat = np.concatenate([b32_by_pid[pid], base_enc.encode_step_bag_32(p["step_norm_texts"]), mh])
        X_rows.append(feat / max(float(np.linalg.norm(feat)), 1e-12))
    X_prompts = np.stack(X_rows, axis=0)
    train_secs_all = np.array([sec_by_pid[p["problem_id"]] for p in train_problems], dtype=np.int64)

    # Deterministic balanced 10% warm-start prefix (27 single-draw prompts: 9/sector -> 0 extra LLM draws!)
    rng_ws = np.random.default_rng(14201)
    warm_idx = sorted(
        int(x)
        for s in range(3)
        for x in rng_ws.choice([i for i, p in enumerate(train_problems) if sec_by_pid[p["problem_id"]] == s], size=9, replace=False)
    )
    assert len(warm_idx) == 27
    warm_trans_raw = extract_opaque_transitions_from_states(
        [train_problems[i] for i in warm_idx], q4_tr_states, sec_by_pid, b32_by_pid, move_ids_by_pid
    )
    warm_tuples = [(t[1], t[3], t[4], t[5]) for t in warm_trans_raw]

    # STRICT P1-1 ZERO-LEAKAGE BUDGET: fixed pre-registered (power=4.0, floor=0.0, prior=2.0, shrink_lambda=0.0)!
    # ZERO extra train traces outside the 135 selected prompts are ever read (NO val k=68 grid, NO 270-trace shrinkage!).
    prec_est = estimate_algebraic_equivariance_precision(
        warm_tuples,
        n_sectors=3,
        prior_strength=FAM3_PRIOR_STRENGTH,
        power=FAM3_ALG_POWER,
        baseline_floor=FAM3_ALG_FLOOR,
        min_tau=FISHER_MIN_TAU,
    )
    tau_locked = prec_est["sector_taus"][train_secs_all]
    # Lexical tie-breaking on (sector_taus, sector_alg_scores_shrunk, sector_alg_scores_raw) (P1-6)
    sec_keys = [
        (
            round(float(prec_est["sector_taus"][s]), 12),
            round(float(prec_est["sector_alg_scores_shrunk"][s]), 12),
            round(float(prec_est["sector_alg_scores_raw"][s]), 12),
        )
        for s in range(3)
    ]
    s_best = int(max(range(3), key=lambda s: sec_keys[s]))
    s_best_is_unique = bool(sum(1 for k in sec_keys if k == sec_keys[s_best]) == 1)
    print(
        f"  [Zero-Extra-Draw Fixed Precision (0 Extra Traces)] power={FAM3_ALG_POWER}, floor={FAM3_ALG_FLOOR}, "
        f"shrink_lam={FAM3_SHRINK_LAMBDA}; alg_raw={np.round(prec_est['sector_alg_scores_raw'], 3).tolist()}, "
        f"taus={np.round(prec_est['sector_taus'], 3).tolist()}, s_best={s_best} ({sec_to_dom_train[s_best]}, unique={s_best_is_unique})",
        flush=True,
    )

    max_orth_fam3 = 0.0
    max_assoc_fam3 = 0.0
    fam3_monotone_all = True

    def _eval_query_subset(
        arm_tag: str,
        indices: np.ndarray,
        split_probs: List[Dict[str, Any]],
        tau_vec: np.ndarray,
        s_best_f: Optional[int] = None,
    ) -> Tuple[Dict[str, Any], float, float]:
        nonlocal max_orth_fam3, max_assoc_fam3, fam3_monotone_all
        sub_probs = [train_problems[int(i)] for i in indices]
        sub_trans = extract_opaque_transitions_from_states(sub_probs, q4_tr_states, sec_by_pid, b32_by_pid, move_ids_by_pid)
        # P1-2: build fiber strictly from selected `sub_probs` + `sub_trans` (ZERO unselected problem vocab!)
        sub_enc, sub_diag = build_unsupervised_cc_encoder_from_transitions(sub_probs, sub_trans, sec_by_pid, n_sectors=3, dim=FIBER_DIM)
        fam3_monotone_all = fam3_monotone_all and all(v["monotone_legal"] for v in sub_diag.values())
        _, n_oov_sub = filter_in_vocab_transitions(sub_trans, sub_enc)
        oov_counts[arm_tag] = int(n_oov_sub)
        Bs, Zps, Zns, Ms = encode_transitions_on_fiber(sub_trans, sub_enc)
        # P1-1: fixed pre-registered shrink_lambda = 0.0 (ZERO 270-trace leakage!)
        bk_s = fit_bank(Bs, Zps, Zns, Ms, 4, 3, "procrustes", shrink_lambda=FAM3_SHRINK_LAMBDA, centroids_override=centroids_k3)
        max_orth_fam3 = max(max_orth_fam3, float(bk_s.get("max_orth_err", 0.0)))
        ev_s = evaluate_bank_on_split(split_probs, bk_s, sub_enc, sec_by_pid, b32_by_pid, move_ids_by_pid, s_best_filter=s_best_f)
        max_assoc_fam3 = max(max_assoc_fam3, float(ev_s.get("max_associativity_err", 0.0)))
        Xs = X_prompts[indices]
        ts = tau_vec[indices]
        inv_eps = 1.0 / FISHER_EPS_REG
        _, f_ld = np.linalg.slogdet(np.eye(X_prompts.shape[1]) + inv_eps * (Xs.T * ts[None, :]) @ Xs)
        _, h_ld = np.linalg.slogdet(np.eye(X_prompts.shape[1]) + inv_eps * (Xs.T @ Xs))
        return ev_s, float(f_ld), float(h_ld)

    def _dom_counts(idxs: np.ndarray) -> Dict[str, int]:
        c = Counter(train_problems[int(i)]["domain"] for i in idxs)
        return {"d1_s3_swap": int(c["d1_s3_swap"]), "d2_affine_neg": int(c["d2_affine_neg"]), "d3_dihedral_d4": int(c["d3_dihedral_d4"])}

    # Strict equal total LLM call budget k=135 across ALL arms (0 extra probe draws, 0 extra val-grid draws!)
    ones_tau = np.ones(len(train_problems), dtype=np.float64)
    sel_alg = select_precision_weighted_fisher_subset(X_prompts, tau_locked, budget_k=135, eps_reg=FISHER_EPS_REG, fixed_prefix_indices=warm_idx)
    sel_unw_pref = select_precision_weighted_fisher_subset(X_prompts, ones_tau, budget_k=135, eps_reg=FISHER_EPS_REG, fixed_prefix_indices=warm_idx)
    sel_unw_nopref = select_d_optimal_prompt_subset(X_prompts, budget_k=135, eps_reg=FISHER_EPS_REG)
    max_mdl_err = max(float(sel_alg["mdl_telescoping_err"]), float(sel_unw_pref["mdl_telescoping_err"]))

    ev_alg, f_ld_alg, h_ld_alg = _eval_query_subset("fam3_alg_fisher_135", sel_alg["selected_indices"], test_problems, tau_locked, s_best_f=s_best)
    ev_up, f_ld_up, h_ld_up = _eval_query_subset("fam3_unw_prefix_135", sel_unw_pref["selected_indices"], test_problems, tau_locked, s_best_f=s_best)
    ev_unp, f_ld_unp, h_ld_unp = _eval_query_subset("fam3_unw_noprefix_135", sel_unw_nopref["selected_indices"], test_problems, tau_locked, s_best_f=s_best)

    rand_folds_all, rand_folds_best, rand_f_lds = [], [], []
    rand_oov_total = 0
    for r_i in range(20):
        r_idx = np.random.default_rng(14400 + r_i).choice(len(train_problems), size=135, replace=False)
        ev_r, f_ld_r, _ = _eval_query_subset(f"fam3_rand_{r_i:02d}", r_idx, test_problems, tau_locked, s_best_f=s_best)
        rand_oov_total += int(oov_counts.pop(f"fam3_rand_{r_i:02d}", 0))
        rand_folds_all.append(ev_r["fold_accs"])
        rand_folds_best.append(ev_r["s_best_fold_accs"])
        rand_f_lds.append(f_ld_r)
    oov_counts["fam3_rand20_total"] = int(rand_oov_total)
    cc_monotone_all = bool(cc_monotone_all and fam3_monotone_all)
    rand_mean_all = np.mean(np.asarray(rand_folds_all, dtype=np.float64), axis=0).tolist()
    rand_mean_best = np.mean(np.asarray(rand_folds_best, dtype=np.float64), axis=0).tolist()

    w_h3b = exact_paired_wilcoxon(ev_alg["fold_accs"], ev_unp["fold_accs"], seed=14932)
    w_h3c_up = exact_paired_wilcoxon(ev_alg["s_best_fold_accs"], ev_up["s_best_fold_accs"], seed=14933)
    w_h3c_rnd = exact_paired_wilcoxon(ev_alg["s_best_fold_accs"], rand_mean_best, seed=14934)
    h3c_iut = make_iut(w_h3c_up, "s_best_vs_prefix_unw", w_h3c_rnd, "s_best_vs_rand20")

    w_all_vs_up = exact_paired_wilcoxon(ev_alg["fold_accs"], ev_up["fold_accs"], seed=14935)
    w_all_vs_rnd = exact_paired_wilcoxon(ev_alg["fold_accs"], rand_mean_all, seed=14936)

    fam3 = apply_holm_bonferroni({
        "H3a_zero_extra_draw_equiv_separates_clean_vs_noisy": w_h3a,
        "H3b_equal135_alg_fisher_vs_noprefix_h6b_trap": w_h3b,
        "H3c_equal135_s_best_vs_prefix_unw_and_rand20": h3c_iut,
    })
    print(
        f"  [Family 3 DONE @ 135 equal calls] H3a OOF eq: D2={np.mean(fold_eq_d2):.3f} vs D1/D3={np.mean(fold_eq_d13):.3f} (p={w_h3a['p_exact_two_sided']:.2e}); "
        f"overall: alg={ev_alg['acc']:.4f} (doms={_dom_counts(sel_alg['selected_indices'])}) vs nopref={ev_unp['acc']:.4f} (p={w_h3b['p_exact_two_sided']:.2e}) "
        f"vs pref={ev_up['acc']:.4f} (p={w_all_vs_up['p_exact_two_sided']:.2e}) vs rand={np.mean(rand_mean_all):.4f}; "
        f"s_best({sec_to_dom_train[s_best]}): alg={ev_alg['s_best_acc']:.4f} vs pref={ev_up['s_best_acc']:.4f} (p={w_h3c_up['p_exact_two_sided']:.2e}) "
        f"vs rand={np.mean(rand_mean_best):.4f} (p={w_h3c_rnd['p_exact_two_sided']:.2e})",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Family 4 (H4a, H4b, H4c) — Zero-Extra-Draw Error Enrichment & Z_CC Replication
    # -----------------------------------------------------------------------
    print("\n[Family 4] Running Zero-Extra-Draw Algebraic Error Enrichment & Unsupervised Z_CC Replication...", flush=True)
    def _is_true_step_trans(pid: int, k: int, src_sym: str, dst_sym: str) -> bool:
        p = p_lut[pid]
        dom, op = p["domain"], p["ops"][k]
        if dom == "d1_s3_swap":
            a, b, c = [int(x) for x in src_sym[3:].split(",")]
            exp = {"swap_01": [b, a, c], "swap_12": [a, c, b], "swap_02": [c, b, a], "rotate_fwd": [c, a, b]}[op]
            return dst_sym == state_to_opaque_symbol(dom, exp)
        if dom == "d2_affine_neg":
            v = int(src_sym[3:])
            exp_v = {"double": 2 * v, "negate": -v, "add3": v + 3, "sub1": v - 1}[op]
            return dst_sym == state_to_opaque_symbol(dom, exp_v)
        d_str, s_str = src_sym[3:].split(",")
        di = D3_DIRS.index(d_str)
        oth = "down" if s_str == "up" else "up"
        if op == "turn_cw":
            exp_s = [D3_DIRS[(di + 1) % 4], s_str]
        elif op == "turn_ccw":
            exp_s = [D3_DIRS[(di - 1) % 4], s_str]
        elif op == "flip_h":
            exp_s = [{"North": "North", "South": "South", "East": "West", "West": "East"}[d_str], oth]
        else:
            exp_s = [{"North": "South", "South": "North", "East": "East", "West": "West"}[d_str], oth]
        return dst_sym == state_to_opaque_symbol(dom, exp_s)

    # P1-4: Strictly out-of-fold (train \ f) equivariance partitioning for H4a (ZERO cross-fold self-voting dependence!)
    cons_err_f: Dict[int, List[float]] = {f: [] for f in range(20)}
    incs_err_f: Dict[int, List[float]] = {f: [] for f in range(20)}
    pooled_cons_err, pooled_incs_err = [], []
    oof_n_consistent, oof_n_inconsistent, oof_n_singleton = 0, 0, 0
    for f in range(20):
        ref_oof: Dict[Tuple[int, int, str], Counter] = {}
        for pid, sec, _b, mid, src, dst, _k in q4_trans:
            if tr_fold_of_pid[pid] == f:
                continue
            ref_oof.setdefault((sec, mid, src), Counter())[dst] += 1
        for pid, sec, _b, mid, src, dst, k in q4_trans:
            if tr_fold_of_pid[pid] != f:
                continue
            cnt = ref_oof.get((sec, mid, src))
            tot_ref = sum(cnt.values()) if cnt else 0
            if tot_ref < 2:
                oof_n_singleton += 1
                continue
            er = 0.0 if _is_true_step_trans(pid, k, src, dst) else 1.0
            frac = float(cnt[dst]) / float(tot_ref) if cnt else 0.0
            if frac > 0.5:
                oof_n_consistent += 1
                cons_err_f[f].append(er)
                pooled_cons_err.append(er)
            else:
                oof_n_inconsistent += 1
                incs_err_f[f].append(er)
                pooled_incs_err.append(er)

    paired_h4a_folds = [f for f in range(20) if cons_err_f[f] and incs_err_f[f]]
    dropped_h4a_folds = [f for f in range(20) if f not in paired_h4a_folds]
    assert len(paired_h4a_folds) >= 1, "H4a has zero non-empty paired folds!"
    w_h4a = exact_paired_wilcoxon(
        [float(np.mean(incs_err_f[f])) for f in paired_h4a_folds],
        [float(np.mean(cons_err_f[f])) for f in paired_h4a_folds],
        seed=14941,
    )
    w_h4a["n_nonempty_paired_folds"] = len(paired_h4a_folds)
    w_h4a["dropped_fold_ids"] = dropped_h4a_folds
    w_h4a["pooled_inconsistent_err"] = float(np.mean(pooled_incs_err)) if pooled_incs_err else 0.0
    w_h4a["pooled_consistent_err"] = float(np.mean(pooled_cons_err)) if pooled_cons_err else 0.0

    # Post-hoc diagnostic: global train-split partition for student training (T_consistent + singletons vs T_inconsistent)
    eq_filt = filter_transitions_by_equivariance([(t[1], t[3], t[4], t[5]) for t in q4_trans], min_pair_support=2, majority_thresh=0.5)
    cons_recs = [q4_trans[i] for i in (eq_filt["consistent_indices"] + eq_filt["singleton_indices"])]
    incs_recs = [q4_trans[i] for i in eq_filt["inconsistent_indices"]]
    _, oov_counts["eq_consistent"] = filter_in_vocab_transitions(cons_recs, cc_fiber_enc)
    _, oov_counts["eq_inconsistent"] = filter_in_vocab_transitions(incs_recs, cc_fiber_enc)
    Bc, Zpc, Znc, Mc = encode_transitions_on_fiber(cons_recs, cc_fiber_enc)
    Bi, Zpi, Zni, Mi = encode_transitions_on_fiber(incs_recs, cc_fiber_enc)
    bank_eq_cons = fit_bank(Bc, Zpc, Znc, Mc, 4, 3, "procrustes", shrink_lambda=locked_lam, centroids_override=centroids_k3)
    bank_eq_incs = fit_bank(Bi, Zpi, Zni, Mi, 4, 3, "procrustes", shrink_lambda=locked_lam, centroids_override=centroids_k3)
    ev_eq_cons = evaluate_bank_on_split(test_problems, bank_eq_cons, cc_fiber_enc, sec_by_pid, b32_by_pid, move_ids_by_pid)
    ev_eq_incs = evaluate_bank_on_split(test_problems, bank_eq_incs, cc_fiber_enc, sec_by_pid, b32_by_pid, move_ids_by_pid)

    ev_zcc_o24 = evaluate_bank_on_split(test_problems, bank_zcc_o24, cc_fiber_enc, sec_by_pid, b32_by_pid, move_ids_by_pid)
    ev_zcc_k1 = evaluate_bank_on_split(test_problems, bank_zcc_k1, cc_fiber_k1, sec_k1_by_pid, b32_by_pid, move_ids_k1_m12)
    ev_zcc_ab = evaluate_bank_on_split(test_problems, bank_zcc_ab, cc_fiber_enc, sec_by_pid, b32_by_pid, move_ids_by_pid)
    ev_zcc_shuf = evaluate_bank_on_split(test_problems, bank_zcc_shuf, cc_fiber_enc, sec_by_pid, b32_by_pid, move_ids_by_pid)

    w_h4b_ab = exact_paired_wilcoxon(ev_zcc_o24["fold_accs"], ev_zcc_ab["fold_accs"], seed=14942)
    w_h4b_sh = exact_paired_wilcoxon(ev_zcc_o24["fold_accs"], ev_zcc_shuf["fold_accs"], seed=14943)
    h4b_iut = make_iut(w_h4b_ab, "vs_abelian", w_h4b_sh, "vs_step_shuffled")
    h4b_iut["mean_commutator_frob"] = float(bank_zcc_o24["mean_commutator_frob"])
    w_h4c = exact_paired_wilcoxon(ev_zcc_o24["fold_accs"], ev_zcc_k1["fold_accs"], seed=14944)

    fam4 = apply_holm_bonferroni({
        "H4a_zero_extra_draw_inconsistent_err_gt_consistent": w_h4a,
        "H4b_seed14000_Zcc_O24_vs_abelian_and_shuf": h4b_iut,
        "H4c_seed14000_K3_vs_fair_pooled_K1_M12": w_h4c,
    })
    print(
        f"  [Family 4 DONE] H4a OOF ({len(paired_h4a_folds)}/20 folds): incs_err={w_h4a['mean_x']:.3f} vs cons_err={w_h4a['mean_y']:.3f} "
        f"(p={w_h4a['p_exact_two_sided']:.2e}); Z_CC O24={ev_zcc_o24['acc']:.4f} (D1={ev_zcc_o24['d1_acc']:.3f}, D2={ev_zcc_o24['d2_acc']:.3f}, D3={ev_zcc_o24['d3_acc']:.3f}) "
        f"vs fair K=1 M=12={ev_zcc_k1['acc']:.4f}, Abelian={ev_zcc_ab['acc']:.4f}, shuf={ev_zcc_shuf['acc']:.4f}; "
        f"diag eq_cons={ev_eq_cons['acc']:.4f} vs eq_incs={ev_eq_incs['acc']:.4f}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Mandatory Verification Audits
    # -----------------------------------------------------------------------
    zero_nn_guard = {
        "torch_loaded": "torch" in sys.modules,
        "mlx_loaded": "mlx" in sys.modules,
        "transformers_loaded": "transformers" in sys.modules,
    }
    max_orth_err = max(
        fam2_res["max_orth_err"],
        max_orth_fam3,
        *(float(bk.get("max_orth_err", 0.0)) for bk in (bank_zcc_o24, bank_zcc_k1, bank_zcc_ab, bank_zcc_shuf, bank_eq_cons, bank_eq_incs)),
    )
    max_assoc_err = max(
        fam2_res["max_assoc_err"],
        max_assoc_fam3,
        *(float(ev.get("max_associativity_err", 0.0)) for ev in (ev_zcc_o24, ev_zcc_k1, ev_zcc_ab, ev_zcc_shuf, ev_eq_cons, ev_eq_incs, ev_alg, ev_up, ev_unp)),
    )
    max_abel_comm_err = max(
        float(fam2_res["max_abelian_commutator"]),
        float(bank_zcc_ab["max_commutator_frob"]),
    )
    assert not any(zero_nn_guard.values()), f"Zero-NN violation: {zero_nn_guard}"
    assert max_orth_err < 1e-13, f"Orthogonality error too high: {max_orth_err}"
    assert max_assoc_err < 1e-13, f"Associativity error too high: {max_assoc_err}"
    assert fam2_res["max_base_radar_drift"] == 0.0, f"Base radar drift non-zero: {fam2_res['max_base_radar_drift']}"
    assert max_abel_comm_err < 1e-13, f"Abelian commutator too high: {max_abel_comm_err}"
    assert max_mdl_err < 1e-12, f"MDL telescoping error too high: {max_mdl_err}"
    assert fam1_res["max_jacobi_noether_err"] < 1e-5, f"Jacobi-Noether error too high: {fam1_res['max_jacobi_noether_err']}"
    assert fam1_res["hessian_audit"]["max_abs_err"] < 1e-6 and fam1_res["hessian_audit"]["all_stable_0pos_3zero_12neg"]
    assert cc_monotone_all, "Coherence Capital monotone_legal failed!"

    oov_eval_lookups = {
        k_ev: {"init": int(ev["oov_init_lookups"]), "cand": int(ev["oov_cand_lookups"])}
        for k_ev, ev in [
            ("Z_CC_O24_sector", ev_zcc_o24),
            ("Z_CC_O24_fair_K1_M12", ev_zcc_k1),
            ("Z_CC_abelian_SO2x12", ev_zcc_ab),
            ("Z_CC_step_shuffled", ev_zcc_shuf),
            ("fam3_alg_fisher_135", ev_alg),
            ("fam3_unw_prefix_135", ev_up),
            ("fam3_unw_noprefix_135", ev_unp),
        ]
    }
    verification_audits = {
        "split_disjointness_10_of_10": disjoint_audit,
        "cross_process_sha256_parity": True,
        "zero_nn_process_separation": zero_nn_guard,
        "max_orthogonality_err": float(max_orth_err),
        "max_associativity_err": float(max_assoc_err),
        "max_base_radar_drift": float(fam2_res["max_base_radar_drift"]),
        "max_abelian_commutator": float(max_abel_comm_err),
        "max_mdl_telescoping_err": float(max_mdl_err),
        "max_jacobi_noether_err": float(fam1_res["max_jacobi_noether_err"]),
        "max_hessian_err": float(fam1_res["hessian_audit"]["max_abs_err"]),
        "cc_monotone_legal_all": bool(cc_monotone_all),
        "oov_transitions_dropped": oov_counts,
        "oov_eval_lookups": oov_eval_lookups,
        "all_audits_pass": True,
    }

    # Summarize all 12 pre-registered hypotheses (requiring BOTH mean_diff > 0 AND W^+ > sum_ranks/2)
    all_hypotheses: Dict[str, Any] = {}
    for fam_name, fdict in [
        ("Family1_Holm3", fam1_res["holm3"]),
        ("Family2_Holm3", fam2_res["holm3"]),
        ("Family3_Holm3", fam3),
        ("Family4_Holm3", fam4),
    ]:
        for hk, hv in fdict.items():
            if hk == "H1a_unified_metriplectic_ascent_vs_pure_transport":
                passed = bool(hv["holm_reject_05"] and _is_positive_wilcoxon(hv) and fam1_res["max_jacobi_noether_err"] < 1e-5 and fam1_res["all_monotone_legal"])
            elif hk == "H1b_chiral_su2_crystal_vs_random_so4":
                passed = bool(
                    hv["holm_reject_05"]
                    and _is_positive_wilcoxon(hv["subtest_chirality"])
                    and _is_positive_wilcoxon(hv["subtest_gauge_capital"])
                    and fam1_res["chiral_crystal_summary"]["min_abs_chi"] > 0.999
                    and fam1_res["hessian_audit"]["all_stable_0pos_3zero_12neg"]
                )
            elif hk == "H1c_unified_zero_free_riding_both_sectors":
                passed = bool(hv["holm_reject_05"] and _is_positive_wilcoxon(hv["subtest_vs_spatial_only_on_CG"]) and _is_positive_wilcoxon(hv["subtest_vs_gauge_only_on_CS"]))
            elif hk == "H2a_gauge_gated_vs_ungated_90pct_fillers":
                passed = bool(hv["holm_reject_05"] and _is_positive_wilcoxon(hv) and fam2_res["min_operator_f1"] >= 0.95)
            elif hk == "H2b_gauge_gated_vs_abelian_and_coupled":
                passed = bool(hv["holm_reject_05"] and _is_positive_wilcoxon(hv["subtest_vs_abelian"]) and _is_positive_wilcoxon(hv["subtest_vs_coupled_base_fiber"]) and fam2_res["max_base_radar_drift"] == 0.0)
            elif hk == "H2c_deep_m10_20_T2048_vs_shuf_and_id":
                passed = bool(hv["holm_reject_05"] and _is_positive_wilcoxon(hv["subtest_deep_vs_step_shuffled"]) and _is_positive_wilcoxon(hv["subtest_deep_vs_identity"]))
            elif hk == "H3b_equal135_alg_fisher_vs_noprefix_h6b_trap":
                passed = bool(hv["holm_reject_05"] and _is_positive_wilcoxon(hv) and (f_ld_alg - f_ld_unp) > 0.0)
            elif hk == "H3c_equal135_s_best_vs_prefix_unw_and_rand20":
                passed = bool(hv["holm_reject_05"] and _is_positive_wilcoxon(hv["subtest_s_best_vs_prefix_unw"]) and _is_positive_wilcoxon(hv["subtest_s_best_vs_rand20"]))
            elif hk == "H4b_seed14000_Zcc_O24_vs_abelian_and_shuf":
                passed = bool(hv["holm_reject_05"] and _is_positive_wilcoxon(hv["subtest_vs_abelian"]) and _is_positive_wilcoxon(hv["subtest_vs_step_shuffled"]) and float(bank_zcc_o24["mean_commutator_frob"]) > 1e-6)
            else:
                passed = bool(hv["holm_reject_05"] and _is_positive_wilcoxon(hv))

            all_hypotheses[hk] = {
                "family": fam_name,
                "mean_diff": float(hv["mean_diff"]),
                "p_exact_two_sided": float(hv["p_exact_two_sided"]),
                "p_directional": float(hv.get("p_directional", hv["p_exact_two_sided"])),
                "p_holm": float(hv["p_holm"]),
                "wins_ties_losses": f"{hv['wins']}/{hv['ties']}/{hv['losses']}",
                "confirmed": passed,
            }

    n_confirmed = sum(1 for v in all_hypotheses.values() if v["confirmed"])

    payload = {
        "experiment_id": "EXP-NEXT-14",
        "candidate_id": "CONV-020",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": float(time.perf_counter() - t0),
        "provenance": {
            "preregistration_exec_sha256": live_prereg_sha,
            "bench_script_sha256": live_bench_sha,
            "collector_manifest_sha256": sha256_file(man_path),
            "cc_atlas_sha256": sha256_file(CC_ATLAS_PATH),
            "git_commit_wayfaring": git_rev_parse(WAYFARING_ROOT, "HEAD"),
            "git_dirty_wayfaring": git_is_dirty(WAYFARING_ROOT),
            "git_commit_platonic_manifolds": git_rev_parse(PLATONIC_ROOT, "HEAD"),
            "git_dirty_platonic_manifolds": git_is_dirty(PLATONIC_ROOT),
            "git_commit_foundation": git_rev_parse(FOUNDATION_ROOT, "HEAD"),
            "git_dirty_foundation": git_is_dirty(FOUNDATION_ROOT),
        },
        "summary_12_hypotheses": {
            "n_confirmed": int(n_confirmed),
            "n_total": int(len(all_hypotheses)),
            "table": all_hypotheses,
        },
        "family1_unified_space_gauge": fam1_res,
        "family2_filler_operator_discovery": fam2_res,
        "track_b_diagnostics": {
            "fiber_dim": int(FIBER_DIM),
            "collector_teacher_accuracy": collector_manifest["donors"]["qwen3_4b"].get("stats_by_split"),
            "qwen3_4b_test_mc6_acc": float(np.mean(q4_mc6_fold_accs)),
            "qwen3_4b_test_raw_em_acc": float(np.mean(q4_raw_fold_accs)),
            "qwen3_4b_test_outcomes": dict(q4_outcomes),
            "candidate_structure_only_baseline_test": cand_struct_diag,
            "unsupervised_K3_sector_purity": sec_purity,
            "sector_to_domain_train_map": {str(k): v for k, v in sec_to_dom_train.items()},
            "zero_shot_M4_move_consistency": move_consistency,
            "unsupervised_Z_CC_sector_diagnostics": {str(k): v for k, v in cc_fiber_diag.items()},
            "unsupervised_Z_CC_K1_pooled_diagnostics": {str(k): v for k, v in cc_fiber_k1_diag.items()},
            "locked_shrink_lambda_K3": float(locked_lam),
            "val_grid_shrink_lambda_K3": val_grid_k3,
            "locked_shrink_lambda_K1_M12": float(locked_lam_k1),
            "val_grid_shrink_lambda_K1_M12": val_grid_k1,
        },
        "family3_zero_extra_draw_alg_fisher": {
            "holm3": fam3,
            "total_llm_calls_all_arms": 135,
            "extra_probe_draws": 0,
            "extra_val_grid_traces": 0,
            "warm_start_n": len(warm_idx),
            "fixed_power": float(FAM3_ALG_POWER),
            "fixed_baseline_floor": float(FAM3_ALG_FLOOR),
            "fixed_prior_strength": float(FAM3_PRIOR_STRENGTH),
            "fixed_shrink_lambda": float(FAM3_SHRINK_LAMBDA),
            "sector_alg_scores_raw_warm": prec_est["sector_alg_scores_raw"].tolist(),
            "sector_alg_scores_shrunk_warm": prec_est["sector_alg_scores_shrunk"].tolist(),
            "sector_taus_locked": prec_est["sector_taus"].tolist(),
            "s_best_unsupervised": int(s_best),
            "s_best_is_unique": bool(s_best_is_unique),
            "s_best_domain": sec_to_dom_train[s_best],
            "h3a_oof_fold_d2": fold_eq_d2,
            "h3a_oof_fold_d13": fold_eq_d13,
            "alg_fisher_135": {
                "acc": ev_alg["acc"],
                "s_best_acc": ev_alg["s_best_acc"],
                "per_domain": {"d1": ev_alg["d1_acc"], "d2": ev_alg["d2_acc"], "d3": ev_alg["d3_acc"]},
                "selected_domains": _dom_counts(sel_alg["selected_indices"]),
                "fisher_logdet": f_ld_alg,
                "homo_logdet": h_ld_alg,
            },
            "unw_prefix_matched_135": {
                "acc": ev_up["acc"],
                "s_best_acc": ev_up["s_best_acc"],
                "per_domain": {"d1": ev_up["d1_acc"], "d2": ev_up["d2_acc"], "d3": ev_up["d3_acc"]},
                "selected_domains": _dom_counts(sel_unw_pref["selected_indices"]),
                "fisher_logdet": f_ld_up,
                "homo_logdet": h_ld_up,
            },
            "unw_noprefix_h6b_trap_135": {
                "acc": ev_unp["acc"],
                "s_best_acc": ev_unp["s_best_acc"],
                "per_domain": {"d1": ev_unp["d1_acc"], "d2": ev_unp["d2_acc"], "d3": ev_unp["d3_acc"]},
                "selected_domains": _dom_counts(sel_unw_nopref["selected_indices"]),
                "fisher_logdet": f_ld_unp,
                "homo_logdet": h_ld_unp,
            },
            "rand20_135": {
                "mean_acc": float(np.mean(rand_mean_all)),
                "mean_s_best_acc": float(np.mean(rand_mean_best)),
                "mean_fisher_logdet": float(np.mean(rand_f_lds)),
            },
            "diag_overall_alg_vs_prefix_unw": w_all_vs_up,
            "diag_overall_alg_vs_rand20": w_all_vs_rnd,
        },
        "family4_equivariance_and_replication": {
            "holm3": fam4,
            "oof_n_consistent": int(oof_n_consistent),
            "oof_n_inconsistent": int(oof_n_inconsistent),
            "oof_n_singleton": int(oof_n_singleton),
            "diag_global_n_consistent": int(eq_filt["n_consistent"]),
            "diag_global_n_inconsistent": int(eq_filt["n_inconsistent"]),
            "diag_global_n_singleton": int(eq_filt["n_singleton"]),
            "models": {
                "Z_CC_O24_sector": ev_zcc_o24,
                "Z_CC_O24_fair_K1_M12": ev_zcc_k1,
                "Z_CC_abelian_SO2x12": ev_zcc_ab,
                "Z_CC_step_shuffled": ev_zcc_shuf,
                "Z_CC_O24_eq_consistent_diag": ev_eq_cons,
                "Z_CC_O24_eq_inconsistent_diag": ev_eq_incs,
            },
            "commutators": {
                "Z_CC_O24_sector": float(bank_zcc_o24["mean_commutator_frob"]),
                "Z_CC_abelian_SO2x12": float(bank_zcc_ab["max_commutator_frob"]),
            },
        },
        "verification_audits": verification_audits,
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== EXP-NEXT-14 COMPLETE ({n_confirmed}/{len(all_hypotheses)} hypotheses confirmed) in {time.perf_counter()-t0:.1f}s ===", flush=True)
    for hk, hv in all_hypotheses.items():
        status = "CONFIRMED" if hv["confirmed"] else "NULL/REFUTED"
        print(
            f"  [{status:12s}] {hk:48s} | diff={hv['mean_diff']:+.4f} | w/t/l={hv['wins_ties_losses']:7s} | "
            f"p_raw={hv['p_exact_two_sided']:.2e} | p_holm={hv['p_holm']:.2e}",
            flush=True,
        )
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
