"""End-to-End Deterministic Runner, Witness Suite, & Archive Verifier for Experiment NA-3.

Usage:
  python3 -B -O -m experiments.nonabelian_compactification_and_crossgroup_streaming.nonabelian_compactification_and_crossgroup_streaming.run \
      --split dev --out /tmp/na3_dev --workers 8
  python3 -B -O -m experiments.nonabelian_compactification_and_crossgroup_streaming.nonabelian_compactification_and_crossgroup_streaming.run \
      --split sealed --out results/nonabelian_compactification_and_crossgroup_streaming/nonabelian_compactification_and_crossgroup_streaming --workers 8
  python3 -B -O -m experiments.nonabelian_compactification_and_crossgroup_streaming.nonabelian_compactification_and_crossgroup_streaming.run \
      --verify results/nonabelian_compactification_and_crossgroup_streaming/nonabelian_compactification_and_crossgroup_streaming
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

from .physics import (
    AutonomousThermostatLattice,
    NA3Config,
    clr_cost_exact,
    clr_drift,
    clr_equilibrium,
    compactify_lifted_state,
    cross_factor_geometry_diagnostics,
    edge_alignments,
    free_gauge_capital,
    predict_words,
    predict_words_lookup,
    predict_words_lookup_commuting,
    solve_direct_lookup,
    solve_kk_lattice,
    thermostat_update_scalar,
)
from .score import evaluate_suite
from .worlds import (
    CompositeWorld,
    CrossGroupStreamingWorld,
    PartialFactorWorld,
    ReplacementWorld,
    build_suite_worlds,
    compute_group_invariants,
    get_group_catalog,
    get_suite_seed_schedule,
    make_g2_composite_world,
    make_partial_factor_world,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


PRE_RUN_SOURCE_FILES: Tuple[str, ...] = (
    "nonabelian_compactification_and_crossgroup_streaming/PROTOCOL.md",
    "nonabelian_compactification_and_crossgroup_streaming/REPLAY.md",
    "nonabelian_compactification_and_crossgroup_streaming/__init__.py",
    "nonabelian_compactification_and_crossgroup_streaming/physics.py",
    "nonabelian_compactification_and_crossgroup_streaming/run.py",
    "nonabelian_compactification_and_crossgroup_streaming/score.py",
    "nonabelian_compactification_and_crossgroup_streaming/test_nonabelian_compactification_and_crossgroup_streaming.py",
    "nonabelian_compactification_and_crossgroup_streaming/worlds.py",
    "nonabelian_compactification_and_crossgroup_streaming_proof/NonAbelianCompactificationAndCrossGroup.lean",
    "nonabelian_compactification_and_crossgroup_streaming_proof/README.md",
    "nonabelian_compactification_and_crossgroup_streaming_proof/check.py",
    "nonabelian_compactification_and_crossgroup_streaming_proof/receipt.json",
)


def compute_source_bundle_sha256() -> str:
    """Deterministic SHA-256 over the canonical 12-file pre-run experiment source manifest."""
    exp_root = Path(__file__).resolve().parent.parent
    h = hashlib.sha256()
    for rel in PRE_RUN_SOURCE_FILES:
        d = _sha256_file(exp_root / rel)
        h.update(f"{d}  {rel}\n".encode("utf-8"))
    return h.hexdigest()


def _git_info() -> Tuple[str, bool]:
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL
            ).decode().strip()
        )
        return head, dirty
    except Exception:
        return "unknown", True


def _peak_rss_mb() -> float:
    """Peak resident set size across parent and child workers in MiB."""
    r_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    r_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    peak_raw = max(r_self, r_child)
    # macOS reports ru_maxrss in bytes; Linux reports KiB
    if sys.platform == "darwin":
        return float(peak_raw) / (1024.0 * 1024.0)
    return float(peak_raw) / 1024.0


def _accuracy(preds: np.ndarray, queries: List[Tuple[int, Tuple[int, ...], int]]) -> float:
    if not queries:
        return 0.0
    truth = np.array([q[2] for q in queries], dtype=np.int64)
    return float(np.mean(preds == truth))


def _random_orth(rng: np.random.Generator, r: int, det_sign: int) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((r, r)))
    if np.linalg.det(Q) * float(det_sign) < 0.0:
        Q[:, 0] = -Q[:, 0]
    assert abs(float(np.linalg.det(Q)) - float(det_sign)) < 1e-12
    return Q


# ---------------------------------------------------------------------------
# Gate 1: Numerical Witnesses for All 6 Formal Lean 4 Theorems
# ---------------------------------------------------------------------------

def verify_theorem_witnesses() -> Dict[str, object]:
    """Numerical witnesses matching all 6 formal theorems in NonAbelianCompactificationAndCrossGroup.lean."""
    rng = np.random.default_rng(20260422)
    checks: Dict[str, Dict[str, object]] = {}
    cfg = NA3Config()

    # T1: Extra-dimensional outlier absorption & clean projection annihilation
    r, k = 6, 12
    R_r = _random_orth(rng, r, 1)
    R_k = _random_orth(rng, k, -1)
    R_blk = np.zeros((r + k, r + k), dtype=np.float64)
    R_blk[:r, :r] = R_r
    R_blk[r:, r:] = R_k
    v_x = rng.standard_normal(r); v_x /= np.linalg.norm(v_x)
    v_y = -R_r @ v_x  # exact anti-aligned outlier (c_bad = -1 < 1)
    u = rng.standard_normal(k); u /= np.linalg.norm(u)
    alpha = np.pi / 3.0
    w_x = np.concatenate([np.cos(alpha) * v_x, np.sin(alpha) * u])
    w_y = np.concatenate([np.cos(alpha) * v_y, np.sin(alpha) * (R_k @ u)])
    c_bad = float(np.dot(v_y, R_r @ v_x))
    c_lift = float(np.dot(w_y, R_blk @ w_x))
    c_formula = float(np.cos(alpha) ** 2 * c_bad + np.sin(alpha) ** 2)
    w_x_pure_tail = np.concatenate([np.zeros(r), u])
    w_y_pure_tail = np.concatenate([np.zeros(r), R_k @ u])
    c_pure_tail = float(np.dot(w_y_pure_tail, R_blk @ w_x_pure_tail))
    P_clean = np.hstack([np.eye(r), np.zeros((r, k))])
    proj_err = float(np.linalg.norm(P_clean @ w_x - np.cos(alpha) * v_x))
    tail_annih_err = float(np.linalg.norm(P_clean @ w_x_pure_tail))
    blk_orth_err = float(np.linalg.norm(R_blk.T @ R_blk - np.eye(r + k)))
    checks["T1_extra_dim_outlier_absorption"] = {
        "c_bad": c_bad,
        "c_lift": c_lift,
        "formula_err": abs(c_lift - c_formula),
        "c_pure_tail": c_pure_tail,
        "proj_err": proj_err,
        "tail_annih_err": tail_annih_err,
        "blk_orth_err": blk_orth_err,
        "pass": bool(
            abs(float(np.dot(w_x, w_x)) - 1.0) < 1e-14
            and abs(float(np.dot(w_y, w_y)) - 1.0) < 1e-14
            and abs(c_lift - c_formula) < 1e-14
            and c_lift > c_bad
            and abs(c_pure_tail - 1.0) < 1e-14
            and proj_err < 1e-14
            and tail_annih_err < 1e-14
            and blk_orth_err < 1e-13
        ),
    }

    # T2: Spectral compactification clean-subspace stability & O(r+k) gauge invariance
    N_t2 = 36
    A_c = rng.standard_normal((N_t2, r))
    Q_c, _ = np.linalg.qr(A_c)
    V_clean = Q_c * np.sqrt(N_t2 / float(r))  # exact covariance eigenvalues = N_t2 / r = 6.0
    # Construct tail orthogonal to V_clean columns (zero cross-covariance) with total tail energy 2.5 < 6.0
    V_tail_raw = rng.standard_normal((N_t2, k))
    V_tail_raw -= Q_c @ (Q_c.T @ V_tail_raw)
    V_tail = V_tail_raw * np.sqrt(2.5 / float(np.sum(V_tail_raw ** 2)))
    V_full = np.hstack([V_clean, V_tail])
    cov = V_full.T @ V_full
    evals, evecs = np.linalg.eigh(cov)
    top_r_evecs = evecs[:, -r:]
    tail_leak = float(np.max(np.abs(top_r_evecs[r:, :])))
    # Also test independent re-execution of compactify_lifted_state under det = +1 and det = -1 rotations
    V_unit = V_full / np.linalg.norm(V_full, axis=1, keepdims=True)
    R_test = np.stack([_random_orth(rng, r + k, 1 if g % 2 == 0 else -1) for g in range(4)], axis=0)
    vp0, _rp0, Q0, tf0 = compactify_lifted_state(V_unit, R_test, r, abelian=False)
    P0 = Q0 @ Q0.T
    g0 = vp0 @ vp0.T
    max_recomp_err = 0.0
    for sgn in (1, -1):
        Q = _random_orth(rng, r + k, sgn)
        V_rot = V_unit @ Q.T
        R_rot = np.einsum("ij,gjk,lk->gil", Q, R_test, Q)
        vp1, _rp1, Q1, tf1 = compactify_lifted_state(V_rot, R_rot, r, abelian=False)
        max_recomp_err = max(
            max_recomp_err,
            float(np.linalg.norm(Q1 @ Q1.T - Q @ P0 @ Q.T)),
            float(np.max(np.abs(vp1 @ vp1.T - g0))),
            abs(tf1 - tf0),
        )
    checks["T2_spectral_compactification_stability"] = {
        "lam_min_clean": float(evals[-r]),
        "lam_max_tail": float(evals[-r - 1]),
        "top_r_tail_leak": tail_leak,
        "max_recomp_gauge_err": max_recomp_err,
        "pass": bool(evals[-r] > evals[-r - 1] and tail_leak < 1e-13 and max_recomp_err < 1e-12),
    }

    # T3: Exact non-isomorphism & structural invariants of order-24 triple (S_4, A_4 x Z_2, D_12)
    cat = get_group_catalog()
    inv_s4 = compute_group_invariants(cat["S_4"])
    inv_a4z2 = compute_group_invariants(cat["A_4xZ_2"])
    inv_d12 = compute_group_invariants(cat["D_12"])
    t3_ok = (
        inv_s4 == {"order": 24, "M": 3, "closure_card": 24, "center_card": 1,
                   "involution_count": 9, "order4_count": 6, "order12_count": 0}
        and inv_a4z2 == {"order": 24, "M": 3, "closure_card": 24, "center_card": 2,
                         "involution_count": 7, "order4_count": 0, "order12_count": 0}
        and inv_d12 == {"order": 24, "M": 3, "closure_card": 24, "center_card": 2,
                        "involution_count": 13, "order4_count": 2, "order12_count": 4}
    )
    checks["T3_nonisomorphic_order24_triple"] = {
        "S_4": inv_s4,
        "A_4xZ_2": inv_a4z2,
        "D_12": inv_d12,
        "pass": bool(t3_ok),
    }

    # T4: Structure-preserving partial poisoning alignment floor & global thermostat quiescence
    # Uses exact c1 = 1.0 matching Lean Theorem 4's 50/50 ceiling premise (`c1 = 1, 0 <= c2`)
    c1, c2 = 1.0, 0.05
    c_mean = 0.5 * (c1 + c2)
    _, phi_mean = thermostat_update_scalar(0.0, c_mean, cfg.c_melt, cfg.tau_heat, cfg.tau_cool)
    _, phi_full = thermostat_update_scalar(0.0, c2, cfg.c_melt, cfg.tau_heat, cfg.tau_cool)
    _, phi_quiescent = thermostat_update_scalar(0.0, 0.5 * (1.0 + 0.45), cfg.c_melt, cfg.tau_heat, cfg.tau_cool)
    ceiling_50 = 1.0 - 1.0 / (2.0 * cfg.c_melt)
    checks["T4_partial_poisoning_alignment_floor"] = {
        "c_mean_50_50": c_mean,
        "phi_partial": phi_mean,
        "phi_full_turnover": phi_full,
        "ceiling_50": ceiling_50,
        "phi_quiescent": phi_quiescent,
        "pass": bool(
            c2 < c_mean < c1
            and phi_mean < phi_full
            and phi_mean <= ceiling_50 + 1e-15
            and phi_quiescent == 0.0
        ),
    }

    # T5: Living CliffordCLR selective factor quarantine dominance (including oracle matched-mean-K)
    r_clr = cfg.r_clr
    c_star, c_bad_clr = 0.98, 0.10
    K_star = clr_equilibrium(c_star, r_clr)
    K_melt = 0.05
    K_f = cfg.K_init
    K_mean = 0.5 * (K_star + K_melt)
    f_c_star = c_star * K_star - float(clr_cost_exact(K_star, r_clr))
    f_c_kf = c_star * K_f - float(clr_cost_exact(K_f, r_clr))
    f_c_km = c_star * K_mean - float(clr_cost_exact(K_mean, r_clr))
    f_b_melt = c_bad_clr * K_melt - float(clr_cost_exact(K_melt, r_clr))
    f_b_kf = c_bad_clr * K_f - float(clr_cost_exact(K_f, r_clr))
    f_b_km = c_bad_clr * K_mean - float(clr_cost_exact(K_mean, r_clr))
    margin_kf = 50.0 * ((f_c_star + f_b_melt) - (f_c_kf + f_b_kf))
    margin_kmean = 50.0 * ((f_c_star + f_b_melt) - (f_c_km + f_b_km))
    checks["T5_factor_quarantine_clr_dominance"] = {
        "K_star": float(K_star),
        "K_mean": float(K_mean),
        "margin_over_uniform_Kf": float(margin_kf),
        "margin_over_matched_Kmean": float(margin_kmean),
        "pass": bool(
            abs(float(clr_drift(K_star, c_star, cfg.eta_K, r_clr))) < 1e-12
            and K_melt < K_mean < K_star
            and f_c_km < f_c_star
            and f_b_km < f_b_melt
            and margin_kf > 1.0
            and margin_kmean > 1.0
        ),
    }

    # T6: Partial-factor & cross-group majority capital inversion + coherent surplus
    n1 = 60
    c_f1 = np.full(n1, c_star)
    K_f1 = np.full(n1, K_star)
    # Independently constructed 50/50 split on Factor 2 (with n1 Factor 1 intact)
    c_old_50 = np.concatenate([c_f1, np.full(25, c_star), np.full(25, c_bad_clr)])
    K_old_50 = np.concatenate([K_f1, np.full(25, K_star), np.full(25, K_melt)])
    c_new_50 = np.concatenate([c_f1, np.full(25, c_bad_clr), np.full(25, c_star)])
    K_new_50 = np.concatenate([K_f1, np.full(25, K_melt), np.full(25, K_star)])
    F_old_50 = float(np.sum(K_old_50 * c_old_50 - clr_cost_exact(K_old_50, r_clr)))
    F_new_50 = float(np.sum(K_new_50 * c_new_50 - clr_cost_exact(K_new_50, r_clr)))
    # 75/25 coherent majority vs size-matched incoherent poisoning evaluated from explicit per-edge profiles
    c_coh_75 = np.concatenate([c_f1, np.full(75, c_star), np.full(25, c_bad_clr)])
    K_coh_75 = np.concatenate([K_f1, np.full(75, K_star), np.full(25, K_melt)])
    c_old_75 = np.concatenate([c_f1, np.full(25, c_star), np.full(75, c_bad_clr)])
    K_old_75 = np.concatenate([K_f1, np.full(25, K_star), np.full(75, K_melt)])
    c_inc_75 = np.concatenate([c_f1, np.full(100, c_bad_clr)])
    K_inc_75 = np.concatenate([K_f1, np.full(100, K_melt)])
    F_coh_75 = float(np.sum(K_coh_75 * c_coh_75 - clr_cost_exact(K_coh_75, r_clr)))
    F_old_75 = float(np.sum(K_old_75 * c_old_75 - clr_cost_exact(K_old_75, r_clr)))
    F_inc_75 = float(np.sum(K_inc_75 * c_inc_75 - clr_cost_exact(K_inc_75, r_clr)))
    expected_surplus = 75.0 * (f_c_star - f_b_melt)
    checks["T6_partial_and_crossgroup_majority_inversion"] = {
        "tie_50_diff": abs(F_new_50 - F_old_50),
        "majority_75_gap": F_coh_75 - F_old_75,
        "coherent_vs_incoherent_surplus": F_coh_75 - F_inc_75,
        "surplus_formula_err": abs((F_coh_75 - F_inc_75) - expected_surplus),
        "pass": bool(
            abs(F_new_50 - F_old_50) < 1e-12
            and (F_coh_75 - F_old_75) > 10.0
            and abs((F_coh_75 - F_inc_75) - expected_surplus) < 1e-11
            and expected_surplus > 10.0
        ),
    }

    n_passed = sum(1 for v in checks.values() if v["pass"])
    return {"checks": checks, "n_passed": int(n_passed), "n_total": len(checks)}


def verify_gauge_and_production_equivariance(cfg: NA3Config) -> Dict[str, object]:
    """Explicit det = +1 / det = -1 gauge invariance + full production permutation equivariance."""
    cat = get_group_catalog()
    rng = np.random.default_rng(20260423)

    w_comp = make_g2_composite_world(
        world_id="EQUIV_COMP", gate="equiv", split="dev", seed=9_199_001, group=cat["S_3xD_5"], r_embed=5
    )
    r_lift = 9
    V0 = rng.standard_normal((w_comp.N, r_lift))
    V0 /= np.linalg.norm(V0, axis=1, keepdims=True)
    R0 = np.stack([_random_orth(rng, r_lift, 1 if g % 2 == 0 else -1) for g in range(w_comp.M)], axis=0)
    K0 = rng.uniform(0.2, 2.0, size=len(w_comp.src))
    F0 = free_gauge_capital(V0, R0, K0, w_comp.src, w_comp.gen, w_comp.dst, cfg.r_clr, 5.0, 10.0, cfg.beta_sep)
    c_bar0 = float(np.mean(edge_alignments(V0, R0, w_comp.src, w_comp.gen, w_comp.dst)))
    th0, _ = thermostat_update_scalar(0.25, c_bar0, cfg.c_melt, cfg.tau_heat, cfg.tau_cool)

    errs = {}
    for label, sgn in (("pos", 1), ("neg", -1)):
        Q = _random_orth(rng, r_lift, sgn)
        Vq = V0 @ Q.T
        Rq = np.einsum("ij,gjk,lk->gil", Q, R0, Q)
        Fq = free_gauge_capital(Vq, Rq, K0, w_comp.src, w_comp.gen, w_comp.dst, cfg.r_clr, 5.0, 10.0, cfg.beta_sep)
        c_bar_q = float(np.mean(edge_alignments(Vq, Rq, w_comp.src, w_comp.gen, w_comp.dst)))
        th_q, _ = thermostat_update_scalar(0.25, c_bar_q, cfg.c_melt, cfg.tau_heat, cfg.tau_cool)
        errs[f"kk_gauge_{label}_err"] = float(abs(Fq - F0))
        errs[f"thermo_gauge_{label}_err"] = float(abs(th_q - th0))

    fast_cfg = NA3Config(n_restarts=4, steps=120, kk_lift_steps=50, kk_post_anneal_steps=15, kk_post_clr_delay=20)
    state_p = rng.permutation(w_comp.N)
    gen_p = rng.permutation(w_comp.M)
    res_a = solve_kk_lattice(
        w_comp.N, w_comp.M, w_comp.r_embed, w_comp.src, w_comp.gen, w_comp.dst, 9_199_001, fast_cfg,
        mode="living_kk_lift",
    )
    res_b = solve_kk_lattice(
        w_comp.N, w_comp.M, w_comp.r_embed, state_p[w_comp.src], gen_p[w_comp.gen], state_p[w_comp.dst],
        9_199_001, fast_cfg, mode="living_kk_lift", init_state_perm=state_p, init_gen_perm=gen_p,
    )
    gram_a = res_a["V"] @ res_a["V"].T
    gram_b = res_b["V"][state_p] @ res_b["V"][state_p].T
    kk_perm_err = max(float(abs(res_a["F_obs"] - res_b["F_obs"])), float(np.max(np.abs(gram_a - gram_b))))

    w_pf = make_partial_factor_world(
        world_id="EQUIV_PF", split="dev", seed=9_199_002, f1=cat["S_3"], f2=cat["S_3"], r_embed=6
    )
    sp_s = rng.permutation(w_pf.N)
    gp_s = rng.permutation(w_pf.M)
    st_cfg = NA3Config(n_restarts=4, stream_tick_steps=90)
    la = AutonomousThermostatLattice(w_pf.N, w_pf.M, w_pf.r_embed, 9_199_002, st_cfg, mode="living_thermo")
    lb = AutonomousThermostatLattice(
        w_pf.N, w_pf.M, w_pf.r_embed, 9_199_002, st_cfg, mode="living_thermo",
        init_state_perm=sp_s, init_gen_perm=gp_s,
    )
    out_a = out_b = None
    for _tname, edges, _fl in (w_pf.tick_A, w_pf.tick_B1_poison):
        edges_p = [(int(sp_s[x]), int(gp_s[g]), int(sp_s[y])) for x, g, y in edges]
        out_a = la.step_window(edges)
        out_b = lb.step_window(edges_p)
    assert out_a is not None and out_b is not None
    gram_sa = out_a["V"] @ out_a["V"].T
    gram_sb = out_b["V"][sp_s] @ out_b["V"][sp_s].T
    stream_perm_err = max(
        float(abs(out_a["F_obs"] - out_b["F_obs"])),
        float(abs(out_a["theta_peak"] - out_b["theta_peak"])),
        float(np.max(np.abs(gram_sa - gram_sb))),
    )

    return {
        **errs,
        "kk_production_perm_err": float(kk_perm_err),
        "stream_production_perm_err": float(stream_perm_err),
    }


# ---------------------------------------------------------------------------
# Per-World Evaluation Workers (Gates 1–5)
# ---------------------------------------------------------------------------

def _eval_g1_dim_sweep(args: Tuple[ReplacementWorld, NA3Config]) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    w, cfg = args
    k_half = w.r_lift_target - w.r_embed
    sweep_specs = [
        ("kk_k0", "native_r_matched_sched", 0),
        ("kk_k4", "living_kk_lift", 4),
        ("stay_k4", "stay_lifted", 4),
        ("kk_k_halfN", "living_kk_lift", k_half),
        ("stay_k_halfN", "stay_lifted", k_half),
    ]
    methods: Dict[str, object] = {}
    arrays: Dict[str, np.ndarray] = {}
    for label, mode, extra_k in sweep_specs:
        res = solve_kk_lattice(
            w.N, w.M, w.r_embed, w.src, w.gen, w.dst, w.seed, cfg,
            mode=mode, extra_dim_override=extra_k,
        )
        qa = _accuracy(predict_words(res["V"], res["R"], w.held_atomic_queries), w.held_atomic_queries)
        q4 = _accuracy(predict_words(res["V"], res["R"], w.unseen_4hop_queries), w.unseen_4hop_queries)
        K = res["K"]
        kc = float(np.mean(K[~w.is_corrupt]))
        kb = float(np.mean(K[w.is_corrupt]))
        methods[label] = {
            "F_obs": float(res["F_obs"]),
            "r_init": int(res["r_init"]),
            "r_final": int(res["r_final"]),
            "phase1_max_so_det_err": float(res["phase1_max_so_det_err"]),
            "mean_tail_energy_frac": float(res["mean_tail_energy_frac"]),
            "held_atomic_acc": qa,
            "unseen_4hop_acc": q4,
            "K_clean_mean": kc,
            "K_bad_mean": kb,
            "K_clean_to_bad_ratio": kc / max(kb, 1e-12),
        }
    arrays[f"{w.world_id}_dim_sweep_4hop"] = np.array([
        methods["kk_k0"]["unseen_4hop_acc"],
        methods["kk_k4"]["unseen_4hop_acc"],
        methods["stay_k4"]["unseen_4hop_acc"],
        methods["kk_k_halfN"]["unseen_4hop_acc"],
        methods["stay_k_halfN"]["unseen_4hop_acc"],
    ], dtype=np.float64)
    row = {
        "world_id": w.world_id, "gate": w.gate, "split": w.split, "seed": w.seed,
        "group_name": w.group_name, "N": w.N, "M": w.M, "r_embed": w.r_embed,
        "metadata": w.metadata, "methods": methods,
    }
    return row, arrays


def _eval_g2_expansion(args: Tuple[CompositeWorld, NA3Config]) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    w, cfg = args
    modes = [
        "living_kk_lift",
        "stay_lifted",
        "native_r_matched_sched",
        "native_so_matched_sched",
        "abelian_kk_lift",
    ]
    methods: Dict[str, object] = {}
    arrays: Dict[str, np.ndarray] = {}
    for m in modes:
        res = solve_kk_lattice(
            w.N, w.M, w.r_embed, w.src, w.gen, w.dst, w.seed, cfg,
            mode=m, extra_dim_override=cfg.kk_extra_dim,
        )
        V_all, R_all = res["V_all"], res["R_all"]
        B = int(V_all.shape[0])
        rep_cross = [
            _accuracy(predict_words(V_all[q], R_all[q], w.g2_cross_factor_queries), w.g2_cross_factor_queries)
            for q in range(B)
        ]
        n_perf = int(sum(x >= 1.0 - 1e-12 for x in rep_cross))
        qa = _accuracy(predict_words(res["V"], res["R"], w.held_atomic_queries), w.held_atomic_queries)
        qx = _accuracy(predict_words(res["V"], res["R"], w.g2_cross_factor_queries), w.g2_cross_factor_queries)
        xc_mean, xc_max = cross_factor_geometry_diagnostics(res["R"], w.cross_gen_pairs)
        methods[m] = {
            "F_obs": float(res["F_obs"]),
            "held_atomic_acc": qa,
            "g2_cross_factor_acc": qx,
            "cross_factor_commutator_norm": float(xc_mean),
            "cross_factor_max_commutator": float(xc_max),
            "n_replicas": B,
            "n_perfect_replicas": n_perf,
            "replica_perfect_frac": float(n_perf) / float(B),
            "replica_mean_cross_acc": float(np.mean(rep_cross)),
            "r_init": int(res["r_init"]),
            "r_final": int(res["r_final"]),
            "phase1_so": bool(res["phase1_so"]),
            "phase1_max_so_det_err": float(res["phase1_max_so_det_err"]),
            "mean_tail_energy_frac": float(res["mean_tail_energy_frac"]),
        }
        if m in ("living_kk_lift", "stay_lifted", "native_r_matched_sched", "native_so_matched_sched"):
            arrays[f"{w.world_id}_{m}_rep_cross"] = np.array(rep_cross, dtype=np.float64)

    tbl = solve_direct_lookup(w.N, w.M, w.src, w.gen, w.dst)
    methods["direct_lookup"] = {
        "held_atomic_acc": _accuracy(predict_words_lookup(tbl, w.held_atomic_queries), w.held_atomic_queries),
        "g2_cross_factor_acc": _accuracy(predict_words_lookup(tbl, w.g2_cross_factor_queries), w.g2_cross_factor_queries),
    }
    methods["commuting_lookup"] = {
        "g2_cross_factor_acc": _accuracy(
            predict_words_lookup_commuting(tbl, w.g2_cross_factor_queries), w.g2_cross_factor_queries
        ),
    }
    row = {
        "world_id": w.world_id, "gate": w.gate, "split": w.split, "seed": w.seed,
        "group_name": w.group_name, "N": w.N, "M": w.M, "r_embed": w.r_embed,
        "metadata": w.metadata, "methods": methods,
    }
    return row, arrays


def _eval_g3_compactification(args: Tuple[ReplacementWorld, NA3Config]) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    w, cfg = args
    extra_k = w.r_lift_target - w.r_embed
    modes = ["living_kk_lift", "stay_lifted", "native_r_matched_sched", "frozen_kk_lift", "abelian_kk_lift"]
    methods: Dict[str, object] = {}
    arrays: Dict[str, np.ndarray] = {}
    for m in modes:
        res = solve_kk_lattice(
            w.N, w.M, w.r_embed, w.src, w.gen, w.dst, w.seed, cfg,
            mode=m, extra_dim_override=extra_k,
        )
        qa = _accuracy(predict_words(res["V"], res["R"], w.held_atomic_queries), w.held_atomic_queries)
        q4 = _accuracy(predict_words(res["V"], res["R"], w.unseen_4hop_queries), w.unseen_4hop_queries)
        K = res["K"]
        kc = float(np.mean(K[~w.is_corrupt]))
        kb = float(np.mean(K[w.is_corrupt]))
        methods[m] = {
            "F_obs": float(res["F_obs"]),
            "r_init": int(res["r_init"]),
            "r_final": int(res["r_final"]),
            "phase1_so": bool(res["phase1_so"]),
            "phase1_max_so_det_err": float(res["phase1_max_so_det_err"]),
            "mean_tail_energy_frac": float(res["mean_tail_energy_frac"]),
            "held_atomic_acc": qa,
            "unseen_4hop_acc": q4,
            "K_clean_mean": kc,
            "K_bad_mean": kb,
            "K_clean_to_bad_ratio": kc / max(kb, 1e-12),
            "bad_melt_frac": float(np.mean(K[w.is_corrupt] < 0.25)),
        }
        if m in ("living_kk_lift", "stay_lifted"):
            arrays[f"{w.world_id}_{m}_K"] = K.astype(np.float64)
    arrays[f"{w.world_id}_is_corrupt"] = w.is_corrupt.astype(np.int8)

    tbl = solve_direct_lookup(w.N, w.M, w.src, w.gen, w.dst)
    methods["direct_lookup"] = {
        "held_atomic_acc": _accuracy(predict_words_lookup(tbl, w.held_atomic_queries), w.held_atomic_queries),
        "unseen_4hop_acc": _accuracy(predict_words_lookup(tbl, w.unseen_4hop_queries), w.unseen_4hop_queries),
    }
    row = {
        "world_id": w.world_id, "gate": w.gate, "split": w.split, "seed": w.seed,
        "group_name": w.group_name, "N": w.N, "M": w.M, "r_embed": w.r_embed,
        "metadata": w.metadata, "methods": methods,
    }
    return row, arrays


def _eval_g4_partial_factor(args: Tuple[PartialFactorWorld, NA3Config]) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    w, cfg = args
    methods: Dict[str, object] = {}
    arrays: Dict[str, np.ndarray] = {}
    living_b1_k_mean = cfg.K_init
    living_end_a_clone: AutonomousThermostatLattice | None = None
    living_out_a: Dict[str, object] | None = None

    for m in ("living_thermo", "frozen_thermo", "frozen_matched_k", "abelian_thermo", "cold_living"):
        if m == "frozen_matched_k":
            # Exact causal end-of-Phase-A fork: identical pre-B1 crystal `(V, R, vel, theta)`,
            # freezing couplings uniformly at `living_thermo`'s exact B1 mean K ONLY during B1/B2!
            assert living_end_a_clone is not None and living_out_a is not None
            out_a = living_out_a
            lat_b1 = living_end_a_clone.clone()
            lat_b1.living_K = False
            lat_b1.k_override = living_b1_k_mean
            lat_b2 = living_end_a_clone.clone()
            lat_b2.living_K = False
            lat_b2.k_override = living_b1_k_mean
        else:
            lat_a = AutonomousThermostatLattice(w.N, w.M, w.r_embed, w.seed, cfg, mode=m)
            out_a = lat_a.step_window(w.tick_A[1])
            if m == "living_thermo":
                living_end_a_clone = lat_a.clone()
                living_out_a = out_a
            lat_b1 = lat_a.clone()
            lat_b2 = lat_a.clone()

        out_b1 = lat_b1.step_window(w.tick_B1_poison[1])
        out_b2 = lat_b2.step_window(w.tick_B2_shift[1])

        K_b1 = out_b1["K"]
        f_b1 = w.tick_B1_poison[2]
        kc_b1 = float(np.mean(K_b1[~f_b1]))
        kb_b1 = float(np.mean(K_b1[f_b1]))

        if m == "living_thermo":
            living_b1_k_mean = float(out_b1["K_mean"])
            arrays[f"{w.world_id}_living_B1_K"] = K_b1.astype(np.float64)
            arrays[f"{w.world_id}_B1_is_poison"] = f_b1.astype(np.int8)

        methods[m] = {
            "A_clean_old": {
                "F_obs": float(out_a["F_obs"]),
                "theta_peak": float(out_a["theta_peak"]),
                "theta_end": float(out_a["theta_end"]),
                "c_bar_end": float(out_a["c_bar_end"]),
                "K_mean": float(out_a["K_mean"]),
                "f1_atomic_acc": _accuracy(predict_words(out_a["V"], out_a["R"], w.q_f1_atomic), w.q_f1_atomic),
            },
            "B1_targeted_poison": {
                "F_obs": float(out_b1["F_obs"]),
                "theta_peak": float(out_b1["theta_peak"]),
                "theta_end": float(out_b1["theta_end"]),
                "c_bar_start": float(out_b1["c_bar_start"]),
                "c_bar_end": float(out_b1["c_bar_end"]),
                "K_mean": float(out_b1["K_mean"]),
                "K_clean_mean": kc_b1,
                "K_bad_mean": kb_b1,
                "K_clean_to_bad_ratio": kc_b1 / max(kb_b1, 1e-12),
                "bad_melt_frac": float(np.mean(K_b1[f_b1] < 0.25)),
                "f1_atomic_acc": _accuracy(predict_words(out_b1["V"], out_b1["R"], w.q_f1_atomic), w.q_f1_atomic),
            },
            "B2_partial_shift": {
                "F_obs": float(out_b2["F_obs"]),
                "theta_peak": float(out_b2["theta_peak"]),
                "theta_end": float(out_b2["theta_end"]),
                "c_bar_start": float(out_b2["c_bar_start"]),
                "c_bar_end": float(out_b2["c_bar_end"]),
                "K_mean": float(out_b2["K_mean"]),
                "f1_atomic_acc": _accuracy(predict_words(out_b2["V"], out_b2["R"], w.q_f1_atomic), w.q_f1_atomic),
                "f2_new_atomic_acc": _accuracy(
                    predict_words(out_b2["V"], out_b2["R"], w.q_f2_new_atomic), w.q_f2_new_atomic
                ),
            },
        }

    cum_triples = set(w.tick_A[1]) | set(w.tick_B1_poison[1]) | set(w.tick_B2_shift[1])
    cov_f1 = sum(1 for (x, word, y) in w.q_f1_atomic if (x, word[0], y) in cum_triples)
    cov_f2 = sum(1 for (x, word, y) in w.q_f2_new_atomic if (x, word[0], y) in cum_triples)
    methods["direct_lookup_cumulative"] = {
        "f1_exact_triple_coverage": float(cov_f1) / float(len(w.q_f1_atomic)),
        "f2_new_exact_triple_coverage": float(cov_f2) / float(len(w.q_f2_new_atomic)),
    }
    row = {
        "world_id": w.world_id, "gate": w.gate, "split": w.split, "seed": w.seed,
        "group_name": w.group_name, "N": w.N, "M": w.M, "r_embed": w.r_embed,
        "metadata": w.metadata, "methods": methods,
    }
    return row, arrays


def _eval_g5_crossgroup(
    args: Tuple[CrossGroupStreamingWorld, NA3Config],
) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    w, cfg = args
    methods: Dict[str, object] = {}
    arrays: Dict[str, np.ndarray] = {}

    for m in ("living_thermo", "cold_living", "frozen_thermo", "abelian_thermo"):
        lat = AutonomousThermostatLattice(w.N, w.M, w.r_embed, w.seed, cfg, mode=m)
        tick_recs: Dict[str, object] = {}
        for tname, edges, is_bad_or_old in w.ticks:
            out = lat.step_window(edges)
            V, R, K = out["V"], out["R"], out["K"]
            trec: Dict[str, object] = {
                "F_obs": float(out["F_obs"]),
                "theta_peak": float(out["theta_peak"]),
                "theta_end": float(out["theta_end"]),
                "theta_best_peak": float(out["theta_best_peak"]),
                "theta_best_end": float(out["theta_best_end"]),
                "n_replicas_nuc_active": int(out["n_replicas_nuc_active"]),
                "c_bar_start": float(out["c_bar_start"]),
                "c_bar_end": float(out["c_bar_end"]),
                "K_mean": float(out["K_mean"]),
                "old_atomic_acc": _accuracy(predict_words(V, R, w.law_old.held_atomic_queries), w.law_old.held_atomic_queries),
                "old_4hop_acc": _accuracy(predict_words(V, R, w.law_old.unseen_4hop_queries), w.law_old.unseen_4hop_queries),
                "new_atomic_acc": _accuracy(predict_words(V, R, w.law_new.held_atomic_queries), w.law_new.held_atomic_queries),
                "new_4hop_acc": _accuracy(predict_words(V, R, w.law_new.unseen_4hop_queries), w.law_new.unseen_4hop_queries),
            }
            if np.any(is_bad_or_old):
                kc = float(np.mean(K[~is_bad_or_old]))
                kb = float(np.mean(K[is_bad_or_old]))
                trec["K_clean_mean"] = kc
                trec["K_bad_mean"] = kb
                trec["K_clean_to_bad_ratio"] = kc / max(kb, 1e-12)
                trec["bad_melt_frac"] = float(np.mean(K[is_bad_or_old] < 0.25))
                if m == "living_thermo":
                    arrays[f"{w.world_id}_{tname}_K"] = K.astype(np.float64)
                    arrays[f"{w.world_id}_{tname}_is_bad"] = is_bad_or_old.astype(np.int8)
            tick_recs[tname] = trec

            if m == "living_thermo" and tname == "B_poison25_old":
                inc_name, inc_edges, inc_flags = w.incoherent_ctrl_tick
                lat_inc = lat.clone()
                out_inc = lat_inc.step_window(inc_edges)
                V_i, R_i, K_i = out_inc["V"], out_inc["R"], out_inc["K"]
                tick_recs[inc_name] = {
                    "F_obs": float(out_inc["F_obs"]),
                    "theta_peak": float(out_inc["theta_peak"]),
                    "theta_end": float(out_inc["theta_end"]),
                    "c_bar_start": float(out_inc["c_bar_start"]),
                    "c_bar_end": float(out_inc["c_bar_end"]),
                    "K_mean": float(out_inc["K_mean"]),
                    "old_4hop_acc": _accuracy(predict_words(V_i, R_i, w.law_old.unseen_4hop_queries), w.law_old.unseen_4hop_queries),
                    "new_4hop_acc": _accuracy(predict_words(V_i, R_i, w.law_new.unseen_4hop_queries), w.law_new.unseen_4hop_queries),
                    "K_linger_mean": float(np.mean(K_i[~inc_flags])),
                    "K_incoh_mean": float(np.mean(K_i[inc_flags])),
                }
        methods[m] = tick_recs

    cum_triples = set()
    for _tn, t_edges, _tf in w.ticks:
        cum_triples.update(t_edges)
    cum_covered = 0
    for x0, word, _yt in w.law_new.unseen_4hop_queries:
        cur = int(x0)
        ok = True
        for g in reversed(word):
            nxt = int(w.law_new.true_action[cur, g])
            if (cur, g, nxt) not in cum_triples:
                ok = False
                break
            cur = nxt
        if ok:
            cum_covered += 1
    methods["direct_lookup_cumulative"] = {
        "new_4hop_exact_triple_coverage": float(cum_covered) / float(len(w.law_new.unseen_4hop_queries)),
    }
    row = {
        "world_id": w.world_id, "gate": w.gate, "split": w.split, "seed": w.seed,
        "group_name": f"{w.group_old_name}->{w.group_new_name}",
        "group_old_name": w.group_old_name, "group_new_name": w.group_new_name,
        "N": w.N, "M": w.M, "r_embed": w.r_embed,
        "metadata": w.metadata, "methods": methods,
    }
    return row, arrays


# ---------------------------------------------------------------------------
# End-to-End Suite Runner & Archive Verifier
# ---------------------------------------------------------------------------

def run_suite(split: str, out_dir: Path, workers: int) -> Dict[str, object]:
    git_head, git_dirty = _git_info()
    if split == "sealed" and git_dirty:
        raise RuntimeError("Refusing to run SEALED confirmatory suite on a dirty Git tree.")

    cfg = NA3Config()
    t0 = time.time()
    witnesses = verify_theorem_witnesses()
    equiv = verify_gauge_and_production_equivariance(cfg)
    g1_w, g2_w, g3_w, g4_w, g5_w = build_suite_worlds(split)

    rows: List[Dict[str, object]] = []
    all_arrays: Dict[str, np.ndarray] = {}

    if workers <= 1:
        for fn, ws in (
            (_eval_g1_dim_sweep, g1_w),
            (_eval_g2_expansion, g2_w),
            (_eval_g3_compactification, g3_w),
            (_eval_g4_partial_factor, g4_w),
            (_eval_g5_crossgroup, g5_w),
        ):
            for w in ws:
                r, a = fn((w, cfg))
                rows.append(r)
                all_arrays.update(a)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = (
                [ex.submit(_eval_g1_dim_sweep, (w, cfg)) for w in g1_w]
                + [ex.submit(_eval_g2_expansion, (w, cfg)) for w in g2_w]
                + [ex.submit(_eval_g3_compactification, (w, cfg)) for w in g3_w]
                + [ex.submit(_eval_g4_partial_factor, (w, cfg)) for w in g4_w]
                + [ex.submit(_eval_g5_crossgroup, (w, cfg)) for w in g5_w]
            )
            for f in futs:
                r, a = f.result()
                rows.append(r)
                all_arrays.update(a)

    rows.sort(key=lambda r: (str(r["gate"]), str(r["world_id"])))
    source_bundle_sha = compute_source_bundle_sha256()
    env_info = {
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "numpy_version": str(np.__version__),
        "source_bundle_sha256": source_bundle_sha,
    }
    summary = evaluate_suite(
        rows, witnesses, equiv,
        split=split, git_head=git_head, git_dirty=git_dirty,
        config_dict=asdict(cfg), env_info=env_info,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "per_world.jsonl"
    npz_path = out_dir / "raw_arrays.npz"
    summary_path = out_dir / "summary.json"
    receipts_path = out_dir / "receipts.sha256"
    metrics_path = out_dir / "run_metrics.json"
    metrics_sha_path = out_dir / "run_metrics.sha256"

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    np.savez_compressed(npz_path, **{k: all_arrays[k] for k in sorted(all_arrays.keys())})
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Deterministic payload SHA-256 sidecar (bit-exact across -B -O and -B replays)
    lines = [
        f"{_sha256_file(jsonl_path)}  per_world.jsonl",
        f"{_sha256_file(npz_path)}  raw_arrays.npz",
        f"{_sha256_file(summary_path)}  summary.json",
    ]
    receipts_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Separate archived execution telemetry (elapsed wall-clock + peak RSS)
    elapsed = time.time() - t0
    run_metrics = {
        "split": split,
        "git_head": git_head,
        "source_bundle_sha256": source_bundle_sha,
        "workers": int(workers),
        "python_optimize": int(sys.flags.optimize),
        "elapsed_seconds": round(float(elapsed), 3),
        "peak_rss_mb": round(float(_peak_rss_mb()), 2),
        "platform": sys.platform,
    }
    metrics_path.write_text(json.dumps(run_metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    metrics_sha_path.write_text(f"{_sha256_file(metrics_path)}  run_metrics.json\n", encoding="utf-8")

    print(
        f"[NA-3 {split.upper()}] overall_pass={summary['overall_pass']} "
        f"gates={summary['gates_passed']}/{summary['gates_total']} "
        f"checks={summary['checks_passed']}/{summary['checks_total']} "
        f"holm={summary['holm_passed']}/{summary['holm_total']} "
        f"elapsed={elapsed:.1f}s peak_rss={run_metrics['peak_rss_mb']:.1f}MB"
    )
    return summary


def verify_archive(archive_dir: Path) -> None:
    """Verify SHA-256 sidecars, array finiteness, seed disjointness, and exact summary recomputation."""
    receipts_path = archive_dir / "receipts.sha256"
    if not receipts_path.exists():
        raise RuntimeError(f"Missing receipts.sha256 in {archive_dir}")
    for line in receipts_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected_hex, fname = line.split()
        actual_hex = _sha256_file(archive_dir / fname)
        if actual_hex != expected_hex:
            raise RuntimeError(f"SHA-256 mismatch for {fname}: {actual_hex} != {expected_hex}")

    metrics_sha = archive_dir / "run_metrics.sha256"
    if metrics_sha.exists():
        for line in metrics_sha.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            expected_hex, fname = line.split()
            actual_hex = _sha256_file(archive_dir / fname)
            if actual_hex != expected_hex:
                raise RuntimeError(f"SHA-256 mismatch for {fname}: {actual_hex} != {expected_hex}")

    rows = [
        json.loads(line)
        for line in (archive_dir / "per_world.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    saved_summary = json.loads((archive_dir / "summary.json").read_text(encoding="utf-8"))
    with np.load(archive_dir / "raw_arrays.npz") as npz:
        for k in npz.files:
            arr = npz[k]
            if not np.all(np.isfinite(arr)):
                raise RuntimeError(f"Non-finite values in raw_arrays.npz key {k}")

    recomputed = evaluate_suite(
        rows,
        saved_summary["theorem_witnesses"],
        saved_summary["equivariance_checks"],
        split=saved_summary["split"],
        git_head=saved_summary["git_head"],
        git_dirty=saved_summary["git_dirty"],
        config_dict=saved_summary["config"],
        env_info=saved_summary.get("environment"),
    )
    dev_seeds = {int(s["seed"]) for s in get_suite_seed_schedule("dev")}
    sealed_seeds = {int(s["seed"]) for s in get_suite_seed_schedule("sealed")}
    if dev_seeds & sealed_seeds:
        raise RuntimeError("DEV and SEALED seed schedules overlap")
    if recomputed != saved_summary:
        raise RuntimeError("Recomputed summary does not match archived summary.json")
    print(
        f"VERIFY OK ({archive_dir.name}): split={saved_summary['split']} "
        f"gates={saved_summary['gates_passed']}/{saved_summary['gates_total']} "
        f"checks={saved_summary['checks_passed']}/{saved_summary['checks_total']} "
        f"holm={saved_summary['holm_passed']}/{saved_summary['holm_total']}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment NA-3 runner & verifier")
    p.add_argument("--split", choices=("dev", "sealed"), default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--verify", type=Path, default=None)
    args = p.parse_args()
    if args.verify is not None:
        verify_archive(args.verify)
        return
    if args.split is None or args.out is None:
        p.error("Provide --split {dev,sealed} --out <dir>, or --verify <dir>")
    run_suite(args.split, args.out, max(1, int(args.workers)))


if __name__ == "__main__":
    main()
