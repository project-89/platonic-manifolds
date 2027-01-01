"""End-to-End Deterministic Runner, Witness Suite, & Archive Verifier for Experiment NA-2.

Usage:
  python3 -B -O -m experiments.nonabelian_basin_escape_and_streaming.nonabelian_basin_escape_and_streaming.run \
      --split dev --out /tmp/na2_dev --workers 8
  python3 -B -O -m experiments.nonabelian_basin_escape_and_streaming.nonabelian_basin_escape_and_streaming.run \
      --split sealed --out results/nonabelian_basin_escape_and_streaming/nonabelian_basin_escape_and_streaming --workers 8
  python3 -B -O -m experiments.nonabelian_basin_escape_and_streaming.nonabelian_basin_escape_and_streaming.run \
      --verify results/nonabelian_basin_escape_and_streaming/nonabelian_basin_escape_and_streaming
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
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

from .physics import (
    AutonomousThermostatLattice,
    NA2Config,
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
    StreamingWorld,
    build_suite_worlds,
    get_group_catalog,
    get_suite_seed_schedule,
    make_g2_composite_world,
    make_streaming_growth_poison_world,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


PRE_RUN_SOURCE_FILES: Tuple[str, ...] = (
    "nonabelian_basin_escape_and_streaming/PROTOCOL.md",
    "nonabelian_basin_escape_and_streaming/REPLAY.md",
    "nonabelian_basin_escape_and_streaming/__init__.py",
    "nonabelian_basin_escape_and_streaming/physics.py",
    "nonabelian_basin_escape_and_streaming/run.py",
    "nonabelian_basin_escape_and_streaming/score.py",
    "nonabelian_basin_escape_and_streaming/test_nonabelian_basin_escape_and_streaming.py",
    "nonabelian_basin_escape_and_streaming/worlds.py",
    "nonabelian_basin_escape_and_streaming_proof/NonAbelianChiralUnknotting.lean",
    "nonabelian_basin_escape_and_streaming_proof/README.md",
    "nonabelian_basin_escape_and_streaming_proof/check.py",
    "nonabelian_basin_escape_and_streaming_proof/receipt.json",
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


def _accuracy(preds: np.ndarray, queries: List[Tuple[int, Tuple[int, ...], int]]) -> float:
    if not queries:
        return 0.0
    truth = np.array([q[2] for q in queries], dtype=np.int64)
    return float(np.mean(preds == truth))


# ---------------------------------------------------------------------------
# Gate 1: Numerical Witnesses for All 6 Formal Lean 4 Theorems
# ---------------------------------------------------------------------------

def _left_isoclinic(a: float, b: float, c: float, d: float) -> np.ndarray:
    return np.array([
        [a, -b, -c, -d],
        [b,  a, -d,  c],
        [c,  d,  a, -b],
        [d, -c,  b,  a],
    ], dtype=np.float64)


def _right_isoclinic(a: float, b: float, c: float, d: float) -> np.ndarray:
    return np.array([
        [a, -b, -c, -d],
        [b,  a,  d, -c],
        [c, -d,  a,  b],
        [d,  c, -b,  a],
    ], dtype=np.float64)


def _lift_so(A: np.ndarray) -> np.ndarray:
    r = A.shape[0]
    out = np.zeros((r + 1, r + 1), dtype=np.float64)
    out[:r, :r] = A
    out[r, r] = float(np.linalg.det(A))
    return out


def _parity_path_5(t: float) -> np.ndarray:
    ct, st = float(np.cos(t)), float(np.sin(t))
    return np.array([
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0,  ct, -st, 0.0, 0.0],
        [0.0,  st,  ct, 0.0, 0.0],
        [0.0, 0.0, 0.0,  ct, -st],
        [0.0, 0.0, 0.0,  st,  ct],
    ], dtype=np.float64)


def _random_orth(rng: np.random.Generator, r: int, det_sign: int) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((r, r)))
    if np.linalg.det(Q) * float(det_sign) < 0.0:
        Q[:, 0] = -Q[:, 0]
    assert abs(float(np.linalg.det(Q)) - float(det_sign)) < 1e-12
    return Q


def verify_theorem_witnesses() -> Dict[str, object]:
    """Numerical witnesses matching all 6 formal theorems in `NonAbelianChiralUnknotting.lean`."""
    rng = np.random.default_rng(20260420)
    checks: Dict[str, Dict[str, object]] = {}

    # T1: SO(4) isoclinic chiral splitting & spatial parity inversion
    q1 = np.array([0.5, -0.5, 0.5, 0.5])
    q2 = np.array([0.3, 0.4, -0.5, np.sqrt(1.0 - 0.09 - 0.16 - 0.25)])
    L1 = _left_isoclinic(*q1)
    R2 = _right_isoclinic(*q2)
    opp_comm_err = float(np.linalg.norm(L1 @ R2 - R2 @ L1))
    Li = _left_isoclinic(0.0, 1.0, 0.0, 0.0)
    Lj = _left_isoclinic(0.0, 0.0, 1.0, 0.0)
    same_comm_sq = float(np.sum((Li @ Lj - Lj @ Li) ** 2))
    H = np.diag([1.0, -1.0, -1.0, -1.0])
    parity_err = float(np.linalg.norm(H @ L1 @ H.T - _right_isoclinic(q1[0], -q1[1], -q1[2], -q1[3])))
    checks["T1_so4_chiral_splitting_and_parity"] = {
        "opp_comm_err": opp_comm_err,
        "same_comm_sq": same_comm_sq,
        "parity_err": parity_err,
        "pass": bool(opp_comm_err < 1e-14 and abs(same_comm_sq - 16.0) < 1e-13 and parity_err < 1e-14),
    }

    # T2: Extra-dimensional SO(5) lift connects Left-chiral smoothly to Right-chiral
    lift_L1 = _lift_so(L1)
    lift_R1bar = _lift_so(_right_isoclinic(q1[0], -q1[1], -q1[2], -q1[3]))
    max_det_err = 0.0
    max_orth_err = 0.0
    for t in np.linspace(0.0, np.pi, 21):
        G = _parity_path_5(float(t))
        P = G @ lift_L1 @ G.T
        max_det_err = max(max_det_err, abs(float(np.linalg.det(P)) - 1.0))
        max_orth_err = max(max_orth_err, float(np.linalg.norm(P.T @ P - np.eye(5))))
    end_err = float(np.linalg.norm(_parity_path_5(np.pi) @ lift_L1 @ _parity_path_5(np.pi).T - lift_R1bar))
    checks["T2_extra_dim_so5_chiral_path"] = {
        "max_det_err": max_det_err,
        "max_orth_err": max_orth_err,
        "endpoint_err": end_err,
        "pass": bool(max_det_err < 1e-13 and max_orth_err < 1e-13 and end_err < 1e-13),
    }

    # T3: Exact Wilson-plaquette commutator energy gap ||(R2 R1 - R1 R2) v0||^2 <= 8 sum(1 - c_k)
    min_slack = np.inf
    for _ in range(30):
        r = 5
        R1 = _random_orth(rng, r, 1)
        R2 = _random_orth(rng, r, -1)
        vs = rng.standard_normal((4, r))
        vs /= np.linalg.norm(vs, axis=1, keepdims=True)
        v0, v1, v2, v3 = vs
        lhs = float(np.sum(((R2 @ R1 - R1 @ R2) @ v0) ** 2))
        rhs = 8.0 * (
            (1.0 - float(np.dot(v1, R1 @ v0)))
            + (1.0 - float(np.dot(v3, R2 @ v1)))
            + (1.0 - float(np.dot(v2, R2 @ v0)))
            + (1.0 - float(np.dot(v3, R1 @ v2)))
        )
        min_slack = min(min_slack, rhs - lhs)
    checks["T3_wilson_plaquette_commutator_gap"] = {
        "min_slack": float(min_slack),
        "pass": bool(min_slack >= -1e-12),
    }

    # T4: Global O(r_lift) gauge covariance of spectral compactification (both det = +1 and det = -1)
    # Checks BOTH exact Lean Theorem 4 transported-basis identities AND independent re-running of
    # `compactify_lifted_state` (gauge-invariant subspace projector & projected Gram matrix).
    V_l = rng.standard_normal((24, 9))
    V_l /= np.linalg.norm(V_l, axis=1, keepdims=True)
    R_l = np.stack([_random_orth(rng, 9, 1 if g % 2 == 0 else -1) for g in range(4)], axis=0)
    vp0, rp0, Q_sub0 = compactify_lifted_state(V_l, R_l, 5, abelian=False)
    cov0 = V_l.T @ V_l
    _evals0, evecs0 = np.linalg.eigh(cov0)
    Q_tail0 = evecs0[:, :4]
    tail_e0 = float(np.sum((V_l @ Q_tail0) ** 2))
    P_sub0 = Q_sub0 @ Q_sub0.T
    gram_p0 = vp0 @ vp0.T
    max_t4_err = 0.0
    max_t4_recomp_err = 0.0
    for sgn in (1, -1):
        Q = _random_orth(rng, 9, sgn)
        V_rot = V_l @ Q.T
        R_rot = np.einsum("ij,gjk,lk->gil", Q, R_l, Q)
        cov_rot = V_rot.T @ V_rot
        max_t4_err = max(max_t4_err, float(np.linalg.norm(cov_rot - Q @ cov0 @ Q.T)))
        Q_sub_rot = Q @ Q_sub0
        Q_tail_rot = Q @ Q_tail0
        max_t4_err = max(max_t4_err, float(np.linalg.norm(V_rot @ Q_sub_rot - V_l @ Q_sub0)))
        for g in range(4):
            max_t4_err = max(
                max_t4_err,
                float(np.linalg.norm(Q_sub_rot.T @ R_rot[g] @ Q_sub_rot - Q_sub0.T @ R_l[g] @ Q_sub0)),
            )
        tail_e_rot = float(np.sum((V_rot @ Q_tail_rot) ** 2))
        max_t4_err = max(max_t4_err, abs(tail_e_rot - tail_e0))
        # Independent re-execution of compactify_lifted_state on gauge-transformed inputs
        vp_rot, _rp_rot, Q_sub_ind = compactify_lifted_state(V_rot, R_rot, 5, abelian=False)
        P_sub_ind = Q_sub_ind @ Q_sub_ind.T
        max_t4_recomp_err = max(
            max_t4_recomp_err,
            float(np.linalg.norm(P_sub_ind - Q @ P_sub0 @ Q.T)),
            float(np.max(np.abs(vp_rot @ vp_rot.T - gram_p0))),
        )
    checks["T4_gauge_covariant_compactification"] = {
        "max_err": float(max_t4_err),
        "max_independent_recompact_err": float(max_t4_recomp_err),
        "pass": bool(max_t4_err < 1e-12 and max_t4_recomp_err < 1e-12),
    }

    # T5: Autonomous thermostat gauge invariance, quiescence (c_bar >= c_melt), crisis activation (c_bar < c_melt)
    cfg = NA2Config()
    th_quiescent, phi_q = thermostat_update_scalar(0.0, 0.75, cfg.c_melt, cfg.tau_heat, cfg.tau_cool)
    th_decay, _ = thermostat_update_scalar(0.40, 0.75, cfg.c_melt, cfg.tau_heat, cfg.tau_cool)
    th_decay_exact = (1.0 - 1.0 / cfg.tau_cool) * 0.40
    th_wake, phi_w = thermostat_update_scalar(0.0, 0.25, cfg.c_melt, cfg.tau_heat, cfg.tau_cool)
    checks["T5_autonomous_thermostat_bifurcation"] = {
        "phi_quiescent": float(phi_q),
        "theta_quiescent": float(th_quiescent),
        "decay_err": float(abs(th_decay - th_decay_exact)),
        "phi_crisis": float(phi_w),
        "theta_crisis_wake": float(th_wake),
        "pass": bool(
            phi_q == 0.0 and th_quiescent == 0.0
            and abs(th_decay - th_decay_exact) < 1e-15
            and phi_w > 0.5 and th_wake > 0.05
        ),
    }

    # T6: Living CliffordCLR streaming dominance & exact 50% majority capital inversion
    r_clr = cfg.r_clr
    c_star = 0.99
    c_bad = 0.20
    K_star = clr_equilibrium(c_star, r_clr)
    K_melt = 0.05
    K_f = 1.5
    f_clean_star = c_star * K_star - float(clr_cost_exact(K_star, r_clr))
    f_clean_kf = c_star * K_f - float(clr_cost_exact(K_f, r_clr))
    f_bad_melt = c_bad * K_melt - float(clr_cost_exact(K_melt, r_clr))
    f_bad_kf = c_bad * K_f - float(clr_cost_exact(K_f, r_clr))
    living_margin = (75 * f_clean_star + 25 * f_bad_melt) - (75 * f_clean_kf + 25 * f_bad_kf)
    F_old_75 = 25 * f_clean_star + 75 * f_bad_melt
    F_new_75 = 75 * f_clean_star + 25 * f_bad_melt
    # Independently constructed old-crystal vs new-crystal edge profiles on a 50/50 split
    c_old_50 = np.concatenate([np.full(50, c_star), np.full(50, c_bad)])
    K_old_50 = np.concatenate([np.full(50, K_star), np.full(50, K_melt)])
    c_new_50 = np.concatenate([np.full(50, c_bad), np.full(50, c_star)])
    K_new_50 = np.concatenate([np.full(50, K_melt), np.full(50, K_star)])
    F_old_50 = float(np.sum(K_old_50 * c_old_50 - clr_cost_exact(K_old_50, r_clr)))
    F_new_50 = float(np.sum(K_new_50 * c_new_50 - clr_cost_exact(K_new_50, r_clr)))
    tie_diff = float(abs(F_new_50 - F_old_50))
    checks["T6_streaming_clr_dominance_and_inversion"] = {
        "K_star": float(K_star),
        "clr_drift_at_star": float(clr_drift(K_star, c_star, cfg.eta_K, r_clr)),
        "living_margin_over_frozen": float(living_margin),
        "majority_75_inversion_gap": float(F_new_75 - F_old_75),
        "tie_50_diff": tie_diff,
        "pass": bool(
            abs(float(clr_drift(K_star, c_star, cfg.eta_K, r_clr))) < 1e-12
            and living_margin > 0.5
            and (F_new_75 - F_old_75) > 10.0
            and tie_diff < 1e-12
        ),
    }

    n_passed = sum(1 for v in checks.values() if v["pass"])
    return {"checks": checks, "n_passed": int(n_passed), "n_total": len(checks)}


def verify_gauge_and_production_equivariance(cfg: NA2Config) -> Dict[str, object]:
    """Explicit det = +1 / det = -1 gauge invariance + full production permutation equivariance
    for BOTH Kaluza-Klein lifting and Autonomous Thermostat Streaming.
    """
    cat = get_group_catalog()
    rng = np.random.default_rng(20260421)

    # 1. Explicit det = +1 and det = -1 gauge invariance of KK lifted capital + thermostat step
    w_comp = make_g2_composite_world(
        world_id="EQUIV_COMP", gate="equiv", split="dev", seed=8_199_001, group=cat["S_3xD_5"], r_embed=5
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

    # 2. Full production solver permutation equivariance for Kaluza-Klein lifted solver (small fast B=4, steps=120)
    fast_cfg = NA2Config(n_restarts=4, steps=120, kk_lift_steps=50, kk_post_anneal_steps=15, kk_post_clr_delay=20)
    state_p = rng.permutation(w_comp.N)
    gen_p = rng.permutation(w_comp.M)
    src_p = state_p[w_comp.src]
    gen_p_arr = gen_p[w_comp.gen]
    dst_p = state_p[w_comp.dst]
    res_a = solve_kk_lattice(
        w_comp.N, w_comp.M, w_comp.r_embed, w_comp.src, w_comp.gen, w_comp.dst, 8_199_001, fast_cfg,
        mode="living_kk_lift",
    )
    res_b = solve_kk_lattice(
        w_comp.N, w_comp.M, w_comp.r_embed, src_p, gen_p_arr, dst_p, 8_199_001, fast_cfg,
        mode="living_kk_lift", init_state_perm=state_p, init_gen_perm=gen_p,
    )
    # Compare gauge-invariant Gram matrices and Free Coherence Capital (SVD sign flip is O(r)-gauge-equivalent!)
    gram_a = res_a["V"] @ res_a["V"].T
    V_b_unperm = res_b["V"][state_p]
    gram_b = V_b_unperm @ V_b_unperm.T
    kk_perm_err = max(
        float(abs(res_a["F_obs"] - res_b["F_obs"])),
        float(np.max(np.abs(gram_a - gram_b))),
    )

    # 3. Full production solver permutation equivariance for AutonomousThermostatLattice across 2 ticks
    w_st = make_streaming_growth_poison_world(
        world_id="EQUIV_STR", split="dev", seed=8_199_002, group=cat["A_4"], r_embed=3
    )
    sp_s = rng.permutation(w_st.N)
    gp_s = rng.permutation(w_st.M)
    st_cfg = NA2Config(n_restarts=4, stream_tick_steps=90)
    la = AutonomousThermostatLattice(w_st.N, w_st.M, w_st.r_embed, 8_199_002, st_cfg, mode="living_thermo")
    lb = AutonomousThermostatLattice(
        w_st.N, w_st.M, w_st.r_embed, 8_199_002, st_cfg, mode="living_thermo",
        init_state_perm=sp_s, init_gen_perm=gp_s,
    )
    out_a = out_b = None
    for _tname, edges, _fl in w_st.ticks[:2]:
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
# Per-World Evaluation Workers
# ---------------------------------------------------------------------------

def _eval_composite_world(args: Tuple[CompositeWorld, NA2Config]) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    w, cfg = args
    is_g1 = w.gate == "gate1_formal_and_chiral_traj"
    rec_every = 50 if is_g1 else 0
    modes = ["native_r_na1", "native_r_matched_sched", "living_kk_lift"] if is_g1 else [
        "living_kk_lift", "native_r_matched_sched", "native_r_na1", "stay_lifted", "abelian_kk_lift"
    ]
    methods: Dict[str, object] = {}
    arrays: Dict[str, np.ndarray] = {}

    raw_results: Dict[str, Tuple[Dict[str, object], List[float], List[float]]] = {}
    for m in modes:
        res = solve_kk_lattice(
            w.N, w.M, w.r_embed, w.src, w.gen, w.dst, w.seed, cfg,
            mode=m, record_every=rec_every, cross_gen_pairs=w.cross_gen_pairs,
        )
        V_all, R_all = res["V_all"], res["R_all"]
        B = int(V_all.shape[0])
        rep_cross = [
            _accuracy(predict_words(V_all[q], R_all[q], w.g2_cross_factor_queries), w.g2_cross_factor_queries)
            for q in range(B)
        ]
        rep_xcomm = [
            cross_factor_geometry_diagnostics(R_all[q], w.cross_gen_pairs)[0]
            for q in range(B)
        ]
        raw_results[m] = (res, rep_cross, rep_xcomm)

    # World commuting-crystal reference F_obs across exact-target-dim solvers
    comm_Fs: List[float] = []
    for ref_m in ("living_kk_lift", "native_r_matched_sched", "native_r_na1"):
        if ref_m in raw_results:
            ref_res, _rc, ref_xc = raw_results[ref_m]
            ref_F = ref_res["F_all"]
            for q, xc_val in enumerate(ref_xc):
                if xc_val < 0.1:
                    comm_Fs.append(float(ref_F[q]))
    world_best_comm_F = max(comm_Fs) if comm_Fs else float("-inf")

    for m in modes:
        res, rep_cross, rep_xcomm = raw_results[m]
        V_all, R_all, F_all = res["V_all"], res["R_all"], res["F_all"]
        B = int(V_all.shape[0])
        # Strict 100% exact cross-factor accuracy for perfect replica count
        n_perf = int(sum(x >= 1.0 - 1e-12 for x in rep_cross))
        n_misfolded = int(sum(xc > 0.5 for xc in rep_xcomm))
        n_misfolded_lower_F = int(
            sum(xc > 0.5 and float(F_all[q]) < world_best_comm_F - 1e-6 for q, xc in enumerate(rep_xcomm))
        )

        qa = _accuracy(predict_words(res["V"], res["R"], w.held_atomic_queries), w.held_atomic_queries)
        qx = _accuracy(predict_words(res["V"], res["R"], w.g2_cross_factor_queries), w.g2_cross_factor_queries)
        xc, xb = cross_factor_geometry_diagnostics(res["R"], w.cross_gen_pairs)

        mrec: Dict[str, object] = {
            "F_obs": float(res["F_obs"]),
            "c_clean_mean": float(np.mean(res["c"])),
            "K_mean": float(np.mean(res["K"])),
            "held_atomic_acc": qa,
            "g2_cross_factor_acc": qx,
            "cross_factor_commutator_norm": float(xc),
            "cross_block_defect_norm": float(xb),
            "n_replicas": B,
            "n_perfect_replicas": n_perf,
            "replica_perfect_frac": float(n_perf) / float(B),
            "replica_mean_cross_acc": float(np.mean(rep_cross)),
            "n_misfolded_high_xcomm": n_misfolded,
            "n_misfolded_strictly_lower_F": n_misfolded_lower_F,
            "r_init": int(res["r_init"]),
            "r_final": int(res["r_final"]),
            "phase1_so": bool(res["phase1_so"]),
            "phase1_max_so_det_err": float(res["phase1_max_so_det_err"]),
        }
        if is_g1:
            mrec["trajectory"] = res["trajectory"]
        methods[m] = mrec
        if m in ("living_kk_lift", "native_r_matched_sched", "native_r_na1"):
            arrays[f"{w.world_id}_{m}_F_all"] = F_all.astype(np.float64)
            arrays[f"{w.world_id}_{m}_rep_cross"] = np.array(rep_cross, dtype=np.float64)
            arrays[f"{w.world_id}_{m}_rep_xcomm"] = np.array(rep_xcomm, dtype=np.float64)

    if not is_g1:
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
        "world_id": w.world_id,
        "gate": w.gate,
        "split": w.split,
        "seed": w.seed,
        "group_name": w.group_name,
        "N": w.N,
        "M": w.M,
        "r_embed": w.r_embed,
        "metadata": w.metadata,
        "methods": methods,
    }
    return row, arrays


def _eval_streaming_world(args: Tuple[StreamingWorld, NA2Config]) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    w, cfg = args
    is_g3 = w.gate == "gate3_streaming_poison"
    methods: Dict[str, object] = {}
    arrays: Dict[str, np.ndarray] = {}

    if is_g3:
        # Gate 3: living_thermo, frozen_thermo, frozen_matched_k (matched to living T4 K_mean), abelian_thermo
        # Run living_thermo first so we know its exact observed final T4 mean K for the matched-K control
        living_t4_k_mean = cfg.K_init
        for m in ("living_thermo", "frozen_thermo", "frozen_matched_k", "abelian_thermo"):
            k_ov = living_t4_k_mean if m == "frozen_matched_k" else None
            phys_mode = "frozen_thermo" if m == "frozen_matched_k" else m
            lat = AutonomousThermostatLattice(w.N, w.M, w.r_embed, w.seed, cfg, mode=phys_mode, k_override=k_ov)
            tick_recs: Dict[str, object] = {}
            for tname, edges, is_bad in w.ticks:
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
                    "held_atomic_acc": _accuracy(predict_words(V, R, w.law_old.held_atomic_queries), w.law_old.held_atomic_queries),
                    "noncomm_2hop_acc": _accuracy(predict_words(V, R, w.law_old.noncomm_2hop_queries), w.law_old.noncomm_2hop_queries),
                    "unseen_4hop_acc": _accuracy(predict_words(V, R, w.law_old.unseen_4hop_queries), w.law_old.unseen_4hop_queries),
                }
                if np.any(is_bad):
                    kc = float(np.mean(K[~is_bad]))
                    kb = float(np.mean(K[is_bad]))
                    trec["K_clean_mean"] = kc
                    trec["K_bad_mean"] = kb
                    trec["K_clean_to_bad_ratio"] = kc / max(kb, 1e-12)
                    trec["bad_melt_frac"] = float(np.mean(K[is_bad] < 0.25))
                    if m == "living_thermo":
                        living_t4_k_mean = float(out["K_mean"])
                        arrays[f"{w.world_id}_living_T4_K"] = K.astype(np.float64)
                        arrays[f"{w.world_id}_T4_is_corrupt"] = is_bad.astype(np.int8)
                tick_recs[tname] = trec
            methods[m] = tick_recs

        # Direct lookup on clean T3 (100% clean observed)
        _t3_name, t3_edges, _t3_f = w.ticks[2]
        src3 = np.array([e[0] for e in t3_edges], dtype=np.int64)
        gen3 = np.array([e[1] for e in t3_edges], dtype=np.int64)
        dst3 = np.array([e[2] for e in t3_edges], dtype=np.int64)
        tbl3 = solve_direct_lookup(w.N, w.M, src3, gen3, dst3)
        methods["direct_lookup_t3"] = {
            "held_atomic_acc": _accuracy(predict_words_lookup(tbl3, w.law_old.held_atomic_queries), w.law_old.held_atomic_queries),
            "unseen_4hop_acc": _accuracy(predict_words_lookup(tbl3, w.law_old.unseen_4hop_queries), w.law_old.unseen_4hop_queries),
        }
    else:
        # Gate 4: Stability-Plasticity across law_old -> law_new (+ equal-turnover 75% incoherent ctrl)
        assert w.law_new is not None
        for m in ("living_thermo", "cold_living", "frozen_thermo", "abelian_thermo"):
            lat = AutonomousThermostatLattice(w.N, w.M, w.r_embed, w.seed, cfg, mode=m)
            tick_recs = {}
            for tname, edges, is_bad_or_old in w.ticks:
                out = lat.step_window(edges)
                V, R, K = out["V"], out["R"], out["K"]
                trec = {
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

                # Fork matched-turnover 75% incoherent corruption control from exact end of Phase B
                if m == "living_thermo" and tname == "B_poison25_old" and w.incoherent_ctrl_tick is not None:
                    inc_name, inc_edges, inc_flags = w.incoherent_ctrl_tick
                    lat_inc = lat.clone()
                    out_inc = lat_inc.step_window(inc_edges)
                    V_i, R_i, K_i = out_inc["V"], out_inc["R"], out_inc["K"]
                    tick_recs[inc_name] = {
                        "F_obs": float(out_inc["F_obs"]),
                        "theta_peak": float(out_inc["theta_peak"]),
                        "theta_end": float(out_inc["theta_end"]),
                        "theta_best_peak": float(out_inc["theta_best_peak"]),
                        "theta_best_end": float(out_inc["theta_best_end"]),
                        "n_replicas_nuc_active": int(out_inc["n_replicas_nuc_active"]),
                        "c_bar_start": float(out_inc["c_bar_start"]),
                        "c_bar_end": float(out_inc["c_bar_end"]),
                        "K_mean": float(out_inc["K_mean"]),
                        "old_4hop_acc": _accuracy(predict_words(V_i, R_i, w.law_old.unseen_4hop_queries), w.law_old.unseen_4hop_queries),
                        "new_4hop_acc": _accuracy(predict_words(V_i, R_i, w.law_new.unseen_4hop_queries), w.law_new.unseen_4hop_queries),
                        "K_linger_mean": float(np.mean(K_i[~inc_flags])),
                        "K_incoh_mean": float(np.mean(K_i[inc_flags])),
                    }
            methods[m] = tick_recs

        # Cumulative-history exact-triple lookup baseline across ALL ticks A + B + C1 + C2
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
        "world_id": w.world_id,
        "gate": w.gate,
        "split": w.split,
        "seed": w.seed,
        "group_name": w.group_name,
        "N": w.N,
        "M": w.M,
        "r_embed": w.r_embed,
        "metadata": w.metadata,
        "methods": methods,
    }
    return row, arrays


def run_suite(split: str, out_dir: Path, workers: int) -> Dict[str, object]:
    git_head, git_dirty = _git_info()
    if split == "sealed" and git_dirty:
        raise RuntimeError("Refusing to run SEALED confirmatory suite on a dirty Git tree.")

    cfg = NA2Config()
    t0 = time.time()
    witnesses = verify_theorem_witnesses()
    equiv = verify_gauge_and_production_equivariance(cfg)
    comp_worlds, stream_worlds = build_suite_worlds(split)

    rows: List[Dict[str, object]] = []
    all_arrays: Dict[str, np.ndarray] = {}

    if workers <= 1:
        for w in comp_worlds:
            r, a = _eval_composite_world((w, cfg))
            rows.append(r)
            all_arrays.update(a)
        for w in stream_worlds:
            r, a = _eval_streaming_world((w, cfg))
            rows.append(r)
            all_arrays.update(a)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            comp_futs = [ex.submit(_eval_composite_world, (w, cfg)) for w in comp_worlds]
            stream_futs = [ex.submit(_eval_streaming_world, (w, cfg)) for w in stream_worlds]
            for f in comp_futs + stream_futs:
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

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    np.savez_compressed(npz_path, **{k: all_arrays[k] for k in sorted(all_arrays.keys())})
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        f"{_sha256_file(jsonl_path)}  per_world.jsonl",
        f"{_sha256_file(npz_path)}  raw_arrays.npz",
        f"{_sha256_file(summary_path)}  summary.json",
    ]
    receipts_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    elapsed = time.time() - t0
    print(
        f"[NA-2 {split.upper()}] overall_pass={summary['overall_pass']} "
        f"gates={summary['gates_passed']}/{summary['gates_total']} "
        f"checks={summary['checks_passed']}/{summary['checks_total']} "
        f"holm={summary['holm_passed']}/{summary['holm_total']} "
        f"elapsed={elapsed:.1f}s"
    )
    return summary


def verify_archive(archive_dir: Path) -> None:
    """Verify SHA-256 sidecars, array finiteness, and exact recomputation of summary from per_world.jsonl."""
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
    p = argparse.ArgumentParser(description="Experiment NA-2 runner & verifier")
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
