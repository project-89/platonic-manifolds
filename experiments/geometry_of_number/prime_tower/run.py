"""Pre-registered runner and bit-exact deterministic replay harness for Experiment R-X11."""
import os

# Enforce deterministic single-threaded BLAS before importing NumPy/SciPy
for _env in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import dataclasses
import hashlib
import io
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
PROOF_DIR = HERE.parent / "prime_tower_proof"
DEFAULT_OUT = REPO_ROOT / "results" / "geometry_of_number" / "prime_tower"

if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from prime_tower.baselines import (
    run_compact_m_estimator_flow,
    run_compact_so8_open,
    run_conformal_m_estimator_flow,
    run_huber_irls_procrustes,
    run_irls_aff,
    run_transition_table,
)
from prime_tower.physics import (
    AdelicParams,
    CompactParams,
    ConformalParams,
    eval_compact_F,
    eval_compact_observables,
    eval_conformal_F,
    init_conformal_state,
    random_so_batch,
    run_adelic_crystal,
    run_compact_so,
    run_conformal_sl2,
)
from prime_tower.score import evaluate_all_gates
from prime_tower.worlds import (
    ALL_PRODUCTION_SEEDS,
    DEV_SEEDS,
    GATE1_COMPACT_SEEDS,
    GATE1_CONFORMAL_SEEDS,
    GATE2_CLEAN_SEEDS,
    GATE2_CORRUPT_SEEDS,
    GATE3_SPAWN_SEEDS,
    GATE4_CLEAN_SEEDS,
    GATE45_CORRUPT_SEEDS,
    GATE6_ADELIC_SEEDS,
    assert_disjoint_splits,
    make_adelic_world,
    make_open_window_world,
    make_primorial30_world,
    make_spawn_z6_to_z30_world,
)

BUNDLE_FILES = (
    "experiments/geometry_of_number/prime_tower/PROTOCOL.md",
    "experiments/geometry_of_number/prime_tower/__init__.py",
    "experiments/geometry_of_number/prime_tower/worlds.py",
    "experiments/geometry_of_number/prime_tower/physics.py",
    "experiments/geometry_of_number/prime_tower/baselines.py",
    "experiments/geometry_of_number/prime_tower/score.py",
    "experiments/geometry_of_number/prime_tower/run.py",
    "experiments/geometry_of_number/prime_tower_proof/PrimeTower.lean",
    "experiments/geometry_of_number/prime_tower_proof/check.py",
    "experiments/geometry_of_number/prime_tower_proof/receipt.json",
)

DETERMINISTIC_FILES = (
    "raw_results.json",
    "verdict.json",
    "summary.json",
    "raw_arrays.npz",
)

SPAWN_THRESHOLD = 0.02


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def compute_bundle_digests(repo_root: Path) -> Tuple[Dict[str, str], str]:
    digests = {rel: _sha256_file(repo_root / rel) for rel in BUNDLE_FILES}
    payload = json.dumps(digests, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return digests, _sha256_bytes(payload)


def git_head_and_clean(repo_root: Path) -> Tuple[str, bool, str]:
    head = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"]).decode().strip()
    porcelain = subprocess.check_output(["git", "-C", str(repo_root), "status", "--porcelain"]).decode().strip()
    return head, (porcelain == ""), porcelain


def _eval_compact_preds(Q: np.ndarray, R: np.ndarray, held_edges: np.ndarray, comp_edges: np.ndarray) -> Tuple[float, float, float]:
    h_ok = 0
    for s, d, o in held_edges:
        pred = int(np.argmax(Q @ (R[int(o)] @ Q[int(s)])))
        if pred == int(d):
            h_ok += 1
    c_ok = 0
    for s, d in comp_edges:
        pred = int(np.argmax(Q @ (R[1] @ (R[2] @ Q[int(s)]))))
        if pred == int(d):
            c_ok += 1
    G = Q @ Q.T
    np.fill_diagonal(G, -2.0)
    return h_ok / max(1, len(held_edges)), c_ok / max(1, len(comp_edges)), float(np.max(G))


def _eval_wr(K: np.ndarray, is_lie: np.ndarray) -> float:
    if not np.any(is_lie):
        return 0.0
    return float(np.mean(K[is_lie]) / max(float(np.mean(K[~is_lie])), 1e-12))


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    af = a.ravel().astype(np.float64)
    bf = b.ravel().astype(np.float64)
    sa = float(np.std(af))
    sb = float(np.std(bf))
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(af, bf)[0, 1])


def _eval_open_window(
    x: np.ndarray,
    y: np.ndarray,
    lam: np.ndarray,
    b: np.ndarray,
    K: np.ndarray,
    world,
    is_lie_override: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    lam_err = float(np.max(np.abs(lam - world.lam_targets)))
    lam_prime_err = float(np.max(np.abs(lam[3:6] - world.lam_targets[3:6])))
    u0s = [
        -float(b[k]) / (math.exp(float(lam[k])) - 1.0)
        for k in range(3, world.M_op)
        if abs(math.exp(float(lam[k])) - 1.0) > 1e-2
    ]
    u0 = float(np.median(u0s)) if u0s else 0.0
    step_b = float(b[0]) if abs(float(b[0])) > 1e-6 else 1.0
    if len(u0s) == 3:
        zero_spread_units = float((max(u0s) - min(u0s)) / max(abs(step_b), 1e-6))
    else:
        zero_spread_units = float(world.W)
    n_hat = (x[world.perm] - u0) / step_b
    W = world.W
    n_hat_mae = float(np.mean(np.abs(n_hat - np.arange(1, W + 1, dtype=np.float64))))
    ord_ok = 0
    for i in range(W):
        for j in range(i + 1, W):
            if n_hat[i] < n_hat[j]:
                ord_ok += 1
    order_acc = ord_ok / (W * (W - 1) // 2)

    held_ok = 0
    held_mult_ok = 0
    held_mult_tot = 0
    for s, d, o in world.held_edges:
        o_i = int(o)
        pred_x = math.exp(float(lam[o_i])) * float(x[int(s)]) + float(b[o_i])
        pred_v = int(np.argmin(np.abs(x - pred_x)))
        hit = (pred_v == int(d))
        if hit:
            held_ok += 1
        if o_i >= 3:
            held_mult_tot += 1
            if hit:
                held_mult_ok += 1

    comp_ok = 0
    for s, d, oa, ob in world.comp_edges:
        mid_x = math.exp(float(lam[int(ob)])) * float(x[int(s)]) + float(b[int(ob)])
        end_x = math.exp(float(lam[int(oa)])) * mid_x + float(b[int(oa)])
        if int(np.argmin(np.abs(x - end_x))) == int(d):
            comp_ok += 1

    lie_mask = world.is_lie if is_lie_override is None else is_lie_override
    wr = _eval_wr(K, lie_mask) if len(K) == len(lie_mask) else 0.0
    return {
        "held": held_ok / max(1, len(world.held_edges)),
        "held_mult": held_mult_ok / max(1, held_mult_tot),
        "comp": comp_ok / max(1, len(world.comp_edges)),
        "ord": order_acc,
        "lam_err": lam_err,
        "lam_prime_err": lam_prime_err,
        "zero_spread_units": float(zero_spread_units),
        "n_hat_mae": float(n_hat_mae),
        "max_y": float(np.max(np.abs(y))),
        "wr": wr,
    }


def _roundtrip_npz(arrays: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Serialize arrays into an in-memory NPZ buffer and deserialize fresh copies."""
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    buf.seek(0)
    with np.load(buf) as data:
        return {k: np.array(data[k], copy=True) for k in data.files}


def _fit_quotient_ops(Q6: np.ndarray, q_map: np.ndarray, obs30: np.ndarray, M_op: int) -> np.ndarray:
    """Data-derived SO(4) quotient operators on Z_6 fitted solely from Stage-2 observed transitions."""
    D = Q6.shape[1]
    R_quot = np.zeros((M_op, D, D), dtype=np.float64)
    for a in range(M_op):
        m = obs30[:, 2] == a
        if not np.any(m):
            R_quot[a] = np.eye(D, dtype=np.float64)
            continue
        qs = Q6[q_map[obs30[m, 0]]]
        qd = Q6[q_map[obs30[m, 1]]]
        M_a = qd.T @ qs
        U, _, Vt = np.linalg.svd(M_a)
        Ra = U @ Vt
        if np.linalg.det(Ra) < 0.0:
            U[:, -1] *= -1.0
            Ra = U @ Vt
        R_quot[a] = Ra
    return R_quot


# =============================================================================
# PER-WORLD WORKER FUNCTIONS (TOP-LEVEL FOR PICKLING + DETERMINISTIC REPLAY)
# =============================================================================

def _worker_gate1_compact(seed: int) -> Dict[str, Any]:
    world = make_primorial30_world(seed=seed, frac_lie=0.20)
    params = CompactParams(steps=2600, R_batch=2)
    rng_init = np.random.default_rng(seed + 1000)
    Q0 = rng_init.normal(0.0, 1.0, size=(2, 30, 8))
    Q0 /= np.linalg.norm(Q0, axis=2, keepdims=True)
    R0 = random_so_batch(rng_init, 2, 3, 8, abelian=False)
    K0 = np.full((2, len(world.obs_edges)), params.k0, dtype=np.float64)

    res = run_compact_so(
        30, 3, 8, world.obs_edges, params, mode="live_infonce", seed=seed + 100,
        init_Q=Q0, init_R=R0, init_K=K0, record_audit=True,
    )
    # Genuine zero-step literal snapshot restoration through NPZ round-trip (no renormalization)
    snap_loaded = _roundtrip_npz({"Q": res["Q_all"], "R": res["R_all"], "K": res["K_all"]})
    p_zero = CompactParams(steps=0, R_batch=2)
    rest = run_compact_so(
        30, 3, 8, world.obs_edges, p_zero, mode="live_infonce",
        init_Q=snap_loaded["Q"], init_R=snap_loaded["R"], init_K=snap_loaded["K"],
        renormalize_init=False,
    )
    restore_state_diff = float(
        max(
            np.max(np.abs(rest["Q_all"] - res["Q_all"])),
            np.max(np.abs(rest["R_all"] - res["R_all"])),
            np.max(np.abs(rest["K_all"] - res["K_all"])),
        )
    )
    restore_F_diff = float(np.max(np.abs(rest["F_all"] - res["F_all"])))

    # dt -> dt/2 -> dt/4 RK2 convergence on identical initial state over T = 8.0 (200 / 400 / 800 steps)
    Q0_1 = Q0[:1].copy()
    R0_1 = R0[:1].copy()
    K0_1 = K0[:1].copy()
    p_c = CompactParams(dt=0.04, steps=200, R_batch=1)
    p_f = CompactParams(dt=0.02, steps=400, R_batch=1)
    p_u = CompactParams(dt=0.01, steps=800, R_batch=1)
    r_c = run_compact_so(30, 3, 8, world.obs_edges, p_c, mode="live_infonce", init_Q=Q0_1, init_R=R0_1, init_K=K0_1)
    r_f = run_compact_so(30, 3, 8, world.obs_edges, p_f, mode="live_infonce", init_Q=Q0_1, init_R=R0_1, init_K=K0_1)
    r_u = run_compact_so(30, 3, 8, world.obs_edges, p_u, mode="live_infonce", init_Q=Q0_1, init_R=R0_1, init_K=K0_1)
    err_cf = float(
        np.linalg.norm(r_c["Q"] - r_f["Q"])
        + np.linalg.norm(r_c["R"] - r_f["R"])
        + np.linalg.norm(r_c["K"] - r_f["K"])
    )
    err_fu = float(
        np.linalg.norm(r_f["Q"] - r_u["Q"])
        + np.linalg.norm(r_f["R"] - r_u["R"])
        + np.linalg.norm(r_f["K"] - r_u["K"])
    )
    refine_ratio = err_fu / max(err_cf, 1e-15)

    # Full-horizon held-out prediction agreement between dt=0.04 (2600) and dt=0.02 (5200) on winning initial replica
    b_idx = int(res["best_idx"])
    p_full_f = CompactParams(dt=0.02, steps=5200, R_batch=1)
    r_full_f = run_compact_so(
        30, 3, 8, world.obs_edges, p_full_f, mode="live_infonce",
        init_Q=Q0[b_idx : b_idx + 1], init_R=R0[b_idx : b_idx + 1], init_K=K0[b_idx : b_idx + 1],
    )
    agree = 0
    for s, _d, o in world.held_edges:
        p1 = int(np.argmax(res["Q"] @ (res["R"][int(o)] @ res["Q"][int(s)])))
        p2 = int(np.argmax(r_full_f["Q"] @ (r_full_f["R"][int(o)] @ r_full_f["Q"][int(s)])))
        if p1 == p2:
            agree += 1

    aud = res["audit"]
    return {
        "seed": seed,
        **aud,
        "restore_state_diff": restore_state_diff,
        "restore_F_diff": restore_F_diff,
        "refine_err_cf": err_cf,
        "refine_err_fu": err_fu,
        "refine_ratio": refine_ratio,
        "refine_pred_agree": agree / max(1, len(world.held_edges)),
    }


def _worker_gate1_conformal(seed: int) -> Dict[str, Any]:
    world = make_open_window_world(seed=seed, frac_lie=0.25)
    params = ConformalParams(steps=7000, R_batch=2)
    rng_init = np.random.default_rng(seed + 1000)
    st0 = init_conformal_state(rng_init, 2, world.W, world.M_op)
    K0 = np.full((2, len(world.obs_edges)), params.k0, dtype=np.float64)

    res = run_conformal_sl2(
        world.W, world.M_op, world.obs_edges, params, mode="live_conf_sl2", seed=seed + 100,
        init_state=st0, init_K=K0, record_audit=True,
    )
    # Genuine zero-step literal snapshot restoration through NPZ round-trip
    snap_loaded = _roundtrip_npz({
        "x": res["x_all"], "y": res["y_all"], "lam": res["lam_all"], "bt": res["bt_all"], "K": res["K_all"],
    })
    p_zero = ConformalParams(steps=0, R_batch=2)
    rest = run_conformal_sl2(
        world.W, world.M_op, world.obs_edges, p_zero, mode="live_conf_sl2",
        init_state=(snap_loaded["x"], snap_loaded["y"], snap_loaded["lam"], snap_loaded["bt"]),
        init_K=snap_loaded["K"],
    )
    restore_state_diff = float(
        max(
            np.max(np.abs(rest["x_all"] - res["x_all"])),
            np.max(np.abs(rest["y_all"] - res["y_all"])),
            np.max(np.abs(rest["lam_all"] - res["lam_all"])),
            np.max(np.abs(rest["bt_all"] - res["bt_all"])),
            np.max(np.abs(rest["K_all"] - res["K_all"])),
        )
    )
    restore_F_diff = float(np.max(np.abs(rest["F_all"] - res["F_all"])))

    # dt -> dt/2 -> dt/4 RK2 convergence on identical initial state over T = 5.0 (500 / 1000 / 2000 steps)
    st0_1 = tuple(a[:1].copy() for a in st0)
    K0_1 = K0[:1].copy()
    p_c = ConformalParams(dt=0.010, steps=500, R_batch=1)
    p_f = ConformalParams(dt=0.005, steps=1000, R_batch=1)
    p_u = ConformalParams(dt=0.0025, steps=2000, R_batch=1)
    r_c = run_conformal_sl2(world.W, world.M_op, world.obs_edges, p_c, init_state=st0_1, init_K=K0_1)
    r_f = run_conformal_sl2(world.W, world.M_op, world.obs_edges, p_f, init_state=st0_1, init_K=K0_1)
    r_u = run_conformal_sl2(world.W, world.M_op, world.obs_edges, p_u, init_state=st0_1, init_K=K0_1)
    err_cf = float(
        np.linalg.norm(r_c["x"] - r_f["x"])
        + np.linalg.norm(r_c["y"] - r_f["y"])
        + np.linalg.norm(r_c["lam"] - r_f["lam"])
        + np.linalg.norm(r_c["bt"] - r_f["bt"])
        + np.linalg.norm(r_c["K"] - r_f["K"])
    )
    err_fu = float(
        np.linalg.norm(r_f["x"] - r_u["x"])
        + np.linalg.norm(r_f["y"] - r_u["y"])
        + np.linalg.norm(r_f["lam"] - r_u["lam"])
        + np.linalg.norm(r_f["bt"] - r_u["bt"])
        + np.linalg.norm(r_f["K"] - r_u["K"])
    )
    refine_ratio = err_fu / max(err_cf, 1e-15)

    b_idx = int(res["best_idx"])
    st_b = tuple(a[b_idx : b_idx + 1].copy() for a in st0)
    p_full_f = ConformalParams(dt=0.005, steps=14000, R_batch=1)
    r_full_f = run_conformal_sl2(
        world.W, world.M_op, world.obs_edges, p_full_f,
        init_state=st_b, init_K=K0[b_idx : b_idx + 1],
    )
    agree = 0
    for s, _d, o in world.held_edges:
        o_i = int(o)
        p1 = int(np.argmin(np.abs(res["x"] - (math.exp(float(res["lam"][o_i])) * float(res["x"][int(s)]) + float(res["b"][o_i])))))
        p2 = int(np.argmin(np.abs(r_full_f["x"] - (math.exp(float(r_full_f["lam"][o_i])) * float(r_full_f["x"][int(s)]) + float(r_full_f["b"][o_i])))))
        if p1 == p2:
            agree += 1

    aud = res["audit"]
    return {
        "seed": seed,
        **aud,
        "restore_state_diff": restore_state_diff,
        "restore_F_diff": restore_F_diff,
        "refine_err_cf": err_cf,
        "refine_err_fu": err_fu,
        "refine_ratio": refine_ratio,
        "refine_pred_agree": agree / max(1, len(world.held_edges)),
    }


def _worker_gate2_clean(seed: int) -> Dict[str, Any]:
    world = make_primorial30_world(seed=seed, frac_lie=0.0)
    params = CompactParams(steps=2600, R_batch=6)
    row: Dict[str, Any] = {"seed": seed}
    for arm in ("live_infonce", "live_nematic", "live_nematic_strong", "frozen_k_infonce", "abelian_so2_infonce"):
        res = run_compact_so(30, 3, 8, world.obs_edges, params, mode=arm, seed=seed + 100)
        h, c, mc = _eval_compact_preds(res["Q"], res["R"], world.held_edges, world.comp_edges)
        row[f"{arm}_held"] = h
        row[f"{arm}_comp"] = c
        row[f"{arm}_max_cos"] = mc
    return row


def _worker_gate2_corrupt(seed: int) -> Dict[str, Any]:
    world = make_primorial30_world(seed=seed, frac_lie=0.20)
    params = CompactParams(steps=2600, R_batch=6)
    row: Dict[str, Any] = {"seed": seed}
    for arm in (
        "live_infonce",
        "live_infonce_soft_clr",
        "live_nematic",
        "live_nematic_strong",
        "frozen_k_infonce",
        "ungated_clr_infonce",
        "abelian_so2_infonce",
    ):
        res = run_compact_so(30, 3, 8, world.obs_edges, params, mode=arm, seed=seed + 100)
        h, c, mc = _eval_compact_preds(res["Q"], res["R"], world.held_edges, world.comp_edges)
        row[f"{arm}_held"] = h
        row[f"{arm}_comp"] = c
        row[f"{arm}_max_cos"] = mc
        row[f"{arm}_wr"] = _eval_wr(res["K"], world.is_lie)
    for loss_name in ("huber", "tukey"):
        res = run_compact_m_estimator_flow(30, 3, 8, world.obs_edges, params, loss=loss_name, seed=seed + 100)
        h, c, mc = _eval_compact_preds(res["Q"], res["R"], world.held_edges, world.comp_edges)
        row[f"{loss_name}_flow_infonce_held"] = h
        row[f"{loss_name}_flow_infonce_comp"] = c
        row[f"{loss_name}_flow_infonce_max_cos"] = mc
        row[f"{loss_name}_flow_infonce_wr"] = _eval_wr(res["K"], world.is_lie)
    res_irls = run_huber_irls_procrustes(30, 3, 8, world.obs_edges, R_batch=6, seed=seed + 100)
    h, c, mc = _eval_compact_preds(res_irls["Q"], res_irls["R"], world.held_edges, world.comp_edges)
    row["huber_irls_procrustes_held"] = h
    row["huber_irls_procrustes_comp"] = c
    row["huber_irls_procrustes_max_cos"] = mc
    tbl = run_transition_table(30, 3, world.obs_edges, world.held_edges, world.comp_edges)
    row["transition_table_held"] = tbl["held_acc"]
    row["transition_table_comp"] = tbl["comp_acc"]
    return row


def _worker_gate3_spawn(seed: int) -> Dict[str, Any]:
    world = make_spawn_z6_to_z30_world(seed=seed)
    p6 = CompactParams(steps=1200, R_batch=6)
    p30 = CompactParams(steps=2800, R_batch=8)

    # Stage 1: settle Z_6 in SO(4)
    res6 = run_compact_so(6, 2, 4, world.edges6, p6, mode="live_infonce", seed=seed + 100)
    Q6 = res6["Q"]
    R6 = res6["R"]
    pr6, _v6, ex6 = eval_compact_observables(Q6, beta=p6.beta, gd=p6.gd)

    # Stage 2: Prime p=5 arrives -> 5-fold fiber lift onto Z_30 vertices
    Q30_lift = Q6[world.q_map]  # exact 5-fold fiber lift
    pr_lift, _vl, ex_lift = eval_compact_observables(Q30_lift, beta=p6.beta, gd=p6.gd)
    delta_pr = pr_lift - pr6
    delta_ex = ex_lift - ex6
    theory_jump = (p6.gd / p6.beta) * math.log(5.0)
    infonce_trig = bool(delta_ex > SPAWN_THRESHOLD)
    nematic_trig = bool(abs(delta_pr) > SPAWN_THRESHOLD)

    rng = np.random.default_rng(seed + 200)
    R_b = p30.R_batch
    G_pre = Q30_lift @ Q30_lift.T
    # Equal data-derived Z_6 quotient operators fitted purely from observed Stage-2 transitions (no hardcoded 7 == 1 mod 6)
    R_quot = _fit_quotient_ops(Q6, world.q_map, world.obs30, 3)

    # Prepared D=4 -> D=8 warm-spawn initial state (uses R_quot on :4,:4)
    Q_new = rng.normal(0.0, 1.0, size=(R_b, 30, 4))
    Q_new /= np.linalg.norm(Q_new, axis=2, keepdims=True)
    Q8_init = np.zeros((R_b, 30, 8), dtype=np.float64)
    Q8_init[:, :, :4] = math.sqrt(0.5) * Q30_lift[None, :, :]
    Q8_init[:, :, 4:] = math.sqrt(0.5) * Q_new
    R8_init = np.zeros((R_b, 3, 8, 8), dtype=np.float64)
    U_new = random_so_batch(rng, R_b, 3, 4, abelian=False)
    for b in range(R_b):
        for a in range(3):
            R8_init[b, a, :4, :4] = R_quot[a]
            R8_init[b, a, 4:, 4:] = U_new[b, a]

    # Prepared D=4 fixed-dimension initial state (bit-identical inherited R_quot!)
    Q4_init = Q30_lift[None, :, :] + rng.normal(0.0, 0.05, size=(R_b, 30, 4))
    Q4_init /= np.linalg.norm(Q4_init, axis=2, keepdims=True)
    R4_init = np.broadcast_to(R_quot[None, :, :, :], (R_b, 3, 4, 4)).copy()
    if not np.array_equal(R8_init[:, :, :4, :4], R4_init):
        raise RuntimeError("Gate 3 inherited operator mismatch between D=4->8 and D=4 arms")

    cache_d8: Optional[Tuple[float, float, float]] = None
    cache_d4: Optional[Tuple[float, float, float]] = None

    def _eval_branch(do_spawn: bool) -> Tuple[float, float, float]:
        nonlocal cache_d8, cache_d4
        if do_spawn:
            if cache_d8 is None:
                res_sp = run_compact_so(
                    30, 3, 8, world.obs30, p30, mode="live_infonce", seed=seed + 300,
                    init_Q=Q8_init, init_R=R8_init,
                )
                h, _, mc = _eval_compact_preds(res_sp["Q"], res_sp["R"], world.held30, np.empty((0, 2), dtype=np.int64))
                ret = _safe_corr(G_pre, res_sp["Q"][:, :4] @ res_sp["Q"][:, :4].T)
                cache_d8 = (h, mc, ret)
            return cache_d8
        else:
            if cache_d4 is None:
                res_d4 = run_compact_so(
                    30, 3, 4, world.obs30, p30, mode="live_infonce", seed=seed + 400,
                    init_Q=Q4_init, init_R=R4_init,
                )
                h, _, mc = _eval_compact_preds(res_d4["Q"], res_d4["R"], world.held30, np.empty((0, 2), dtype=np.int64))
                ret = _safe_corr(G_pre, res_d4["Q"] @ res_d4["Q"].T)
                cache_d4 = (h, mc, ret)
            return cache_d4

    # Arm 1: InfoNCE-gated online growth (genuinely wired to infonce_trig)
    h_spawn, mc_spawn, retain_spawn = _eval_branch(infonce_trig)
    # Arm 2: frozen_dim_d4 (always stays D=4, identical inherited R_quot)
    h_d4, _, _ = _eval_branch(False)
    # Arm 3: nematic_trigger_ablation (genuinely wired to nematic_trig)
    h_nem_trig, _, _ = _eval_branch(nematic_trig)

    # Arm 4: cold_start_d8 (forgets Z_6 and initializes fresh random D=8)
    res_cold = run_compact_so(30, 3, 8, world.obs30, p30, mode="live_infonce", seed=seed + 500)
    h_cold, _, _ = _eval_compact_preds(res_cold["Q"], res_cold["R"], world.held30, np.empty((0, 2), dtype=np.int64))
    retain_cold = _safe_corr(G_pre, res_cold["Q"][:, :4] @ res_cold["Q"][:, :4].T)

    return {
        "seed": seed,
        "pr6": pr6,
        "pr_lift": pr_lift,
        "delta_pr": delta_pr,
        "delta_infonce": delta_ex,
        "theory_infonce_jump": theory_jump,
        "delta_infonce_err": delta_ex - theory_jump,
        "infonce_triggered": infonce_trig,
        "nematic_triggered": nematic_trig,
        "spawn_held": h_spawn,
        "spawn_max_cos": mc_spawn,
        "spawn_z6_retain_r": retain_spawn,
        "frozen_d4_held": h_d4,
        "nematic_trig_held": h_nem_trig,
        "cold_d8_held": h_cold,
        "cold_d8_z6_retain_r": retain_cold,
    }


def _worker_gate4_clean(seed: int) -> Dict[str, Any]:
    world = make_open_window_world(seed=seed, frac_lie=0.0)
    params = ConformalParams(steps=7000, R_batch=8)
    res = run_conformal_sl2(world.W, world.M_op, world.obs_edges, params, mode="live_conf_sl2", seed=seed + 100)
    m = _eval_open_window(res["x"], res["y"], res["lam"], res["b"], res["K"], world)
    return {
        "seed": seed,
        "live_held": m["held"],
        "live_held_mult": m["held_mult"],
        "live_comp": m["comp"],
        "live_ord": m["ord"],
        "live_lam_err": m["lam_err"],
        "live_lam_prime_err": m["lam_prime_err"],
        "live_zero_spread_units": m["zero_spread_units"],
        "live_n_hat_mae": m["n_hat_mae"],
        "live_max_y": m["max_y"],
        "lam_vec": res["lam"].tolist(),
    }


def _worker_gate45_corrupt(seed: int) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, np.ndarray]]:
    world = make_open_window_world(seed=seed, frac_lie=0.25)
    params = ConformalParams(steps=7000, R_batch=8)
    row4: Dict[str, Any] = {"seed": seed}

    # Primary living 2D conformal SL(2, R)
    res_live = run_conformal_sl2(world.W, world.M_op, world.obs_edges, params, mode="live_conf_sl2", seed=seed + 100)
    ml = _eval_open_window(res_live["x"], res_live["y"], res_live["lam"], res_live["b"], res_live["K"], world)
    for k, v in ml.items():
        row4[f"live_{k}"] = v
    row4["live_lam_vec"] = res_live["lam"].tolist()

    # Matched physics controls
    for arm, pfx in (
        ("frozen_k_sl2", "frozen_k"),
        ("ungated_clr_sl2", "ungated_clr"),
        ("mult_only_no_s", "mult_only"),
    ):
        res_a = run_conformal_sl2(world.W, world.M_op, world.obs_edges, params, mode=arm, seed=seed + 100)
        lie_ov = world.is_lie[world.obs_edges[:, 2] >= 3] if arm == "mult_only_no_s" else None
        ma = _eval_open_window(res_a["x"], res_a["y"], res_a["lam"], res_a["b"], res_a["K"], world, is_lie_override=lie_ov)
        for k, v in ma.items():
            row4[f"{pfx}_{k}"] = v

    # Compact SO(8) Gap-1 obstruction ablation (commensurate predictive endpoints!)
    res_so8 = run_compact_so8_open(world.W, world.M_op, world.obs_edges, seed=seed + 100)
    so8_ok = 0
    so8_mult_ok = 0
    so8_mult_tot = 0
    for s, d, o in world.held_edges:
        o_i = int(o)
        hit = int(np.argmax(res_so8["Q"] @ (res_so8["R"][o_i] @ res_so8["Q"][int(s)]))) == int(d)
        if hit:
            so8_ok += 1
        if o_i >= 3:
            so8_mult_tot += 1
            if hit:
                so8_mult_ok += 1
    so8_comp_ok = sum(
        1 for s, d, oa, ob in world.comp_edges
        if int(np.argmax(res_so8["Q"] @ (res_so8["R"][int(oa)] @ (res_so8["R"][int(ob)] @ res_so8["Q"][int(s)])))) == int(d)
    )
    row4["compact_so8_held"] = so8_ok / max(1, len(world.held_edges))
    row4["compact_so8_held_mult"] = so8_mult_ok / max(1, so8_mult_tot)
    row4["compact_so8_comp"] = so8_comp_ok / max(1, len(world.comp_edges))
    row4["compact_so8_log_det_max_err"] = float(np.max(np.abs(res_so8["lam"] - world.lam_targets)))

    # Robust static M-estimator conformal flows (dK/dt = 0)
    for loss_name in ("huber", "tukey"):
        res_m = run_conformal_m_estimator_flow(world.W, world.M_op, world.obs_edges, params, loss=loss_name, seed=seed + 100)
        mm = _eval_open_window(res_m["x"], res_m["y"], res_m["lam"], res_m["b"], res_m["K"], world)
        for k, v in mm.items():
            row4[f"{loss_name}_sl2_{k}"] = v

    # Classical IRLS affine baseline
    res_irls = run_irls_aff(world.W, world.M_op, world.obs_edges, R_batch=8, seed=seed + 100)
    mi = _eval_open_window(res_irls["x"], res_irls["y"], res_irls["lam"], res_irls["b"], res_irls["K"], world)
    for k, v in mi.items():
        row4[f"irls_aff_{k}"] = v

    # ------------------------------------------------------------------
    # GATE 5: Matched Causal Bond-Memory Fork (identical fresh state!)
    # ------------------------------------------------------------------
    K_settled = res_live["K"].copy()
    # Genuine zero-step literal snapshot restoration through NPZ round-trip
    snap5 = _roundtrip_npz({
        "x": res_live["x"][None], "y": res_live["y"][None],
        "lam": res_live["lam"][None], "bt": res_live["bt"][None], "K": K_settled[None],
    })
    rest5 = run_conformal_sl2(
        world.W, world.M_op, world.obs_edges, ConformalParams(steps=0, R_batch=1), mode="live_conf_sl2",
        init_state=(snap5["x"], snap5["y"], snap5["lam"], snap5["bt"]), init_K=snap5["K"],
    )
    restore5_state_diff = float(
        max(
            np.max(np.abs(rest5["x"] - res_live["x"])),
            np.max(np.abs(rest5["y"] - res_live["y"])),
            np.max(np.abs(rest5["lam"] - res_live["lam"])),
            np.max(np.abs(rest5["bt"] - res_live["bt"])),
            np.max(np.abs(rest5["K"] - K_settled)),
        )
    )
    restore_F_diff = float(abs(float(rest5["F"]) - float(res_live["F"])))

    rng_fork = np.random.default_rng(seed + 500000)
    fresh_state = init_conformal_state(rng_fork, params.R_batch, world.W, world.M_op)
    K_scrambled = K_settled[rng_fork.permutation(len(K_settled))]

    res_pres = run_conformal_sl2(
        world.W, world.M_op, world.obs_edges, params, mode="preserved_k_held",
        init_state=fresh_state, init_K=K_settled,
    )
    res_scram = run_conformal_sl2(
        world.W, world.M_op, world.obs_edges, params, mode="scrambled_k_held",
        init_state=fresh_state, init_K=K_scrambled,
    )
    res_lfork = run_conformal_sl2(
        world.W, world.M_op, world.obs_edges, params, mode="live_fork",
        init_state=fresh_state, init_K=K_settled,
    )
    mp = _eval_open_window(res_pres["x"], res_pres["y"], res_pres["lam"], res_pres["b"], res_pres["K"], world)
    ms = _eval_open_window(res_scram["x"], res_scram["y"], res_scram["lam"], res_scram["b"], res_scram["K"], world)
    mf = _eval_open_window(res_lfork["x"], res_lfork["y"], res_lfork["lam"], res_lfork["b"], res_lfork["K"], world)

    row5: Dict[str, Any] = {
        "seed": seed,
        "restore_state_diff": restore5_state_diff,
        "restore_F_diff": restore_F_diff,
        "preserved_held": mp["held"],
        "preserved_ord": mp["ord"],
        "preserved_lam_err": mp["lam_err"],
        "scrambled_held": ms["held"],
        "scrambled_ord": ms["ord"],
        "scrambled_lam_err": ms["lam_err"],
        "live_fork_held": mf["held"],
        "live_fork_ord": mf["ord"],
        "live_fork_lam_err": mf["lam_err"],
    }
    arrs = {
        f"g4_s{seed}_x": res_live["x"],
        f"g4_s{seed}_y": res_live["y"],
        f"g4_s{seed}_lam": res_live["lam"],
        f"g4_s{seed}_K": res_live["K"],
    }
    return row4, row5, arrs


def _eval_adelic_res(res: Dict[str, np.ndarray], world) -> Dict[str, float]:
    x = res["x"]
    lam = res["lam"]
    b = res["b"]
    Q = res["Q"]
    R = res["R"]
    lam_err = float(np.max(np.abs(lam - world.lam_targets)))
    u0s = [
        -float(b[k]) / (math.exp(float(lam[k])) - 1.0)
        for k in range(3, 6)
        if abs(math.exp(float(lam[k])) - 1.0) > 1e-2
    ]
    u0 = float(np.median(u0s)) if u0s else 0.0
    step_b = float(b[0]) if abs(float(b[0])) > 1e-6 else 1.0
    n_hat = (x[world.perm] - u0) / step_b
    W = world.W
    ord_ok = sum(1 for i in range(W) for j in range(i + 1, W) if n_hat[i] < n_hat[j])
    ord_acc = ord_ok / (W * (W - 1) // 2)

    arch_held = np.concatenate([world.sh_held, world.ar_held], axis=0)
    arch_ok = sum(
        1 for s, d, o in arch_held
        if int(np.argmin(np.abs(x - (math.exp(float(lam[int(o)])) * float(x[int(s)]) + float(b[int(o)]))))) == int(d)
    )
    fin_held = np.concatenate([world.sh_held, world.fi_held], axis=0)
    fin_ok = sum(
        1 for s, d, o in fin_held
        if int(np.argmax(Q @ (R[int(o)] @ Q[int(s)]))) == int(d)
    )
    G = Q @ Q.T
    np.fill_diagonal(G, -2.0)

    # Held-out Archimedean multiplicative log-ratio self-consistency
    lr_errs = []
    for s, d, o in world.ar_held:
        ns = (float(x[int(s)]) - u0) / step_b
        nd = (float(x[int(d)]) - u0) / step_b
        if ns > 1e-3 and nd > 1e-3:
            lr_errs.append(abs(math.log(nd / ns) - float(lam[int(o)])))
    adelic_lr_err = float(np.mean(lr_errs)) if lr_errs else float("inf")
    if not math.isfinite(adelic_lr_err):
        adelic_lr_err = 10.0

    return {
        "arch_held": arch_ok / max(1, len(arch_held)),
        "fin_held": fin_ok / max(1, len(fin_held)),
        "ord": ord_acc,
        "lam_err": lam_err,
        "max_cos": float(np.max(G)),
        "w_sh": _eval_wr(res["K_sh"], world.sh_is_lie),
        "adelic_log_ratio_err": adelic_lr_err,
        "adelic_log_ratio_n_valid": int(len(lr_errs)),
    }


def _worker_gate6_adelic(seed: int) -> Dict[str, Any]:
    world = make_adelic_world(seed=seed, frac_lie=0.20)
    params = AdelicParams(steps=6000, R_batch=6)
    row: Dict[str, Any] = {"seed": seed}
    for mode, pfx in (
        ("live_adelic", "live"),
        ("frozen_k_adelic", "frozen"),
        ("decoupled_places", "decoupled"),
    ):
        res = run_adelic_crystal(world.W, world.sh_edges, world.ar_edges, world.fi_edges, params, mode=mode, seed=seed + 100)
        m = _eval_adelic_res(res, world)
        for k, v in m.items():
            row[f"{pfx}_{k}"] = v
    return row


def _run_pool(fn, items: Sequence, workers: int) -> List[Any]:
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ProcessPoolExecutor(max_workers=min(workers, len(items))) as pool:
        return list(pool.map(fn, items))


def execute_suite(mode: str, workers: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    assert_disjoint_splits()
    if mode == "smoke":
        g1c_seeds = DEV_SEEDS[:1]
        g1a_seeds = DEV_SEEDS[1:2]
        g2cl_seeds = DEV_SEEDS[:2]
        g2co_seeds = DEV_SEEDS[:2]
        g3_seeds = DEV_SEEDS[:2]
        g4cl_seeds = DEV_SEEDS[:2]
        g45_seeds = DEV_SEEDS[:2]
        g6_seeds = DEV_SEEDS[:2]
    else:
        g1c_seeds = GATE1_COMPACT_SEEDS
        g1a_seeds = GATE1_CONFORMAL_SEEDS
        g2cl_seeds = GATE2_CLEAN_SEEDS
        g2co_seeds = GATE2_CORRUPT_SEEDS
        g3_seeds = GATE3_SPAWN_SEEDS
        g4cl_seeds = GATE4_CLEAN_SEEDS
        g45_seeds = GATE45_CORRUPT_SEEDS
        g6_seeds = GATE6_ADELIC_SEEDS

    t_stage = time.perf_counter()
    g1_compact = _run_pool(_worker_gate1_compact, g1c_seeds, workers)
    g1_conformal = _run_pool(_worker_gate1_conformal, g1a_seeds, workers)
    print(f"  [Gate 1] done in {time.perf_counter() - t_stage:.1f}s", flush=True)
    t_stage = time.perf_counter()
    g2_clean = _run_pool(_worker_gate2_clean, g2cl_seeds, workers)
    g2_corrupt = _run_pool(_worker_gate2_corrupt, g2co_seeds, workers)
    print(f"  [Gate 2] done in {time.perf_counter() - t_stage:.1f}s", flush=True)
    t_stage = time.perf_counter()
    g3_spawn = _run_pool(_worker_gate3_spawn, g3_seeds, workers)
    print(f"  [Gate 3] done in {time.perf_counter() - t_stage:.1f}s", flush=True)
    t_stage = time.perf_counter()
    g4_clean = _run_pool(_worker_gate4_clean, g4cl_seeds, workers)
    g45_out = _run_pool(_worker_gate45_corrupt, g45_seeds, workers)
    print(f"  [Gate 4 & 5] done in {time.perf_counter() - t_stage:.1f}s", flush=True)
    g4_corrupt = [x[0] for x in g45_out]
    g5_fork = [x[1] for x in g45_out]
    arrays: Dict[str, np.ndarray] = {}
    for _, _, a_dict in g45_out:
        arrays.update(a_dict)
    t_stage = time.perf_counter()
    g6_adelic = _run_pool(_worker_gate6_adelic, g6_seeds, workers)
    print(f"  [Gate 6] done in {time.perf_counter() - t_stage:.1f}s", flush=True)

    raw = {
        "schema_version": "r-x11-v1",
        "mode": mode,
        "gate1_compact": sorted(g1_compact, key=lambda r: r["seed"]),
        "gate1_conformal": sorted(g1_conformal, key=lambda r: r["seed"]),
        "gate2_clean": sorted(g2_clean, key=lambda r: r["seed"]),
        "gate2_corrupt": sorted(g2_corrupt, key=lambda r: r["seed"]),
        "gate3_spawn": sorted(g3_spawn, key=lambda r: r["seed"]),
        "gate4_clean": sorted(g4_clean, key=lambda r: r["seed"]),
        "gate4_corrupt": sorted(g4_corrupt, key=lambda r: r["seed"]),
        "gate5_fork": sorted(g5_fork, key=lambda r: r["seed"]),
        "gate6_adelic": sorted(g6_adelic, key=lambda r: r["seed"]),
    }
    return raw, arrays


def write_deterministic_archive(
    out_dir: Path,
    raw: Dict[str, Any],
    verdict: Dict[str, Any],
    arrays: Dict[str, np.ndarray],
    git_head: str,
    bundle_digests: Dict[str, str],
    bundle_sha: str,
    wall_s: float,
    peak_rss_mb: float,
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema_version": "r-x11-v1",
        "overall_pass": verdict["overall_pass"],
        "gates_passed": verdict["gates_passed"],
        "gates_total": verdict["gates_total"],
        "gate_pass": {k: v["pass"] for k, v in verdict["gates"].items()},
        "git_head": git_head,
        "pre_run_bundle_sha256": bundle_sha,
        "lean_receipt_sha256": bundle_digests["experiments/geometry_of_number/prime_tower_proof/receipt.json"],
    }

    (out_dir / "raw_results.json").write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n")
    (out_dir / "verdict.json").write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    # Deterministic sorted npz write
    sorted_arrs = {k: arrays[k] for k in sorted(arrays.keys())}
    np.savez(out_dir / "raw_arrays.npz", **sorted_arrs)

    file_hashes = {name: _sha256_file(out_dir / name) for name in DETERMINISTIC_FILES}
    manifest = {
        "schema_version": "r-x11-v1",
        "git_head": git_head,
        "pre_run_bundle_sha256": bundle_sha,
        "lean_receipt_sha256": bundle_digests["experiments/geometry_of_number/prime_tower_proof/receipt.json"],
        "bundle_digests": bundle_digests,
        "output_digests": file_hashes,
        "params": {
            "compact": dataclasses.asdict(CompactParams()),
            "conformal": dataclasses.asdict(ConformalParams()),
            "adelic": dataclasses.asdict(AdelicParams()),
        },
        "seed_counts": {
            "gate1_compact": len(raw["gate1_compact"]),
            "gate1_conformal": len(raw["gate1_conformal"]),
            "gate2_clean": len(raw["gate2_clean"]),
            "gate2_corrupt": len(raw["gate2_corrupt"]),
            "gate3_spawn": len(raw["gate3_spawn"]),
            "gate4_clean": len(raw["gate4_clean"]),
            "gate4_corrupt": len(raw["gate4_corrupt"]),
            "gate5_fork": len(raw["gate5_fork"]),
            "gate6_adelic": len(raw["gate6_adelic"]),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    receipt_lines = [f"{file_hashes[name]}  {name}" for name in DETERMINISTIC_FILES]
    receipt_lines.append(f"{_sha256_file(out_dir / 'manifest.json')}  manifest.json")
    (out_dir / "receipts.sha256").write_text("\n".join(receipt_lines) + "\n")

    # Separate non-deterministic runtime telemetry (excluded from deterministic replay hash)
    telemetry = {
        "wall_seconds": round(wall_s, 3),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
    }
    (out_dir / "runtime_telemetry.json").write_text(json.dumps(telemetry, indent=2, sort_keys=True) + "\n")
    return file_hashes


def verify_replay_pin(repo_root: Path, expected_dir: Path) -> Dict[str, Any]:
    exp_manifest = json.loads((expected_dir / "manifest.json").read_text())
    head, clean, porcelain = git_head_and_clean(repo_root)
    if not clean:
        raise RuntimeError(f"Replay requires a clean Git working tree:\n{porcelain}")
    exp_head = exp_manifest["git_head"]
    rc = subprocess.run(
        ["git", "-C", str(repo_root), "merge-base", "--is-ancestor", exp_head, head],
        check=False,
    ).returncode
    if rc != 0:
        raise RuntimeError(f"Current HEAD {head} is not equal to or descendant of archived pin {exp_head}")
    code_diff = subprocess.check_output(
        [
            "git", "-C", str(repo_root), "diff", f"{exp_head}..{head}", "--",
            "experiments/geometry_of_number/prime_tower",
            "experiments/geometry_of_number/prime_tower_proof",
        ]
    ).decode().strip()
    if code_diff:
        raise RuntimeError(f"Experiment or proof sources changed between archived pin {exp_head} and HEAD {head}")
    _, cur_bundle_sha = compute_bundle_digests(repo_root)
    if cur_bundle_sha != exp_manifest["pre_run_bundle_sha256"]:
        raise RuntimeError(
            f"Bundle SHA mismatch: {cur_bundle_sha} != {exp_manifest['pre_run_bundle_sha256']}"
        )
    return exp_manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment R-X11 Runner & Replay Verifier")
    ap.add_argument("--mode", choices=("smoke", "production", "replay"), required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--expected", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    bundle_digests, bundle_sha = compute_bundle_digests(REPO_ROOT)
    head, clean, porcelain = git_head_and_clean(REPO_ROOT)

    if args.mode == "smoke":
        if args.out is None:
            raise ValueError("--out is required for smoke mode (never writes into production archive)")
        if args.out.resolve() == DEFAULT_OUT.resolve():
            raise ValueError("Smoke mode refuses to overwrite the production archive directory")
        t0 = time.perf_counter()
        raw, arrays = execute_suite("smoke", workers=args.workers)
        verdict = evaluate_all_gates(raw)
        wall_s = time.perf_counter() - t0
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
        write_deterministic_archive(args.out, raw, verdict, arrays, head, bundle_digests, bundle_sha, wall_s, rss_mb)
        print(f"SMOKE DONE in {wall_s:.1f}s | gates={verdict['gates_passed']}/{verdict['gates_total']} | out={args.out}")
        return

    if args.mode == "production":
        if not clean:
            raise RuntimeError(f"Production confirmatory run requires a clean Git working tree:\n{porcelain}")
        out_dir = args.out if args.out is not None else DEFAULT_OUT
        t0 = time.perf_counter()
        raw, arrays = execute_suite("production", workers=args.workers)
        verdict = evaluate_all_gates(raw)
        wall_s = time.perf_counter() - t0
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
        hashes = write_deterministic_archive(out_dir, raw, verdict, arrays, head, bundle_digests, bundle_sha, wall_s, rss_mb)
        print(
            f"PRODUCTION DONE in {wall_s:.1f}s | overall_pass={verdict['overall_pass']} "
            f"({verdict['gates_passed']}/{verdict['gates_total']}) | git_head={head[:12]}"
        )
        for name, h in hashes.items():
            print(f"  {name}: {h}")
        return

    if args.mode == "replay":
        expected_dir = args.expected if args.expected is not None else DEFAULT_OUT
        exp_manifest = verify_replay_pin(REPO_ROOT, expected_dir)
        t0 = time.perf_counter()
        raw, arrays = execute_suite("production", workers=args.workers)
        verdict = evaluate_all_gates(raw)
        wall_s = time.perf_counter() - t0
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Use the archived pin git_head when reconstructing deterministic manifest/summary
            # (already verified identical code tree and bundle SHA256 against archived pin!)
            hashes = write_deterministic_archive(
                tmp_dir, raw, verdict, arrays, exp_manifest["git_head"], bundle_digests, bundle_sha, wall_s, rss_mb
            )
            for fname in (*DETERMINISTIC_FILES, "manifest.json", "receipts.sha256"):
                got = _sha256_file(tmp_dir / fname)
                exp = _sha256_file(expected_dir / fname)
                if got != exp:
                    raise RuntimeError(f"REPLAY MISMATCH on {fname}: got {got} != expected {exp}")
        print(
            f"REPLAY PASS (100% BIT-EXACT across all artifacts) in {wall_s:.1f}s | "
            f"pin={exp_manifest['git_head'][:12]} | bundle={bundle_sha[:12]}"
        )


if __name__ == "__main__":
    main()
