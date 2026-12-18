"""Pre-registered runner and bit-exact deterministic replay harness for Experiment R-X12."""
import os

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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DEFAULT_OUT = REPO_ROOT / "results" / "geometry_of_number" / "prime_tower_anneal"

if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from prime_tower_anneal.baselines import (
    run_compact_m_estimator_flow,
    run_compact_so8_open,
    run_conformal_m_estimator_flow,
    run_huber_irls_procrustes,
    run_irls_aff,
    run_transition_table,
)
from prime_tower_anneal.physics import (
    AdelicAnnealParams,
    CompactAnnealParams,
    ConformalAnnealParams,
    SpawnProductParams,
    eval_compact_observables,
    init_conformal_state,
    random_so_batch,
    run_adelic_crystal,
    run_compact_so,
    run_conformal_sl2,
    run_spawn_product_to_full,
)
from prime_tower_anneal.score import evaluate_all_gates
from prime_tower_anneal.worlds import (
    ALL_PRODUCTION_SEEDS,
    DEV_SEEDS,
    GATE1_COMPACT_SEEDS,
    GATE1_CONFORMAL_SEEDS,
    GATE1_SPAWN_SEEDS,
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
    "experiments/geometry_of_number/prime_tower_anneal/PROTOCOL.md",
    "experiments/geometry_of_number/prime_tower_anneal/__init__.py",
    "experiments/geometry_of_number/prime_tower_anneal/worlds.py",
    "experiments/geometry_of_number/prime_tower_anneal/physics.py",
    "experiments/geometry_of_number/prime_tower_anneal/baselines.py",
    "experiments/geometry_of_number/prime_tower_anneal/score.py",
    "experiments/geometry_of_number/prime_tower_anneal/run.py",
    "experiments/geometry_of_number/prime_tower_anneal_proof/PrimeTowerAnneal.lean",
    "experiments/geometry_of_number/prime_tower_anneal_proof/check.py",
    "experiments/geometry_of_number/prime_tower_anneal_proof/receipt.json",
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


def _sub_seed(world_seed: int, gate_tag: str, purpose: str) -> int:
    """Purpose-specific deterministic RNG seed stream (eliminates cross-gate seed reuse)."""
    digest = hashlib.sha256(f"rx12:{gate_tag}:{purpose}:{world_seed}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2 ** 31 - 1)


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
        if int(np.argmax(Q @ (R[int(o)] @ Q[int(s)]))) == int(d):
            h_ok += 1
    c_ok = 0
    for s, d in comp_edges:
        if int(np.argmax(Q @ (R[1] @ (R[2] @ Q[int(s)])))) == int(d):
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
    zero_spread_units = float((max(u0s) - min(u0s)) / max(abs(step_b), 1e-6)) if len(u0s) == 3 else float(world.W)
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
        hit = (int(np.argmin(np.abs(x - pred_x))) == int(d))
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
# PER-WORLD WORKER FUNCTIONS
# =============================================================================

def _worker_gate1_compact(seed: int) -> Dict[str, Any]:
    world = make_primorial30_world(seed=seed, frac_lie=0.20)
    params = CompactAnnealParams(steps=3200, R_batch=2, T_cool=44.8)
    rng_init = np.random.default_rng(_sub_seed(seed, "g1_compact", "init"))
    Q0 = rng_init.normal(0.0, 1.0, size=(2, 30, 8))
    Q0 /= np.linalg.norm(Q0, axis=2, keepdims=True)
    R0 = random_so_batch(rng_init, 2, 3, 8, abelian=False)
    K0 = np.full((2, len(world.obs_edges)), params.k0, dtype=np.float64)

    res = run_compact_so(
        30, 3, 8, world.obs_edges, params, mode="live_anneal", seed=_sub_seed(seed, "g1_compact", "solver"),
        init_Q=Q0, init_R=R0, init_K=K0, record_audit=True,
    )
    snap = _roundtrip_npz({"Q": res["Q_all"], "R": res["R_all"], "K": res["K_all"]})
    rest = run_compact_so(
        30, 3, 8, world.obs_edges, CompactAnnealParams(steps=0, R_batch=2, T_cool=0.0),
        mode="live_anneal", init_Q=snap["Q"], init_R=snap["R"], init_K=snap["K"],
        renormalize_init=False,
    )
    restore_state_diff = float(max(
        np.max(np.abs(rest["Q_all"] - res["Q_all"])),
        np.max(np.abs(rest["R_all"] - res["R_all"])),
        np.max(np.abs(rest["K_all"] - res["K_all"])),
    ))
    restore_F_diff = float(np.max(np.abs(rest["F_all"] - res["F_all"])))

    # RK2 dt -> dt/2 -> dt/4 over T = 8.0 with continuous physical T_cool = 4.0
    Q0_1, R0_1, K0_1 = Q0[:1].copy(), R0[:1].copy(), K0[:1].copy()
    r_c = run_compact_so(30, 3, 8, world.obs_edges, CompactAnnealParams(dt=0.04, steps=200, R_batch=1, T_cool=4.0), init_Q=Q0_1, init_R=R0_1, init_K=K0_1)
    r_f = run_compact_so(30, 3, 8, world.obs_edges, CompactAnnealParams(dt=0.02, steps=400, R_batch=1, T_cool=4.0), init_Q=Q0_1, init_R=R0_1, init_K=K0_1)
    r_u = run_compact_so(30, 3, 8, world.obs_edges, CompactAnnealParams(dt=0.01, steps=800, R_batch=1, T_cool=4.0), init_Q=Q0_1, init_R=R0_1, init_K=K0_1)
    err_cf = float(np.linalg.norm(r_c["Q"] - r_f["Q"]) + np.linalg.norm(r_c["R"] - r_f["R"]) + np.linalg.norm(r_c["K"] - r_f["K"]))
    err_fu = float(np.linalg.norm(r_f["Q"] - r_u["Q"]) + np.linalg.norm(r_f["R"] - r_u["R"]) + np.linalg.norm(r_f["K"] - r_u["K"]))
    refine_ratio = err_fu / max(err_cf, 1e-15)

    b_idx = int(res["best_idx"])
    r_full_f = run_compact_so(
        30, 3, 8, world.obs_edges, CompactAnnealParams(dt=0.02, steps=6400, R_batch=1, T_cool=44.8),
        init_Q=Q0[b_idx : b_idx + 1], init_R=R0[b_idx : b_idx + 1], init_K=K0[b_idx : b_idx + 1],
    )
    agree = sum(
        1 for s, _d, o in world.held_edges
        if int(np.argmax(res["Q"] @ (res["R"][int(o)] @ res["Q"][int(s)]))) ==
           int(np.argmax(r_full_f["Q"] @ (r_full_f["R"][int(o)] @ r_full_f["Q"][int(s)])))
    )
    return {
        "seed": seed,
        **res["audit"],
        "restore_state_diff": restore_state_diff,
        "restore_F_diff": restore_F_diff,
        "refine_err_cf": err_cf,
        "refine_err_fu": err_fu,
        "refine_ratio": refine_ratio,
        "refine_pred_agree": agree / max(1, len(world.held_edges)),
    }


def _worker_gate1_spawn(seed: int) -> Dict[str, Any]:
    world = make_spawn_z6_to_z30_world(seed=seed)
    res6 = run_compact_so(6, 2, 4, world.edges6, CompactAnnealParams(steps=1200, R_batch=4, anneal=False, k0=0.80), mode="rx11_unannealed", seed=_sub_seed(seed, "g1_spawn", "stage1"))
    Q6 = res6["Q"]
    Q30_lift = Q6[world.q_map]
    R_quot = _fit_quotient_ops(Q6, world.q_map, world.obs30, 3)

    rng = np.random.default_rng(_sub_seed(seed, "g1_spawn", "init"))
    Q_new = rng.normal(0.0, 1.0, size=(2, 30, 5))
    Q_new /= np.linalg.norm(Q_new, axis=2, keepdims=True)
    Q9_0 = np.zeros((2, 30, 9), dtype=np.float64)
    Q9_0[:, :, :4] = math.sqrt(0.5) * Q30_lift[None, :, :]
    Q9_0[:, :, 4:] = math.sqrt(0.5) * Q_new
    R9_0 = np.zeros((2, 3, 9, 9), dtype=np.float64)
    U_new = random_so_batch(rng, 2, 3, 5, abelian=False)
    for b in range(2):
        for a in range(3):
            R9_0[b, a, :4, :4] = R_quot[a]
            R9_0[b, a, 4:, 4:] = U_new[b, a]
    K0 = np.full((2, len(world.obs30)), 0.35, dtype=np.float64)

    params = SpawnProductParams(steps=3200, R_batch=2, T_rel=76.8)
    res = run_spawn_product_to_full(
        30, 3, 4, 5, world.obs30, params, init_Q=Q9_0, init_R=R9_0, init_K=K0,
        use_product_bundle=True, record_audit=True,
    )
    snap = _roundtrip_npz({"Q": res["Q_all"], "R": res["R_all"], "K": res["K_all"]})
    rest = run_spawn_product_to_full(
        30, 3, 4, 5, world.obs30, SpawnProductParams(steps=0, R_batch=2, T_rel=0.0),
        init_Q=snap["Q"], init_R=snap["R"], init_K=snap["K"],
        use_product_bundle=False, renormalize_init=False,
    )
    restore_state_diff = float(max(
        np.max(np.abs(rest["Q_all"] - res["Q_all"])),
        np.max(np.abs(rest["R_all"] - res["R_all"])),
        np.max(np.abs(rest["K_all"] - res["K_all"])),
    ))
    restore_F_diff = float(np.max(np.abs(rest["F_all"] - res["F_all"])))

    # RK2 dt -> dt/2 -> dt/4 over T = 8.0 spanning BOTH product phase [0, 4.0] and full release [4.0, 8.0]
    Q0_1, R0_1, K0_1 = Q9_0[:1].copy(), R9_0[:1].copy(), K0[:1].copy()
    r_c = run_spawn_product_to_full(30, 3, 4, 5, world.obs30, SpawnProductParams(dt=0.04, steps=200, R_batch=1, T_rel=4.0), Q0_1, R0_1, K0_1)
    r_f = run_spawn_product_to_full(30, 3, 4, 5, world.obs30, SpawnProductParams(dt=0.02, steps=400, R_batch=1, T_rel=4.0), Q0_1, R0_1, K0_1)
    r_u = run_spawn_product_to_full(30, 3, 4, 5, world.obs30, SpawnProductParams(dt=0.01, steps=800, R_batch=1, T_rel=4.0), Q0_1, R0_1, K0_1)
    err_cf = float(np.linalg.norm(r_c["Q"] - r_f["Q"]) + np.linalg.norm(r_c["R"] - r_f["R"]) + np.linalg.norm(r_c["K"] - r_f["K"]))
    err_fu = float(np.linalg.norm(r_f["Q"] - r_u["Q"]) + np.linalg.norm(r_f["R"] - r_u["R"]) + np.linalg.norm(r_f["K"] - r_u["K"]))
    refine_ratio = err_fu / max(err_cf, 1e-15)

    b_idx = int(res["best_idx"])
    r_full_f = run_spawn_product_to_full(
        30, 3, 4, 5, world.obs30, SpawnProductParams(dt=0.02, steps=6400, R_batch=1, T_rel=76.8),
        Q9_0[b_idx : b_idx + 1], R9_0[b_idx : b_idx + 1], K0[b_idx : b_idx + 1],
    )
    agree = sum(
        1 for s, _d, o in world.held30
        if int(np.argmax(res["Q"] @ (res["R"][int(o)] @ res["Q"][int(s)]))) ==
           int(np.argmax(r_full_f["Q"] @ (r_full_f["R"][int(o)] @ r_full_f["Q"][int(s)])))
    )
    return {
        "seed": seed,
        **res["audit"],
        "restore_state_diff": restore_state_diff,
        "restore_F_diff": restore_F_diff,
        "refine_err_cf": err_cf,
        "refine_err_fu": err_fu,
        "refine_ratio": refine_ratio,
        "refine_pred_agree": agree / max(1, len(world.held30)),
    }


def _worker_gate1_conformal(seed: int) -> Dict[str, Any]:
    world = make_open_window_world(seed=seed, frac_lie=0.25)
    params = ConformalAnnealParams(steps=7000, R_batch=2)
    rng_init = np.random.default_rng(_sub_seed(seed, "g1_conformal", "init"))
    st0 = init_conformal_state(rng_init, 2, world.W, world.M_op)
    K0 = np.full((2, len(world.obs_edges)), params.k0, dtype=np.float64)

    res = run_conformal_sl2(
        world.W, world.M_op, world.obs_edges, params, mode="live_conf_anneal", seed=_sub_seed(seed, "g1_conformal", "solver"),
        init_state=st0, init_K=K0, record_audit=True,
    )
    snap = _roundtrip_npz({
        "x": res["x_all"], "y": res["y_all"], "lam": res["lam_all"], "bt": res["bt_all"], "K": res["K_all"],
    })
    rest = run_conformal_sl2(
        world.W, world.M_op, world.obs_edges, ConformalAnnealParams(steps=0, R_batch=2, T_cool=0.0),
        mode="live_conf_anneal",
        init_state=(snap["x"], snap["y"], snap["lam"], snap["bt"]), init_K=snap["K"],
    )
    restore_state_diff = float(max(
        np.max(np.abs(rest["x_all"] - res["x_all"])),
        np.max(np.abs(rest["y_all"] - res["y_all"])),
        np.max(np.abs(rest["lam_all"] - res["lam_all"])),
        np.max(np.abs(rest["bt_all"] - res["bt_all"])),
        np.max(np.abs(rest["K_all"] - res["K_all"])),
    ))
    restore_F_diff = float(np.max(np.abs(rest["F_all"] - res["F_all"])))

    # RK2 dt -> dt/2 -> dt/4 over T = 5.0 spanning cooling [0, 2.5], CLR ramp [1.5, 3.0], post-cool [2.5, 5.0]
    st0_1 = tuple(a[:1].copy() for a in st0)
    K0_1 = K0[:1].copy()
    r_c = run_conformal_sl2(world.W, world.M_op, world.obs_edges, ConformalAnnealParams(dt=0.010, steps=500, R_batch=1, T_cool=2.5, T_k_start=1.5, T_k_span=1.5), init_state=st0_1, init_K=K0_1)
    r_f = run_conformal_sl2(world.W, world.M_op, world.obs_edges, ConformalAnnealParams(dt=0.005, steps=1000, R_batch=1, T_cool=2.5, T_k_start=1.5, T_k_span=1.5), init_state=st0_1, init_K=K0_1)
    r_u = run_conformal_sl2(world.W, world.M_op, world.obs_edges, ConformalAnnealParams(dt=0.0025, steps=2000, R_batch=1, T_cool=2.5, T_k_start=1.5, T_k_span=1.5), init_state=st0_1, init_K=K0_1)
    err_cf = float(
        np.linalg.norm(r_c["x"] - r_f["x"]) + np.linalg.norm(r_c["y"] - r_f["y"])
        + np.linalg.norm(r_c["lam"] - r_f["lam"]) + np.linalg.norm(r_c["bt"] - r_f["bt"])
        + np.linalg.norm(r_c["K"] - r_f["K"])
    )
    err_fu = float(
        np.linalg.norm(r_f["x"] - r_u["x"]) + np.linalg.norm(r_f["y"] - r_u["y"])
        + np.linalg.norm(r_f["lam"] - r_u["lam"]) + np.linalg.norm(r_f["bt"] - r_u["bt"])
        + np.linalg.norm(r_f["K"] - r_u["K"])
    )
    refine_ratio = err_fu / max(err_cf, 1e-15)

    b_idx = int(res["best_idx"])
    st_b = tuple(a[b_idx : b_idx + 1].copy() for a in st0)
    r_full_f = run_conformal_sl2(
        world.W, world.M_op, world.obs_edges, ConformalAnnealParams(dt=0.005, steps=14000, R_batch=1),
        init_state=st_b, init_K=K0[b_idx : b_idx + 1],
    )
    agree = 0
    for s, _d, o in world.held_edges:
        o_i = int(o)
        p1 = int(np.argmin(np.abs(res["x"] - (math.exp(float(res["lam"][o_i])) * float(res["x"][int(s)]) + float(res["b"][o_i])))))
        p2 = int(np.argmin(np.abs(r_full_f["x"] - (math.exp(float(r_full_f["lam"][o_i])) * float(r_full_f["x"][int(s)]) + float(r_full_f["b"][o_i])))))
        if p1 == p2:
            agree += 1
    return {
        "seed": seed,
        **res["audit"],
        "restore_state_diff": restore_state_diff,
        "restore_F_diff": restore_F_diff,
        "refine_err_cf": err_cf,
        "refine_err_fu": err_fu,
        "refine_ratio": refine_ratio,
        "refine_pred_agree": agree / max(1, len(world.held_edges)),
    }


def _worker_gate2_clean(seed: int) -> Dict[str, Any]:
    world = make_primorial30_world(seed=seed, frac_lie=0.0)
    params = CompactAnnealParams(steps=3200, R_batch=8)
    row: Dict[str, Any] = {"seed": seed}
    s_init = _sub_seed(seed, "g2_clean", "solver")
    for arm in ("live_anneal", "rx11_unannealed", "live_nematic", "frozen_k_anneal", "abelian_so2_anneal"):
        res = run_compact_so(30, 3, 8, world.obs_edges, params, mode=arm, seed=s_init)
        h, c, mc = _eval_compact_preds(res["Q"], res["R"], world.held_edges, world.comp_edges)
        row[f"{arm}_held"] = h
        row[f"{arm}_comp"] = c
        row[f"{arm}_max_cos"] = mc
    return row


def _worker_gate2_corrupt(seed: int) -> Dict[str, Any]:
    world = make_primorial30_world(seed=seed, frac_lie=0.20)
    params = CompactAnnealParams(steps=3200, R_batch=8)
    row: Dict[str, Any] = {"seed": seed}
    s_init = _sub_seed(seed, "g2_corrupt", "solver")
    for arm in (
        "live_anneal",
        "rx11_unannealed",
        "live_nematic",
        "frozen_k_anneal",
        "ungated_clr_anneal",
        "abelian_so2_anneal",
    ):
        res = run_compact_so(30, 3, 8, world.obs_edges, params, mode=arm, seed=s_init)
        h, c, mc = _eval_compact_preds(res["Q"], res["R"], world.held_edges, world.comp_edges)
        row[f"{arm}_held"] = h
        row[f"{arm}_comp"] = c
        row[f"{arm}_max_cos"] = mc
        row[f"{arm}_wr"] = _eval_wr(res["K"], world.is_lie)
    for loss_name in ("huber", "tukey"):
        res = run_compact_m_estimator_flow(30, 3, 8, world.obs_edges, params, loss=loss_name, seed=s_init)
        h, c, mc = _eval_compact_preds(res["Q"], res["R"], world.held_edges, world.comp_edges)
        row[f"{loss_name}_flow_held"] = h
        row[f"{loss_name}_flow_comp"] = c
        row[f"{loss_name}_flow_max_cos"] = mc
        row[f"{loss_name}_flow_wr"] = _eval_wr(res["K"], world.is_lie)
    res_irls = run_huber_irls_procrustes(30, 3, 8, world.obs_edges, R_batch=8, seed=s_init)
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
    p6 = CompactAnnealParams(steps=1200, R_batch=6, anneal=False, k0=0.80)
    p_sp = SpawnProductParams(steps=3200, R_batch=10, T_rel=76.8)
    R_b = p_sp.R_batch

    # Stage 1: settle Z_6 in SO(4)
    res6 = run_compact_so(6, 2, 4, world.edges6, p6, mode="rx11_unannealed", seed=_sub_seed(seed, "g3_spawn", "stage1"))
    Q6 = res6["Q"]
    pr6, _v6, ex6 = eval_compact_observables(Q6, beta=p6.beta, gd=p6.gd_cold)

    # Stage 2: Prime p=5 arrives -> 5-fold fiber lift onto Z_30 vertices (conditional on developmental lineage q_map)
    Q30_lift = Q6[world.q_map]
    pr_lift, _vl, ex_lift = eval_compact_observables(Q30_lift, beta=p6.beta, gd=p6.gd_cold)
    delta_pr = pr_lift - pr6
    delta_ex = ex_lift - ex6
    theory_jump = (p6.gd_cold / p6.beta) * math.log(5.0)
    infonce_trig = bool(delta_ex > SPAWN_THRESHOLD)
    nematic_trig = bool(abs(delta_pr) > SPAWN_THRESHOLD)

    rng = np.random.default_rng(_sub_seed(seed, "g3_spawn", "warm_init"))
    G_pre = Q30_lift @ Q30_lift.T
    R_quot = _fit_quotient_ops(Q6, world.q_map, world.obs30, 3)

    # D=4 -> D=9 parity-lifted SO(4) x SO(5) initialization
    Q_new5 = rng.normal(0.0, 1.0, size=(R_b, 30, 5))
    Q_new5 /= np.linalg.norm(Q_new5, axis=2, keepdims=True)
    Q9_init = np.zeros((R_b, 30, 9), dtype=np.float64)
    Q9_init[:, :, :4] = math.sqrt(0.5) * Q30_lift[None, :, :]
    Q9_init[:, :, 4:] = math.sqrt(0.5) * Q_new5
    R9_init = np.zeros((R_b, 3, 9, 9), dtype=np.float64)
    U_new5 = random_so_batch(rng, R_b, 3, 5, abelian=False)
    for b in range(R_b):
        for a in range(3):
            R9_init[b, a, :4, :4] = R_quot[a]
            R9_init[b, a, 4:, 4:] = U_new5[b, a]

    # R-X11 D=4 -> D=8 direct warm-spawn initialization (identical inherited R_quot)
    Q_new4 = rng.normal(0.0, 1.0, size=(R_b, 30, 4))
    Q_new4 /= np.linalg.norm(Q_new4, axis=2, keepdims=True)
    Q8_init = np.zeros((R_b, 30, 8), dtype=np.float64)
    Q8_init[:, :, :4] = math.sqrt(0.5) * Q30_lift[None, :, :]
    Q8_init[:, :, 4:] = math.sqrt(0.5) * Q_new4
    R8_init = np.zeros((R_b, 3, 8, 8), dtype=np.float64)
    U_new4 = random_so_batch(rng, R_b, 3, 4, abelian=False)
    for b in range(R_b):
        for a in range(3):
            R8_init[b, a, :4, :4] = R_quot[a]
            R8_init[b, a, 4:, 4:] = U_new4[b, a]

    # D=4 fixed-dimension initialization (identical inherited R_quot)
    Q4_init = Q30_lift[None, :, :] + rng.normal(0.0, 0.05, size=(R_b, 30, 4))
    Q4_init /= np.linalg.norm(Q4_init, axis=2, keepdims=True)
    R4_init = np.broadcast_to(R_quot[None, :, :, :], (R_b, 3, 4, 4)).copy()

    if not (np.array_equal(R9_init[:, :, :4, :4], R4_init) and np.array_equal(R8_init[:, :, :4, :4], R4_init)):
        raise RuntimeError("Gate 3 inherited operator mismatch across arms")

    cache_d9: Optional[Tuple[float, float, float]] = None
    cache_d4: Optional[Tuple[float, float, float]] = None

    def _eval_branch(do_spawn: bool) -> Tuple[float, float, float]:
        nonlocal cache_d9, cache_d4
        if do_spawn:
            if cache_d9 is None:
                res_sp = run_spawn_product_to_full(
                    30, 3, 4, 5, world.obs30, p_sp, init_Q=Q9_init, init_R=R9_init,
                    use_product_bundle=True,
                )
                h, _, mc = _eval_compact_preds(res_sp["Q"], res_sp["R"], world.held30, np.empty((0, 2), dtype=np.int64))
                ret = _safe_corr(G_pre, res_sp["Q"][:, :4] @ res_sp["Q"][:, :4].T)
                cache_d9 = (h, mc, ret)
            return cache_d9
        else:
            if cache_d4 is None:
                p_d4 = CompactAnnealParams(
                    steps=3200, R_batch=R_b, gd_hot=p_sp.gd_hot, gd_cold=p_sp.gd_cold,
                    beta=p_sp.beta, k0=p_sp.k0, T_cool=p_sp.T_rel,
                    ek_soft_frac=p_sp.ek_soft_frac, ek_power=p_sp.ek_power,
                )
                res_d4 = run_compact_so(30, 3, 4, world.obs30, p_d4, mode="live_anneal", seed=_sub_seed(seed, "g3_spawn", "d4"), init_Q=Q4_init, init_R=R4_init)
                h, _, mc = _eval_compact_preds(res_d4["Q"], res_d4["R"], world.held30, np.empty((0, 2), dtype=np.int64))
                ret = _safe_corr(G_pre, res_d4["Q"] @ res_d4["Q"].T)
                cache_d4 = (h, mc, ret)
            return cache_d4

    h_prod, mc_prod, ret_prod = _eval_branch(infonce_trig)
    h_d4, _, _ = _eval_branch(False)
    h_nem, _, _ = _eval_branch(nematic_trig)

    # Ablation A: direct D=4->9 without product-bundle intervention (same parity lift & exact same (gd_t, ek_t) schedule)
    res_dir = run_spawn_product_to_full(
        30, 3, 4, 5, world.obs30, p_sp, init_Q=Q9_init, init_R=R9_init,
        use_product_bundle=False,
    )
    h_dir, _, mc_dir = _eval_compact_preds(res_dir["Q"], res_dir["R"], world.held30, np.empty((0, 2), dtype=np.int64))
    ret_dir = _safe_corr(G_pre, res_dir["Q"][:, :4] @ res_dir["Q"][:, :4].T)

    # Ablation B: Historical R-X11 D=4->8 direct warm spawn (matched steps=3200, R_batch=10)
    p_rx11 = CompactAnnealParams(steps=3200, R_batch=R_b, anneal=False, k0=0.80)
    res_rx11 = run_compact_so(30, 3, 8, world.obs30, p_rx11, mode="rx11_unannealed", seed=_sub_seed(seed, "g3_spawn", "rx11_d8"), init_Q=Q8_init, init_R=R8_init)
    h_rx11, _, _ = _eval_compact_preds(res_rx11["Q"], res_rx11["R"], world.held30, np.empty((0, 2), dtype=np.int64))
    ret_rx11 = _safe_corr(G_pre, res_rx11["Q"][:, :4] @ res_rx11["Q"][:, :4].T)

    # Ablation C: Cold start D=9 with bit-identical (gd_t, ek_t) annealing & bond-mobility schedule
    p_cold = CompactAnnealParams(
        steps=3200, R_batch=R_b, gd_hot=p_sp.gd_hot, gd_cold=p_sp.gd_cold,
        beta=p_sp.beta, k0=p_sp.k0, T_cool=p_sp.T_rel,
        ek_soft_frac=p_sp.ek_soft_frac, ek_power=p_sp.ek_power,
    )
    res_cold = run_compact_so(30, 3, 9, world.obs30, p_cold, mode="live_anneal", seed=_sub_seed(seed, "g3_spawn", "cold_d9"))
    h_cold, _, _ = _eval_compact_preds(res_cold["Q"], res_cold["R"], world.held30, np.empty((0, 2), dtype=np.int64))
    ret_cold = _safe_corr(G_pre, res_cold["Q"][:, :4] @ res_cold["Q"][:, :4].T)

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
        "spawn_product_d9_held": h_prod,
        "spawn_product_d9_max_cos": mc_prod,
        "spawn_product_d9_z6_retain_r": ret_prod,
        "spawn_direct_d9_held": h_dir,
        "spawn_direct_d9_max_cos": mc_dir,
        "spawn_direct_d9_z6_retain_r": ret_dir,
        "rx11_spawn_d8_held": h_rx11,
        "rx11_spawn_d8_z6_retain_r": ret_rx11,
        "frozen_d4_held": h_d4,
        "nematic_trig_held": h_nem,
        "cold_d9_held": h_cold,
        "cold_d9_z6_retain_r": ret_cold,
    }


def _worker_gate4_clean(seed: int) -> Dict[str, Any]:
    world = make_open_window_world(seed=seed, frac_lie=0.0)
    params = ConformalAnnealParams(steps=7000, R_batch=8)
    s_init = _sub_seed(seed, "g4_clean", "solver")
    res_live = run_conformal_sl2(world.W, world.M_op, world.obs_edges, params, mode="live_conf_anneal", seed=s_init)
    res_rx11 = run_conformal_sl2(world.W, world.M_op, world.obs_edges, params, mode="rx11_fixed_sigma", seed=s_init)
    ml = _eval_open_window(res_live["x"], res_live["y"], res_live["lam"], res_live["b"], res_live["K"], world)
    mr = _eval_open_window(res_rx11["x"], res_rx11["y"], res_rx11["lam"], res_rx11["b"], res_rx11["K"], world)
    return {
        "seed": seed,
        **{f"live_{k}": v for k, v in ml.items()},
        **{f"rx11_{k}": v for k, v in mr.items()},
        "lam_vec": res_live["lam"].tolist(),
    }


def _worker_gate45_corrupt(seed: int) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, np.ndarray]]:
    world = make_open_window_world(seed=seed, frac_lie=0.25)
    params = ConformalAnnealParams(steps=7000, R_batch=8)
    row4: Dict[str, Any] = {"seed": seed}

    s_init = _sub_seed(seed, "g45_corrupt", "solver")
    res_live = run_conformal_sl2(world.W, world.M_op, world.obs_edges, params, mode="live_conf_anneal", seed=s_init)
    ml = _eval_open_window(res_live["x"], res_live["y"], res_live["lam"], res_live["b"], res_live["K"], world)
    for k, v in ml.items():
        row4[f"live_{k}"] = v
    row4["live_lam_vec"] = res_live["lam"].tolist()

    for arm, pfx in (
        ("rx11_fixed_sigma", "rx11"),
        ("frozen_k_anneal", "frozen_k"),
        ("ungated_clr_anneal", "ungated_clr"),
        ("mult_only_anneal", "mult_only"),
    ):
        res_a = run_conformal_sl2(world.W, world.M_op, world.obs_edges, params, mode=arm, seed=s_init)
        lie_ov = world.is_lie[world.obs_edges[:, 2] >= 3] if arm == "mult_only_anneal" else None
        ma = _eval_open_window(res_a["x"], res_a["y"], res_a["lam"], res_a["b"], res_a["K"], world, is_lie_override=lie_ov)
        for k, v in ma.items():
            row4[f"{pfx}_{k}"] = v

    res_so8 = run_compact_so8_open(world.W, world.M_op, world.obs_edges, seed=s_init)
    so8_ok = so8_mult_ok = so8_mult_tot = 0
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

    for loss_name in ("huber", "tukey"):
        res_m = run_conformal_m_estimator_flow(world.W, world.M_op, world.obs_edges, params, loss=loss_name, seed=s_init)
        mm = _eval_open_window(res_m["x"], res_m["y"], res_m["lam"], res_m["b"], res_m["K"], world)
        for k, v in mm.items():
            row4[f"{loss_name}_sl2_{k}"] = v

    res_irls = run_irls_aff(world.W, world.M_op, world.obs_edges, R_batch=8, seed=s_init)
    mi = _eval_open_window(res_irls["x"], res_irls["y"], res_irls["lam"], res_irls["b"], res_irls["K"], world)
    for k, v in mi.items():
        row4[f"irls_aff_{k}"] = v

    # GATE 5: Matched Causal Bond-Memory Fork
    K_settled = res_live["K"].copy()
    snap5 = _roundtrip_npz({
        "x": res_live["x"][None], "y": res_live["y"][None],
        "lam": res_live["lam"][None], "bt": res_live["bt"][None], "K": K_settled[None],
    })
    rest5 = run_conformal_sl2(
        world.W, world.M_op, world.obs_edges, ConformalAnnealParams(steps=0, R_batch=1, T_cool=0.0),
        mode="live_conf_anneal",
        init_state=(snap5["x"], snap5["y"], snap5["lam"], snap5["bt"]), init_K=snap5["K"],
    )
    restore5_state_diff = float(max(
        np.max(np.abs(rest5["x"] - res_live["x"])),
        np.max(np.abs(rest5["y"] - res_live["y"])),
        np.max(np.abs(rest5["lam"] - res_live["lam"])),
        np.max(np.abs(rest5["bt"] - res_live["bt"])),
        np.max(np.abs(rest5["K"] - K_settled)),
    ))
    restore_F_diff = float(abs(float(rest5["F"]) - float(res_live["F"])))

    rng_fork = np.random.default_rng(_sub_seed(seed, "g5_fork", "fresh_and_scramble"))
    fresh_state = init_conformal_state(rng_fork, params.R_batch, world.W, world.M_op)
    K_scrambled = K_settled[rng_fork.permutation(len(K_settled))]

    res_pres = run_conformal_sl2(world.W, world.M_op, world.obs_edges, params, mode="preserved_k_held", init_state=fresh_state, init_K=K_settled)
    res_scram = run_conformal_sl2(world.W, world.M_op, world.obs_edges, params, mode="scrambled_k_held", init_state=fresh_state, init_K=K_scrambled)
    res_lfork = run_conformal_sl2(world.W, world.M_op, world.obs_edges, params, mode="live_fork", init_state=fresh_state, init_K=K_settled)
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


def _worker_gate6_adelic(seed: int) -> Dict[str, Any]:
    world = make_adelic_world(seed=seed, frac_lie=0.25)
    params = AdelicAnnealParams(steps=6000, R_batch=8)
    row: Dict[str, Any] = {"seed": seed}

    def _eval_ad(res: Dict[str, np.ndarray], pfx: str) -> None:
        x, lam, b = res["x"], res["lam"], res["b"]
        Q, R = res["Q"], res["R"]
        ar_held = np.concatenate([world.sh_held, world.ar_held], axis=0)
        ar_ok = sum(
            1 for s, d, o in ar_held
            if int(np.argmin(np.abs(x - (math.exp(float(lam[int(o)])) * float(x[int(s)]) + float(b[int(o)]))))) == int(d)
        )
        u0s = [-float(b[k]) / (math.exp(float(lam[k])) - 1.0) for k in range(3, 6) if abs(math.exp(float(lam[k])) - 1.0) > 1e-2]
        u0 = float(np.median(u0s)) if u0s else 0.0
        step_b = float(b[0]) if abs(float(b[0])) > 1e-6 else 1.0
        n_hat = (x[world.perm] - u0) / step_b
        W = world.W
        ord_ok = sum(1 for i in range(W) for j in range(i + 1, W) if n_hat[i] < n_hat[j])
        fi_held = np.concatenate([world.sh_held, world.fi_held], axis=0)
        fi_ok = sum(1 for s, d, o in fi_held if int(np.argmax(Q @ (R[int(o)] @ Q[int(s)]))) == int(d))
        fi_cos = float(np.mean([float(Q[int(d)] @ (R[int(o)] @ Q[int(s)])) for s, d, o in fi_held]))
        G = Q @ Q.T
        np.fill_diagonal(G, -2.0)

        ratio_errs: List[float] = []
        n_valid = 0
        for p_idx, p in enumerate((2, 3, 5)):
            for m_idx in range(p_idx, 3):
                q = (2, 3, 5)[m_idx]
                prod = p * q
                if prod <= W:
                    val = float(n_hat[prod - 1])
                    if val > 0.1:
                        n_valid += 1
                        ratio_errs.append(abs(math.log(val) - (float(lam[3 + p_idx]) + float(lam[3 + m_idx]))))
                    else:
                        ratio_errs.append(math.log(float(W)))
        row[f"{pfx}_arch_held"] = ar_ok / max(1, len(ar_held))
        row[f"{pfx}_ord"] = ord_ok / (W * (W - 1) // 2)
        row[f"{pfx}_lam_err"] = float(np.max(np.abs(lam - world.lam_targets)))
        row[f"{pfx}_fin_held"] = fi_ok / max(1, len(fi_held))
        row[f"{pfx}_fin_cos"] = fi_cos
        row[f"{pfx}_max_cos"] = float(np.max(G))
        row[f"{pfx}_w_sh"] = _eval_wr(res["K_sh"], world.sh_is_lie)
        row[f"{pfx}_adelic_log_ratio_err"] = float(np.mean(ratio_errs)) if ratio_errs else 0.0
        row[f"{pfx}_adelic_log_ratio_n_valid"] = int(n_valid)

    s_init = _sub_seed(seed, "g6_adelic", "solver")
    for mode, pfx in (
        ("live_adelic_anneal", "live"),
        ("rx11_unannealed_adelic", "rx11"),
        ("frozen_k_adelic", "frozen"),
        ("decoupled_places", "decoupled"),
    ):
        res = run_adelic_crystal(world.W, world.sh_edges, world.ar_edges, world.fi_edges, params, mode=mode, seed=s_init)
        _eval_ad(res, pfx)
    return row


def _run_suite(mode: str, workers: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    assert_disjoint_splits()
    if mode == "dev":
        g1c_seeds = DEV_SEEDS[:1]
        g1s_seeds = DEV_SEEDS[:1]
        g1a_seeds = DEV_SEEDS[1:2]
        g2cl_seeds = DEV_SEEDS[:2]
        g2co_seeds = DEV_SEEDS[:2]
        g3_seeds = DEV_SEEDS[:2]
        g4cl_seeds = DEV_SEEDS[:2]
        g45_seeds = DEV_SEEDS[:2]
        g6_seeds = DEV_SEEDS[:2]
    else:
        g1c_seeds = GATE1_COMPACT_SEEDS
        g1s_seeds = GATE1_SPAWN_SEEDS
        g1a_seeds = GATE1_CONFORMAL_SEEDS
        g2cl_seeds = GATE2_CLEAN_SEEDS
        g2co_seeds = GATE2_CORRUPT_SEEDS
        g3_seeds = GATE3_SPAWN_SEEDS
        g4cl_seeds = GATE4_CLEAN_SEEDS
        g45_seeds = GATE45_CORRUPT_SEEDS
        g6_seeds = GATE6_ADELIC_SEEDS

    def _map(fn, items):
        if workers <= 1 or len(items) <= 1:
            return [fn(x) for x in items]
        with ProcessPoolExecutor(max_workers=min(workers, len(items))) as ex:
            return list(ex.map(fn, items))

    g1_c = _map(_worker_gate1_compact, g1c_seeds)
    g1_s = _map(_worker_gate1_spawn, g1s_seeds)
    g1_a = _map(_worker_gate1_conformal, g1a_seeds)
    g2_cl = _map(_worker_gate2_clean, g2cl_seeds)
    g2_co = _map(_worker_gate2_corrupt, g2co_seeds)
    g3_sp = _map(_worker_gate3_spawn, g3_seeds)
    g4_cl = _map(_worker_gate4_clean, g4cl_seeds)
    g45_res = _map(_worker_gate45_corrupt, g45_seeds)
    g4_co = [r[0] for r in g45_res]
    g5_fk = [r[1] for r in g45_res]
    arrays: Dict[str, np.ndarray] = {}
    for _, _, arr_d in g45_res:
        arrays.update(arr_d)
    g6_ad = _map(_worker_gate6_adelic, g6_seeds)

    raw = {
        "schema_version": "r_x12_v1",
        "mode": mode,
        "gate1_compact": g1_c,
        "gate1_spawn": g1_s,
        "gate1_conformal": g1_a,
        "gate2_clean": g2_cl,
        "gate2_corrupt": g2_co,
        "gate3_spawn": g3_sp,
        "gate4_clean": g4_cl,
        "gate4_corrupt": g4_co,
        "gate5_fork": g5_fk,
        "gate6_adelic": g6_ad,
    }
    return raw, arrays


def _write_deterministic_npz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    import zipfile
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for key in sorted(arrays.keys()):
            buf = io.BytesIO()
            np.save(buf, np.asarray(arrays[key]), allow_pickle=False)
            zi = zipfile.ZipInfo(filename=f"{key}.npy", date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            zf.writestr(zi, buf.getvalue())


def _write_outputs(
    out_dir: Path,
    raw: Dict[str, Any],
    verdict: Dict[str, Any],
    arrays: Dict[str, np.ndarray],
    execution_pin: str,
    bundle_digests: Dict[str, str],
    bundle_sha256: str,
    wall_s: float,
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_results.json"
    verd_path = out_dir / "verdict.json"
    sum_path = out_dir / "summary.json"
    npz_path = out_dir / "raw_arrays.npz"
    man_path = out_dir / "manifest.json"
    sha_path = out_dir / "receipts.sha256"
    tel_path = out_dir / "runtime_telemetry.json"

    raw_path.write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n")
    verd_path.write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
    summary = {
        "experiment": "R-X12",
        "overall_pass": verdict["overall_pass"],
        "gates_passed": verdict["gates_passed"],
        "gates_total": verdict["gates_total"],
        "gate_pass_map": {f"gate{i}": verdict["gates"][f"gate{i}"]["pass"] for i in range(1, 7)},
        "gate2_summary": verdict["gates"]["gate2"]["summary"],
        "gate3_summary": verdict["gates"]["gate3"]["summary"],
        "gate4_summary": verdict["gates"]["gate4"]["summary"],
        "gate5_summary": verdict["gates"]["gate5"]["summary"],
        "gate6_summary": verdict["gates"]["gate6"]["summary"],
    }
    sum_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_deterministic_npz(npz_path, arrays)

    det_digests = {name: _sha256_file(out_dir / name) for name in DETERMINISTIC_FILES}
    manifest = {
        "experiment": "R-X12",
        "mode": raw["mode"],
        "execution_pin_commit": execution_pin,
        "pre_run_bundle_sha256": bundle_sha256,
        "bundle_files_sha256": bundle_digests,
        "deterministic_artifacts_sha256": det_digests,
        "production_seed_count": len(ALL_PRODUCTION_SEEDS),
    }
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    lines = [f"{det_digests[n]}  {n}" for n in DETERMINISTIC_FILES]
    lines.append(f"{_sha256_file(man_path)}  manifest.json")
    sha_path.write_text("\n".join(lines) + "\n")

    rss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    telemetry = {
        "wall_seconds": round(wall_s, 3),
        "ru_maxrss_native": rss_bytes,
        "platform": sys.platform,
        "python": sys.version.split()[0],
    }
    tel_path.write_text(json.dumps(telemetry, indent=2, sort_keys=True) + "\n")
    return det_digests


def verify_replay_pin(repo_root: Path, expected_manifest: Dict[str, Any]) -> None:
    head, clean, porcelain = git_head_and_clean(repo_root)
    if not clean:
        raise RuntimeError(f"Replay requires clean Git HEAD; dirty tree:\n{porcelain}")
    pin = expected_manifest["execution_pin_commit"]
    rc = subprocess.run(["git", "-C", str(repo_root), "merge-base", "--is-ancestor", pin, head]).returncode
    if rc != 0:
        raise RuntimeError(f"Archived execution_pin_commit {pin} is not an ancestor of HEAD {head}")
    diff = subprocess.check_output(
        ["git", "-C", str(repo_root), "diff", f"{pin}..{head}", "--", *BUNDLE_FILES]
    ).decode().strip()
    if diff:
        raise RuntimeError(f"Replay detected code/proof drift since execution pin {pin}")
    _, live_bundle = compute_bundle_digests(repo_root)
    if live_bundle != expected_manifest["pre_run_bundle_sha256"]:
        raise RuntimeError("pre_run_bundle_sha256 mismatch")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dev", "production", "replay"), required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--expected", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="Allow overwriting existing deterministic outputs in --out")
    args = ap.parse_args()

    head, clean, porcelain = git_head_and_clean(REPO_ROOT)
    bundle_digests, bundle_sha = compute_bundle_digests(REPO_ROOT)

    if args.mode == "production":
        if not clean:
            raise RuntimeError(f"Confirmatory production run requires clean Git HEAD:\n{porcelain}")
        if not args.force:
            existing = [
                n for n in (DETERMINISTIC_FILES + ("manifest.json", "receipts.sha256"))
                if (args.out / n).exists()
            ]
            if existing:
                raise RuntimeError(
                    f"Refusing to overwrite archived deterministic outputs in {args.out}: {existing} "
                    f"(pass --force or choose a fresh --out directory)"
                )
        t0 = time.perf_counter()
        raw, arrays = _run_suite("production", args.workers)
        verdict = evaluate_all_gates(raw)
        wall_s = time.perf_counter() - t0
        _write_outputs(args.out, raw, verdict, arrays, head, bundle_digests, bundle_sha, wall_s)
        print(f"PRODUCTION COMPLETE in {wall_s:.1f}s | overall_pass={verdict['overall_pass']} ({verdict['gates_passed']}/6) | pin={head[:12]} | bundle={bundle_sha[:12]}")
        for i in range(1, 7):
            g = verdict["gates"][f"gate{i}"]
            print(f"  Gate {i}: {'PASS' if g['pass'] else 'FAIL'} ({sum(g['checks'].values())}/{len(g['checks'])})")

    elif args.mode == "dev":
        t0 = time.perf_counter()
        raw, arrays = _run_suite("dev", args.workers)
        verdict = evaluate_all_gates(raw)
        wall_s = time.perf_counter() - t0
        print(f"DEV SMOKE COMPLETE in {wall_s:.1f}s | overall_pass={verdict['overall_pass']} ({verdict['gates_passed']}/6)")
        for i in range(1, 7):
            g = verdict["gates"][f"gate{i}"]
            print(f"  Gate {i}: {'PASS' if g['pass'] else 'FAIL'} ({sum(g['checks'].values())}/{len(g['checks'])})")

    elif args.mode == "replay":
        exp_dir = args.expected
        exp_manifest = json.loads((exp_dir / "manifest.json").read_text())
        verify_replay_pin(REPO_ROOT, exp_manifest)
        t0 = time.perf_counter()
        raw, arrays = _run_suite("production", args.workers)
        verdict = evaluate_all_gates(raw)
        wall_s = time.perf_counter() - t0
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            _write_outputs(tmp_dir, raw, verdict, arrays, exp_manifest["execution_pin_commit"], bundle_digests, bundle_sha, wall_s)
            for fname in DETERMINISTIC_FILES + ("manifest.json", "receipts.sha256"):
                got_h = _sha256_file(tmp_dir / fname)
                exp_h = _sha256_file(exp_dir / fname)
                if got_h != exp_h:
                    raise RuntimeError(f"REPLAY MISMATCH on {fname}: got {got_h} != expected {exp_h}")
        print(f"REPLAY PASS (100% BIT-EXACT across all artifacts) in {wall_s:.1f}s | pin={exp_manifest['execution_pin_commit'][:12]} | bundle={bundle_sha[:12]}")


if __name__ == "__main__":
    main()
