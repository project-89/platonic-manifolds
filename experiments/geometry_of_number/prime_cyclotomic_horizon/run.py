"""Pre-registered runner and bit-exact deterministic replay harness for Experiment R-X15."""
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
from typing import Any, Dict, List, Tuple
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DEFAULT_OUT = REPO_ROOT / "results" / "geometry_of_number" / "prime_cyclotomic_horizon"

if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from prime_cyclotomic_horizon.physics import (
    ALPHA_EQ,
    BETA_COMPACT_EQ,
    CompactEqParams,
    analyze_divisor_spectrum,
    compute_op_frustration,
    degree_scaled_gd,
    eval_compact_F,
    lift_compact_state_exact,
    random_so_batch,
    run_compact_so,
    seed_orthogonal_fiber,
    seed_same_dim_tangent_kick,
)
from prime_cyclotomic_horizon.score import evaluate_all_gates
from prime_cyclotomic_horizon.worlds import (
    ALL_PRODUCTION_SEEDS,
    DEV_SEEDS,
    GATE1_Z105_SO48_SEEDS,
    GATE1_Z210_SO48_SEEDS,
    GATE1_Z70_SO32_SEEDS,
    GATE2_Z70_GALOIS_SEEDS,
    GATE3_Z70_SPAWN_SEEDS,
    GATE4_Z105_ODD3P_SEEDS,
    GATE5_Z210_4PRIME_SEEDS,
    assert_disjoint_splits,
    make_z105_world,
    make_z210_world,
    make_z70_full_orbit_world,
    make_z70_small_orbit_world,
)

BUNDLE_FILES = (
    "experiments/geometry_of_number/prime_cyclotomic_horizon/PROTOCOL.md",
    "experiments/geometry_of_number/prime_cyclotomic_horizon/REPLAY.md",
    "experiments/geometry_of_number/prime_cyclotomic_horizon/__init__.py",
    "experiments/geometry_of_number/prime_cyclotomic_horizon/worlds.py",
    "experiments/geometry_of_number/prime_cyclotomic_horizon/physics.py",
    "experiments/geometry_of_number/prime_cyclotomic_horizon/score.py",
    "experiments/geometry_of_number/prime_cyclotomic_horizon/run.py",
    "experiments/geometry_of_number/prime_cyclotomic_horizon/test_prime_cyclotomic_horizon.py",
    "experiments/geometry_of_number/prime_cyclotomic_horizon_proof/PrimeCyclotomicHorizon.lean",
    "experiments/geometry_of_number/prime_cyclotomic_horizon_proof/README.md",
    "experiments/geometry_of_number/prime_cyclotomic_horizon_proof/check.py",
    "experiments/geometry_of_number/prime_cyclotomic_horizon_proof/receipt.json",
)

DETERMINISTIC_FILES = (
    "raw_results.json",
    "verdict.json",
    "summary.json",
    "raw_arrays.npz",
)

TIE_TOL = 1e-12
SPAWN_FRUST_THR = 0.15
SPAWN_EPS_ORTH = 1.0 / math.sqrt(2.0)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _sub_seed(world_seed: int, gate_tag: str, purpose: str) -> int:
    digest = hashlib.sha256(f"rx15:{gate_tag}:{purpose}:{world_seed}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2 ** 31 - 1)


def compute_bundle_digests(repo_root: Path) -> Tuple[Dict[str, str], str]:
    digests = {rel: _sha256_file(repo_root / rel) for rel in BUNDLE_FILES}
    payload = json.dumps(digests, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return digests, _sha256_bytes(payload)


def git_head_and_clean(repo_root: Path) -> Tuple[str, bool, str]:
    head = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"]).decode().strip()
    porcelain = subprocess.check_output(["git", "-C", str(repo_root), "status", "--porcelain"]).decode().strip()
    return head, (porcelain == ""), porcelain


def _unique_argmax(scores: np.ndarray, tol: float = TIE_TOL) -> int:
    mx = float(np.max(scores))
    winners = np.flatnonzero(scores >= mx - tol)
    if len(winners) != 1:
        return -1
    return int(winners[0])


def _eval_compact_preds(
    Q: np.ndarray,
    R: np.ndarray,
    held_edges: np.ndarray,
    comp_edges: np.ndarray,
    comp_ops: Tuple[int, int] = (3, 4),
) -> Tuple[float, float, float, float]:
    h_ok = 0
    h_cos_sum = 0.0
    for s, d, o in held_edges:
        pred_v = R[int(o)] @ Q[int(s)]
        scores = Q @ pred_v
        if _unique_argmax(scores) == int(d):
            h_ok += 1
        h_cos_sum += float(scores[int(d)])
    c_ok = 0
    op_a, op_b = comp_ops
    for s, d in comp_edges:
        scores = Q @ (R[op_a] @ (R[op_b] @ Q[int(s)]))
        if _unique_argmax(scores) == int(d):
            c_ok += 1
    G = Q @ Q.T
    np.fill_diagonal(G, -2.0)
    n_h = max(1, len(held_edges))
    return h_ok / n_h, c_ok / max(1, len(comp_edges)), float(np.max(G)), h_cos_sum / n_h


def _eval_wr(K: np.ndarray, is_lie: np.ndarray) -> float:
    if not np.any(is_lie):
        return 0.0
    return float(np.mean(K[is_lie]) / max(float(np.mean(K[~is_lie])), 1e-12))


def _eval_batch_stats(res: Dict[str, Any], world) -> Dict[str, float]:
    h, c, mcos, hcos = _eval_compact_preds(res["Q"], res["R"], world.held_edges, world.comp_edges, world.comp_ops)
    wr = _eval_wr(res["K"], world.is_lie)
    R_b = len(res["F_all"])
    rep_comps = [
        _eval_compact_preds(res["Q_all"][b], res["R_all"][b], world.held_edges, world.comp_edges, world.comp_ops)[1]
        for b in range(R_b)
    ]
    spec = analyze_divisor_spectrum(res["Q"], world.perm, world.N)
    return {
        "held": float(h),
        "comp": float(c),
        "hcos": float(hcos),
        "mcos": float(mcos),
        "wr": float(wr),
        "collapsed": 1.0 if mcos >= 0.95 else 0.0,
        "perf_rep": float(np.mean([x >= 0.99 for x in rep_comps])),
        "mean_rep_comp": float(np.mean(rep_comps)),
        "prim_power": float(spec["prim_power"]),
        "multi_prime_power": float(spec["multi_prime_power"]),
    }


def _roundtrip_npz(arrays: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    buf.seek(0)
    with np.load(buf) as data:
        return {k: np.array(data[k], copy=True) for k in data.files}


def _write_deterministic_npz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for k in sorted(arrays.keys()):
            arr = np.ascontiguousarray(arrays[k])
            buf = io.BytesIO()
            np.lib.format.write_array(buf, arr, allow_pickle=False)
            zi = zipfile.ZipInfo(filename=f"{k}.npy", date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            zf.writestr(zi, buf.getvalue())


# =============================================================================
# PER-WORLD WORKER FUNCTIONS (TOP-LEVEL FOR MACOS SPAWN MULTIPROCESSING)
# =============================================================================

def _run_gate1_compact_world(world, gate_tag: str, steps: int = 3200) -> Dict[str, Any]:
    params = CompactEqParams(steps=steps, R_batch=2)
    rng_init = np.random.default_rng(_sub_seed(world.seed, gate_tag, "init"))
    Q0 = rng_init.normal(0.0, 1.0, size=(2, world.N, world.D_ambient))
    Q0 /= np.linalg.norm(Q0, axis=2, keepdims=True)
    R0 = random_so_batch(rng_init, 2, world.M_op, world.D_ambient, abelian=False)
    K0 = np.full((2, len(world.obs_edges)), params.k0, dtype=np.float64)

    res = run_compact_so(
        world.N, world.M_op, world.D_ambient, world.obs_edges, params,
        mode="live_eq", seed=_sub_seed(world.seed, gate_tag, "solver"),
        init_Q=Q0, init_R=R0, init_K=K0, record_audit=True,
    )
    snap = _roundtrip_npz({"Q": res["Q_all"], "R": res["R_all"], "K": res["K_all"]})
    rest = run_compact_so(
        world.N, world.M_op, world.D_ambient, world.obs_edges,
        CompactEqParams(steps=0, R_batch=2), mode="live_eq",
        init_Q=snap["Q"], init_R=snap["R"], init_K=snap["K"],
        renormalize_init=False,
    )
    restore_state_diff = float(max(
        np.max(np.abs(rest["Q_all"] - res["Q_all"])),
        np.max(np.abs(rest["R_all"] - res["R_all"])),
        np.max(np.abs(rest["K_all"] - res["K_all"])),
    ))
    restore_F_diff = float(np.max(np.abs(rest["F_all"] - res["F_all"])))

    # RK2 dt -> dt/2 -> dt/4 over T = 8.0 on replicate 0
    Q0_1, R0_1, K0_1 = Q0[:1].copy(), R0[:1].copy(), K0[:1].copy()
    r_c = run_compact_so(world.N, world.M_op, world.D_ambient, world.obs_edges, CompactEqParams(dt=0.04, steps=200, R_batch=1), mode="live_eq", init_Q=Q0_1, init_R=R0_1, init_K=K0_1)
    r_f = run_compact_so(world.N, world.M_op, world.D_ambient, world.obs_edges, CompactEqParams(dt=0.02, steps=400, R_batch=1), mode="live_eq", init_Q=Q0_1, init_R=R0_1, init_K=K0_1)
    r_u = run_compact_so(world.N, world.M_op, world.D_ambient, world.obs_edges, CompactEqParams(dt=0.01, steps=800, R_batch=1), mode="live_eq", init_Q=Q0_1, init_R=R0_1, init_K=K0_1)
    err_cf = float(np.linalg.norm(r_c["Q"] - r_f["Q"]) + np.linalg.norm(r_c["R"] - r_f["R"]) + np.linalg.norm(r_c["K"] - r_f["K"]))
    err_fu = float(np.linalg.norm(r_f["Q"] - r_u["Q"]) + np.linalg.norm(r_f["R"] - r_u["R"]) + np.linalg.norm(r_f["K"] - r_u["K"]))
    refine_ratio = err_fu / max(err_cf, 1e-15)

    # Same-trajectory full-horizon dt -> dt/2 prediction agreement on selected replicate
    b_idx = int(res["best_idx"])
    r_full_f = run_compact_so(
        world.N, world.M_op, world.D_ambient, world.obs_edges,
        CompactEqParams(dt=0.02, steps=2 * steps, R_batch=1), mode="live_eq",
        init_Q=Q0[b_idx : b_idx + 1], init_R=R0[b_idx : b_idx + 1], init_K=K0[b_idx : b_idx + 1],
    )
    agree = sum(
        1 for s, _d, o in world.held_edges
        if _unique_argmax(res["Q"] @ (res["R"][int(o)] @ res["Q"][int(s)])) ==
           _unique_argmax(r_full_f["Q"] @ (r_full_f["R"][int(o)] @ r_full_f["Q"][int(s)]))
    )
    return {
        "seed": world.seed,
        "N": world.N,
        "D_ambient": world.D_ambient,
        **res["audit"],
        "restore_state_diff": restore_state_diff,
        "restore_F_diff": restore_F_diff,
        "refine_err_cf": err_cf,
        "refine_err_fu": err_fu,
        "refine_ratio": refine_ratio,
        "refine_pred_agree": agree / max(1, len(world.held_edges)),
    }


def _worker_gate1_z70(args: Tuple[int, int]) -> Dict[str, Any]:
    seed, steps = args
    return _run_gate1_compact_world(make_z70_full_orbit_world(seed, D_ambient=32), "g1_z70", steps=steps)


def _worker_gate1_z105(args: Tuple[int, int]) -> Dict[str, Any]:
    seed, steps = args
    return _run_gate1_compact_world(make_z105_world(seed, D_ambient=48), "g1_z105", steps=steps)


def _worker_gate1_z210_and_lift(args: Tuple[int, int]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    seed, steps = args
    z210_row = _run_gate1_compact_world(make_z210_world(seed, D_ambient=48), "g1_z210", steps=steps)
    # Exact zero-work isometric lift SO(12) -> SO(32) on a Z_70 state after 400 living steps
    w70 = make_z70_full_orbit_world(seed, D_ambient=12)
    p = CompactEqParams(steps=min(400, steps), R_batch=2)
    r12 = run_compact_so(w70.N, w70.M_op, 12, w70.obs_edges, p, mode="live_eq", seed=_sub_seed(seed, "g1_lift", "base"))
    rng_ext = np.random.default_rng(_sub_seed(seed, "g1_lift", "ext"))
    R_ext = random_so_batch(rng_ext, 2, w70.M_op, 20, abelian=False)
    Q_l, R_l = lift_compact_state_exact(r12["Q_all"], r12["R_all"], R_ext)
    gd_eff = degree_scaled_gd(w70.N, len(w70.obs_edges), p.r, p.alpha_eq)
    F0, c0, _ = eval_compact_F(r12["Q_all"], r12["R_all"], r12["K_all"], w70.obs_edges, w70.M_op, p.r, p.g1, p.g2, gd_eff, p.beta)
    F1, c1, _ = eval_compact_F(Q_l, R_l, r12["K_all"], w70.obs_edges, w70.M_op, p.r, p.g1, p.g2, gd_eff, p.beta)
    G0 = np.matmul(r12["Q_all"], np.swapaxes(r12["Q_all"], 1, 2))
    G1 = np.matmul(Q_l, np.swapaxes(Q_l, 1, 2))
    I32 = np.eye(32, dtype=np.float64)[None, None, :, :]
    RtR = np.matmul(np.swapaxes(R_l, 2, 3), R_l)
    lift_row = {
        "seed": seed,
        "lift_F_diff": float(np.max(np.abs(F1 - F0))),
        "lift_G_diff": float(np.max(np.abs(G1 - G0))),
        "lift_c_diff": float(np.max(np.abs(c1 - c0))),
        "lift_ortho_err": float(np.max(np.abs(RtR - I32))),
        "lift_det_err": float(np.max(np.abs(np.linalg.det(R_l) - 1.0))),
    }
    return z210_row, lift_row


def _worker_gate2(args: Tuple[int, int, int, bool]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    seed, steps, R_batch, save_arr = args
    w32 = make_z70_full_orbit_world(seed, D_ambient=32)
    w24 = make_z70_full_orbit_world(seed, D_ambient=24)
    w12 = make_z70_full_orbit_world(seed, D_ambient=12)
    wsm = make_z70_small_orbit_world(seed, D_ambient=12)
    p = CompactEqParams(steps=steps, R_batch=R_batch)

    r_so32 = run_compact_so(w32.N, w32.M_op, 32, w32.obs_edges, p, mode="live_eq", seed=_sub_seed(seed, "g2", "so32"))
    r_so24 = run_compact_so(w24.N, w24.M_op, 24, w24.obs_edges, p, mode="live_eq", seed=_sub_seed(seed, "g2", "so24"))
    r_so12 = run_compact_so(w12.N, w12.M_op, 12, w12.obs_edges, p, mode="live_eq", seed=_sub_seed(seed, "g2", "so12"))
    r_small = run_compact_so(wsm.N, wsm.M_op, 12, wsm.obs_edges, p, mode="live_eq", seed=_sub_seed(seed, "g2", "so12"))
    r_fixed = run_compact_so(w32.N, w32.M_op, 32, w32.obs_edges, p, mode="fixed_gd05", seed=_sub_seed(seed, "g2", "so32"))
    r_frozen = run_compact_so(w32.N, w32.M_op, 32, w32.obs_edges, p, mode="frozen_k_eq", seed=_sub_seed(seed, "g2", "so32"))

    s32 = _eval_batch_stats(r_so32, w32)
    s24 = _eval_batch_stats(r_so24, w24)
    s12 = _eval_batch_stats(r_so12, w12)
    ssm = _eval_batch_stats(r_small, wsm)
    sfx = _eval_batch_stats(r_fixed, w32)
    sfr = _eval_batch_stats(r_frozen, w32)

    row = {"seed": seed}
    for pref, st in (("so32", s32), ("so24", s24), ("so12", s12), ("small", ssm), ("fixed", sfx), ("frozen", sfr)):
        for k, v in st.items():
            row[f"{pref}_{k}"] = v

    arrs: Dict[str, np.ndarray] = {}
    if save_arr:
        arrs["g2_so32_Q"] = r_so32["Q"]
        arrs["g2_so32_R"] = r_so32["R"]
        arrs["g2_so32_K"] = r_so32["K"]
        arrs["g2_so32_perm"] = w32.perm
        arrs["g2_so12_Q"] = r_so12["Q"]
        arrs["g2_so12_R"] = r_so12["R"]
        arrs["g2_so12_K"] = r_so12["K"]
    return row, arrs


def _worker_gate3(args: Tuple[int, int, int, int, bool]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    seed, s1, s2, R_batch, save_arr = args
    wf = make_z70_full_orbit_world(seed, D_ambient=12)
    ws = make_z70_small_orbit_world(seed, D_ambient=12)
    p1 = CompactEqParams(steps=s1, R_batch=R_batch)

    # Exact shared step-s1 prefix for full-orbit Z_70 and specificity prefix for small-orbit Z_70
    r1f = run_compact_so(wf.N, wf.M_op, 12, wf.obs_edges, p1, mode="live_eq", seed=_sub_seed(seed, "g3", "prefix"))
    r1s = run_compact_so(ws.N, ws.M_op, 12, ws.obs_edges, p1, mode="live_eq", seed=_sub_seed(seed, "g3", "prefix"))
    ff, cb_f = compute_op_frustration(r1f["Q_all"], r1f["R_all"], wf.obs_edges, wf.M_op)
    fs, _ = compute_op_frustration(r1s["Q_all"], r1s["R_all"], ws.obs_edges, ws.M_op)
    trig_f = float(np.mean(ff > SPAWN_FRUST_THR))
    trig_s = float(np.mean(fs > SPAWN_FRUST_THR))

    # Shared orthogonal fiber seed (SO(12) -> SO(32)) and matched same-dimension SO(12) tangent kick
    rng_ext = np.random.default_rng(_sub_seed(seed, "g3", "fiber"))
    Q_ext = rng_ext.normal(0.0, 1.0, size=(R_batch, wf.N, 20))
    Q_ext /= np.linalg.norm(Q_ext, axis=2, keepdims=True)
    R_ext = random_so_batch(rng_ext, R_batch, wf.M_op, 20, abelian=False)

    rng_kick = np.random.default_rng(_sub_seed(seed, "g3", "same_dim_kick"))
    Z_kick = rng_kick.normal(0.0, 1.0, size=(R_batch, wf.N, 12))
    Q_kick_all = seed_same_dim_tangent_kick(r1f["Q_all"], Z_kick, eps_orth=SPAWN_EPS_ORTH)
    Q_spawn_all = seed_orthogonal_fiber(r1f["Q_all"], Q_ext, eps_orth=SPAWN_EPS_ORTH)
    _, R_spawn_all = lift_compact_state_exact(r1f["Q_all"], r1f["R_all"], R_ext)

    # Strictly depleted-bond re-awakening on frustrated replicates: ONLY on a* = argmin c_bar_a,
    # lifting depleted bonds K < k0 up to k0 while leaving all healthy bonds K >= k0 untouched.
    K_reaw = r1f["K_all"].copy()
    op = wf.obs_edges[:, 2]
    n_dep_total = 0
    n_a_star_total = 0
    for b in range(R_batch):
        if ff[b] > SPAWN_FRUST_THR:
            a_star = int(np.argmin(cb_f[b]))
            m = (op == a_star)
            n_dep_total += int(np.sum(K_reaw[b, m] < p1.k0))
            n_a_star_total += int(np.sum(m))
            K_reaw[b, m] = np.maximum(K_reaw[b, m], p1.k0)
    reaw_min_dK = float(np.min(K_reaw - r1f["K_all"]))
    reaw_depleted_frac = float(n_dep_total / n_a_star_total) if n_a_star_total > 0 else 0.0

    # Record explicit discontinuous capital (Delta F) and Gram (Delta G) jumps at the step-s1 intervention
    gd_eff = degree_scaled_gd(wf.N, len(wf.obs_edges), p1.r, p1.alpha_eq)
    F_pre, _, _ = eval_compact_F(r1f["Q_all"], r1f["R_all"], r1f["K_all"], wf.obs_edges, wf.M_op, p1.r, p1.g1, p1.g2, gd_eff, p1.beta)
    F_reaw_only, _, _ = eval_compact_F(r1f["Q_all"], r1f["R_all"], K_reaw, wf.obs_edges, wf.M_op, p1.r, p1.g1, p1.g2, gd_eff, p1.beta)
    F_kick_only, _, _ = eval_compact_F(Q_kick_all, r1f["R_all"], r1f["K_all"], wf.obs_edges, wf.M_op, p1.r, p1.g1, p1.g2, gd_eff, p1.beta)
    F_kick_reaw, _, _ = eval_compact_F(Q_kick_all, r1f["R_all"], K_reaw, wf.obs_edges, wf.M_op, p1.r, p1.g1, p1.g2, gd_eff, p1.beta)
    F_spawn_only, _, _ = eval_compact_F(Q_spawn_all, R_spawn_all, r1f["K_all"], wf.obs_edges, wf.M_op, p1.r, p1.g1, p1.g2, gd_eff, p1.beta)
    F_spawn_reaw, _, _ = eval_compact_F(Q_spawn_all, R_spawn_all, K_reaw, wf.obs_edges, wf.M_op, p1.r, p1.g1, p1.g2, gd_eff, p1.beta)
    G_pre = np.matmul(r1f["Q_all"], np.swapaxes(r1f["Q_all"], 1, 2))
    G_kick = np.matmul(Q_kick_all, np.swapaxes(Q_kick_all, 1, 2))
    G_spawn = np.matmul(Q_spawn_all, np.swapaxes(Q_spawn_all, 1, 2))
    trig_mask = ff > SPAWN_FRUST_THR
    if np.any(trig_mask):
        jump_dF_reaw = float(np.mean(F_reaw_only[trig_mask] - F_pre[trig_mask]))
        jump_dF_kick = float(np.mean(F_kick_only[trig_mask] - F_pre[trig_mask]))
        jump_dF_kick_reaw = float(np.mean(F_kick_reaw[trig_mask] - F_pre[trig_mask]))
        jump_dF_spawn = float(np.mean(F_spawn_only[trig_mask] - F_pre[trig_mask]))
        jump_dF_spawn_reaw = float(np.mean(F_spawn_reaw[trig_mask] - F_pre[trig_mask]))
        jump_dG_kick = float(np.max(np.abs(G_kick[trig_mask] - G_pre[trig_mask])))
        jump_dG_spawn = float(np.max(np.abs(G_spawn[trig_mask] - G_pre[trig_mask])))
    else:
        jump_dF_reaw = 0.0
        jump_dF_kick = 0.0
        jump_dF_kick_reaw = 0.0
        jump_dF_spawn = 0.0
        jump_dF_spawn_reaw = 0.0
        jump_dG_kick = 0.0
        jump_dG_spawn = 0.0

    # Pre-compute un-triggered replicate continuations once so every arm shares the
    # exact bit-identical autonomous SO(12) trajectory on all un-triggered replicates.
    p_one = CompactEqParams(steps=s2, R_batch=1)
    untrig_cache: Dict[int, Dict[str, np.ndarray]] = {}
    for b in range(R_batch):
        if not trig_mask[b]:
            untrig_cache[b] = run_compact_so(
                wf.N, wf.M_op, 12, wf.obs_edges, p_one, mode="live_eq",
                init_Q=r1f["Q_all"][b : b + 1], init_R=r1f["R_all"][b : b + 1], init_K=r1f["K_all"][b : b + 1],
            )

    def _run_fork_arm(arm_kind: str, K_in: np.ndarray) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
        F_list: List[float] = []
        comps: List[float] = []
        frs: List[float] = []
        rep_out: List[Tuple[Tuple[float, float, float, float, float], Dict[str, np.ndarray]]] = []
        for b in range(R_batch):
            if not trig_mask[b]:
                rb = untrig_cache[b]
            elif arm_kind == "spawn":
                rb = run_compact_so(
                    wf.N, wf.M_op, 32, wf.obs_edges, p_one, mode="live_eq",
                    init_Q=Q_spawn_all[b : b + 1], init_R=R_spawn_all[b : b + 1], init_K=K_in[b : b + 1],
                )
            elif arm_kind == "kick":
                rb = run_compact_so(
                    wf.N, wf.M_op, 12, wf.obs_edges, p_one, mode="live_eq",
                    init_Q=Q_kick_all[b : b + 1], init_R=r1f["R_all"][b : b + 1], init_K=K_in[b : b + 1],
                )
            else:
                rb = run_compact_so(
                    wf.N, wf.M_op, 12, wf.obs_edges, p_one, mode="live_eq",
                    init_Q=r1f["Q_all"][b : b + 1], init_R=r1f["R_all"][b : b + 1], init_K=K_in[b : b + 1],
                )
            h, c, mcos, hcos = _eval_compact_preds(rb["Q"], rb["R"], wf.held_edges, wf.comp_edges, wf.comp_ops)
            wr = _eval_wr(rb["K"], wf.is_lie)
            fr_b, _ = compute_op_frustration(rb["Q_all"], rb["R_all"], wf.obs_edges, wf.M_op)
            F_list.append(float(rb["F"]))
            comps.append(float(c))
            frs.append(float(fr_b[0]))
            rep_out.append(((h, c, hcos, mcos, wr), rb))
        best = int(np.argmax(F_list))
        (h, c, hcos, mcos, wr), best_rb = rep_out[best]
        stats = {
            "held": float(h),
            "comp": float(c),
            "hcos": float(hcos),
            "mcos": float(mcos),
            "wr": float(wr),
            "collapsed": 1.0 if mcos >= 0.95 else 0.0,
            "mean_comp": float(np.mean(comps)),
            "perf_rep": float(np.mean([x >= 0.99 for x in comps])),
            "end_frust": float(np.mean(frs)),
        }
        return stats, best_rb

    s_stay, best_stay = _run_fork_arm("stay", r1f["K_all"])
    s_stay_reaw, _ = _run_fork_arm("stay", K_reaw)
    s_stay_kick_reaw, _ = _run_fork_arm("kick", K_reaw)
    s_spawn_dead, _ = _run_fork_arm("spawn", r1f["K_all"])
    s_spawn_reaw, best_spawn_reaw = _run_fork_arm("spawn", K_reaw)

    # Cold SO(32) matched-horizon reference
    w32 = make_z70_full_orbit_world(seed, D_ambient=32)
    r_cold32 = run_compact_so(w32.N, w32.M_op, 32, w32.obs_edges, CompactEqParams(steps=s1 + s2, R_batch=R_batch), mode="live_eq", seed=_sub_seed(seed, "g3", "cold32"))
    s_cold32 = _eval_batch_stats(r_cold32, w32)

    row: Dict[str, Any] = {
        "seed": seed,
        "trigger_full": trig_f,
        "trigger_small": trig_s,
        "prefix_frust_full": float(np.mean(ff)),
        "prefix_frust_small": float(np.mean(fs)),
        "reaw_min_dK": reaw_min_dK,
        "reaw_depleted_frac": reaw_depleted_frac,
        "jump_dF_reaw": jump_dF_reaw,
        "jump_dF_kick": jump_dF_kick,
        "jump_dF_kick_reaw": jump_dF_kick_reaw,
        "jump_dF_spawn": jump_dF_spawn,
        "jump_dF_spawn_reaw": jump_dF_spawn_reaw,
        "jump_dG_kick": jump_dG_kick,
        "jump_dG_spawn": jump_dG_spawn,
        "cold_so32_comp": s_cold32["comp"],
        "cold_so32_mean_comp": s_cold32["mean_rep_comp"],
        "cold_so32_perf_rep": s_cold32["perf_rep"],
    }
    for pref, st in (
        ("stay", s_stay),
        ("stay_reaw", s_stay_reaw),
        ("stay_kick_reaw", s_stay_kick_reaw),
        ("spawn_dead", s_spawn_dead),
        ("spawn_reaw", s_spawn_reaw),
    ):
        for k, v in st.items():
            row[f"{pref}_{k}"] = v

    arrs: Dict[str, np.ndarray] = {}
    if save_arr:
        arrs["g3_spawn_reaw_Q"] = best_spawn_reaw["Q"]
        arrs["g3_spawn_reaw_R"] = best_spawn_reaw["R"]
        arrs["g3_spawn_reaw_K"] = best_spawn_reaw["K"]
        arrs["g3_stay_Q"] = best_stay["Q"]
        arrs["g3_stay_R"] = best_stay["R"]
        arrs["g3_stay_K"] = best_stay["K"]
    return row, arrs


def _worker_gate4_or_5(args: Tuple[str, int, int, int, bool]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    tag, seed, steps, R_batch, save_arr = args
    if tag == "g4":
        w48 = make_z105_world(seed, D_ambient=48)
        w14 = make_z105_world(seed, D_ambient=14)
        arr_pref = "g4_z105"
    else:
        w48 = make_z210_world(seed, D_ambient=48)
        w14 = make_z210_world(seed, D_ambient=14)
        arr_pref = "g5_z210"
    p = CompactEqParams(steps=steps, R_batch=R_batch)

    r_so48 = run_compact_so(w48.N, w48.M_op, 48, w48.obs_edges, p, mode="live_eq", seed=_sub_seed(seed, tag, "so48"))
    r_so14 = run_compact_so(w14.N, w14.M_op, 14, w14.obs_edges, p, mode="live_eq", seed=_sub_seed(seed, tag, "so14"))
    r_fixed = run_compact_so(w48.N, w48.M_op, 48, w48.obs_edges, p, mode="fixed_gd05", seed=_sub_seed(seed, tag, "so48"))
    r_frozen = run_compact_so(w48.N, w48.M_op, 48, w48.obs_edges, p, mode="frozen_k_eq", seed=_sub_seed(seed, tag, "so48"))
    r_abel = run_compact_so(w48.N, w48.M_op, 48, w48.obs_edges, p, mode="abelian_so2_eq", seed=_sub_seed(seed, tag, "abel"))

    row: Dict[str, Any] = {"seed": seed}
    for pref, res_a, w_a in (
        ("so48", r_so48, w48),
        ("so14", r_so14, w14),
        ("fixed", r_fixed, w48),
        ("frozen", r_frozen, w48),
        ("abelian", r_abel, w48),
    ):
        st = _eval_batch_stats(res_a, w_a)
        for k, v in st.items():
            row[f"{pref}_{k}"] = v

    arrs: Dict[str, np.ndarray] = {}
    if save_arr:
        arrs[f"{arr_pref}_so48_Q"] = r_so48["Q"]
        arrs[f"{arr_pref}_so48_R"] = r_so48["R"]
        arrs[f"{arr_pref}_so48_K"] = r_so48["K"]
        arrs[f"{arr_pref}_perm"] = w48.perm
        arrs[f"{arr_pref}_so14_Q"] = r_so14["Q"]
        arrs[f"{arr_pref}_so14_R"] = r_so14["R"]
    return row, arrs


def _run_suite(mode: str, workers: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    assert_disjoint_splits()
    if mode == "dev":
        g1_z70_s = (DEV_SEEDS[0],)
        g1_z105_s = (DEV_SEEDS[1],)
        g1_z210_s = (DEV_SEEDS[2],)
        g2_s = DEV_SEEDS[:2]
        g3_s = DEV_SEEDS[:2]
        g4_s = DEV_SEEDS[:2]
        g5_s = DEV_SEEDS[:2]
        g1_steps = 400
        main_steps = 800
        g3_s1, g3_s2 = 300, 500
        g23_rb = 4
        g45_rb = 2
    else:
        g1_z70_s = GATE1_Z70_SO32_SEEDS
        g1_z105_s = GATE1_Z105_SO48_SEEDS
        g1_z210_s = GATE1_Z210_SO48_SEEDS
        g2_s = GATE2_Z70_GALOIS_SEEDS
        g3_s = GATE3_Z70_SPAWN_SEEDS
        g4_s = GATE4_Z105_ODD3P_SEEDS
        g5_s = GATE5_Z210_4PRIME_SEEDS
        g1_steps = 3200
        main_steps = 3200
        g3_s1, g3_s2 = 1200, 2000
        g23_rb = 8
        g45_rb = 4

    arrays: Dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        g1_z70 = list(ex.map(_worker_gate1_z70, [(s, g1_steps) for s in g1_z70_s]))
        g1_z105 = list(ex.map(_worker_gate1_z105, [(s, g1_steps) for s in g1_z105_s]))
        g1_z210_pairs = list(ex.map(_worker_gate1_z210_and_lift, [(s, g1_steps) for s in g1_z210_s]))
        g1_z210 = [p[0] for p in g1_z210_pairs]
        g1_lift = [p[1] for p in g1_z210_pairs]

        g2_res = list(ex.map(_worker_gate2, [(s, main_steps, g23_rb, i == 0) for i, s in enumerate(g2_s)]))
        g3_res = list(ex.map(_worker_gate3, [(s, g3_s1, g3_s2, g23_rb, i == 0) for i, s in enumerate(g3_s)]))
        g4_res = list(ex.map(_worker_gate4_or_5, [("g4", s, main_steps, g45_rb, i == 0) for i, s in enumerate(g4_s)]))
        g5_res = list(ex.map(_worker_gate4_or_5, [("g5", s, main_steps, g45_rb, i == 0) for i, s in enumerate(g5_s)]))

    for res_list in (g2_res, g3_res, g4_res, g5_res):
        for _, arrs in res_list:
            arrays.update(arrs)

    raw = {
        "experiment": "R-X15",
        "mode": mode,
        "alpha_eq": ALPHA_EQ,
        "beta_compact_eq": BETA_COMPACT_EQ,
        "spawn_frust_thr": SPAWN_FRUST_THR,
        "spawn_eps_orth": SPAWN_EPS_ORTH,
        "gate1": {"z70": g1_z70, "z105": g1_z105, "z210": g1_z210, "lift": g1_lift},
        "gate2": [p[0] for p in g2_res],
        "gate3": [p[0] for p in g3_res],
        "gate4": [p[0] for p in g4_res],
        "gate5": [p[0] for p in g5_res],
    }
    return raw, arrays


def _write_outputs(
    out_dir: Path,
    raw: Dict[str, Any],
    verdict: Dict[str, Any],
    summary: Dict[str, Any],
    arrays: Dict[str, np.ndarray],
    execution_pin: str,
    bundle_digests: Dict[str, str],
    bundle_sha256: str,
    wall_s: float,
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_results.json"
    ver_path = out_dir / "verdict.json"
    sum_path = out_dir / "summary.json"
    npz_path = out_dir / "raw_arrays.npz"
    man_path = out_dir / "manifest.json"
    sha_path = out_dir / "receipts.sha256"
    tel_path = out_dir / "runtime_telemetry.json"

    raw_path.write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n")
    ver_path.write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
    sum_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_deterministic_npz(npz_path, arrays)

    det_digests = {name: _sha256_file(out_dir / name) for name in DETERMINISTIC_FILES}
    manifest = {
        "experiment": "R-X15",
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
    if expected_manifest.get("mode") != "production":
        raise RuntimeError(f"Replay expects archived mode='production', got {expected_manifest.get('mode')!r}")
    live_digests, live_bundle = compute_bundle_digests(repo_root)
    if live_digests != expected_manifest.get("bundle_files_sha256") or live_bundle != expected_manifest["pre_run_bundle_sha256"]:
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

    if args.mode == "production":
        if not clean:
            raise RuntimeError(f"Confirmatory production run requires clean Git HEAD:\n{porcelain}")
        bundle_digests, bundle_sha = compute_bundle_digests(REPO_ROOT)
        if not args.force:
            existing = [
                n for n in (DETERMINISTIC_FILES + ("manifest.json", "receipts.sha256"))
                if (args.out / n).exists()
            ]
            if existing:
                raise RuntimeError(
                    f"Refusing to overwrite archived deterministic outputs in {args.out}: {existing}"
                )
        t0 = time.perf_counter()
        raw, arrays = _run_suite("production", args.workers)
        verdict, summary = evaluate_all_gates(raw)
        wall_s = time.perf_counter() - t0
        _write_outputs(args.out, raw, verdict, summary, arrays, head, bundle_digests, bundle_sha, wall_s)
        print(
            f"PRODUCTION COMPLETE in {wall_s:.1f}s | overall_pass={verdict['overall_pass']} "
            f"({verdict['n_gates_passed']}/5 gates, {verdict['n_checks_passed']}/{verdict['n_checks_total']} checks) "
            f"| pin={head[:12]} | bundle={bundle_sha[:12]}"
        )
        for i in range(1, 6):
            g = verdict["gates"][f"gate{i}"]
            print(f"  Gate {i}: {'PASS' if g['pass'] else 'FAIL'} ({sum(g['checks'].values())}/{len(g['checks'])})")

    elif args.mode == "dev":
        t0 = time.perf_counter()
        raw, arrays = _run_suite("dev", args.workers)
        verdict, summary = evaluate_all_gates(raw)
        wall_s = time.perf_counter() - t0
        if args.out != DEFAULT_OUT:
            bundle_digests, bundle_sha = compute_bundle_digests(REPO_ROOT)
            _write_outputs(args.out, raw, verdict, summary, arrays, head, bundle_digests, bundle_sha, wall_s)
        print(
            f"DEV SMOKE COMPLETE in {wall_s:.1f}s | overall_pass={verdict['overall_pass']} "
            f"({verdict['n_gates_passed']}/5 gates, {verdict['n_checks_passed']}/{verdict['n_checks_total']} checks)"
        )
        for i in range(1, 6):
            g = verdict["gates"][f"gate{i}"]
            failed = [k for k, v in g["checks"].items() if not v]
            print(
                f"  Gate {i}: {'PASS' if g['pass'] else 'FAIL'} ({sum(g['checks'].values())}/{len(g['checks'])})"
                + (f" failed={failed}" if failed else "")
            )

    elif args.mode == "replay":
        exp_dir = args.expected
        exp_manifest = json.loads((exp_dir / "manifest.json").read_text())
        verify_replay_pin(REPO_ROOT, exp_manifest)
        bundle_digests, bundle_sha = compute_bundle_digests(REPO_ROOT)
        t0 = time.perf_counter()
        raw, arrays = _run_suite("production", args.workers)
        verdict, summary = evaluate_all_gates(raw)
        wall_s = time.perf_counter() - t0
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            _write_outputs(tmp_dir, raw, verdict, summary, arrays, exp_manifest["execution_pin_commit"], bundle_digests, bundle_sha, wall_s)
            for fname in DETERMINISTIC_FILES + ("manifest.json", "receipts.sha256"):
                got_h = _sha256_file(tmp_dir / fname)
                exp_h = _sha256_file(exp_dir / fname)
                if got_h != exp_h:
                    raise RuntimeError(f"REPLAY MISMATCH on {fname}: got {got_h} != expected {exp_h}")
        print(
            f"REPLAY PASS (100% BIT-EXACT across all artifacts) in {wall_s:.1f}s "
            f"| pin={exp_manifest['execution_pin_commit'][:12]} | bundle={bundle_sha[:12]}"
        )


if __name__ == "__main__":
    main()
