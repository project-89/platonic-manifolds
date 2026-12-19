"""Pre-registered runner and bit-exact deterministic replay harness for Experiment R-X14."""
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

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DEFAULT_OUT = REPO_ROOT / "results" / "geometry_of_number" / "prime_ladder_phase"

if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from prime_ladder_phase.physics import (
    ALPHA_EQ,
    ALPHA_PHASE_GRID,
    BETA_COMPACT_EQ,
    AdelicEqParams,
    CompactEqParams,
    init_conformal_state,
    random_so_batch,
    run_adelic_crystal,
    run_compact_so,
)
from prime_ladder_phase.score import evaluate_all_gates
from prime_ladder_phase.worlds import (
    ALL_PRODUCTION_SEEDS,
    DEV_SEEDS,
    GATE1_ADELIC_SEEDS,
    GATE1_Z66_SEEDS,
    GATE1_Z70_SEEDS,
    GATE2_Z30_TAIL_SEEDS,
    GATE3_LADDER_Z30_SEEDS,
    GATE3_LADDER_Z42_SEEDS,
    GATE3_LADDER_Z66_SEEDS,
    GATE3_LADDER_Z70_SEEDS,
    GATE4_PHASE_Z42_SEEDS,
    GATE4_PHASE_Z70_SEEDS,
    GATE5_ADELIC_TAIL_SEEDS,
    assert_disjoint_splits,
    make_adelic_world,
    make_highdeg_z30_world,
    make_highdeg_z42_world,
    make_highdeg_z66_world,
    make_highdeg_z70_world,
)

BUNDLE_FILES = (
    "experiments/geometry_of_number/prime_ladder_phase/PROTOCOL.md",
    "experiments/geometry_of_number/prime_ladder_phase/REPLAY.md",
    "experiments/geometry_of_number/prime_ladder_phase/__init__.py",
    "experiments/geometry_of_number/prime_ladder_phase/worlds.py",
    "experiments/geometry_of_number/prime_ladder_phase/physics.py",
    "experiments/geometry_of_number/prime_ladder_phase/score.py",
    "experiments/geometry_of_number/prime_ladder_phase/run.py",
    "experiments/geometry_of_number/prime_ladder_phase/test_prime_ladder_phase.py",
    "experiments/geometry_of_number/prime_ladder_phase_proof/PrimeLadderPhase.lean",
    "experiments/geometry_of_number/prime_ladder_phase_proof/README.md",
    "experiments/geometry_of_number/prime_ladder_phase_proof/check.py",
    "experiments/geometry_of_number/prime_ladder_phase_proof/receipt.json",
)

DETERMINISTIC_FILES = (
    "raw_results.json",
    "verdict.json",
    "summary.json",
    "raw_arrays.npz",
)

TIE_TOL = 1e-12
ALPHA_TAG_PAIRS: Tuple[Tuple[float, str], ...] = (
    (0.03, "a003"),
    (0.08, "a008"),
    (0.15, "a015"),
    (0.25, "a025"),
    (0.45, "a045"),
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _sub_seed(world_seed: int, gate_tag: str, purpose: str) -> int:
    digest = hashlib.sha256(f"rx14:{gate_tag}:{purpose}:{world_seed}".encode("utf-8")).digest()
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


def _unique_argmin(dists: np.ndarray, tol: float = TIE_TOL) -> int:
    mn = float(np.min(dists))
    winners = np.flatnonzero(dists <= mn + tol)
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


def _roundtrip_npz(arrays: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    buf.seek(0)
    with np.load(buf) as data:
        return {k: np.array(data[k], copy=True) for k in data.files}


# =============================================================================
# PER-WORLD WORKER FUNCTIONS (TOP-LEVEL FOR MACOS SPAWN MULTIPROCESSING)
# =============================================================================

def _run_gate1_compact_world(world, gate_tag: str) -> Dict[str, Any]:
    params = CompactEqParams(steps=3200, R_batch=2)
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

    # RK2 dt -> dt/2 -> dt/4 over T = 8.0 on the exact autonomous equilibrium flow
    Q0_1, R0_1, K0_1 = Q0[:1].copy(), R0[:1].copy(), K0[:1].copy()
    r_c = run_compact_so(world.N, world.M_op, world.D_ambient, world.obs_edges, CompactEqParams(dt=0.04, steps=200, R_batch=1), mode="live_eq", init_Q=Q0_1, init_R=R0_1, init_K=K0_1)
    r_f = run_compact_so(world.N, world.M_op, world.D_ambient, world.obs_edges, CompactEqParams(dt=0.02, steps=400, R_batch=1), mode="live_eq", init_Q=Q0_1, init_R=R0_1, init_K=K0_1)
    r_u = run_compact_so(world.N, world.M_op, world.D_ambient, world.obs_edges, CompactEqParams(dt=0.01, steps=800, R_batch=1), mode="live_eq", init_Q=Q0_1, init_R=R0_1, init_K=K0_1)
    err_cf = float(np.linalg.norm(r_c["Q"] - r_f["Q"]) + np.linalg.norm(r_c["R"] - r_f["R"]) + np.linalg.norm(r_c["K"] - r_f["K"]))
    err_fu = float(np.linalg.norm(r_f["Q"] - r_u["Q"]) + np.linalg.norm(r_f["R"] - r_u["R"]) + np.linalg.norm(r_f["K"] - r_u["K"]))
    refine_ratio = err_fu / max(err_cf, 1e-15)

    # Same-trajectory full-horizon dt -> dt/2 prediction agreement
    b_idx = int(res["best_idx"])
    r_full_f = run_compact_so(
        world.N, world.M_op, world.D_ambient, world.obs_edges,
        CompactEqParams(dt=0.02, steps=6400, R_batch=1), mode="live_eq",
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


def _worker_gate1_z70(seed: int) -> Dict[str, Any]:
    return _run_gate1_compact_world(make_highdeg_z70_world(seed=seed, frac_lie=0.25), "g1_z70")


def _worker_gate1_z66(seed: int) -> Dict[str, Any]:
    return _run_gate1_compact_world(make_highdeg_z66_world(seed=seed, frac_lie=0.25), "g1_z66")


def _worker_gate1_adelic(seed: int) -> Dict[str, Any]:
    world = make_adelic_world(seed=seed, frac_lie=0.25)
    params = AdelicEqParams(steps=6000, R_batch=2)
    rng_init = np.random.default_rng(_sub_seed(seed, "g1_adelic", "init"))
    x0, y0, lam0, bt0 = init_conformal_state(rng_init, 2, world.W, 6)
    Q0 = rng_init.normal(0.0, 1.0, size=(2, world.W, 8))
    Q0 /= np.linalg.norm(Q0, axis=2, keepdims=True)
    R0 = random_so_batch(rng_init, 2, 5, 8, abelian=False)
    K_sh0 = np.full((2, len(world.sh_edges)), params.k0, dtype=np.float64)
    K_ar0 = np.full((2, len(world.ar_edges)), params.k0, dtype=np.float64)
    K_fi0 = np.full((2, len(world.fi_edges)), params.k0, dtype=np.float64)
    bundle0 = {
        "x": x0, "y": y0, "lam": lam0, "bt": bt0,
        "Q": Q0, "R": R0,
        "K_sh_ar": K_sh0, "K_sh_fi": K_sh0.copy(),
        "K_ar": K_ar0, "K_fi": K_fi0,
    }

    res = run_adelic_crystal(
        world.W, world.sh_edges, world.ar_edges, world.fi_edges, params,
        mode="live_adelic_eq", init_bundle=bundle0, record_audit=True,
    )
    snap = _roundtrip_npz({
        "x": res["x_all"], "y": res["y_all"], "lam": res["lam_all"], "bt": res["bt_all"],
        "Q": res["Q_all"], "R": res["R_all"],
        "K_sh_ar": res["K_sh_ar_all"], "K_sh_fi": res["K_sh_fi_all"],
        "K_ar": res["K_ar_all"], "K_fi": res["K_fi_all"],
    })
    rest = run_adelic_crystal(
        world.W, world.sh_edges, world.ar_edges, world.fi_edges,
        AdelicEqParams(steps=0, R_batch=2, T_cool=0.0),
        mode="live_adelic_eq", init_bundle=snap,
    )
    restore_state_diff = float(max(
        np.max(np.abs(rest["x_all"] - res["x_all"])),
        np.max(np.abs(rest["y_all"] - res["y_all"])),
        np.max(np.abs(rest["lam_all"] - res["lam_all"])),
        np.max(np.abs(rest["bt_all"] - res["bt_all"])),
        np.max(np.abs(rest["Q_all"] - res["Q_all"])),
        np.max(np.abs(rest["R_all"] - res["R_all"])),
        np.max(np.abs(rest["K_sh_ar_all"] - res["K_sh_ar_all"])),
        np.max(np.abs(rest["K_sh_fi_all"] - res["K_sh_fi_all"])),
        np.max(np.abs(rest["K_ar_all"] - res["K_ar_all"])),
        np.max(np.abs(rest["K_fi_all"] - res["K_fi_all"])),
    ))
    restore_F_diff = float(np.max(np.abs(rest["F_all"] - res["F_all"])))

    b1 = {k: v[:1].copy() for k, v in bundle0.items()}
    r_c = run_adelic_crystal(world.W, world.sh_edges, world.ar_edges, world.fi_edges, AdelicEqParams(dt=0.010, steps=500, R_batch=1, T_cool=2.5, T_k_start=1.5, T_k_span=1.5), init_bundle=b1)
    r_f = run_adelic_crystal(world.W, world.sh_edges, world.ar_edges, world.fi_edges, AdelicEqParams(dt=0.005, steps=1000, R_batch=1, T_cool=2.5, T_k_start=1.5, T_k_span=1.5), init_bundle=b1)
    r_u = run_adelic_crystal(world.W, world.sh_edges, world.ar_edges, world.fi_edges, AdelicEqParams(dt=0.0025, steps=2000, R_batch=1, T_cool=2.5, T_k_start=1.5, T_k_span=1.5), init_bundle=b1)

    def _ad_diff(a, b):
        return float(
            np.linalg.norm(a["x"] - b["x"]) + np.linalg.norm(a["y"] - b["y"])
            + np.linalg.norm(a["lam"] - b["lam"]) + np.linalg.norm(a["bt"] - b["bt"])
            + np.linalg.norm(a["Q"] - b["Q"]) + np.linalg.norm(a["R"] - b["R"])
            + np.linalg.norm(a["K_sh"] - b["K_sh"]) + np.linalg.norm(a["K_ar"] - b["K_ar"]) + np.linalg.norm(a["K_fi"] - b["K_fi"])
        )

    err_cf = _ad_diff(r_c, r_f)
    err_fu = _ad_diff(r_f, r_u)
    refine_ratio = err_fu / max(err_cf, 1e-15)

    b_idx = int(res["best_idx"])
    bb = {k: v[b_idx : b_idx + 1].copy() for k, v in bundle0.items()}
    r_full_f = run_adelic_crystal(
        world.W, world.sh_edges, world.ar_edges, world.fi_edges,
        AdelicEqParams(dt=0.005, steps=12000, R_batch=1),
        mode="live_adelic_eq", init_bundle=bb,
    )
    ar_held = np.concatenate([world.sh_held, world.ar_held], axis=0)
    fi_held = np.concatenate([world.sh_held, world.fi_held], axis=0)
    agree = 0
    for s, _d, o in ar_held:
        o_i = int(o)
        p1 = _unique_argmin(np.abs(res["x"] - (math.exp(float(res["lam"][o_i])) * float(res["x"][int(s)]) + float(res["b"][o_i]))))
        p2 = _unique_argmin(np.abs(r_full_f["x"] - (math.exp(float(r_full_f["lam"][o_i])) * float(r_full_f["x"][int(s)]) + float(r_full_f["b"][o_i]))))
        if p1 == p2:
            agree += 1
    for s, _d, o in fi_held:
        p1 = _unique_argmax(res["Q"] @ (res["R"][int(o)] @ res["Q"][int(s)]))
        p2 = _unique_argmax(r_full_f["Q"] @ (r_full_f["R"][int(o)] @ r_full_f["Q"][int(s)]))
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
        "refine_pred_agree": agree / max(1, len(ar_held) + len(fi_held)),
    }


def _worker_gate2_z30_tail(seed: int) -> Dict[str, Any]:
    """Gate 2: Tail-powered high-degree 5-op Z_30 (+1,+2,+3,*7,*11, +25% added lies) in SO(8)."""
    world = make_highdeg_z30_world(seed=seed, frac_lie=0.25)
    params = CompactEqParams(steps=3200, R_batch=8)
    row: Dict[str, Any] = {"seed": seed, "d_bar": float(2.0 * len(world.obs_edges) / world.N)}
    s_init = _sub_seed(seed, "g2_z30_tail", "solver")
    for arm in ("live_eq", "fixed_gd05", "frozen_k_eq", "abelian_so2_eq"):
        res = run_compact_so(world.N, world.M_op, world.D_ambient, world.obs_edges, params, mode=arm, seed=s_init)
        h, c, mc, hc = _eval_compact_preds(res["Q"], res["R"], world.held_edges, world.comp_edges, world.comp_ops)
        row[f"{arm}_held"] = h
        row[f"{arm}_comp"] = c
        row[f"{arm}_max_cos"] = mc
        row[f"{arm}_held_cos"] = hc
        row[f"{arm}_wr"] = _eval_wr(res["K"], world.is_lie)
    return row


def _run_gate3_ladder_world(world, tag: str, save_seed_set: Tuple[int, ...]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    params = CompactEqParams(steps=3200, R_batch=8)
    row: Dict[str, Any] = {
        "seed": world.seed,
        "modulus": world.N,
        "D_ambient": world.D_ambient,
        "d_bar": float(2.0 * len(world.obs_edges) / world.N),
    }
    arrs: Dict[str, np.ndarray] = {}
    s_init = _sub_seed(world.seed, f"g3_ladder_{tag}", "solver")
    for arm in ("live_eq", "fixed_gd05", "frozen_k_eq", "abelian_so2_eq", "live_nematic"):
        res = run_compact_so(world.N, world.M_op, world.D_ambient, world.obs_edges, params, mode=arm, seed=s_init)
        h, c, mc, hc = _eval_compact_preds(res["Q"], res["R"], world.held_edges, world.comp_edges, world.comp_ops)
        row[f"{arm}_held"] = h
        row[f"{arm}_comp"] = c
        row[f"{arm}_max_cos"] = mc
        row[f"{arm}_held_cos"] = hc
        row[f"{arm}_wr"] = _eval_wr(res["K"], world.is_lie)
        if arm == "live_eq" and world.seed in save_seed_set:
            arrs[f"g3_{tag}_s{world.seed}_Q"] = res["Q"]
            arrs[f"g3_{tag}_s{world.seed}_R"] = res["R"]
            arrs[f"g3_{tag}_s{world.seed}_K"] = res["K"]
            arrs[f"g3_{tag}_s{world.seed}_perm"] = world.perm
    return row, arrs


def _worker_gate3_z30(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    return _run_gate3_ladder_world(make_highdeg_z30_world(seed=seed, frac_lie=0.25), "z30", (GATE3_LADDER_Z30_SEEDS[0], DEV_SEEDS[0]))


def _worker_gate3_z42(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    return _run_gate3_ladder_world(make_highdeg_z42_world(seed=seed, frac_lie=0.25), "z42", (GATE3_LADDER_Z42_SEEDS[0], DEV_SEEDS[0]))


def _worker_gate3_z66(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    return _run_gate3_ladder_world(make_highdeg_z66_world(seed=seed, frac_lie=0.25), "z66", (GATE3_LADDER_Z66_SEEDS[0], DEV_SEEDS[0]))


def _worker_gate3_z70(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    return _run_gate3_ladder_world(make_highdeg_z70_world(seed=seed, frac_lie=0.25), "z70", (GATE3_LADDER_Z70_SEEDS[0], DEV_SEEDS[0]))


def _run_gate4_phase_world(world, tag: str) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "seed": world.seed,
        "modulus": world.N,
        "D_ambient": world.D_ambient,
        "d_bar": float(2.0 * len(world.obs_edges) / world.N),
    }
    s_init = _sub_seed(world.seed, f"g4_phase_{tag}", "solver")
    for alpha, atag in ALPHA_TAG_PAIRS:
        params = CompactEqParams(steps=3200, R_batch=8, alpha_eq=alpha)
        res = run_compact_so(world.N, world.M_op, world.D_ambient, world.obs_edges, params, mode="live_eq", seed=s_init)
        h, c, mc, hc = _eval_compact_preds(res["Q"], res["R"], world.held_edges, world.comp_edges, world.comp_ops)
        row[f"{atag}_held"] = h
        row[f"{atag}_comp"] = c
        row[f"{atag}_max_cos"] = mc
        row[f"{atag}_held_cos"] = hc
        row[f"{atag}_wr"] = _eval_wr(res["K"], world.is_lie)
        row[f"{atag}_gd"] = float(res["gd_used"])
    return row


def _worker_gate4_z42(seed: int) -> Dict[str, Any]:
    return _run_gate4_phase_world(make_highdeg_z42_world(seed=seed, frac_lie=0.25), "z42")


def _worker_gate4_z70(seed: int) -> Dict[str, Any]:
    return _run_gate4_phase_world(make_highdeg_z70_world(seed=seed, frac_lie=0.25), "z70")


def _worker_gate5_adelic_tail(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Gate 5: Tail-powered Joint Adelic crystal Aff+(R) x SO(8) & confirmatory cross-place rescue."""
    world = make_adelic_world(seed=seed, frac_lie=0.25)
    params = AdelicEqParams(steps=6000, R_batch=8)
    row: Dict[str, Any] = {"seed": seed}
    arrs: Dict[str, np.ndarray] = {}

    def _eval_ad(res: Dict[str, np.ndarray], pfx: str) -> None:
        x, lam, b = res["x"], res["lam"], res["b"]
        Q, R = res["Q"], res["R"]
        ar_held = np.concatenate([world.sh_held, world.ar_held], axis=0)
        ar_ok = sum(
            1 for s, d, o in ar_held
            if _unique_argmin(np.abs(x - (math.exp(float(lam[int(o)])) * float(x[int(s)]) + float(b[int(o)])))) == int(d)
        )
        u0s = [-float(b[k]) / (math.exp(float(lam[k])) - 1.0) for k in range(3, 6) if abs(math.exp(float(lam[k])) - 1.0) > 1e-2]
        u0 = float(np.median(u0s)) if u0s else 0.0
        step_b = float(b[0]) if abs(float(b[0])) > 1e-6 else 1.0
        n_hat = (x[world.perm] - u0) / step_b
        W = world.W
        ord_ok = sum(1 for i in range(W) for j in range(i + 1, W) if n_hat[i] < n_hat[j])
        fi_held = np.concatenate([world.sh_held, world.fi_held], axis=0)
        fi_ok = sum(1 for s, d, o in fi_held if _unique_argmax(Q @ (R[int(o)] @ Q[int(s)])) == int(d))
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

    s_init = _sub_seed(seed, "g5_adelic_tail", "solver")
    for mode, pfx in (
        ("live_adelic_eq", "live"),
        ("rx12_anneal_adelic", "rx12"),
        ("decoupled_places", "decoupled"),
        ("frozen_k_adelic", "frozen"),
    ):
        res = run_adelic_crystal(world.W, world.sh_edges, world.ar_edges, world.fi_edges, params, mode=mode, seed=s_init)
        _eval_ad(res, pfx)
        if mode == "live_adelic_eq" and seed in (GATE5_ADELIC_TAIL_SEEDS[0], DEV_SEEDS[0]):
            arrs[f"g5_s{seed}_x"] = res["x"]
            arrs[f"g5_s{seed}_lam"] = res["lam"]
            arrs[f"g5_s{seed}_Q"] = res["Q"]
            arrs[f"g5_s{seed}_R"] = res["R"]
            arrs[f"g5_s{seed}_K_sh"] = res["K_sh"]
            arrs[f"g5_s{seed}_perm"] = world.perm
    return row, arrs


def _run_suite(mode: str, workers: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    assert_disjoint_splits()
    if mode == "dev":
        g1_70_s = DEV_SEEDS[:1]
        g1_66_s = DEV_SEEDS[1:2]
        g1_ad_s = DEV_SEEDS[2:3]
        g2_s = DEV_SEEDS[:2]
        g3_30_s = DEV_SEEDS[:2]
        g3_42_s = DEV_SEEDS[:2]
        g3_66_s = DEV_SEEDS[:2]
        g3_70_s = DEV_SEEDS[:2]
        g4_42_s = DEV_SEEDS[:2]
        g4_70_s = DEV_SEEDS[:2]
        g5_s = DEV_SEEDS[:2]
    else:
        g1_70_s = GATE1_Z70_SEEDS
        g1_66_s = GATE1_Z66_SEEDS
        g1_ad_s = GATE1_ADELIC_SEEDS
        g2_s = GATE2_Z30_TAIL_SEEDS
        g3_30_s = GATE3_LADDER_Z30_SEEDS
        g3_42_s = GATE3_LADDER_Z42_SEEDS
        g3_66_s = GATE3_LADDER_Z66_SEEDS
        g3_70_s = GATE3_LADDER_Z70_SEEDS
        g4_42_s = GATE4_PHASE_Z42_SEEDS
        g4_70_s = GATE4_PHASE_Z70_SEEDS
        g5_s = GATE5_ADELIC_TAIL_SEEDS

    def _map(fn, items):
        if workers <= 1 or len(items) <= 1:
            return [fn(x) for x in items]
        with ProcessPoolExecutor(max_workers=min(workers, len(items))) as ex:
            return list(ex.map(fn, items))

    arrays: Dict[str, np.ndarray] = {}
    g1_70 = _map(_worker_gate1_z70, g1_70_s)
    g1_66 = _map(_worker_gate1_z66, g1_66_s)
    g1_ad = _map(_worker_gate1_adelic, g1_ad_s)
    g2 = _map(_worker_gate2_z30_tail, g2_s)

    g3_30_res = _map(_worker_gate3_z30, g3_30_s)
    g3_42_res = _map(_worker_gate3_z42, g3_42_s)
    g3_66_res = _map(_worker_gate3_z66, g3_66_s)
    g3_70_res = _map(_worker_gate3_z70, g3_70_s)
    g3_30 = [r[0] for r in g3_30_res]
    g3_42 = [r[0] for r in g3_42_res]
    g3_66 = [r[0] for r in g3_66_res]
    g3_70 = [r[0] for r in g3_70_res]
    for grp in (g3_30_res, g3_42_res, g3_66_res, g3_70_res):
        for _, arr_d in grp:
            arrays.update(arr_d)

    g4_42 = _map(_worker_gate4_z42, g4_42_s)
    g4_70 = _map(_worker_gate4_z70, g4_70_s)

    g5_res = _map(_worker_gate5_adelic_tail, g5_s)
    g5 = [r[0] for r in g5_res]
    for _, arr_d in g5_res:
        arrays.update(arr_d)

    raw = {
        "schema_version": "r_x14_v1",
        "mode": mode,
        "universal_law": {
            "alpha_eq": ALPHA_EQ,
            "beta_compact_eq": BETA_COMPACT_EQ,
            "alpha_phase_grid": list(ALPHA_PHASE_GRID),
        },
        "gate1_z70": g1_70,
        "gate1_z66": g1_66,
        "gate1_adelic": g1_ad,
        "gate2_z30_tail": g2,
        "gate3_ladder_z30": g3_30,
        "gate3_ladder_z42": g3_42,
        "gate3_ladder_z66": g3_66,
        "gate3_ladder_z70": g3_70,
        "gate4_phase_z42": g4_42,
        "gate4_phase_z70": g4_70,
        "gate5_adelic_tail": g5,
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
        "experiment": "R-X14",
        "overall_pass": verdict["summary"]["overall_pass"],
        "n_gates_passed": verdict["summary"]["n_gates_passed"],
        "n_gates_total": verdict["summary"]["n_gates_total"],
        "n_checks_passed": verdict["summary"]["n_checks_passed"],
        "n_checks_total": verdict["summary"]["n_checks_total"],
        "gate_pass_map": {f"gate{i}": verdict["gates"][f"gate{i}"]["pass"] for i in range(1, 6)},
        "gates": {f"gate{i}": verdict["summary"][f"gate{i}"] for i in range(1, 6)},
    }
    sum_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_deterministic_npz(npz_path, arrays)

    det_digests = {name: _sha256_file(out_dir / name) for name in DETERMINISTIC_FILES}
    manifest = {
        "experiment": "R-X14",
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
                    f"Refusing to overwrite archived deterministic outputs in {args.out}: {existing} "
                    f"(pass --force or choose a fresh --out directory)"
                )
        t0 = time.perf_counter()
        raw, arrays = _run_suite("production", args.workers)
        verdict = evaluate_all_gates(raw)
        wall_s = time.perf_counter() - t0
        _write_outputs(args.out, raw, verdict, arrays, head, bundle_digests, bundle_sha, wall_s)
        s = verdict["summary"]
        print(f"PRODUCTION COMPLETE in {wall_s:.1f}s | overall_pass={s['overall_pass']} ({s['n_gates_passed']}/5 gates, {s['n_checks_passed']}/{s['n_checks_total']} checks) | pin={head[:12]} | bundle={bundle_sha[:12]}")
        for i in range(1, 6):
            g = verdict["gates"][f"gate{i}"]
            print(f"  Gate {i}: {'PASS' if g['pass'] else 'FAIL'} ({sum(g['checks'].values())}/{len(g['checks'])})")

    elif args.mode == "dev":
        t0 = time.perf_counter()
        raw, arrays = _run_suite("dev", args.workers)
        verdict = evaluate_all_gates(raw)
        wall_s = time.perf_counter() - t0
        s = verdict["summary"]
        print(f"DEV SMOKE COMPLETE in {wall_s:.1f}s | overall_pass={s['overall_pass']} ({s['n_gates_passed']}/5 gates, {s['n_checks_passed']}/{s['n_checks_total']} checks)")
        for i in range(1, 6):
            g = verdict["gates"][f"gate{i}"]
            failed = [k for k, v in g["checks"].items() if not v]
            print(f"  Gate {i}: {'PASS' if g['pass'] else 'FAIL'} ({sum(g['checks'].values())}/{len(g['checks'])})" + (f" failed={failed}" if failed else ""))

    elif args.mode == "replay":
        exp_dir = args.expected
        exp_manifest = json.loads((exp_dir / "manifest.json").read_text())
        verify_replay_pin(REPO_ROOT, exp_manifest)
        bundle_digests, bundle_sha = compute_bundle_digests(REPO_ROOT)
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
