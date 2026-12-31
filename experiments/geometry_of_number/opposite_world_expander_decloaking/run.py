"""CLI driver & bit-exact deterministic replay runner for Experiment R-J20 (The Opposite World).

Usage:
  python3 -B -O experiments/geometry_of_number/opposite_world_expander_decloaking/run.py --print-bundle-sha
  python3 -B -O experiments/geometry_of_number/opposite_world_expander_decloaking/run.py --smoke --workers 8
  python3 -B -O experiments/geometry_of_number/opposite_world_expander_decloaking/run.py --confirm --workers 8
  python3 -B -O experiments/geometry_of_number/opposite_world_expander_decloaking/run.py --replay-verify --workers 8
"""
from __future__ import annotations

import os
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
from scipy.special import ive

# Allow direct script execution (`python3 .../run.py`) as well as `-m` import
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.geometry_of_number.opposite_world_expander_decloaking.physics import (
    K_STAR,
    R_u1_cf,
    active_topology_stats,
    circular_partition_accuracy,
    clr_cost,
    clr_drift,
    compute_auroc,
    deg_balanced_free_capital,
    effective_conductance,
    evolve_deg_balanced_rk2,
    evolve_deg_balanced_split_euler,
    evolve_so_cayley_euler,
    evolve_so_rk2,
    fixed_threshold_f1,
    mat_alignments,
    mat_free_capital,
    oracle_best_f1,
    partition_accuracy,
    signed_perm_group_b3_second_moment,
    spectral_readouts_exact,
    static_spectral_baselines_so,
    triangle_holonomy_baseline,
)
from experiments.geometry_of_number.opposite_world_expander_decloaking.score import score_all
from experiments.geometry_of_number.opposite_world_expander_decloaking.worlds import (
    G2_DT,
    G2_ETA_K,
    G2_ETA_TH,
    G2_GAMMA_BIFURC,
    G2_T_RAND,
    G2_T_THM4,
    G2_THM4_ETA_K,
    G2_THM4_ETA_TH,
    K_FLOOR,
    R_EFF,
    SO_DT,
    SO_ETA_K,
    SO_T_G3A,
    SO_T_G3B,
    SO_T_G4,
    WorldTask,
    build_buried_nnn_sheet_in_expander,
    build_tasks,
    make_deg_matched_expander,
    make_dense_sbm,
    rand_so2_block_batch,
    rand_so_batch,
)


BUNDLE_FILES = (
    "experiments/geometry_of_number/opposite_world_expander_decloaking/PROTOCOL.md",
    "experiments/geometry_of_number/opposite_world_expander_decloaking/REPLAY.md",
    "experiments/geometry_of_number/opposite_world_expander_decloaking/__init__.py",
    "experiments/geometry_of_number/opposite_world_expander_decloaking/physics.py",
    "experiments/geometry_of_number/opposite_world_expander_decloaking/run.py",
    "experiments/geometry_of_number/opposite_world_expander_decloaking/score.py",
    "experiments/geometry_of_number/opposite_world_expander_decloaking/test_opposite_world_expander_decloaking.py",
    "experiments/geometry_of_number/opposite_world_expander_decloaking/worlds.py",
    "experiments/geometry_of_number/opposite_world_expander_decloaking_proof/OppositeWorldExpanderDecloaking.lean",
    "experiments/geometry_of_number/opposite_world_expander_decloaking_proof/README.md",
    "experiments/geometry_of_number/opposite_world_expander_decloaking_proof/check.py",
    "experiments/geometry_of_number/opposite_world_expander_decloaking_proof/receipt.json",
)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_bundle_sha(repo_root: Path) -> tuple[str, dict[str, str]]:
    per_file: dict[str, str] = {}
    h = hashlib.sha256()
    for rel in sorted(BUNDLE_FILES):
        p = repo_root / rel
        digest = file_sha256(p)
        per_file[rel] = digest
        h.update(f"{digest}  {rel}\n".encode("utf-8"))
    return h.hexdigest(), per_file


def check_clean_git_pin(repo_root: Path) -> str:
    head = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"]).decode().strip()
    porcelain = subprocess.check_output(
        ["git", "-C", str(repo_root), "status", "--porcelain", "--", *BUNDLE_FILES]
    ).decode().strip()
    if porcelain:
        raise RuntimeError(f"Dirty bundle files detected before --confirm:\n{porcelain}")
    return head


# ==============================================================================
# Individual Task Workers
# ==============================================================================

def _run_g1_spot(task: WorldTask) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    rng = np.random.default_rng(task.seed)
    # 1. Gauss CF exactness on [0, 6] (where the 18-stage CF is actually evaluated, not ive fallback)
    ks = np.linspace(0.0, 6.0, 2001)
    cf = R_u1_cf(ks)
    ref = ive(1, ks) / np.maximum(ive(0, ks), 1e-300)
    gauss_err = float(np.max(np.abs(cf - ref)))

    # 2. Theorem 3 Degree-Balanced Hessian finite-difference second-variation check
    N_h = 32
    src_h, dst_h, _ = make_dense_sbm(N_h, 8.0, 2.0, seed=task.seed + 1, het=True)
    d_h = np.bincount(np.concatenate([src_h, dst_h]), minlength=N_h).astype(np.float64)
    v_raw = rng.standard_normal(N_h)
    v_orth = v_raw - (np.dot(d_h, v_raw) / np.sum(d_h))
    gamma_h = 0.36 * K_STAR
    K_vec = np.full(len(src_h), K_STAR, dtype=np.float64)
    eps = 1e-4
    f_0 = deg_balanced_free_capital(src_h, dst_h, d_h, gamma_h, np.zeros(N_h), K_vec, R_EFF)
    f_p = deg_balanced_free_capital(src_h, dst_h, d_h, gamma_h, eps * v_orth, K_vec, R_EFF)
    f_m = deg_balanced_free_capital(src_h, dst_h, d_h, gamma_h, -eps * v_orth, K_vec, R_EFF)
    num_sec = (f_p - 2.0 * f_0 + f_m) / (eps * eps)
    ana_sec = float(gamma_h * np.dot(d_h, v_orth ** 2) - K_STAR * np.sum((v_orth[src_h] - v_orth[dst_h]) ** 2))
    hess_rel_err = float(abs(num_sec - ana_sec) / max(abs(ana_sec), 1.0))

    # 3. Theorem 4 Living vs Frozen pruning ratio at r = 5, eps = K*/1000
    eps_k = K_STAR / 1000.0
    dF_liv = (K_STAR - float(clr_cost(K_STAR, R_EFF))) - (-eps_k - float(clr_cost(eps_k, R_EFF)))
    dF_frz = 2.0 * K_STAR
    thm4_ratio = float(dF_frz / dF_liv)

    # 4. Theorem 5 local SO(8) gauge invariance
    N_g, D_g = 12, 8
    src_g, dst_g, _ = make_dense_sbm(N_g, 4.0, 2.0, seed=task.seed + 2, het=False)
    U_g = rand_so_batch(rng, N_g, D_g)
    R_g = rand_so_batch(rng, len(src_g), D_g)
    g_loc = rand_so_batch(rng, N_g, D_g)
    K_g = rng.uniform(0.3, 1.8, size=len(src_g))
    U_p = g_loc @ U_g
    R_p = g_loc[src_g] @ R_g @ np.swapaxes(g_loc[dst_g], 1, 2)
    c_orig = mat_alignments(src_g, dst_g, R_g, U_g)
    c_trans = mat_alignments(src_g, dst_g, R_p, U_p)
    F_orig = mat_free_capital(src_g, dst_g, R_g, U_g, K_g, R_EFF)
    F_trans = mat_free_capital(src_g, dst_g, R_p, U_p, K_g, R_EFF)
    gauge_err = float(max(np.max(np.abs(c_orig - c_trans)), abs(F_orig - F_trans) / max(abs(F_orig), 1.0)))

    # 5. Theorem 7 finite hyperoctahedral group B_3 second moment = 1/9
    b3_mom = signed_perm_group_b3_second_moment()
    b3_err = float(abs(b3_mom - 1.0 / 9.0))

    # 6. Production integrator vs unsplit RK2 agreement (both U(1) Degree-Balanced and SO(8))
    src_u1, dst_u1, _ = make_dense_sbm(64, 8.0, 1.5, seed=task.seed + 3, het=False)
    phi0_u1 = rng.uniform(-np.pi, np.pi, size=64)
    K0_u1 = np.full(len(src_u1), K_STAR, dtype=np.float64)
    res_u1_prod = evolve_deg_balanced_split_euler(
        src_u1, dst_u1, 64, phi0_u1, K0_u1, 0.36 * K_STAR, True,
        T=40.0, dt=G2_DT, eta_th=G2_ETA_TH, eta_K=G2_ETA_K, substeps=4, r_eff=R_EFF,
    )
    res_u1_rk2 = evolve_deg_balanced_rk2(
        src_u1, dst_u1, 64, phi0_u1, K0_u1, 0.36 * K_STAR,
        T=40.0, dt=0.01, eta_th=G2_ETA_TH, eta_K=G2_ETA_K, r_eff=R_EFF,
    )
    split_u1_K_err = float(np.mean(np.abs(res_u1_prod["K"] - res_u1_rk2["K"])) / K_STAR)

    src_so, dst_so, R_so, _, _, _, _ = build_buried_nnn_sheet_in_expander(
        4, 4, 8, seed=task.seed + 4, has_seam=False, pure_expander=False
    )
    U0_so = rand_so_batch(rng, 16, 8)
    K0_so = np.full(len(src_so), K_STAR, dtype=np.float64)
    res_so_prod = evolve_so_cayley_euler(
        src_so, dst_so, R_so, U0_so, K0_so, True,
        T=30.0, dt=SO_DT, eta_U=8.0, eta_K=SO_ETA_K, r_eff=R_EFF,
    )
    res_so_rk2 = evolve_so_rk2(
        src_so, dst_so, R_so, U0_so, K0_so,
        T=30.0, dt=0.01, eta_U=8.0, eta_K=SO_ETA_K, r_eff=R_EFF,
    )
    split_so8_K_err = float(np.mean(np.abs(res_so_prod["K"] - res_so_rk2["K"])) / K_STAR)

    row = {
        "gate": task.gate,
        "subgate": task.subgate,
        "name": task.name,
        "seed": task.seed,
        "K_star": K_STAR,
        "gauss_cf_max_err": gauss_err,
        "hessian_rel_err": hess_rel_err,
        "thm4_frozen_over_living_ratio": thm4_ratio,
        "gauge_inv_max_err": gauge_err,
        "b3_second_moment": b3_mom,
        "b3_second_moment_err": b3_err,
        "split_u1_K_err": split_u1_K_err,
        "split_so8_K_err": split_so8_K_err,
        "split_so8_orth_err": res_so_prod["orth_err"],
    }
    return row, {}


def _run_g1_ode_u1_bal(task: WorldTask) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    N = int(task.params["N"])
    rng = np.random.default_rng(task.seed)
    src, dst, _ = make_dense_sbm(N, 8.0, 2.0, seed=task.seed, het=True)
    phi0 = rng.uniform(-np.pi, np.pi, size=N)
    K0 = rng.uniform(0.5 * K_STAR, 1.1 * K_STAR, size=len(src))
    gamma = 0.36 * K_STAR
    r_full = evolve_deg_balanced_rk2(src, dst, N, phi0, K0, gamma, T=2.0, dt=0.01, eta_th=0.5, eta_K=0.5)
    r_half = evolve_deg_balanced_rk2(src, dst, N, phi0, K0, gamma, T=2.0, dt=0.005, eta_th=0.5, eta_K=0.5)
    r_qtr = evolve_deg_balanced_rk2(src, dst, N, phi0, K0, gamma, T=2.0, dt=0.0025, eta_th=0.5, eta_K=0.5)
    rk2_ratio = float(r_qtr["bal_err"] / max(r_full["bal_err"], 1e-18))
    row = {
        "gate": task.gate,
        "subgate": task.subgate,
        "name": task.name,
        "seed": task.seed,
        "N": N,
        "dF_qtr": r_qtr["dF"],
        "bal_full": r_full["bal_err"],
        "bal_half": r_half["bal_err"],
        "bal_qtr": r_qtr["bal_err"],
        "rk2_ratio": rk2_ratio,
        "mono_violations_qtr": r_qtr["mono_violations"],
    }
    return row, {}


def _run_g1_ode_so8(task: WorldTask) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    N = int(task.params["N"])
    D = int(task.params["D"])
    L = int(round(math.sqrt(N)))
    rng = np.random.default_rng(task.seed)
    src, dst, R, _, _, _, _ = build_buried_nnn_sheet_in_expander(L, 4, D, seed=task.seed, has_seam=True)
    U0 = rand_so_batch(rng, N, D)
    K0 = rng.uniform(0.5 * K_STAR, 1.1 * K_STAR, size=len(src))
    r_full = evolve_so_rk2(src, dst, R, U0, K0, T=1.6, dt=0.02, eta_U=4.0, eta_K=0.5)
    r_half = evolve_so_rk2(src, dst, R, U0, K0, T=1.6, dt=0.01, eta_U=4.0, eta_K=0.5)
    r_qtr = evolve_so_rk2(src, dst, R, U0, K0, T=1.6, dt=0.005, eta_U=4.0, eta_K=0.5)
    rk2_ratio = float(r_qtr["bal_err"] / max(r_full["bal_err"], 1e-18))
    row = {
        "gate": task.gate,
        "subgate": task.subgate,
        "name": task.name,
        "seed": task.seed,
        "N": N,
        "D": D,
        "dF_qtr": r_qtr["dF"],
        "bal_full": r_full["bal_err"],
        "bal_half": r_half["bal_err"],
        "bal_qtr": r_qtr["bal_err"],
        "rk2_ratio": rk2_ratio,
        "mono_violations_qtr": r_qtr["mono_violations"],
        "max_orth_err_qtr": r_qtr["max_orth_err"],
    }
    return row, {}


def _run_g1_fixed_frust_ext(task: WorldTask) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Direct empirical verification of Lean Theorem 9 (fixed random SO(8) frames, zero tree gauge-fixing)."""
    N = int(task.params["N"])
    D = int(task.params["D"])
    L = int(round(math.sqrt(N)))
    dc = int(task.params["d_clutter"])
    rng = np.random.default_rng(task.seed)
    src, dst, R, _, _, _, _ = build_buried_nnn_sheet_in_expander(L, dc, D, seed=task.seed, pure_expander=True)
    U_fix = rand_so_batch(rng, N, D)
    c_e = mat_alignments(src, dst, R, U_fix)
    c_max = float(np.max(c_e))
    # Theorem 9 extinction rate: gamma_ext = eta_K * (2/r - max(c_max, 0) / 2)
    eta_K = 1.0
    gamma_ext = float(eta_K * (2.0 / R_EFF - max(c_max, 0.0) / 2.0))
    K = np.full(len(src), K_STAR, dtype=np.float64)
    T = 80.0
    dt = 0.02
    n_steps = int(round(T / dt))
    viol = 0
    for step in range(1, n_steps + 1):
        K = np.maximum(K + dt * clr_drift(K, c_e, eta_K, R_EFF), K_FLOOR)
        t_now = step * dt
        env = K_STAR * math.exp(-gamma_ext * t_now)
        if float(np.max(K)) > env + 1e-10:
            viol += 1
    row = {
        "gate": task.gate,
        "subgate": task.subgate,
        "name": task.name,
        "seed": task.seed,
        "N": N,
        "D": D,
        "c_max": c_max,
        "gamma_ext": gamma_ext,
        "max_K_rel_end": float(np.max(K) / K_STAR),
        "envelope_violations": int(viol),
    }
    return row, {}


def _run_g2_dense_balanced(task: WorldTask) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    p = task.params
    N = int(p["N"])
    is_exp = bool(p["is_expander"])
    src, dst, labels = make_dense_sbm(N, float(p["d_in"]), float(p["d_out"]), seed=task.seed, het=bool(p["het"]))
    if is_exp:
        src, dst = make_deg_matched_expander(src, dst, N, seed=int(p["rewire_seed"]))

    lam2_L, fvec_L, lam2_S, fvec_S = spectral_readouts_exact(src, dst, N)
    acc_L = partition_accuracy(fvec_L, labels) if not is_exp else 0.5
    acc_S = partition_accuracy(fvec_S, labels) if not is_exp else 0.5

    rng = np.random.default_rng(int(p["init_seed"]))
    phi0 = rng.uniform(-np.pi, np.pi, size=N)
    K0 = np.full(len(src), K_STAR, dtype=np.float64)

    # 1. Degree-Balanced Living CliffordCLR (100% random initial phases, ZERO Fiedler oracle)
    res_liv = evolve_deg_balanced_split_euler(
        src, dst, N, phi0, K0, G2_GAMMA_BIFURC * K_STAR, True,
        T=G2_T_RAND, dt=G2_DT, eta_th=G2_ETA_TH, eta_K=G2_ETA_K, substeps=4, r_eff=R_EFF,
    )
    # 2. Unrepelled R-J19 Living CliffordCLR baseline (gamma = 0)
    res_unrep = evolve_deg_balanced_split_euler(
        src, dst, N, phi0, K0, 0.0, True,
        T=G2_T_RAND, dt=G2_DT, eta_th=G2_ETA_TH, eta_K=G2_ETA_K, substeps=4, r_eff=R_EFF,
    )
    # 3. Frozen Degree-Balanced baseline (dK/dt = 0)
    res_frz = evolve_deg_balanced_split_euler(
        src, dst, N, phi0, K0, G2_GAMMA_BIFURC * K_STAR, False,
        T=G2_T_RAND, dt=G2_DT, eta_th=G2_ETA_TH, eta_K=G2_ETA_K, substeps=4, r_eff=R_EFF,
    )

    K_liv_rel = res_liv["K"] / K_STAR
    K_unrep_rel = res_unrep["K"] / K_STAR
    lam2_liv, fvec_liv, _, _ = spectral_readouts_exact(src, dst, N, K_liv_rel)
    lam2_unrep, _, _, _ = spectral_readouts_exact(src, dst, N, K_unrep_rel)

    liv_lam2_ratio = float(lam2_liv / max(lam2_L, 1e-12))
    unrep_lam2_ratio = float(lam2_unrep / max(lam2_L, 1e-12))
    acc_liv = partition_accuracy(fvec_liv, labels) if not is_exp else 0.5
    acc_frz = circular_partition_accuracy(res_frz["phi"], labels) if not is_exp else 0.5

    if not is_exp:
        cross = labels[src] != labels[dst]
        liv_cross_k = float(np.mean(K_liv_rel[cross]))
        liv_intra_k = float(np.mean(K_liv_rel[~cross]))
    else:
        liv_cross_k = float(np.mean(K_liv_rel))
        liv_intra_k = float(np.min(K_liv_rel))

    liv_cleaved = bool(liv_lam2_ratio < 1e-4 and res_liv["mag"] < 0.25)
    unrep_cleaved = bool(unrep_lam2_ratio < 1e-4 and res_unrep["mag"] < 0.25)

    row = {
        "gate": task.gate,
        "subgate": task.subgate,
        "name": task.name,
        "seed": task.seed,
        "regime": str(p["regime"]),
        "N": N,
        "n_edges": int(len(src)),
        "lam2_L_frozen": lam2_L,
        "lam2_Lsym_frozen": lam2_S,
        "acc_fiedler_L": acc_L,
        "acc_fiedler_Lsym": acc_S,
        "acc_frz": acc_frz,
        "acc_liv": acc_liv,
        "liv_lam2_ratio": liv_lam2_ratio,
        "unrep_lam2_ratio": unrep_lam2_ratio,
        "liv_mag": res_liv["mag"],
        "frz_mag": res_frz["mag"],
        "unrep_mag": res_unrep["mag"],
        "liv_cross_k": liv_cross_k,
        "liv_intra_k": liv_intra_k,
        "liv_dF": res_liv["dF"],
        "liv_cleaved": liv_cleaved,
        "unrep_cleaved": unrep_cleaved,
    }
    arrays = {f"{task.name}__K_liv_rel": K_liv_rel.astype(np.float64)}
    return row, arrays


def _run_g2_thm4_subbif(task: WorldTask) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Direct empirical witness of Lean Theorem 4: at sub-bifurcation gamma/K* = 0.16 < lam2(L_sym),
    starting from a slightly perturbed antipodal balanced cut, Living prunes & stays cleaved while
    Frozen collapses back to uniform synchronization (mag -> 1)."""
    p = task.params
    N = int(p["N"])
    gamma_ratio = float(p["gamma_ratio"])
    src, dst, labels = make_dense_sbm(N, float(p["d_in"]), float(p["d_out"]), seed=task.seed, het=False)
    lam2_L, _, lam2_S, _ = spectral_readouts_exact(src, dst, N)

    rng = np.random.default_rng(int(p["jitter_seed"]))
    # Antipodal balanced split with 0.08 rad symmetry-breaking perturbation (so Frozen isn't stuck at unstable saddle!)
    phi0 = np.where(labels == 0, 0.0, math.pi) + rng.normal(0.0, 0.08, size=N)
    K0 = np.full(len(src), K_STAR, dtype=np.float64)

    res_liv = evolve_deg_balanced_split_euler(
        src, dst, N, phi0, K0, gamma_ratio * K_STAR, True,
        T=G2_T_THM4, dt=G2_DT, eta_th=G2_THM4_ETA_TH, eta_K=G2_THM4_ETA_K, substeps=4, r_eff=R_EFF,
    )
    res_frz = evolve_deg_balanced_split_euler(
        src, dst, N, phi0, K0, gamma_ratio * K_STAR, False,
        T=G2_T_THM4, dt=G2_DT, eta_th=G2_THM4_ETA_TH, eta_K=G2_THM4_ETA_K, substeps=4, r_eff=R_EFF,
    )
    K_liv_rel = res_liv["K"] / K_STAR
    lam2_liv, fvec_liv, _, _ = spectral_readouts_exact(src, dst, N, K_liv_rel)
    liv_lam2_ratio = float(lam2_liv / max(lam2_L, 1e-12))
    cross = labels[src] != labels[dst]
    liv_cross_k = float(np.mean(K_liv_rel[cross]))
    liv_intra_k = float(np.mean(K_liv_rel[~cross]))
    liv_acc = partition_accuracy(fvec_liv, labels)

    row = {
        "gate": task.gate,
        "subgate": task.subgate,
        "name": task.name,
        "seed": task.seed,
        "N": N,
        "gamma_ratio": gamma_ratio,
        "lam2_Lsym_frozen": lam2_S,
        "liv_lam2_ratio": liv_lam2_ratio,
        "liv_mag": res_liv["mag"],
        "frz_mag": res_frz["mag"],
        "liv_cross_k": liv_cross_k,
        "liv_intra_k": liv_intra_k,
        "liv_acc": liv_acc,
        "liv_dF": res_liv["dF"],
        "liv_cleaved": bool(liv_lam2_ratio < 1e-6 and liv_acc >= 0.98),
        "frz_synced": bool(res_frz["mag"] >= 0.95),
    }
    return row, {}


def _run_so_world(task: WorldTask, include_baselines: bool) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    p = task.params
    L = int(p["L"])
    N = L * L
    D = int(p["D"])
    dc = int(p["d_clutter"])
    has_seam = bool(p["has_seam"])
    pure_exp = bool(p["pure_expander"])
    comm_torus = bool(p.get("commuting_torus", False))
    G_hom_nnn = (3.0 * L / (L - 1.0)) * K_STAR

    src, dst, R, kind, lpin, rpin, _ = build_buried_nnn_sheet_in_expander(
        L, dc, D, seed=task.seed, has_seam=has_seam, pure_expander=pure_exp, commuting_torus=comm_torus
    )
    rng = np.random.default_rng(int(p["init_seed"]))
    U0 = rand_so2_block_batch(rng, N, D) if comm_torus else rand_so_batch(rng, N, D)
    K0 = np.full(len(src), K_STAR, dtype=np.float64)

    T_run = SO_T_G3A if task.subgate == "dim_sweep" else (SO_T_G3B if task.subgate == "controls" else SO_T_G4)
    eta_U = 1.0 * D
    res_liv = evolve_so_cayley_euler(
        src, dst, R, U0, K0, True, T=T_run, dt=SO_DT, eta_U=eta_U, eta_K=SO_ETA_K, r_eff=R_EFF
    )
    K_rel = res_liv["K"] / K_STAR
    g_liv_rel = effective_conductance(src, dst, res_liv["K"], N, lpin, rpin) / G_hom_nnn

    # Frozen-Wall-Torn control (cleanly separates pure hiding from wall healing per R-J19 P2-1!)
    K_frz_torn = np.where(kind == 1, K_FLOOR, K_STAR)
    g_frz_torn_rel = effective_conductance(src, dst, K_frz_torn, N, lpin, rpin) / G_hom_nnn

    n_act, mean_deg, n_tri = active_topology_stats(src, dst, K_rel, N, thr=0.5)
    clut_mask = kind == 2
    k_clut_mean = float(np.mean(K_rel[clut_mask]))
    clut_surv_frac = float(np.mean(K_rel[clut_mask] > 0.01))

    if not pure_exp:
        heal_mask = kind == 0
        labels_edge = heal_mask.astype(np.int64)
        k_heal_mean = float(np.mean(K_rel[heal_mask]))
        k_seam_mean = float(np.mean(K_rel[kind == 1])) if has_seam else 0.0
        f1_liv = fixed_threshold_f1(K_rel > 0.5, labels_edge)
        auroc_liv = compute_auroc(K_rel, labels_edge)
    else:
        labels_edge = np.zeros(len(src), dtype=np.int64)
        k_heal_mean = 0.0
        k_seam_mean = 0.0
        f1_liv = 0.0
        auroc_liv = 0.5

    row: dict[str, Any] = {
        "gate": task.gate,
        "subgate": task.subgate,
        "name": task.name,
        "seed": task.seed,
        "L": L,
        "N": N,
        "D": D,
        "d_clutter": dc,
        "has_seam": has_seam,
        "pure_expander": pure_exp,
        "commuting_torus": comm_torus,
        "f1_liv": f1_liv,
        "auroc_liv": auroc_liv,
        "k_heal_mean": k_heal_mean,
        "k_seam_mean": k_seam_mean,
        "k_clut_mean": k_clut_mean,
        "clut_surv_frac": clut_surv_frac,
        "g_liv_rel": g_liv_rel,
        "g_frz_torn_rel": g_frz_torn_rel,
        "active_edges": n_act,
        "mean_active_deg": mean_deg,
        "active_triangles": n_tri,
        "dF_liv": res_liv["dF"],
        "orth_err": res_liv["orth_err"],
    }
    if "control" in p:
        row["control"] = str(p["control"])

    if include_baselines:
        # 1. Frozen SO(D) baseline (dK/dt = 0) given oracle-best threshold F1 AND AUROC
        res_frz = evolve_so_cayley_euler(
            src, dst, R, U0, K0, False, T=T_run, dt=SO_DT, eta_U=eta_U, eta_K=SO_ETA_K, r_eff=R_EFF
        )
        c_frz = res_frz["c_final"]
        row["f1_frz_oracle"] = oracle_best_f1(c_frz, labels_edge)
        row["auroc_frz"] = compute_auroc(c_frz, labels_edge)
        # 2. Static Spectral baselines: polar-rounded top-D sync + stronger unrounded rank-D/2D/4D projectors
        spec = static_spectral_baselines_so(src, dst, R, N, D, proj_ranks=(D, 2 * D, 4 * D))
        row["f1_spec_polar_oracle"] = oracle_best_f1(spec["polar_D"], labels_edge)
        row["auroc_spec_polar"] = compute_auroc(spec["polar_D"], labels_edge)
        row["f1_spec_proj_D_oracle"] = oracle_best_f1(spec[f"proj_{D}"], labels_edge)
        row["auroc_spec_proj_D"] = compute_auroc(spec[f"proj_{D}"], labels_edge)
        row["f1_spec_proj_2D_oracle"] = oracle_best_f1(spec[f"proj_{2 * D}"], labels_edge)
        row["auroc_spec_proj_2D"] = compute_auroc(spec[f"proj_{2 * D}"], labels_edge)
        row["f1_spec_proj_4D_oracle"] = oracle_best_f1(spec[f"proj_{4 * D}"], labels_edge)
        row["auroc_spec_proj_4D"] = compute_auroc(spec[f"proj_{4 * D}"], labels_edge)
        # 3. One-pass static local triangle-holonomy baseline (fixed > 0.999 rule + oracle F1 + AUROC)
        tri_scores = triangle_holonomy_baseline(src, dst, R, N, D)
        row["f1_tri_fixed"] = fixed_threshold_f1(tri_scores > 0.999, labels_edge)
        row["f1_tri_oracle"] = oracle_best_f1(tri_scores, labels_edge)
        row["auroc_tri"] = compute_auroc(tri_scores, labels_edge)

    arrays = {f"{task.name}__K_rel": K_rel.astype(np.float64)}
    return row, arrays


def execute_task(task: WorldTask) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if task.gate == "gate1":
        if task.subgate == "spot":
            return _run_g1_spot(task)
        if task.subgate == "ode_u1_bal":
            return _run_g1_ode_u1_bal(task)
        if task.subgate == "ode_so8":
            return _run_g1_ode_so8(task)
        if task.subgate == "fixed_frust_ext":
            return _run_g1_fixed_frust_ext(task)
    elif task.gate == "gate2":
        if task.subgate == "dense_balanced":
            return _run_g2_dense_balanced(task)
        if task.subgate == "thm4_subbif":
            return _run_g2_thm4_subbif(task)
    elif task.gate == "gate3":
        return _run_so_world(task, include_baselines=False)
    elif task.gate == "gate4":
        return _run_so_world(task, include_baselines=True)
    raise ValueError(f"Unhandled task: {task.gate}/{task.subgate}")


def run_suite(
    mode: str,
    out_dir: Path,
    workers: int,
    seed_offset: int = 0,
    git_head_pin: str | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    tasks = build_tasks(mode, seed_offset=seed_offset)
    rows: list[dict[str, Any]] = []
    all_arrays: dict[str, np.ndarray] = {}

    if workers <= 1:
        results = [execute_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(execute_task, tasks))

    for row, arrs in results:
        rows.append(row)
        all_arrays.update(arrs)

    summary = score_all(rows, mode, _REPO_ROOT, seed_offset=seed_offset)
    bundle_sha, bundle_files_sha = compute_bundle_sha(_REPO_ROOT)
    summary["pre_run_bundle_sha256"] = bundle_sha
    summary["bundle_files_sha256"] = bundle_files_sha
    if git_head_pin is not None:
        summary["git_head_pin"] = git_head_pin

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "per_world.jsonl"
    npz_path = out_dir / "raw_arrays.npz"
    summary_path = out_dir / "summary.json"
    receipts_path = out_dir / "receipts.sha256"

    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    np.savez(npz_path, **{k: all_arrays[k] for k in sorted(all_arrays.keys())})
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        f"{file_sha256(jsonl_path)}  per_world.jsonl",
        f"{file_sha256(npz_path)}  raw_arrays.npz",
        f"{file_sha256(summary_path)}  summary.json",
    ]
    receipts_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    elapsed = time.time() - t0
    print(
        f"[R-J20 {mode}] verdict={summary['overall_verdict']} "
        f"gates={summary['gates_passed']}/{summary['gates_total']} "
        f"checks={summary['checks_passed']}/{summary['checks_total']} "
        f"invariants={summary['invariants_passed']}/{summary['invariants_total']} "
        f"worlds={len(rows)} elapsed={elapsed:.2f}s"
    )
    for gname, g in summary["gates"].items():
        status = "PASS" if g["pass"] else "FAIL"
        print(f"  {gname}: {status} ({g['passed']}/{g['total']})")
        for ck, ok in g["checks"].items():
            if not ok:
                print(f"    FAIL check: {ck}")
    for ik, ok in summary["structural_invariants"].items():
        if not ok:
            print(f"    FAIL invariant: {ik}")
    return summary


def replay_verify(archive_dir: Path, workers: int) -> None:
    expected_summary = json.loads((archive_dir / "summary.json").read_text())
    expected_bundle = expected_summary["pre_run_bundle_sha256"]
    live_bundle, _ = compute_bundle_sha(_REPO_ROOT)
    if live_bundle != expected_bundle:
        raise RuntimeError(f"Bundle SHA mismatch: live={live_bundle} != archived={expected_bundle}")
    git_pin = expected_summary.get("git_head_pin")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        run_suite("SEALED_CONFIRMATORY", tmp_dir, workers=workers, seed_offset=0, git_head_pin=git_pin)
        for fname in ("per_world.jsonl", "raw_arrays.npz", "summary.json", "receipts.sha256"):
            s_arch = file_sha256(archive_dir / fname)
            s_new = file_sha256(tmp_dir / fname)
            if s_arch != s_new:
                raise RuntimeError(f"Replay SHA mismatch on {fname}: archive={s_arch} != replay={s_new}")
            print(f"  BIT-EXACT MATCH {fname}: {s_arch}")
    print("REPLAY_VERIFY_OK: 4/4 archive files bit-exact.")


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment R-J20: The Opposite World runner")
    p.add_argument("--print-bundle-sha", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--replay-verify", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()

    if args.print_bundle_sha:
        sha, files = compute_bundle_sha(_REPO_ROOT)
        print(f"pre_run_bundle_sha256: {sha}")
        for rel, d in files.items():
            print(f"  {d}  {rel}")
        return

    if args.smoke:
        out = args.out_dir or (Path(tempfile.gettempdir()) / "rj20_dev_smoke")
        run_suite("DEV", out, workers=args.workers)
        return

    archive_dir = _REPO_ROOT / "results" / "geometry_of_number" / "opposite_world_expander_decloaking"
    if args.confirm:
        git_pin = check_clean_git_pin(_REPO_ROOT)
        out = args.out_dir or archive_dir
        run_suite("SEALED_CONFIRMATORY", out, workers=args.workers, git_head_pin=git_pin)
        return

    if args.replay_verify:
        replay_verify(archive_dir, workers=args.workers)
        return

    p.print_help()


if __name__ == "__main__":
    main()
