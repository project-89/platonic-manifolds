"""Reproducible CLI runner & bit-exact replay verifier for Experiment R-J23."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any
import numpy as np
from scipy.linalg import expm
from scipy.special import ive

from .physics import (
    K_FLOOR,
    K_STAR,
    R_u1_cf,
    clr_drift,
    compiler_and_runtime_provenance,
    compute_auroc,
    count_short_cycles_and_girth,
    detachment_and_cluster_stats,
    effective_conductance,
    ensure_so_clr_lib,
    evolve_so_living_stage,
    evolve_so_naive_reference,
    evolve_so_rk2,
    evolve_so_two_stage,
    fixed_threshold_f1,
    hex6_holonomy_baseline,
    hex6_holonomy_reference,
    oracle_best_f1,
    solve_K_star,
    square_holonomy_baseline,
    static_spectral_baselines_so,
    triangle_holonomy_baseline,
)
from .score import evaluate_all
from .worlds import (
    BETA_FLOOR_RJ22,
    DERIVED_SEED_SCHEME,
    DIA111_L1,
    DIA111_L2,
    DIA111_LAYERS,
    DT_FINE,
    DT_PROD,
    ETA_K,
    LX_3D,
    LY_3D,
    LZ_3D,
    R_EFF_BASE,
    R_EFF_HIGH_NOISE,
    T_STAGE1,
    T_STAGE2,
    WorldTask,
    add_so_gauge_noise,
    build_buried_3d_cubic,
    build_buried_diamond_111,
    build_nonstationary_3d_cubic,
    build_symplectic_w4_cracked,
    build_symplectic_w5_intact,
    build_tasks,
    derived_rng,
    rand_so_batch,
    symplectic_w4_base,
    symplectic_w5_base,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parent
PROOF_DIR = EXP_DIR.parent / "dynamic_so_uncloaking_proof"

PRE_RUN_BUNDLE_FILES = (
    "experiments/geometry_of_number/dynamic_so_uncloaking_proof/DynamicSOUncloaking.lean",
    "experiments/geometry_of_number/dynamic_so_uncloaking_proof/check.py",
    "experiments/geometry_of_number/dynamic_so_uncloaking_proof/receipt.json",
    "experiments/geometry_of_number/dynamic_so_uncloaking_proof/README.md",
    "experiments/geometry_of_number/dynamic_so_uncloaking/__init__.py",
    "experiments/geometry_of_number/dynamic_so_uncloaking/PROTOCOL.md",
    "experiments/geometry_of_number/dynamic_so_uncloaking/so_clr_kernel.cpp",
    "experiments/geometry_of_number/dynamic_so_uncloaking/worlds.py",
    "experiments/geometry_of_number/dynamic_so_uncloaking/physics.py",
    "experiments/geometry_of_number/dynamic_so_uncloaking/score.py",
    "experiments/geometry_of_number/dynamic_so_uncloaking/run.py",
    "experiments/geometry_of_number/dynamic_so_uncloaking/test_dynamic_so_uncloaking.py",
)

G_HOM_DIA111_RIM = (48.0 / 29.0) * K_STAR
G_HOM_DIA111_INT = (16.0 / 7.0) * K_STAR


def g_hom_3d_rim(Lx: int, Ly: int, Lz: int, k_star: float = K_STAR) -> float:
    return (float(Ly * Lz) / float(Lx - 1)) * k_star


def g_hom_3d_int(Lx: int, Ly: int, Lz: int, k_star: float = K_STAR) -> float:
    return (float(Ly * Lz) / float(Lx - 3)) * k_star


def g_hom_3d_span(Ly: int, Lz: int, hops: int, k_star: float = K_STAR) -> float:
    return (float(Ly * Lz) / float(hops)) * k_star


def compute_pre_run_bundle_sha256() -> tuple[str, dict[str, str]]:
    """Compute canonical SHA-256 over all 12 locked pre-run files."""
    per_file: dict[str, str] = {}
    h = hashlib.sha256()
    for rel in PRE_RUN_BUNDLE_FILES:
        data = (REPO_ROOT / rel).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        per_file[rel] = digest
        h.update(f"{rel}:{digest}\n".encode("utf-8"))
    return h.hexdigest(), per_file


def check_git_provenance() -> dict[str, Any]:
    """Inspect HEAD SHA, cleanliness of R-J23 bundle files, Lean receipt, and compiler versions."""
    head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]).decode().strip()
    porcelain_raw = subprocess.check_output([
        "git", "-C", str(REPO_ROOT), "status", "--porcelain", "--",
        "experiments/geometry_of_number/dynamic_so_uncloaking",
        "experiments/geometry_of_number/dynamic_so_uncloaking_proof",
    ]).decode().splitlines()
    allowed_untracked = (
        "experiments/geometry_of_number/dynamic_so_uncloaking/results/",
        "experiments/geometry_of_number/dynamic_so_uncloaking/smoke_results/",
        "experiments/geometry_of_number/dynamic_so_uncloaking/__pycache__/",
        "experiments/geometry_of_number/dynamic_so_uncloaking_proof/__pycache__/",
    )
    dirty_lines: list[str] = []
    for line in porcelain_raw:
        if not line.strip():
            continue
        status_code = line[:2]
        rel_path = line[3:].strip()
        if status_code == "??" and any(
            rel_path.startswith(p) or (rel_path + "/").startswith(p) for p in allowed_untracked
        ):
            continue
        dirty_lines.append(line)
    bundle_porcelain = subprocess.check_output([
        "git", "-C", str(REPO_ROOT), "status", "--porcelain", "--",
        *PRE_RUN_BUNDLE_FILES,
    ]).decode().strip()
    receipt = json.loads((PROOF_DIR / "receipt.json").read_text())
    lean_sha = hashlib.sha256((PROOF_DIR / "DynamicSOUncloaking.lean").read_bytes()).hexdigest()
    lean_verified = bool(
        receipt.get("tier") == "PROVEN (Lean 4)"
        and receipt.get("sha256") == lean_sha
        and len(receipt.get("dependencies", {})) == 6
    )
    bundle_sha, file_shas = compute_pre_run_bundle_sha256()
    return {
        "git_head": head,
        "git_bundle_clean": len(dirty_lines) == 0 and len(bundle_porcelain) == 0,
        "pre_run_bundle_sha256": bundle_sha,
        "pre_run_file_sha256": file_shas,
        "lean_verified": lean_verified,
        "lean_proof_sha256": lean_sha,
        "lean_declarations": sorted(receipt.get("dependencies", {}).keys()),
        "runtime": compiler_and_runtime_provenance(),
    }


# ==============================================================================
# 1. Gate 1 Foundations Task (Exact Theorem Checks, C++ / Hex6 Parity, Cayley-RK2)
# ==============================================================================

def _run_gate1_foundations(seed: int) -> dict[str, Any]:
    # 1. Gauss CF & K* residuals for r_eff = 5.0 and r_eff = 7.0
    xs = np.linspace(1e-4, 6.0, 400)
    exact_r0 = ive(1, xs) / ive(0, xs)
    cf_max_err = float(np.max(np.abs(R_u1_cf(xs) - exact_r0)))
    k5 = solve_K_star(R_EFF_BASE)
    k7 = solve_K_star(R_EFF_HIGH_NOISE)
    kstar5_res = float(abs(R_u1_cf(k5) - 2.0 * k5 / R_EFF_BASE))
    kstar7_res = float(abs(R_u1_cf(k7) - 2.0 * k7 / R_EFF_HIGH_NOISE))

    # 2. Theorem 1: Riemannian O(D) 2nd-derivative check of antipodal clutter pendant under K<-K* vs floor 0.35
    D = 8
    rng = derived_rng(seed, 11)
    A = rng.standard_normal((D, D))
    Om = 0.5 * (A - A.T)
    Om /= np.linalg.norm(Om, "fro")
    eps = 1e-3
    U_p2 = -expm(2.0 * eps * Om)
    U_p1 = -expm(eps * Om)
    U_0 = -np.eye(D)
    U_m1 = -expm(-eps * Om)
    U_m2 = -expm(-2.0 * eps * Om)

    def f_loc(U: np.ndarray, w_clut: float, w_sig: float) -> float:
        return (w_clut * K_STAR / D) * float(np.trace(U.T @ (-np.eye(D)))) + (w_sig * K_STAR / D) * float(np.trace(U.T @ np.eye(D)))

    def d2_fd4(w_clut: float, w_sig: float) -> float:
        return (
            -f_loc(U_p2, w_clut, w_sig)
            + 16.0 * f_loc(U_p1, w_clut, w_sig)
            - 30.0 * f_loc(U_0, w_clut, w_sig)
            + 16.0 * f_loc(U_m1, w_clut, w_sig)
            - f_loc(U_m2, w_clut, w_sig)
        ) / (12.0 * eps * eps)

    q_noisy = 0.90
    h_reset_dia111 = d2_fd4(1.0, 3.0 * q_noisy)
    h_floor_dia111 = d2_fd4(1.0, 3.0 * BETA_FLOOR_RJ22 * q_noisy)
    h_reset_3d = d2_fd4(1.0, 5.0 * q_noisy)
    pred_reset_dia111 = ((3.0 * q_noisy - 1.0) * K_STAR / D) * float(np.sum(Om * Om))
    pred_floor_dia111 = ((3.0 * BETA_FLOOR_RJ22 * q_noisy - 1.0) * K_STAR / D) * float(np.sum(Om * Om))
    pred_reset_3d = ((5.0 * q_noisy - 1.0) * K_STAR / D) * float(np.sum(Om * Om))
    hess_err = max(
        abs(h_reset_dia111 - pred_reset_dia111),
        abs(h_floor_dia111 - pred_floor_dia111),
        abs(h_reset_3d - pred_reset_3d),
    )

    # 3. Theorem 2: Exact combinatorial girth = 8 on W(4) & W(5) and girth = 6 on Dia111
    w4_n, w4_e = symplectic_w4_base()
    w4_cyc = count_short_cycles_and_girth(
        np.array([e[0] for e in w4_e], dtype=np.int64),
        np.array([e[1] for e in w4_e], dtype=np.int64),
        w4_n,
    )
    w5_n, w5_e = symplectic_w5_base()
    w5_cyc = count_short_cycles_and_girth(
        np.array([e[0] for e in w5_e], dtype=np.int64),
        np.array([e[1] for e in w5_e], dtype=np.int64),
        w5_n,
    )
    g_dia_pure = build_buried_diamond_111(DIA111_LAYERS, DIA111_L1, DIA111_L2, 0, 8, derived_rng(seed, 12), has_seam=False)
    dia_cyc = count_short_cycles_and_girth(g_dia_pure["src"], g_dia_pure["dst"], g_dia_pure["N"])

    # 4. Theorem 3: Quenched SO(16) isotropic noise q1, q4 ≈ q1^4, q6 ≈ q1^6 at sigma = 0.85 & CLR cutoff
    rng_q = derived_rng(seed, 13)
    I16 = np.broadcast_to(np.eye(16), (2400, 16, 16)).copy()
    Rq = add_so_gauge_noise(rng_q, I16, 0.85)
    q1 = float(np.mean(np.trace(Rq, axis1=1, axis2=2) / 16.0))
    R4 = Rq[:600] @ Rq[600:1200] @ Rq[1200:1800] @ Rq[1800:2400]
    q4 = float(np.mean(np.trace(R4, axis1=1, axis2=2) / 16.0))
    R6 = Rq[:400] @ Rq[400:800] @ Rq[800:1200] @ Rq[1200:1600] @ Rq[1600:2000] @ Rq[2000:2400]
    q6 = float(np.mean(np.trace(R6, axis1=1, axis2=2) / 16.0))
    drift_r5_068 = float(clr_drift(np.array([0.5]), np.array([0.68]), ETA_K, R_EFF_BASE)[0])
    drift_r7_068 = float(clr_drift(np.array([0.5]), np.array([0.68]), ETA_K, R_EFF_HIGH_NOISE)[0])

    # 5. Theorem 4 & 5: Unsplit Cayley-RK2 post-reset ascent, O(dt^2) order ratio, & Grönwall dead-bond bound
    g_rk = build_buried_3d_cubic(4, 4, 2, 4, 8, derived_rng(seed, 14), has_seam=True, noise_sigma=0.25)
    U0_rk = rand_so_batch(derived_rng(seed, 15), g_rk["N"], 8)
    K0_rk = np.full(len(g_rk["src"]), K_STAR, dtype=np.float64)
    rk_coarse = evolve_so_rk2(g_rk["src"], g_rk["dst"], g_rk["R"], U0_rk, K0_rk, 2.0, 0.01, 8.0, ETA_K, R_EFF_BASE)
    rk_mid = evolve_so_rk2(g_rk["src"], g_rk["dst"], g_rk["R"], U0_rk, K0_rk, 2.0, 0.005, 8.0, ETA_K, R_EFF_BASE)
    rk_fine = evolve_so_rk2(g_rk["src"], g_rk["dst"], g_rk["R"], U0_rk, K0_rk, 2.0, 0.0025, 8.0, ETA_K, R_EFF_BASE)
    e_cm = float(np.max(np.abs(rk_coarse["K"] - rk_mid["K"])))
    e_mf = float(np.max(np.abs(rk_mid["K"] - rk_fine["K"])))
    rk2_order_ratio = float(e_mf / max(e_cm, 1e-15))
    # Direct numerical ODE check of Theorem 4 dead-bond growth from eps = 1e-12 over T = 180 at c = 1.0
    k_dead = 1e-12
    for _ in range(int(round(T_STAGE2 / DT_PROD))):
        k_dead = k_dead + DT_PROD * ETA_K * (1.0 * R_u1_cf(k_dead) - 2.0 * k_dead / R_EFF_BASE)
    dead_bond_amp_ratio = float(k_dead / 1e-12)

    # 6. C++ kernel parity vs naive NumPy across D in {8, 16, 20}, 0.0 chunk diff, & C++ hex6 parity
    max_u_err = 0.0
    max_k_err = 0.0
    max_cu_diff = 0.0
    max_ck_diff = 0.0
    for idx_d, D_test in enumerate((8, 16, 20)):
        g_t = build_buried_3d_cubic(4, 3, 2, 4, D_test, derived_rng(seed, 20 + idx_d), has_seam=True, noise_sigma=0.20)
        U_t = rand_so_batch(derived_rng(seed, 30 + idx_d), g_t["N"], D_test)
        K_t = np.full(len(g_t["src"]), K_STAR, dtype=np.float64)
        ref = evolve_so_naive_reference(g_t["src"], g_t["dst"], g_t["R"], U_t, K_t, 1.0, DT_PROD, float(D_test), ETA_K, R_EFF_BASE)
        c1 = evolve_so_living_stage(g_t["src"], g_t["dst"], g_t["R"], U_t, K_t, 1.0, DT_PROD, float(D_test), ETA_K, R_EFF_BASE, n_chunks=1)
        c8 = evolve_so_living_stage(g_t["src"], g_t["dst"], g_t["R"], U_t, K_t, 1.0, DT_PROD, float(D_test), ETA_K, R_EFF_BASE, n_chunks=8)
        max_u_err = max(max_u_err, float(np.max(np.abs(c1["U"] - ref["U"]))))
        max_k_err = max(max_k_err, float(np.max(np.abs(c1["K"] - ref["K"]))))
        max_cu_diff = max(max_cu_diff, float(np.max(np.abs(c1["U"] - c8["U"]))))
        max_ck_diff = max(max_ck_diff, float(np.max(np.abs(c1["K"] - c8["K"]))))

    g_h6 = build_buried_diamond_111(4, 3, 3, 2, 16, derived_rng(seed, 40), has_seam=True, noise_sigma=0.20)
    h6_ref = hex6_holonomy_reference(g_h6["src"], g_h6["dst"], g_h6["R"], g_h6["N"], 16)
    h6_c1 = hex6_holonomy_baseline(g_h6["src"], g_h6["dst"], g_h6["R"], g_h6["N"], 16, n_chunks=1)
    h6_c4 = hex6_holonomy_baseline(g_h6["src"], g_h6["dst"], g_h6["R"], g_h6["N"], 16, n_chunks=4)
    hex6_vs_ref_err = float(np.max(np.abs(h6_c1 - h6_ref)))
    hex6_chunk_diff = float(np.max(np.abs(h6_c1 - h6_c4)))

    return {
        "cf_max_err": cf_max_err,
        "kstar5_res": kstar5_res,
        "kstar7_res": kstar7_res,
        "thm1_h_reset_dia111": float(h_reset_dia111),
        "thm1_h_floor_dia111": float(h_floor_dia111),
        "thm1_h_reset_3d": float(h_reset_3d),
        "thm1_hess_err": float(hess_err),
        "w4_n": int(w4_n),
        "w4_m": int(len(w4_e)),
        "w4_girth": int(w4_cyc["girth"]),
        "w4_n3": int(w4_cyc["n3"]),
        "w4_n4": int(w4_cyc["n4"]),
        "w4_tr_a5": int(w4_cyc["tr_a5"]),
        "w4_is_bipartite": bool(w4_cyc["is_bipartite"]),
        "w5_n": int(w5_n),
        "w5_m": int(len(w5_e)),
        "w5_girth": int(w5_cyc["girth"]),
        "w5_n3": int(w5_cyc["n3"]),
        "w5_n4": int(w5_cyc["n4"]),
        "w5_tr_a5": int(w5_cyc["tr_a5"]),
        "w5_is_bipartite": bool(w5_cyc["is_bipartite"]),
        "dia111_girth": int(dia_cyc["girth"]),
        "dia111_n3": int(dia_cyc["n3"]),
        "dia111_n4": int(dia_cyc["n4"]),
        "dia111_tr_a5": int(dia_cyc["tr_a5"]),
        "dia111_is_bipartite": bool(dia_cyc["is_bipartite"]),
        "thm3_q1": q1,
        "thm3_q4": q4,
        "thm3_q6": q6,
        "thm3_drift_r5_068": drift_r5_068,
        "thm3_drift_r7_068": drift_r7_068,
        "rk2_mono_violations": int(rk_fine["mono_violations"]),
        "rk2_bal_err": float(rk_fine["bal_err"]),
        "rk2_max_orth_err": float(rk_fine["max_orth_err"]),
        "rk2_order_ratio": rk2_order_ratio,
        "dead_bond_amp_ratio": dead_bond_amp_ratio,
        "cpp_vs_naive_u_err": max_u_err,
        "cpp_vs_naive_k_err": max_k_err,
        "cpp_chunk_u_diff": max_cu_diff,
        "cpp_chunk_k_diff": max_ck_diff,
        "hex6_vs_ref_err": hex6_vs_ref_err,
        "hex6_chunk_diff": hex6_chunk_diff,
    }


# ==============================================================================
# 2. Metric Evaluators & Per-World Runner
# ==============================================================================

def _eval_crystal_k(
    prefix: str,
    g: dict[str, Any],
    K: np.ndarray,
    gh_rim: float,
    gh_int: float,
    orth_err: float,
    dF_stage2: float,
    k_star: float = K_STAR,
) -> dict[str, Any]:
    y = (g["kind"] == 0).astype(np.int64)
    K_rel = K / k_star
    f1 = oracle_best_f1(K_rel, y)
    f1_fix = fixed_threshold_f1(K_rel, y, thr=0.5)
    auc = compute_auroc(K_rel, y)
    rg = effective_conductance(g["src"], g["dst"], K, g["N"], g["rim_left"], g["rim_right"]) / gh_rim
    ig = effective_conductance(g["src"], g["dst"], K, g["N"], g["int_left"], g["int_right"]) / gh_int
    int_ports = np.concatenate([g["int_left"], g["int_right"]])
    det = detachment_and_cluster_stats(g["src"], g["dst"], g["kind"], K_rel, g["N"], thr=0.5, int_ports=int_ports)
    sig_mask = g["kind"] == 0
    clut_mask = g["kind"] != 0
    return {
        f"{prefix}_f1": f1,
        f"{prefix}_fixed_f1": f1_fix,
        f"{prefix}_auroc": auc,
        f"{prefix}_rim_g": rg,
        f"{prefix}_int_g": ig,
        f"{prefix}_ksig_med": float(np.median(K_rel[sig_mask])) if np.any(sig_mask) else 0.0,
        f"{prefix}_kclut_max": float(np.max(K_rel[clut_mask])) if np.any(clut_mask) else 0.0,
        f"{prefix}_n_detached_cluster_verts": det["n_detached_cluster_verts"],
        f"{prefix}_n_multisite_shards": det["n_multisite_shards"],
        f"{prefix}_max_detached_cluster_size": det["max_detached_cluster_size"],
        f"{prefix}_orth_err": float(orth_err),
        f"{prefix}_dF_stage2": float(dF_stage2),
    }


def run_world_task(task: WorldTask, n_chunks: int = 1) -> dict[str, Any]:
    p = task.params
    metrics: dict[str, Any] = {}
    npz_arrays: dict[str, np.ndarray] = {}

    if task.subgate == "foundations":
        metrics.update(_run_gate1_foundations(task.seed))

    # ---- Gate 1 Hard Noisy Fine-dt Audit: Dia111 Noisy ----
    elif task.subgate == "g1_dt_fine_dia111_noisy":
        D = int(p["D"])
        g = build_buried_diamond_111(DIA111_LAYERS, DIA111_L1, DIA111_L2, int(p["dc"]), D, task.seed, has_seam=True, noise_sigma=float(p["sigma"]))
        U0 = rand_so_batch(derived_rng(task.seed, 100 + D), g["N"], D)
        K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)
        rp = evolve_so_two_stage(g["src"], g["dst"], g["R"], U0, K0, T_STAGE1, T_STAGE2, DT_PROD, float(D), ETA_K, pulse_mode="reset", r_eff=R_EFF_BASE, n_chunks=n_chunks)
        rf = evolve_so_two_stage(g["src"], g["dst"], g["R"], U0, K0, T_STAGE1, T_STAGE2, DT_FINE, float(D), ETA_K, pulse_mode="reset", r_eff=R_EFF_BASE, n_chunks=n_chunks)
        metrics.update(_eval_crystal_k("prod", g, rp["K"], G_HOM_DIA111_RIM, G_HOM_DIA111_INT, rp["orth_err"], rp["dF_stage2"]))
        metrics.update(_eval_crystal_k("fine", g, rf["K"], G_HOM_DIA111_RIM, G_HOM_DIA111_INT, rf["orth_err"], rf["dF_stage2"]))
        npz_arrays[f"{task.name}__prod_K_rel"] = rp["K"] / K_STAR
        npz_arrays[f"{task.name}__fine_K_rel"] = rf["K"] / K_STAR

    # ---- Gate 1 Hard Noisy Fine-dt Audit: 3D High-Noise (sigma = 0.85, r_eff = 7.0) ----
    elif task.subgate == "g1_dt_fine_3d_high_noise":
        D = int(p["D"])
        reff = float(p["r_eff"])
        ks = solve_K_star(reff)
        Lx, Ly, Lz = int(p["Lx"]), int(p["Ly"]), int(p["Lz"])
        gh_r = g_hom_3d_rim(Lx, Ly, Lz, ks)
        gh_i = g_hom_3d_int(Lx, Ly, Lz, ks)
        g = build_buried_3d_cubic(Lx, Ly, Lz, int(p["dc"]), D, task.seed, has_seam=True, noise_sigma=float(p["sigma"]))
        U0 = rand_so_batch(derived_rng(task.seed, 100 + D), g["N"], D)
        K0 = np.full(len(g["src"]), ks, dtype=np.float64)
        rp = evolve_so_two_stage(g["src"], g["dst"], g["R"], U0, K0, T_STAGE1, T_STAGE2, DT_PROD, float(D), ETA_K, pulse_mode="reset", r_eff=reff, n_chunks=n_chunks)
        rf = evolve_so_two_stage(g["src"], g["dst"], g["R"], U0, K0, T_STAGE1, T_STAGE2, DT_FINE, float(D), ETA_K, pulse_mode="reset", r_eff=reff, n_chunks=n_chunks)
        metrics.update(_eval_crystal_k("prod", g, rp["K"], gh_r, gh_i, rp["orth_err"], rp["dF_stage2"], k_star=ks))
        metrics.update(_eval_crystal_k("fine", g, rf["K"], gh_r, gh_i, rf["orth_err"], rf["dF_stage2"], k_star=ks))
        npz_arrays[f"{task.name}__prod_K_rel"] = rp["K"] / ks
        npz_arrays[f"{task.name}__fine_K_rel"] = rf["K"] / ks

    # ---- Gate 2A/2B/2C: Paired Head-to-Head Reset (K*) vs Floor (0.35 K*) vs No-Pulse (Shared Stage 1) ----
    elif task.subgate in ("g2_3d_4x_noisy", "g2_dia111_noisy", "g2_dia111_heavy"):
        D = int(p["D"])
        if task.subgate == "g2_3d_4x_noisy":
            Lx, Ly, Lz = int(p["Lx"]), int(p["Ly"]), int(p["Lz"])
            g = build_buried_3d_cubic(Lx, Ly, Lz, int(p["dc"]), D, task.seed, has_seam=True, noise_sigma=float(p["sigma"]))
            gh_r, gh_i = g_hom_3d_rim(Lx, Ly, Lz), g_hom_3d_int(Lx, Ly, Lz)
        else:
            g = build_buried_diamond_111(DIA111_LAYERS, DIA111_L1, DIA111_L2, int(p["dc"]), D, task.seed, has_seam=True, noise_sigma=float(p["sigma"]))
            gh_r, gh_i = G_HOM_DIA111_RIM, G_HOM_DIA111_INT
        U0 = rand_so_batch(derived_rng(task.seed, 100 + D), g["N"], D)
        K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)
        s1 = evolve_so_living_stage(g["src"], g["dst"], g["R"], U0, K0, T_STAGE1, DT_PROD, float(D), ETA_K, R_EFF_BASE, n_chunks=n_chunks)
        s_reset = evolve_so_living_stage(g["src"], g["dst"], g["R"], s1["U"], np.full_like(s1["K"], K_STAR), T_STAGE2, DT_PROD, float(D), ETA_K, R_EFF_BASE, n_chunks=n_chunks)
        s_floor = evolve_so_living_stage(g["src"], g["dst"], g["R"], s1["U"], np.maximum(s1["K"], BETA_FLOOR_RJ22 * K_STAR), T_STAGE2, DT_PROD, float(D), ETA_K, R_EFF_BASE, n_chunks=n_chunks)
        s_np = evolve_so_living_stage(g["src"], g["dst"], g["R"], s1["U"], s1["K"].copy(), T_STAGE2, DT_PROD, float(D), ETA_K, R_EFF_BASE, n_chunks=n_chunks)
        metrics.update(_eval_crystal_k("reset", g, s_reset["K"], gh_r, gh_i, max(s1["orth_err"], s_reset["orth_err"]), s_reset["dF"]))
        metrics.update(_eval_crystal_k("floor", g, s_floor["K"], gh_r, gh_i, max(s1["orth_err"], s_floor["orth_err"]), s_floor["dF"]))
        metrics.update(_eval_crystal_k("nopulse", g, s_np["K"], gh_r, gh_i, max(s1["orth_err"], s_np["orth_err"]), s_np["dF"]))
        npz_arrays[f"{task.name}__reset_K_rel"] = s_reset["K"] / K_STAR
        npz_arrays[f"{task.name}__floor_K_rel"] = s_floor["K"] / K_STAR
        npz_arrays[f"{task.name}__nopulse_K_rel"] = s_np["K"] / K_STAR

    # ---- Gate 2D: Giant N = 4,096 Paired Reset (K*) vs R-J22 Floor (0.35 K*) ----
    elif task.subgate == "g2_scale_4k_3d":
        D = int(p["D"])
        Lx, Ly, Lz = int(p["Lx"]), int(p["Ly"]), int(p["Lz"])
        g = build_buried_3d_cubic(Lx, Ly, Lz, int(p["dc"]), D, task.seed, has_seam=True, noise_sigma=float(p["sigma"]))
        gh_r, gh_i = g_hom_3d_rim(Lx, Ly, Lz), g_hom_3d_int(Lx, Ly, Lz)
        U0 = rand_so_batch(derived_rng(task.seed, 100 + D), g["N"], D)
        K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)
        s1 = evolve_so_living_stage(g["src"], g["dst"], g["R"], U0, K0, T_STAGE1, DT_PROD, float(D), ETA_K, R_EFF_BASE, n_chunks=n_chunks)
        s_reset = evolve_so_living_stage(g["src"], g["dst"], g["R"], s1["U"], np.full_like(s1["K"], K_STAR), T_STAGE2, DT_PROD, float(D), ETA_K, R_EFF_BASE, n_chunks=n_chunks)
        s_floor = evolve_so_living_stage(g["src"], g["dst"], g["R"], s1["U"], np.maximum(s1["K"], BETA_FLOOR_RJ22 * K_STAR), T_STAGE2, DT_PROD, float(D), ETA_K, R_EFF_BASE, n_chunks=n_chunks)
        metrics.update(_eval_crystal_k("reset", g, s_reset["K"], gh_r, gh_i, max(s1["orth_err"], s_reset["orth_err"]), s_reset["dF"]))
        metrics.update(_eval_crystal_k("floor", g, s_floor["K"], gh_r, gh_i, max(s1["orth_err"], s_floor["orth_err"]), s_floor["dF"]))
        npz_arrays[f"{task.name}__reset_K_rel"] = s_reset["K"] / K_STAR
        npz_arrays[f"{task.name}__floor_K_rel"] = s_floor["K"] / K_STAR

    # ---- Gate 2E: Multi-World N = 8,192 Ensemble under Zero-Knob Reset (K*) ----
    elif task.subgate == "g2_scale_8k_3d":
        D = int(p["D"])
        Lx, Ly, Lz = int(p["Lx"]), int(p["Ly"]), int(p["Lz"])
        g = build_buried_3d_cubic(Lx, Ly, Lz, int(p["dc"]), D, task.seed, has_seam=True, noise_sigma=float(p["sigma"]))
        gh_r, gh_i = g_hom_3d_rim(Lx, Ly, Lz), g_hom_3d_int(Lx, Ly, Lz)
        U0 = rand_so_batch(derived_rng(task.seed, 100 + D), g["N"], D)
        K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)
        res = evolve_so_two_stage(g["src"], g["dst"], g["R"], U0, K0, T_STAGE1, T_STAGE2, DT_PROD, float(D), ETA_K, pulse_mode="reset", r_eff=R_EFF_BASE, n_chunks=n_chunks)
        metrics.update(_eval_crystal_k("reset", g, res["K"], gh_r, gh_i, res["orth_err"], res["dF_stage2"]))
        npz_arrays[f"{task.name}__reset_K_rel"] = res["K"] / K_STAR

    # ---- Gate 3A/3B: Cracked & Intact Girth-8 Symplectic 2 x W(4) vs tri3, sq4, hex6, proj ----
    elif task.subgate in ("g3_girth8_w4_cracked", "g3_girth8_w4_intact"):
        D = int(p["D"])
        has_seam = bool(p["has_seam"])
        g = build_symplectic_w4_cracked(int(p["dc"]), D, task.seed, has_seam=has_seam, noise_sigma=float(p["sigma"]))
        sig_mask = g["kind"] == 0
        y = sig_mask.astype(np.int64)
        # Verify exact signal-subgraph girth (on cracked arm, signal is 2 disjoint copies of W(4) => girth == 8)
        cyc_sig = count_short_cycles_and_girth(g["src"][sig_mask], g["dst"][sig_mask], g["N"])
        # Reference intact conductance across the 32 seam bridges
        sig_plus_seam = g["kind"] <= 1
        g0 = effective_conductance(g["src"][sig_plus_seam], g["dst"][sig_plus_seam], np.full(int(np.sum(sig_plus_seam)), K_STAR), g["N"], g["port_left"], g["port_right"])
        U0 = rand_so_batch(derived_rng(task.seed, 100 + D), g["N"], D)
        K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)
        res = evolve_so_two_stage(g["src"], g["dst"], g["R"], U0, K0, T_STAGE1, T_STAGE2, DT_PROD, float(D), ETA_K, pulse_mode="reset", r_eff=R_EFF_BASE, n_chunks=n_chunks)
        K_rel = res["K"] / K_STAR
        g_seam = effective_conductance(g["src"], g["dst"], res["K"], g["N"], g["port_left"], g["port_right"]) / g0
        det = detachment_and_cluster_stats(g["src"], g["dst"], g["kind"], K_rel, g["N"], thr=0.5, min_main_size=85)
        metrics.update({
            "sig_girth": int(cyc_sig["girth"]),
            "reset_f1": oracle_best_f1(K_rel, y),
            "reset_fixed_f1": fixed_threshold_f1(K_rel, y, thr=0.5),
            "reset_auroc": compute_auroc(K_rel, y),
            "reset_seam_g": float(g_seam),
            "reset_ksig_med": float(np.median(K_rel[sig_mask])),
            "reset_kclut_max": float(np.max(K_rel[~sig_mask])),
            "reset_n_detached_cluster_verts": det["n_detached_cluster_verts"],
            "reset_n_multisite_shards": det["n_multisite_shards"],
            "reset_orth_err": float(res["orth_err"]),
            "reset_dF_stage2": float(res["dF_stage2"]),
        })
        if has_seam:
            t3 = triangle_holonomy_baseline(g["src"], g["dst"], g["R"], g["N"], D)
            s4 = square_holonomy_baseline(g["src"], g["dst"], g["R"], g["N"], D)
            h6 = hex6_holonomy_baseline(g["src"], g["dst"], g["R"], g["N"], D, n_chunks=1)
            spec = static_spectral_baselines_so(g["src"], g["dst"], g["R"], g["N"], D, proj_ranks=(16, 32, 64, 128, 256))
            proj_f1s = {r: oracle_best_f1(spec[f"proj_{r}"], y) for r in (16, 32, 64, 128, 256)}
            polar_f1 = oracle_best_f1(spec["polar_D"], y)
            proj_best = float(max(proj_f1s.values()))
            metrics.update({
                "tri3_f1": oracle_best_f1(t3, y),
                "tri3_auroc": compute_auroc(t3, y),
                "sq4_f1": oracle_best_f1(s4, y),
                "sq4_auroc": compute_auroc(s4, y),
                "hex6_f1": oracle_best_f1(h6, y),
                "hex6_auroc": compute_auroc(h6, y),
                "polar_D_f1": polar_f1,
                "proj16_f1": proj_f1s[16],
                "proj32_f1": proj_f1s[32],
                "proj64_f1": proj_f1s[64],
                "proj128_f1": proj_f1s[128],
                "proj256_f1": proj_f1s[256],
                "proj_best_f1": proj_best,
                "spec_best_f1": float(max(polar_f1, proj_best)),
            })
        npz_arrays[f"{task.name}__reset_K_rel"] = K_rel

    # ---- Gate 3C: Intact Prime-Field Girth-8 Symplectic W(5) vs tri3, sq4, hex6, proj ----
    elif task.subgate == "g3_girth8_w5_intact":
        D = int(p["D"])
        g = build_symplectic_w5_intact(int(p["dc"]), D, task.seed, noise_sigma=float(p["sigma"]))
        sig_mask = g["kind"] == 0
        y = sig_mask.astype(np.int64)
        cyc_sig = count_short_cycles_and_girth(g["src"][sig_mask], g["dst"][sig_mask], g["N"])
        U0 = rand_so_batch(derived_rng(task.seed, 100 + D), g["N"], D)
        K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)
        res = evolve_so_two_stage(g["src"], g["dst"], g["R"], U0, K0, T_STAGE1, T_STAGE2, DT_PROD, float(D), ETA_K, pulse_mode="reset", r_eff=R_EFF_BASE, n_chunks=n_chunks)
        K_rel = res["K"] / K_STAR
        det = detachment_and_cluster_stats(g["src"], g["dst"], g["kind"], K_rel, g["N"], thr=0.5, min_main_size=100)
        t3 = triangle_holonomy_baseline(g["src"], g["dst"], g["R"], g["N"], D)
        s4 = square_holonomy_baseline(g["src"], g["dst"], g["R"], g["N"], D)
        h6 = hex6_holonomy_baseline(g["src"], g["dst"], g["R"], g["N"], D, n_chunks=1)
        spec = static_spectral_baselines_so(g["src"], g["dst"], g["R"], g["N"], D, proj_ranks=(16, 32, 64, 128, 256))
        proj_f1s = {r: oracle_best_f1(spec[f"proj_{r}"], y) for r in (16, 32, 64, 128, 256)}
        polar_f1 = oracle_best_f1(spec["polar_D"], y)
        proj_best = float(max(proj_f1s.values()))
        metrics.update({
            "sig_girth": int(cyc_sig["girth"]),
            "reset_f1": oracle_best_f1(K_rel, y),
            "reset_fixed_f1": fixed_threshold_f1(K_rel, y, thr=0.5),
            "reset_auroc": compute_auroc(K_rel, y),
            "reset_ksig_med": float(np.median(K_rel[sig_mask])),
            "reset_kclut_max": float(np.max(K_rel[~sig_mask])),
            "reset_n_detached_cluster_verts": det["n_detached_cluster_verts"],
            "reset_n_multisite_shards": det["n_multisite_shards"],
            "reset_orth_err": float(res["orth_err"]),
            "reset_dF_stage2": float(res["dF_stage2"]),
            "tri3_f1": oracle_best_f1(t3, y),
            "tri3_auroc": compute_auroc(t3, y),
            "sq4_f1": oracle_best_f1(s4, y),
            "sq4_auroc": compute_auroc(s4, y),
            "hex6_f1": oracle_best_f1(h6, y),
            "hex6_auroc": compute_auroc(h6, y),
            "polar_D_f1": polar_f1,
            "proj16_f1": proj_f1s[16],
            "proj32_f1": proj_f1s[32],
            "proj64_f1": proj_f1s[64],
            "proj128_f1": proj_f1s[128],
            "proj256_f1": proj_f1s[256],
            "proj_best_f1": proj_best,
            "spec_best_f1": float(max(polar_f1, proj_best)),
        })
        npz_arrays[f"{task.name}__reset_K_rel"] = K_rel

    # ---- Gate 3D: Quenched High-Noise 3D Cubic (sigma = 0.85, r_eff = 7.0 vs r_eff = 5.0 vs sq4 & proj) ----
    elif task.subgate == "g3_3d_high_noise":
        D = int(p["D"])
        Lx, Ly, Lz = int(p["Lx"]), int(p["Ly"]), int(p["Lz"])
        g = build_buried_3d_cubic(Lx, Ly, Lz, int(p["dc"]), D, task.seed, has_seam=True, noise_sigma=float(p["sigma"]))
        y = (g["kind"] == 0).astype(np.int64)
        U0 = rand_so_batch(derived_rng(task.seed, 100 + D), g["N"], D)
        ks7 = solve_K_star(R_EFF_HIGH_NOISE)
        ks5 = solve_K_star(R_EFF_BASE)
        res7 = evolve_so_two_stage(g["src"], g["dst"], g["R"], U0, np.full(len(g["src"]), ks7), T_STAGE1, T_STAGE2, DT_PROD, float(D), ETA_K, pulse_mode="reset", r_eff=R_EFF_HIGH_NOISE, n_chunks=n_chunks)
        res5 = evolve_so_two_stage(g["src"], g["dst"], g["R"], U0, np.full(len(g["src"]), ks5), T_STAGE1, T_STAGE2, DT_PROD, float(D), ETA_K, pulse_mode="reset", r_eff=R_EFF_BASE, n_chunks=n_chunks)
        metrics.update(_eval_crystal_k("r7", g, res7["K"], g_hom_3d_rim(Lx, Ly, Lz, ks7), g_hom_3d_int(Lx, Ly, Lz, ks7), res7["orth_err"], res7["dF_stage2"], k_star=ks7))
        metrics.update(_eval_crystal_k("r5", g, res5["K"], g_hom_3d_rim(Lx, Ly, Lz, ks5), g_hom_3d_int(Lx, Ly, Lz, ks5), res5["orth_err"], res5["dF_stage2"], k_star=ks5))
        s4 = square_holonomy_baseline(g["src"], g["dst"], g["R"], g["N"], D)
        spec = static_spectral_baselines_so(g["src"], g["dst"], g["R"], g["N"], D, proj_ranks=(16, 32, 64, 128, 256))
        proj_f1s = {r: oracle_best_f1(spec[f"proj_{r}"], y) for r in (16, 32, 64, 128, 256)}
        polar_f1 = oracle_best_f1(spec["polar_D"], y)
        proj_best = float(max(proj_f1s.values()))
        metrics.update({
            "sq4_f1": oracle_best_f1(s4, y),
            "sq4_auroc": compute_auroc(s4, y),
            "polar_D_f1": polar_f1,
            "proj16_f1": proj_f1s[16],
            "proj32_f1": proj_f1s[32],
            "proj64_f1": proj_f1s[64],
            "proj128_f1": proj_f1s[128],
            "proj256_f1": proj_f1s[256],
            "proj_best_f1": proj_best,
            "spec_best_f1": float(max(polar_f1, proj_best)),
        })
        npz_arrays[f"{task.name}__r7_K_rel"] = res7["K"] / ks7
        npz_arrays[f"{task.name}__r5_K_rel"] = res5["K"] / ks5

    # ---- Gate 4: Non-Stationary Moving & Healing Crack (plus Stationary Causal Control) ----
    elif task.subgate in ("g4_nonstationary_3d_d8", "g4_nonstationary_3d_d16", "g4_stationary_control"):
        D = int(p["D"])
        Lx, Ly, Lz = int(p["Lx"]), int(p["Ly"]), int(p["Lz"])
        is_stat = bool(p["stationary_control"])
        g = build_nonstationary_3d_cubic(Lx, Ly, Lz, int(p["dc"]), D, task.seed, noise_sigma=float(p["sigma"]), stationary_control=is_stat)
        src, dst, kind, N = g["src"], g["dst"], g["kind"], g["N"]
        g0_a = g_hom_3d_span(Ly, Lz, 3, K_STAR)  # x=1 to x=4 (3 hops)
        g0_b = g_hom_3d_span(Ly, Lz, 2, K_STAR)  # x=4 to x=6 (2 hops)
        U0 = rand_so_batch(derived_rng(task.seed, 100 + D), N, D)
        K0 = np.full(len(src), K_STAR, dtype=np.float64)
        # Epoch 1 (Crack A open, Crack B intact)
        e1 = evolve_so_two_stage(src, dst, g["R1"], U0, K0, T_STAGE1, T_STAGE2, DT_PROD, float(D), ETA_K, pulse_mode="reset", r_eff=R_EFF_BASE, n_chunks=n_chunks)
        K1, U1 = e1["K"], e1["U"]
        y1 = ((kind == 0) | (kind == 2)).astype(np.int64)
        y2 = y1 if is_stat else ((kind == 0) | (kind == 1)).astype(np.int64)
        ep1_ga = effective_conductance(src, dst, K1, N, g["plane_1"], g["plane_4"]) / g0_a
        ep1_gb = effective_conductance(src, dst, K1, N, g["plane_4"], g["plane_6"]) / g0_b
        # Epoch 2: (a) Frozen K1, (b) Living NO-PULSE, (c) Living ZERO-KNOB RESET K<-K*
        e2_np = evolve_so_living_stage(src, dst, g["R2"], U1, K1.copy(), T_STAGE2, DT_PROD, float(D), ETA_K, R_EFF_BASE, n_chunks=n_chunks)
        e2_rs = evolve_so_living_stage(src, dst, g["R2"], U1, np.full_like(K1, K_STAR), T_STAGE2, DT_PROD, float(D), ETA_K, R_EFF_BASE, n_chunks=n_chunks)
        K1_rel = K1 / K_STAR
        K2_np_rel = e2_np["K"] / K_STAR
        K2_rs_rel = e2_rs["K"] / K_STAR
        cut_a = kind == 1
        cut_b = kind == 2
        metrics.update({
            "ep1_ga": float(ep1_ga),
            "ep1_gb": float(ep1_gb),
            "ep1_kA_mean": float(np.mean(K1_rel[cut_a])),
            "ep1_kB_mean": float(np.mean(K1_rel[cut_b])),
            "ep1_f1": oracle_best_f1(K1_rel, y1),
            "ep1_fixed_f1": fixed_threshold_f1(K1_rel, y1, thr=0.5),
            "ep1_orth_err": float(e1["orth_err"]),
            "ep1_dF_stage2": float(e1["dF_stage2"]),
            "ep2_frozen_f1": oracle_best_f1(K1_rel, y2),
            "ep2_frozen_fixed_f1": fixed_threshold_f1(K1_rel, y2, thr=0.5),
            "ep2_nopulse_ga": float(effective_conductance(src, dst, e2_np["K"], N, g["plane_1"], g["plane_4"]) / g0_a),
            "ep2_nopulse_gb": float(effective_conductance(src, dst, e2_np["K"], N, g["plane_4"], g["plane_6"]) / g0_b),
            "ep2_nopulse_kA_mean": float(np.mean(K2_np_rel[cut_a])),
            "ep2_nopulse_kB_mean": float(np.mean(K2_np_rel[cut_b])),
            "ep2_nopulse_f1": oracle_best_f1(K2_np_rel, y2),
            "ep2_nopulse_fixed_f1": fixed_threshold_f1(K2_np_rel, y2, thr=0.5),
            "ep2_nopulse_orth_err": float(e2_np["orth_err"]),
            "ep2_nopulse_dF_stage2": float(e2_np["dF"]),
            "ep2_reset_ga": float(effective_conductance(src, dst, e2_rs["K"], N, g["plane_1"], g["plane_4"]) / g0_a),
            "ep2_reset_gb": float(effective_conductance(src, dst, e2_rs["K"], N, g["plane_4"], g["plane_6"]) / g0_b),
            "ep2_reset_kA_mean": float(np.mean(K2_rs_rel[cut_a])),
            "ep2_reset_kB_mean": float(np.mean(K2_rs_rel[cut_b])),
            "ep2_reset_f1": oracle_best_f1(K2_rs_rel, y2),
            "ep2_reset_fixed_f1": fixed_threshold_f1(K2_rs_rel, y2, thr=0.5),
            "ep2_reset_orth_err": float(e2_rs["orth_err"]),
            "ep2_reset_dF_stage2": float(e2_rs["dF"]),
        })
        npz_arrays[f"{task.name}__ep1_K_rel"] = K1_rel
        npz_arrays[f"{task.name}__ep2_nopulse_K_rel"] = K2_np_rel
        npz_arrays[f"{task.name}__ep2_reset_K_rel"] = K2_rs_rel

    else:
        raise ValueError(f"Unknown subgate: {task.subgate}")

    return {
        "gate": task.gate,
        "subgate": task.subgate,
        "name": task.name,
        "seed": task.seed,
        "derived_seed_scheme": DERIVED_SEED_SCHEME,
        "params": task.params,
        "metrics": metrics,
        "npz_arrays": npz_arrays,
    }


# ==============================================================================
# 3. Minimal Exact Raw-NPZ Parity Check (inv5)
# ==============================================================================

def verify_raw_npz_parity(rows: list[dict[str, Any]], npz_path: Path) -> bool:
    """Verify every expected K_rel array exists in raw_arrays.npz and recomputes all primary metrics."""
    data = np.load(npz_path)
    expected_arms: dict[str, tuple[str, ...]] = {
        "foundations": (),
        "g1_dt_fine_dia111_noisy": ("prod", "fine"),
        "g1_dt_fine_3d_high_noise": ("prod", "fine"),
        "g2_3d_4x_noisy": ("reset", "floor", "nopulse"),
        "g2_dia111_noisy": ("reset", "floor", "nopulse"),
        "g2_dia111_heavy": ("reset", "floor", "nopulse"),
        "g2_scale_4k_3d": ("reset", "floor"),
        "g2_scale_8k_3d": ("reset",),
        "g3_girth8_w4_cracked": ("reset",),
        "g3_girth8_w4_intact": ("reset",),
        "g3_girth8_w5_intact": ("reset",),
        "g3_3d_high_noise": ("r7", "r5"),
        "g4_nonstationary_3d_d8": ("ep1", "ep2_nopulse", "ep2_reset"),
        "g4_nonstationary_3d_d16": ("ep1", "ep2_nopulse", "ep2_reset"),
        "g4_stationary_control": ("ep1", "ep2_nopulse", "ep2_reset"),
    }
    expected_keys: set[str] = set()
    for row in rows:
        sg = row["subgate"]
        p = row["params"]
        m = row["metrics"]
        seed = int(row["seed"])
        for arm in expected_arms[sg]:
            key = f"{row['name']}__{arm}_K_rel"
            expected_keys.add(key)
            if key not in data.files:
                return False
            K_rel = np.asarray(data[key], dtype=np.float64)
            if sg in ("g1_dt_fine_dia111_noisy", "g2_dia111_noisy", "g2_dia111_heavy"):
                g = build_buried_diamond_111(DIA111_LAYERS, DIA111_L1, DIA111_L2, int(p["dc"]), int(p["D"]), seed, has_seam=True, noise_sigma=float(p["sigma"]))
                sig_mask = g["kind"] == 0
                y = sig_mask.astype(np.int64)
                rg = effective_conductance(g["src"], g["dst"], K_rel * K_STAR, g["N"], g["rim_left"], g["rim_right"]) / G_HOM_DIA111_RIM
                ig = effective_conductance(g["src"], g["dst"], K_rel * K_STAR, g["N"], g["int_left"], g["int_right"]) / G_HOM_DIA111_INT
                det = detachment_and_cluster_stats(g["src"], g["dst"], g["kind"], K_rel, g["N"], thr=0.5, int_ports=np.concatenate([g["int_left"], g["int_right"]]))
                if abs(oracle_best_f1(K_rel, y) - m[f"{arm}_f1"]) > 1e-9 or abs(fixed_threshold_f1(K_rel, y) - m[f"{arm}_fixed_f1"]) > 1e-9:
                    return False
                if abs(rg - m[f"{arm}_rim_g"]) > 1e-9 or abs(ig - m[f"{arm}_int_g"]) > 1e-9:
                    return False
                if abs(float(np.median(K_rel[sig_mask])) - m[f"{arm}_ksig_med"]) > 1e-9 or abs(float(np.max(K_rel[~sig_mask])) - m[f"{arm}_kclut_max"]) > 1e-9:
                    return False
                if det["n_detached_cluster_verts"] != m[f"{arm}_n_detached_cluster_verts"] or det["n_multisite_shards"] != m[f"{arm}_n_multisite_shards"]:
                    return False
            elif sg in ("g1_dt_fine_3d_high_noise", "g2_3d_4x_noisy", "g2_scale_4k_3d", "g2_scale_8k_3d", "g3_3d_high_noise"):
                Lx, Ly, Lz = int(p["Lx"]), int(p["Ly"]), int(p["Lz"])
                g = build_buried_3d_cubic(Lx, Ly, Lz, int(p["dc"]), int(p["D"]), seed, has_seam=True, noise_sigma=float(p["sigma"]))
                reff = R_EFF_HIGH_NOISE if (sg == "g1_dt_fine_3d_high_noise" or (sg == "g3_3d_high_noise" and arm == "r7")) else R_EFF_BASE
                ks = solve_K_star(reff)
                sig_mask = g["kind"] == 0
                y = sig_mask.astype(np.int64)
                rg = effective_conductance(g["src"], g["dst"], K_rel * ks, g["N"], g["rim_left"], g["rim_right"]) / g_hom_3d_rim(Lx, Ly, Lz, ks)
                ig = effective_conductance(g["src"], g["dst"], K_rel * ks, g["N"], g["int_left"], g["int_right"]) / g_hom_3d_int(Lx, Ly, Lz, ks)
                det = detachment_and_cluster_stats(g["src"], g["dst"], g["kind"], K_rel, g["N"], thr=0.5, int_ports=np.concatenate([g["int_left"], g["int_right"]]))
                if abs(oracle_best_f1(K_rel, y) - m[f"{arm}_f1"]) > 1e-9 or abs(fixed_threshold_f1(K_rel, y) - m[f"{arm}_fixed_f1"]) > 1e-9:
                    return False
                if abs(rg - m[f"{arm}_rim_g"]) > 1e-9 or abs(ig - m[f"{arm}_int_g"]) > 1e-9:
                    return False
                if abs(float(np.median(K_rel[sig_mask])) - m[f"{arm}_ksig_med"]) > 1e-9 or abs(float(np.max(K_rel[~sig_mask])) - m[f"{arm}_kclut_max"]) > 1e-9:
                    return False
                if det["n_detached_cluster_verts"] != m[f"{arm}_n_detached_cluster_verts"] or det["n_multisite_shards"] != m[f"{arm}_n_multisite_shards"]:
                    return False
            elif sg in ("g3_girth8_w4_cracked", "g3_girth8_w4_intact"):
                g = build_symplectic_w4_cracked(int(p["dc"]), int(p["D"]), seed, has_seam=bool(p["has_seam"]), noise_sigma=float(p["sigma"]))
                sig_mask = g["kind"] == 0
                y = sig_mask.astype(np.int64)
                sig_plus_seam = g["kind"] <= 1
                g0 = effective_conductance(g["src"][sig_plus_seam], g["dst"][sig_plus_seam], np.full(int(np.sum(sig_plus_seam)), K_STAR), g["N"], g["port_left"], g["port_right"])
                gs = effective_conductance(g["src"], g["dst"], K_rel * K_STAR, g["N"], g["port_left"], g["port_right"]) / g0
                det = detachment_and_cluster_stats(g["src"], g["dst"], g["kind"], K_rel, g["N"], thr=0.5, min_main_size=85)
                if abs(oracle_best_f1(K_rel, y) - m["reset_f1"]) > 1e-9 or abs(fixed_threshold_f1(K_rel, y) - m["reset_fixed_f1"]) > 1e-9:
                    return False
                if abs(gs - m["reset_seam_g"]) > 1e-9:
                    return False
                if abs(float(np.median(K_rel[sig_mask])) - m["reset_ksig_med"]) > 1e-9 or abs(float(np.max(K_rel[~sig_mask])) - m["reset_kclut_max"]) > 1e-9:
                    return False
                if det["n_detached_cluster_verts"] != m["reset_n_detached_cluster_verts"] or det["n_multisite_shards"] != m["reset_n_multisite_shards"]:
                    return False
            elif sg == "g3_girth8_w5_intact":
                g = build_symplectic_w5_intact(int(p["dc"]), int(p["D"]), seed, noise_sigma=float(p["sigma"]))
                sig_mask = g["kind"] == 0
                y = sig_mask.astype(np.int64)
                det = detachment_and_cluster_stats(g["src"], g["dst"], g["kind"], K_rel, g["N"], thr=0.5, min_main_size=100)
                if abs(oracle_best_f1(K_rel, y) - m["reset_f1"]) > 1e-9 or abs(fixed_threshold_f1(K_rel, y) - m["reset_fixed_f1"]) > 1e-9:
                    return False
                if abs(float(np.median(K_rel[sig_mask])) - m["reset_ksig_med"]) > 1e-9 or abs(float(np.max(K_rel[~sig_mask])) - m["reset_kclut_max"]) > 1e-9:
                    return False
                if det["n_detached_cluster_verts"] != m["reset_n_detached_cluster_verts"] or det["n_multisite_shards"] != m["reset_n_multisite_shards"]:
                    return False
            elif sg in ("g4_nonstationary_3d_d8", "g4_nonstationary_3d_d16", "g4_stationary_control"):
                Lx, Ly, Lz = int(p["Lx"]), int(p["Ly"]), int(p["Lz"])
                is_stat = bool(p["stationary_control"])
                g = build_nonstationary_3d_cubic(Lx, Ly, Lz, int(p["dc"]), int(p["D"]), seed, noise_sigma=float(p["sigma"]), stationary_control=is_stat)
                kind = g["kind"]
                y1 = ((kind == 0) | (kind == 2)).astype(np.int64)
                y_use = y1 if (arm == "ep1" or is_stat) else ((kind == 0) | (kind == 1)).astype(np.int64)
                g0_a = g_hom_3d_span(Ly, Lz, 3, K_STAR)
                g0_b = g_hom_3d_span(Ly, Lz, 2, K_STAR)
                ga = effective_conductance(g["src"], g["dst"], K_rel * K_STAR, g["N"], g["plane_1"], g["plane_4"]) / g0_a
                gb = effective_conductance(g["src"], g["dst"], K_rel * K_STAR, g["N"], g["plane_4"], g["plane_6"]) / g0_b
                ka = float(np.mean(K_rel[kind == 1]))
                kb = float(np.mean(K_rel[kind == 2]))
                if abs(oracle_best_f1(K_rel, y_use) - m[f"{arm}_f1"]) > 1e-9 or abs(fixed_threshold_f1(K_rel, y_use) - m[f"{arm}_fixed_f1"]) > 1e-9:
                    return False
                if abs(ga - m[f"{arm}_ga"]) > 1e-9 or abs(gb - m[f"{arm}_gb"]) > 1e-9:
                    return False
                if abs(ka - m[f"{arm}_kA_mean"]) > 1e-9 or abs(kb - m[f"{arm}_kB_mean"]) > 1e-9:
                    return False
    return set(data.files) == expected_keys


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_suite(mode: str, out_dir: Path, workers: int) -> dict[str, Any]:
    """Execute full `--smoke` (DEV) or `--confirm` (SEALED) suite and write immutable receipts."""
    t0 = time.perf_counter()
    ensure_so_clr_lib()
    prov = check_git_provenance()
    if mode == "confirm":
        if not prov["git_bundle_clean"]:
            raise RuntimeError("Refusing --confirm on dirty R-J23 working tree! Commit clean PIN first.")
        if not prov["lean_verified"]:
            raise RuntimeError("Refusing --confirm without verified Lean 4 receipt.json!")

    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(mode)
    giant_subgates = {"g2_scale_4k_3d", "g2_scale_8k_3d"}
    small_tasks = [t for t in tasks if t.subgate not in giant_subgates]
    giant_tasks = [t for t in tasks if t.subgate in giant_subgates]

    results_by_name: dict[str, dict[str, Any]] = {}
    if workers > 1 and len(small_tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_world_task, t) for t in small_tasks]
            for fut in as_completed(futs):
                res = fut.result()
                results_by_name[res["name"]] = res
                print(f"  [done] {res['name']} ({time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        for t in small_tasks:
            res = run_world_task(t, n_chunks=1)
            results_by_name[res["name"]] = res
            print(f"  [done] {res['name']} ({time.perf_counter() - t0:.1f}s)", flush=True)

    for t in giant_tasks:
        res = run_world_task(t, n_chunks=8)
        results_by_name[res["name"]] = res
        print(f"  [done] {res['name']} [giant 8-chunk] ({time.perf_counter() - t0:.1f}s)", flush=True)

    ordered = [results_by_name[t.name] for t in tasks]
    rows: list[dict[str, Any]] = []
    all_npz: dict[str, np.ndarray] = {}
    for res in ordered:
        npz_part = res.pop("npz_arrays")
        all_npz.update(npz_part)
        rows.append(res)

    jsonl_path = out_dir / "per_world.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n")

    npz_path = out_dir / "raw_arrays.npz"
    np.savez_compressed(npz_path, **{k: all_npz[k] for k in sorted(all_npz.keys())})

    npz_ok = verify_raw_npz_parity(rows, npz_path)
    summary = evaluate_all(rows, mode, prov, npz_ok)
    elapsed = round(time.perf_counter() - t0, 2)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    receipts_lines = [
        f"{_sha256_file(out_dir / fname)}  {fname}"
        for fname in ("per_world.jsonl", "raw_arrays.npz", "summary.json")
    ]
    (out_dir / "receipts.sha256").write_text("\n".join(receipts_lines) + "\n")

    n_eval = sum(v is not None for v in summary["checks"].values())
    n_pass = sum(v is True for v in summary["checks"].values())
    n_skip = len(summary["checks"]) - n_eval
    skip_str = f" (+{n_skip} not_evaluated_in_smoke)" if n_skip else ""
    print(
        f"\n[R-J23 {mode.upper()}] OVERALL={summary['overall_verdict']} | "
        f"gates={sum(summary['gate_pass'].values())}/4 | "
        f"checks={n_pass}/{n_eval}{skip_str} | "
        f"invariants={sum(summary['invariants'].values())}/{len(summary['invariants'])} | "
        f"worlds={len(rows)} | elapsed={elapsed:.1f}s",
        flush=True,
    )
    return summary


def verify_replay(archive_dir: Path, mode: str, workers: int) -> None:
    """Re-run suite from scratch in a temporary directory and verify byte-exact SHA-256 identity."""
    with tempfile.TemporaryDirectory() as td:
        tmp_out = Path(td) / "replay"
        run_suite(mode, tmp_out, workers)
        files = ("per_world.jsonl", "raw_arrays.npz", "summary.json", "receipts.sha256")
        mismatches: list[str] = []
        for fn in files:
            h_arch = _sha256_file(archive_dir / fn)
            h_rep = _sha256_file(tmp_out / fn)
            if h_arch != h_rep:
                mismatches.append(f"{fn}: archive={h_arch} != replay={h_rep}")
        if mismatches:
            raise RuntimeError("REPLAY MISMATCH:\n" + "\n".join(mismatches))
        print(f"REPLAY_VERIFY_OK: {len(files)}/{len(files)} files byte-identical.", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment R-J23 Runner & Bit-Exact Replay Verifier")
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--smoke", action="store_true", help="Run DEV split smoke suite")
    grp.add_argument("--confirm", action="store_true", help="Run SEALED_CONFIRMATORY suite")
    grp.add_argument("--verify-replay", type=Path, default=None, help="Verify bit-exact replay against archived directory")
    p.add_argument("--out", type=Path, default=None, help="Output directory (defaults to results/ for --confirm)")
    p.add_argument("--workers", type=int, default=6, help="Parallel worker processes for N <= 1024 worlds")
    p.add_argument("--replay-mode", choices=("smoke", "confirm"), default="confirm")
    args = p.parse_args()

    if args.verify_replay is not None:
        verify_replay(args.verify_replay, args.replay_mode, args.workers)
    elif args.smoke:
        out = args.out if args.out is not None else (EXP_DIR / "smoke_results")
        summary = run_suite("smoke", out, args.workers)
        if summary["overall_verdict"] != "PASS":
            raise SystemExit(1)
    else:
        out = args.out if args.out is not None else (EXP_DIR / "results")
        summary = run_suite("confirm", out, args.workers)
        if summary["overall_verdict"] != "PASS":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
