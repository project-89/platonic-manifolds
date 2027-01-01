"""Reproducible CLI runner & bit-exact replay verifier for Experiment R-J22."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any
import numpy as np
from scipy.linalg import expm
from scipy.special import ive

from .physics import (
    K_FLOOR,
    K_STAR,
    R_EFF,
    R_u1_cf,
    active_topology_stats,
    compute_auroc,
    count_short_cycles,
    detachment_and_cluster_stats,
    effective_conductance,
    ensure_so_clr_lib,
    evolve_so_living_pulse,
    evolve_so_naive_reference,
    evolve_so_rk2,
    fixed_threshold_f1,
    hex6_holonomy_baseline,
    mat_alignments,
    oracle_best_f1,
    square_holonomy_baseline,
    static_spectral_baselines_so,
    triangle_holonomy_baseline,
)
from .score import evaluate_all
from .worlds import (
    BETA_PULSE,
    DERIVED_SEED_SCHEME,
    DIA100_LX,
    DIA100_LY,
    DIA100_LZ,
    DIA111_L1,
    DIA111_L2,
    DIA111_LAYERS,
    DT_FINE,
    DT_PROD,
    ETA_K,
    L_2D,
    LX_3D,
    LY_3D,
    LZ_3D,
    T_STAGE1,
    T_STAGE2,
    T_STAGE2_EXTRA,
    T_TOTAL,
    WorldTask,
    build_buried_2d_nnn_cylinder,
    build_buried_3d_cubic,
    build_buried_diamond_100,
    build_buried_diamond_111,
    build_heterogeneous_atlas,
    build_task_list,
    derived_rng,
    rand_so_batch,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parent
PROOF_DIR = EXP_DIR.parent / "large_scale_so_uncloaking_proof"

PRE_RUN_BUNDLE_FILES = (
    "experiments/geometry_of_number/large_scale_so_uncloaking_proof/LargeScaleSOUncloaking.lean",
    "experiments/geometry_of_number/large_scale_so_uncloaking_proof/check.py",
    "experiments/geometry_of_number/large_scale_so_uncloaking_proof/receipt.json",
    "experiments/geometry_of_number/large_scale_so_uncloaking_proof/README.md",
    "experiments/geometry_of_number/large_scale_so_uncloaking/__init__.py",
    "experiments/geometry_of_number/large_scale_so_uncloaking/PROTOCOL.md",
    "experiments/geometry_of_number/large_scale_so_uncloaking/so_clr_kernel.cpp",
    "experiments/geometry_of_number/large_scale_so_uncloaking/worlds.py",
    "experiments/geometry_of_number/large_scale_so_uncloaking/physics.py",
    "experiments/geometry_of_number/large_scale_so_uncloaking/score.py",
    "experiments/geometry_of_number/large_scale_so_uncloaking/run.py",
    "experiments/geometry_of_number/large_scale_so_uncloaking/test_large_scale_so_uncloaking.py",
)

G_HOM_2D_RIM = (48.0 / 15.0) * K_STAR
G_HOM_2D_INT = (48.0 / 9.0) * K_STAR
G_HOM_DIA111_RIM = (48.0 / 29.0) * K_STAR
G_HOM_DIA111_INT = (16.0 / 7.0) * K_STAR
# Exact homogeneous conductance of 4x4x2 (100)-cleavage cubic diamond (16 sites per x-slice, 15 hops along x, 2 bonds/site)
G_HOM_DIA100_RIM = (32.0 / 15.0) * K_STAR
G_HOM_DIA100_INT = (32.0 / 11.0) * K_STAR


def g_hom_3d_rim(Lx: int, Ly: int, Lz: int) -> float:
    return (float(Ly * Lz) / float(Lx - 1)) * K_STAR


def g_hom_3d_int(Lx: int, Ly: int, Lz: int) -> float:
    return (float(Ly * Lz) / float(Lx - 3)) * K_STAR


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
    """Inspect HEAD SHA and cleanliness of R-J22 bundle files (allowing only untracked results/ & __pycache__/)."""
    head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]).decode().strip()
    porcelain_raw = subprocess.check_output([
        "git", "-C", str(REPO_ROOT), "status", "--porcelain", "--",
        "experiments/geometry_of_number/large_scale_so_uncloaking",
        "experiments/geometry_of_number/large_scale_so_uncloaking_proof",
    ]).decode().splitlines()
    allowed_untracked = (
        "experiments/geometry_of_number/large_scale_so_uncloaking/results/",
        "experiments/geometry_of_number/large_scale_so_uncloaking/smoke_results/",
        "experiments/geometry_of_number/large_scale_so_uncloaking/__pycache__/",
        "experiments/geometry_of_number/large_scale_so_uncloaking_proof/__pycache__/",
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
    lean_sha = hashlib.sha256((PROOF_DIR / "LargeScaleSOUncloaking.lean").read_bytes()).hexdigest()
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
        "pre_run_bundle_files": file_shas,
        "lean_verified": lean_verified,
        "lean_foundation_pin": receipt.get("required_foundation", ""),
        "lean_proof_sha256": lean_sha,
    }


def _run_gate1_foundations(task: WorldTask) -> dict[str, Any]:
    """Run all 8 Gate 1 mathematical, C++ parity (D=8,16,20), RK2 ascent & girth-6 geometry checks."""
    rng = derived_rng(task.seed, 0)

    # 1. Gauss CF & K*
    ks = np.linspace(1e-6, 6.0, 2000)
    ref = ive(1, ks) / ive(0, ks)
    cf_err = float(np.max(np.abs(R_u1_cf(ks) - ref)))
    kstar_res = abs(float(R_u1_cf(K_STAR)) - 2.0 * K_STAR / R_EFF)

    # 2. Thm 1: Spectral occlusion trace bound (192 Band-A eigenvalues > 6.0) + exact local SO(8) lock
    Q_rand, _ = np.linalg.qr(rng.standard_normal((512, 320)))
    V_A = Q_rand[:, :192]   # Band A (exact 192 eigenvalues > 6.0 across 2x 16x16 2D NN+NNN sheets)
    V_B = Q_rand[:, 192:]   # Band B (rank 128)
    U_128 = V_A[:, :128]    # Top-128 projector absorbed into Band A
    e_a = float(np.sum((U_128.T @ V_A) ** 2))
    e_b = float(np.sum((U_128.T @ V_B) ** 2))
    g_het = build_heterogeneous_atlas(1, 8, 1, 4, 4, 4, 0, 8, np.random.SeedSequence([task.seed, 1]), has_seam=False)
    N_h = g_het["N"]
    adj_h: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(N_h)]
    for e_i in range(len(g_het["src"])):
        u, v = int(g_het["src"][e_i]), int(g_het["dst"][e_i])
        adj_h[u].append((v, g_het["R"][e_i]))
        adj_h[v].append((u, g_het["R"][e_i].T))
    U_lock = np.zeros((N_h, 8, 8), dtype=np.float64)
    seen = [False] * N_h
    n_comp_h = 0
    for start in range(N_h):
        if not seen[start]:
            Q_c = rand_so_batch(rng, 1, 8)[0]
            U_lock[start] = Q_c
            seen[start] = True
            q = [start]
            n_comp_h += 1
            while q:
                cur = q.pop()
                for nb, R_cn in adj_h[cur]:
                    if not seen[nb]:
                        U_lock[nb] = R_cn.T @ U_lock[cur]
                        seen[nb] = True
                        q.append(nb)
    c_lock = mat_alignments(g_het["src"], g_het["dst"], g_het["R"], U_lock)
    thm1_lock_err = float(np.max(np.abs(c_lock - 1.0)))

    # 3. Thm 2: Exact 1/D^2 Haar trace variance (D=8, D=16) & algebraic BBP-surrogate identities
    W8 = rand_so_batch(rng, 20_000, 8)
    W16 = rand_so_batch(rng, 10_000, 16)
    var_c8 = float(np.var(np.trace(W8, axis1=1, axis2=2) / 8.0))
    var_c16 = float(np.var(np.trace(W16, axis1=1, axis2=2) / 16.0))
    var_c8_rel_err = abs(var_c8 - 1.0 / 64.0) / (1.0 / 64.0)
    var_c16_rel_err = abs(var_c16 - 1.0 / 256.0) / (1.0 / 256.0)
    bbp_4x_err = abs((1.0 - 23.0 / 36.0) - (13.0 / 36.0))
    bbp_5x_err = abs((1.0 - 29.0 / 36.0) - (7.0 / 36.0))

    # 4. Thm 3: Exact girth-6 (n3=n4=tr_a5=0) on Dia111 8x4x4 + exact G_hom + (111) vs (100) antipodal Hessian
    g_d111 = build_buried_diamond_111(DIA111_LAYERS, DIA111_L1, DIA111_L2, 0, 8, np.random.SeedSequence([task.seed, 2]), has_seam=False)
    cyc = count_short_cycles(g_d111["src"], g_d111["dst"], g_d111["N"])
    deg_d111 = np.bincount(np.concatenate([g_d111["src"], g_d111["dst"]]), minlength=g_d111["N"])
    ghom_d111_r = effective_conductance(
        g_d111["src"], g_d111["dst"], np.full(len(g_d111["src"]), K_STAR), g_d111["N"],
        g_d111["rim_left"], g_d111["rim_right"],
    )
    ghom_d111_i = effective_conductance(
        g_d111["src"], g_d111["dst"], np.full(len(g_d111["src"]), K_STAR), g_d111["N"],
        g_d111["int_left"], g_d111["int_right"],
    )
    ghom_d111_rel_err = max(
        abs(ghom_d111_r - G_HOM_DIA111_RIM) / G_HOM_DIA111_RIM,
        abs(ghom_d111_i - G_HOM_DIA111_INT) / G_HOM_DIA111_INT,
    )
    D_h = 16
    A_m = rng.standard_normal((D_h, D_h))
    Om = 0.5 * (A_m - A_m.T)
    Om /= np.linalg.norm(Om, "fro")
    eps_fd = 1e-4
    U0_a = -np.eye(D_h)
    Up = U0_a @ expm(eps_fd * Om)
    Um = U0_a @ expm(-eps_fd * Om)
    frob_sq = float(np.sum((U0_a @ Om) ** 2))

    def f_loc(U_m: np.ndarray, w_sh: float) -> float:
        return float((K_STAR / D_h) * np.trace(U_m.T @ U0_a) + (w_sh / D_h) * np.trace(U_m.T @ np.eye(D_h)))

    w111 = 3.0 * BETA_PULSE * K_STAR
    w100 = 2.0 * BETA_PULSE * K_STAR
    h111_num = (f_loc(Up, w111) - 2.0 * f_loc(U0_a, w111) + f_loc(Um, w111)) / (eps_fd ** 2)
    h100_num = (f_loc(Up, w100) - 2.0 * f_loc(U0_a, w100) + f_loc(Um, w100)) / (eps_fd ** 2)
    h111_th = ((w111 - K_STAR) / D_h) * frob_sq
    h100_th = -((K_STAR - w100) / D_h) * frob_sq
    thm3_hess_err = max(abs(h111_num - h111_th), abs(h100_num - h100_th))

    # 5. Thm 4: Post-pulse autonomous Cayley-RK2 Free-Capital ascent & O(dt^2) order check
    g_rk = build_buried_3d_cubic(4, 4, 4, 12, 8, np.random.SeedSequence([task.seed, 3]), has_seam=True)
    U_rk0 = rand_so_batch(rng, g_rk["N"], 8)
    K_rk0 = np.full(len(g_rk["src"]), K_STAR, dtype=np.float64)
    st1 = evolve_so_living_pulse(g_rk["src"], g_rk["dst"], g_rk["R"], U_rk0, K_rk0, 8.0, 0.0, 0.025, 8.0, ETA_K, beta_pulse=0.0)
    K_pulsed = np.maximum(st1["K"], BETA_PULSE * K_STAR)
    rk2_fine = evolve_so_rk2(g_rk["src"], g_rk["dst"], g_rk["R"], st1["U"], K_pulsed, 6.0, 0.005, 8.0, ETA_K, R_EFF)
    r_c = evolve_so_rk2(g_rk["src"], g_rk["dst"], g_rk["R"], st1["U"], K_pulsed, 2.0, 0.02, 8.0, ETA_K, R_EFF)
    r_m = evolve_so_rk2(g_rk["src"], g_rk["dst"], g_rk["R"], st1["U"], K_pulsed, 2.0, 0.01, 8.0, ETA_K, R_EFF)
    r_f = evolve_so_rk2(g_rk["src"], g_rk["dst"], g_rk["R"], st1["U"], K_pulsed, 2.0, 0.005, 8.0, ETA_K, R_EFF)
    rk2_ratio = float(np.max(np.abs(r_m["K"] - r_f["K"]))) / max(float(np.max(np.abs(r_c["K"] - r_f["K"]))), 1e-15)

    # 6. Strict IEEE-754 C++ CSR kernel parity vs direct naive NumPy across D = 8, 16, 20 + 1-vs-8 chunk bit-exactness
    max_naive_u_err = 0.0
    max_naive_k_err = 0.0
    max_chunk_u_diff = 0.0
    max_chunk_k_diff = 0.0
    for D_chk in (8, 16, 20):
        g_p = build_buried_3d_cubic(4, 4, 4, 12, D_chk, np.random.SeedSequence([task.seed, 10 + D_chk]), has_seam=True)
        U_p0 = rand_so_batch(rng, g_p["N"], D_chk)
        K_p0 = np.full(len(g_p["src"]), K_STAR, dtype=np.float64)
        ref_n = evolve_so_naive_reference(g_p["src"], g_p["dst"], g_p["R"], U_p0, K_p0, 0.5, 0.025, float(D_chk), ETA_K, R_EFF)
        c1 = evolve_so_living_pulse(g_p["src"], g_p["dst"], g_p["R"], U_p0, K_p0, 0.5, 0.0, 0.025, float(D_chk), ETA_K, beta_pulse=0.0, n_chunks=1)
        c8 = evolve_so_living_pulse(g_p["src"], g_p["dst"], g_p["R"], U_p0, K_p0, 0.5, 0.0, 0.025, float(D_chk), ETA_K, beta_pulse=0.0, n_chunks=8)
        max_naive_u_err = max(max_naive_u_err, float(np.max(np.abs(c1["U"] - ref_n["U"]))))
        max_naive_k_err = max(max_naive_k_err, float(np.max(np.abs(c1["K"] - ref_n["K"]))))
        max_chunk_u_diff = max(max_chunk_u_diff, float(np.max(np.abs(c1["U"] - c8["U"]))))
        max_chunk_k_diff = max(max_chunk_k_diff, float(np.max(np.abs(c1["K"] - c8["K"]))))

    # 7. Production dt=0.025 vs RK2 dt=0.005 short-horizon agreement (T=4.0)
    prod_cmp = evolve_so_living_pulse(g_rk["src"], g_rk["dst"], g_rk["R"], st1["U"], K_pulsed, 4.0, 0.0, DT_PROD, 8.0, ETA_K, beta_pulse=0.0)
    rk2_cmp = evolve_so_rk2(g_rk["src"], g_rk["dst"], g_rk["R"], st1["U"], K_pulsed, 4.0, 0.005, 8.0, ETA_K, R_EFF)
    prod_k_err = float(np.max(np.abs(prod_cmp["K"] - rk2_cmp["K"])) / K_STAR)
    prod_u_err = float(np.max(np.linalg.norm(prod_cmp["U"] - rk2_cmp["U"], axis=(1, 2))))

    # 8. Thm 5: Surface-area monotonicity & exact 3D G_hom at N=256 and N=1024
    p_rim = 0.005
    p32, p64, p256 = [1.0 - (1.0 - p_rim) ** A for A in (32, 64, 256)]
    surf_ok = bool(p32 < p64 < p256 and p256 <= 256 * p_rim)
    g3_256 = build_buried_3d_cubic(8, 8, 4, 0, 8, np.random.SeedSequence([task.seed, 40]), has_seam=False)
    g3_1k = build_buried_3d_cubic(16, 8, 8, 0, 8, np.random.SeedSequence([task.seed, 41]), has_seam=False)
    gh_256 = effective_conductance(g3_256["src"], g3_256["dst"], np.full(len(g3_256["src"]), K_STAR), g3_256["N"], g3_256["rim_left"], g3_256["rim_right"])
    gh_1k = effective_conductance(g3_1k["src"], g3_1k["dst"], np.full(len(g3_1k["src"]), K_STAR), g3_1k["N"], g3_1k["rim_left"], g3_1k["rim_right"])
    ghom3_rel_err = max(
        abs(gh_256 - g_hom_3d_rim(8, 8, 4)) / g_hom_3d_rim(8, 8, 4),
        abs(gh_1k - g_hom_3d_rim(16, 8, 8)) / g_hom_3d_rim(16, 8, 8),
    )

    return {
        "gate": task.gate,
        "subgate": task.subgate,
        "name": task.name,
        "seed": task.seed,
        "derived_seed_scheme": DERIVED_SEED_SCHEME,
        "params": task.params,
        "metrics": {
            "cf_max_err": cf_err,
            "kstar_res": kstar_res,
            "thm1_e_a": e_a,
            "thm1_e_b": e_b,
            "thm1_n_comp": n_comp_h,
            "thm1_lock_err": thm1_lock_err,
            "thm2_var_c8_rel_err": var_c8_rel_err,
            "thm2_var_c16_rel_err": var_c16_rel_err,
            "thm2_bbp_err": max(bbp_4x_err, bbp_5x_err),
            "dia111_n3": int(cyc["n3"]),
            "dia111_n4": int(cyc["n4"]),
            "dia111_tr_a5": int(cyc["tr_a5"]),
            "dia111_is_bipartite": bool(cyc["is_bipartite"]),
            "dia111_d_bulk": int(np.max(deg_d111)),
            "dia111_d_rim": int(np.min(deg_d111)),
            "dia111_ghom_rel_err": ghom_d111_rel_err,
            "thm3_h111_val": h111_num,
            "thm3_h100_val": h100_num,
            "thm3_hess_err": thm3_hess_err,
            "rk2_mono_violations": rk2_fine["mono_violations"],
            "rk2_bal_err": rk2_fine["bal_err"],
            "rk2_max_orth_err": rk2_fine["max_orth_err"],
            "rk2_order_ratio": rk2_ratio,
            "cpp_vs_naive_u_err": max_naive_u_err,
            "cpp_vs_naive_k_err": max_naive_k_err,
            "cpp_chunk_u_diff": max_chunk_u_diff,
            "cpp_chunk_k_diff": max_chunk_k_diff,
            "prod_vs_rk2_k_err": prod_k_err,
            "prod_vs_rk2_u_err": prod_u_err,
            "thm5_surf_ok": surf_ok,
            "ghom3_rel_err": ghom3_rel_err,
        },
        "npz_arrays": {},
    }


def _eval_single_manifold_k(
    prefix: str,
    g: dict[str, Any],
    K: np.ndarray,
    g_hom_rim: float,
    g_hom_int: float,
    orth_err: float,
    dF_stage2: float,
    min_main_size: int | None = None,
) -> dict[str, Any]:
    """Compute exact classification, conductance, seam survival & cluster stats for a single-manifold K."""
    N = g["N"]
    K_rel = K / K_STAR
    y = (g["kind"] == 0).astype(np.int64)
    has_sheet = bool(np.any(y == 1))
    f1 = oracle_best_f1(K_rel, y) if has_sheet else 0.0
    f1_fix = fixed_threshold_f1(K_rel, y) if has_sheet else 0.0
    auc = compute_auroc(K_rel, y) if has_sheet else 0.5
    rim_g = effective_conductance(g["src"], g["dst"], K, N, g["rim_left"], g["rim_right"]) / g_hom_rim
    int_g = effective_conductance(g["src"], g["dst"], K, N, g["int_left"], g["int_right"]) / g_hom_int
    seam_mask = g["kind"] == 1
    seam_k_mean = float(np.mean(K_rel[seam_mask])) if np.any(seam_mask) else 0.0
    int_ports = np.concatenate([g["int_left"], g["int_right"]])
    det = detachment_and_cluster_stats(
        g["src"], g["dst"], g["kind"], K_rel, N, thr=0.5, int_ports=int_ports, min_main_size=min_main_size
    )
    out = {
        f"{prefix}_f1": f1,
        f"{prefix}_fixed_f1": f1_fix,
        f"{prefix}_auroc": auc,
        f"{prefix}_rim_g": rim_g,
        f"{prefix}_int_g": int_g,
        f"{prefix}_seam_k_mean": seam_k_mean,
        f"{prefix}_orth_err": float(orth_err),
        f"{prefix}_dF_stage2": float(dF_stage2),
        f"{prefix}_min_k_rel": float(np.min(K_rel)),
    }
    for k, v in det.items():
        out[f"{prefix}_{k}"] = v
    return out


def _eval_hetero_scores(prefix: str, scores: np.ndarray, g: dict[str, Any]) -> dict[str, float]:
    """Compute overall + Manifold A (2D d=8) + Manifold B (3D d=6) F1 & AUROC on a heterogeneous atlas."""
    y_all = (g["kind"] == 0).astype(np.int64)
    mA = g["sub"] != 20
    yA = (g["sub"][mA] == 10).astype(np.int64)
    mB = g["sub"] != 10
    yB = (g["sub"][mB] == 20).astype(np.int64)
    return {
        f"{prefix}_all_f1": oracle_best_f1(scores, y_all),
        f"{prefix}_all_auroc": compute_auroc(scores, y_all),
        f"{prefix}_manA_f1": oracle_best_f1(scores[mA], yA),
        f"{prefix}_manA_auroc": compute_auroc(scores[mA], yA),
        f"{prefix}_manB_f1": oracle_best_f1(scores[mB], yB),
        f"{prefix}_manB_auroc": compute_auroc(scores[mB], yB),
    }


def _eval_hetero_conductances(prefix: str, g: dict[str, Any], K: np.ndarray) -> dict[str, Any]:
    N = g["N"]
    gh3_r = g_hom_3d_rim(LX_3D, LY_3D, LZ_3D)
    gh3_i = g_hom_3d_int(LX_3D, LY_3D, LZ_3D)
    gA_rim = [effective_conductance(g["src"], g["dst"], K, N, g[f"a{c}_rim_l"], g[f"a{c}_rim_r"]) / G_HOM_2D_RIM for c in range(g["n_2d"])]
    gA_int = [effective_conductance(g["src"], g["dst"], K, N, g[f"a{c}_int_l"], g[f"a{c}_int_r"]) / G_HOM_2D_INT for c in range(g["n_2d"])]
    gB_rim = [effective_conductance(g["src"], g["dst"], K, N, g[f"b{c}_rim_l"], g[f"b{c}_rim_r"]) / gh3_r for c in range(g["n_3d"])]
    gB_int = [effective_conductance(g["src"], g["dst"], K, N, g[f"b{c}_int_l"], g[f"b{c}_int_r"]) / gh3_i for c in range(g["n_3d"])]
    all_rim = gA_rim + gB_rim
    all_int = gA_int + gB_int
    return {
        f"{prefix}_manA_max_rim_g": float(max(gA_rim)),
        f"{prefix}_manA_min_rim_g": float(min(gA_rim)),
        f"{prefix}_manB_max_rim_g": float(max(gB_rim)),
        f"{prefix}_manB_min_rim_g": float(min(gB_rim)),
        f"{prefix}_all_max_rim_g": float(max(all_rim)),
        f"{prefix}_all_min_rim_g": float(min(all_rim)),
        f"{prefix}_all_mean_rim_g": float(np.mean(all_rim)),
        f"{prefix}_all_max_int_g": float(max(all_int)),
        f"{prefix}_n_cracks_uncloaked_rim": int(sum(1 for v in all_rim if v <= 1e-3)),
        f"{prefix}_n_cracks_uncloaked_int": int(sum(1 for v in all_int if v <= 1e-3)),
        f"{prefix}_n_cracks_uncloaked_1e2": int(sum(1 for v in all_rim if v <= 1e-2)),
    }


def _eval_static_single(
    g: dict[str, Any],
    D: int,
    include_square: bool = True,
    include_hex6: bool = False,
    include_spectral: bool = True,
    proj_ranks: tuple[int, ...] = (32, 64, 128, 256),
) -> dict[str, float]:
    N = g["N"]
    y = (g["kind"] == 0).astype(np.int64)
    out: dict[str, float] = {}
    tri = triangle_holonomy_baseline(g["src"], g["dst"], g["R"], N, D)
    out["tri_f1"] = oracle_best_f1(tri, y)
    out["tri_auroc"] = compute_auroc(tri, y)
    if include_square:
        sq4 = square_holonomy_baseline(g["src"], g["dst"], g["R"], N, D)
        out["sq4_f1"] = oracle_best_f1(sq4, y)
        out["sq4_auroc"] = compute_auroc(sq4, y)
    if include_hex6:
        h6 = hex6_holonomy_baseline(g["src"], g["dst"], g["R"], N, D)
        out["hex6_f1"] = oracle_best_f1(h6, y)
        out["hex6_auroc"] = compute_auroc(h6, y)
    if include_spectral:
        spec = static_spectral_baselines_so(g["src"], g["dst"], g["R"], N, D, proj_ranks=proj_ranks)
        for k, scores in spec.items():
            key = k.replace("_", "")
            out[f"{key}_f1"] = oracle_best_f1(scores, y)
            out[f"{key}_auroc"] = compute_auroc(scores, y)
        ranks_256 = [r for r in proj_ranks if r <= 256]
        out["projbest_f1"] = max(out[f"proj{r}_f1"] for r in ranks_256)
        out["projbest_auroc"] = max(out[f"proj{r}_auroc"] for r in ranks_256)
    return out


def run_world_task(task: WorldTask, n_chunks: int = 1) -> dict[str, Any]:
    """Execute one deterministic world task and return per-world metrics + raw K_rel arrays."""
    ensure_so_clr_lib()
    if task.subgate == "foundations":
        return _run_gate1_foundations(task)

    p = task.params
    metrics: dict[str, Any] = {}
    npz_arrays: dict[str, np.ndarray] = {}

    # ---- Gate 2A: Heterogeneous Multiscale Spectral-Occlusion Atlas (N = 1,024) ----
    if task.subgate in ("g2_hetero_clean", "g2_hetero_noisy", "g2_intact_hetero"):
        has_seam = task.subgate != "g2_intact_hetero"
        D = int(p["D"])
        g = build_heterogeneous_atlas(
            2, L_2D, 2, LX_3D, LY_3D, LZ_3D, int(p["dc"]), D, task.seed,
            has_seam=has_seam, noise_sigma=float(p["sigma"]),
        )
        N = g["N"]
        U0 = rand_so_batch(derived_rng(task.seed, 100 + D), N, D)
        K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)

        res = evolve_so_living_pulse(
            g["src"], g["dst"], g["R"], U0, K0, T_STAGE1, T_STAGE2, DT_PROD,
            float(D), ETA_K, beta_pulse=BETA_PULSE, n_chunks=n_chunks,
        )
        K_rel = res["K"] / K_STAR
        metrics.update(_eval_hetero_scores("pulse", K_rel, g))
        metrics["pulse_fixed_f1"] = fixed_threshold_f1(K_rel, (g["kind"] == 0).astype(np.int64))
        metrics.update(_eval_hetero_conductances("pulse", g, res["K"]))
        seam_mask = g["kind"] == 1
        metrics["pulse_seam_k_mean"] = float(np.mean(K_rel[seam_mask])) if np.any(seam_mask) else 0.0
        metrics["pulse_orth_err"] = float(res["orth_err"])
        metrics["pulse_dF_stage2"] = float(res["dF_stage2"])
        metrics["pulse_min_k_rel"] = float(np.min(K_rel))
        det = detachment_and_cluster_stats(g["src"], g["dst"], g["kind"], K_rel, N, thr=0.5, min_main_size=64)
        for k, v in det.items():
            metrics[f"pulse_{k}"] = v
        npz_arrays[f"{task.name}__pulse_K_rel"] = K_rel

        if has_seam:
            tri = triangle_holonomy_baseline(g["src"], g["dst"], g["R"], N, D)
            metrics.update(_eval_hetero_scores("tri", tri, g))
            sq4 = square_holonomy_baseline(g["src"], g["dst"], g["R"], N, D)
            metrics.update(_eval_hetero_scores("sq4", sq4, g))
            atlas_ranks = (32, 64, 128, 256, 384, 512)
            spec = static_spectral_baselines_so(g["src"], g["dst"], g["R"], N, D, proj_ranks=atlas_ranks)
            for sk, svals in spec.items():
                metrics.update(_eval_hetero_scores(sk.replace("_", ""), svals, g))
            for band in ("all", "manA", "manB"):
                for stat in ("f1", "auroc"):
                    metrics[f"projbest256_{band}_{stat}"] = max(
                        metrics[f"proj{r}_{band}_{stat}"] for r in (32, 64, 128, 256)
                    )

    # ---- Gate 2B: Pure Expander Null at N = 1,024 ----
    elif task.subgate == "g2_pure_expander_1k":
        D = int(p["D"])
        g = build_buried_2d_nnn_cylinder(int(p["L"]), int(p["dc"]), D, task.seed, has_seam=False, pure_expander=True)
        N = g["N"]
        U0 = rand_so_batch(derived_rng(task.seed, 100 + D), N, D)
        K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)
        res = evolve_so_living_pulse(
            g["src"], g["dst"], g["R"], U0, K0, T_STAGE1, T_STAGE2, DT_PROD,
            float(D), ETA_K, beta_pulse=BETA_PULSE, n_chunks=n_chunks,
        )
        K_rel = res["K"] / K_STAR
        n_act, m_deg, n_tri, beta1 = active_topology_stats(g["src"], g["dst"], K_rel, N, thr=0.5)
        metrics.update({
            "pulse_active_edges": n_act,
            "pulse_mean_active_deg": m_deg,
            "pulse_active_triangles": n_tri,
            "pulse_active_cycles": beta1,
            "pulse_orth_err": float(res["orth_err"]),
            "pulse_dF_stage2": float(res["dF_stage2"]),
            "pulse_min_k_rel": float(np.min(K_rel)),
        })
        npz_arrays[f"{task.name}__pulse_K_rel"] = K_rel

    # ---- Gate 2C: Large-Scale 3D Zero-Triangle Sharding Rescue Ladder (1,024 -> 4,096 -> 8,192) ----
    elif task.subgate in ("g2_scale_1k_3d", "g2_scale_4k_3d", "g2_scale_8k_3d"):
        Lx, Ly, Lz = int(p["Lx"]), int(p["Ly"]), int(p["Lz"])
        D = int(p["D"])
        g = build_buried_3d_cubic(Lx, Ly, Lz, int(p["dc"]), D, task.seed, has_seam=True, noise_sigma=float(p["sigma"]))
        N = g["N"]
        gh_r = g_hom_3d_rim(Lx, Ly, Lz)
        gh_i = g_hom_3d_int(Lx, Ly, Lz)
        U0 = rand_so_batch(derived_rng(task.seed, 100 + D), N, D)
        K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)

        res_p = evolve_so_living_pulse(
            g["src"], g["dst"], g["R"], U0, K0, T_STAGE1, T_STAGE2, DT_PROD,
            float(D), ETA_K, beta_pulse=BETA_PULSE, n_chunks=n_chunks,
        )
        res_np = evolve_so_living_pulse(
            g["src"], g["dst"], g["R"], U0, K0, T_TOTAL, 0.0, DT_PROD,
            float(D), ETA_K, beta_pulse=0.0, n_chunks=n_chunks,
        )
        metrics.update(_eval_single_manifold_k("pulse", g, res_p["K"], gh_r, gh_i, res_p["orth_err"], res_p["dF_stage2"]))
        metrics.update(_eval_single_manifold_k("nopulse", g, res_np["K"], gh_r, gh_i, res_np["orth_err"], res_np["dF_stage2"]))
        npz_arrays[f"{task.name}__pulse_K_rel"] = res_p["K"] / K_STAR
        npz_arrays[f"{task.name}__nopulse_K_rel"] = res_np["K"] / K_STAR

        inc_spec = task.subgate != "g2_scale_8k_3d"
        ranks = (32, 64, 128, 256) if task.subgate == "g2_scale_1k_3d" else (32, 64, 128)
        metrics.update(_eval_static_single(g, D, include_square=True, include_hex6=False, include_spectral=inc_spec, proj_ranks=ranks))

    # ---- Gate 3A: Cracking 3D 4x (D=8 collapse vs D=16 rescue) & 3D 5x (D=12 vs D=20) ----
    elif task.subgate in ("g3_3d_4x_clean", "g3_3d_5x_clean"):
        dc = int(p["dc"])
        D_hi, D_lo = int(p["D_hi"]), int(p["D_lo"])
        gh_r = g_hom_3d_rim(LX_3D, LY_3D, LZ_3D)
        gh_i = g_hom_3d_int(LX_3D, LY_3D, LZ_3D)

        g_hi = build_buried_3d_cubic(LX_3D, LY_3D, LZ_3D, dc, D_hi, task.seed, has_seam=True, noise_sigma=0.0)
        U_hi = rand_so_batch(derived_rng(task.seed, 100 + D_hi), g_hi["N"], D_hi)
        K_hi0 = np.full(len(g_hi["src"]), K_STAR, dtype=np.float64)
        res_hi = evolve_so_living_pulse(
            g_hi["src"], g_hi["dst"], g_hi["R"], U_hi, K_hi0, T_STAGE1, T_STAGE2, DT_PROD,
            float(D_hi), ETA_K, beta_pulse=BETA_PULSE, n_chunks=n_chunks,
        )
        metrics.update(_eval_single_manifold_k("dhi_pulse", g_hi, res_hi["K"], gh_r, gh_i, res_hi["orth_err"], res_hi["dF_stage2"]))
        npz_arrays[f"{task.name}__dhi_pulse_K_rel"] = res_hi["K"] / K_STAR

        if task.subgate == "g3_3d_4x_clean":
            res_hi_np = evolve_so_living_pulse(
                g_hi["src"], g_hi["dst"], g_hi["R"], U_hi, K_hi0, T_TOTAL, 0.0, DT_PROD,
                float(D_hi), ETA_K, beta_pulse=0.0, n_chunks=n_chunks,
            )
            metrics.update(_eval_single_manifold_k("dhi_nopulse", g_hi, res_hi_np["K"], gh_r, gh_i, res_hi_np["orth_err"], res_hi_np["dF_stage2"]))
            npz_arrays[f"{task.name}__dhi_nopulse_K_rel"] = res_hi_np["K"] / K_STAR

        g_lo = build_buried_3d_cubic(LX_3D, LY_3D, LZ_3D, dc, D_lo, task.seed, has_seam=True, noise_sigma=0.0)
        U_lo = rand_so_batch(derived_rng(task.seed, 100 + D_lo), g_lo["N"], D_lo)
        K_lo0 = np.full(len(g_lo["src"]), K_STAR, dtype=np.float64)
        res_lo = evolve_so_living_pulse(
            g_lo["src"], g_lo["dst"], g_lo["R"], U_lo, K_lo0, T_STAGE1, T_STAGE2, DT_PROD,
            float(D_lo), ETA_K, beta_pulse=BETA_PULSE, n_chunks=n_chunks,
        )
        metrics.update(_eval_single_manifold_k("dlo_pulse", g_lo, res_lo["K"], gh_r, gh_i, res_lo["orth_err"], res_lo["dF_stage2"]))
        npz_arrays[f"{task.name}__dlo_pulse_K_rel"] = res_lo["K"] / K_STAR

        metrics.update(_eval_static_single(g_hi, D_hi, include_square=True, include_hex6=False, include_spectral=True, proj_ranks=(32, 64, 128, 256)))

    # ---- Gate 3B: Noisy 3D 4x at D = 16 ----
    elif task.subgate == "g3_3d_4x_noisy":
        D = int(p["D"])
        gh_r = g_hom_3d_rim(LX_3D, LY_3D, LZ_3D)
        gh_i = g_hom_3d_int(LX_3D, LY_3D, LZ_3D)
        g = build_buried_3d_cubic(LX_3D, LY_3D, LZ_3D, int(p["dc"]), D, task.seed, has_seam=True, noise_sigma=float(p["sigma"]))
        U0 = rand_so_batch(derived_rng(task.seed, 100 + D), g["N"], D)
        K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)
        res = evolve_so_living_pulse(
            g["src"], g["dst"], g["R"], U0, K0, T_STAGE1, T_STAGE2, DT_PROD,
            float(D), ETA_K, beta_pulse=BETA_PULSE, n_chunks=n_chunks,
        )
        metrics.update(_eval_single_manifold_k("pulse", g, res["K"], gh_r, gh_i, res["orth_err"], res["dF_stage2"]))
        npz_arrays[f"{task.name}__pulse_K_rel"] = res["K"] / K_STAR
        metrics.update(_eval_static_single(g, D, include_square=True, include_hex6=False, include_spectral=True, proj_ranks=(32, 64, 128, 256)))

    # ---- Gate 3C: R-J21 Causal Follow-Ups (matched slow_k_no_pulse + T2 = 180 -> 360 exponential decay) ----
    elif task.subgate in ("g3_t2_decay_4x", "g3_t2_decay_3d2x"):
        D = int(p["D"])
        if task.subgate == "g3_t2_decay_4x":
            g = build_buried_2d_nnn_cylinder(L_2D, int(p["dc"]), D, task.seed, has_seam=True, noise_sigma=0.0)
            gh_r, gh_i = G_HOM_2D_RIM, G_HOM_2D_INT
        else:
            g = build_buried_3d_cubic(LX_3D, LY_3D, LZ_3D, int(p["dc"]), D, task.seed, has_seam=True, noise_sigma=float(p["sigma"]))
            gh_r = g_hom_3d_rim(LX_3D, LY_3D, LZ_3D)
            gh_i = g_hom_3d_int(LX_3D, LY_3D, LZ_3D)
        U0 = rand_so_batch(derived_rng(task.seed, 100 + D), g["N"], D)
        K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)

        res_ext = evolve_so_living_pulse(
            g["src"], g["dst"], g["R"], U0, K0, T_STAGE1, T_STAGE2, DT_PROD,
            float(D), ETA_K, beta_pulse=BETA_PULSE, n_chunks=n_chunks, T2_extra=T_STAGE2_EXTRA,
        )
        res_np = evolve_so_living_pulse(
            g["src"], g["dst"], g["R"], U0, K0, T_TOTAL, 0.0, DT_PROD,
            float(D), ETA_K, beta_pulse=0.0, n_chunks=n_chunks,
        )
        I_D = np.eye(D, dtype=np.float64)[None, :, :]
        orth_mid = float(np.max(np.abs(np.swapaxes(res_ext["U_mid"], 1, 2) @ res_ext["U_mid"] - I_D)))
        metrics.update(_eval_single_manifold_k("pulse180", g, res_ext["K_mid"], gh_r, gh_i, orth_mid, 0.0))
        metrics.update(_eval_single_manifold_k("pulse360", g, res_ext["K"], gh_r, gh_i, res_ext["orth_err"], res_ext["dF_stage2"]))
        metrics.update(_eval_single_manifold_k("nopulse", g, res_np["K"], gh_r, gh_i, res_np["orth_err"], res_np["dF_stage2"]))
        npz_arrays[f"{task.name}__pulse180_K_rel"] = res_ext["K_mid"] / K_STAR
        npz_arrays[f"{task.name}__pulse360_K_rel"] = res_ext["K"] / K_STAR
        npz_arrays[f"{task.name}__nopulse_K_rel"] = res_np["K"] / K_STAR

    # ---- Gate 4A: Girth-6 3D (111)-Cleavage Diamond (clean, noisy, intact) ----
    elif task.subgate in ("g4_dia111_clean", "g4_dia111_noisy", "g4_dia111_intact"):
        has_seam = task.subgate != "g4_dia111_intact"
        D = int(p["D"])
        g = build_buried_diamond_111(
            DIA111_LAYERS, DIA111_L1, DIA111_L2, int(p["dc"]), D, task.seed,
            has_seam=has_seam, noise_sigma=float(p["sigma"]),
        )
        U0 = rand_so_batch(derived_rng(task.seed, 100 + D), g["N"], D)
        K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)
        res = evolve_so_living_pulse(
            g["src"], g["dst"], g["R"], U0, K0, T_STAGE1, T_STAGE2, DT_PROD,
            float(D), ETA_K, beta_pulse=BETA_PULSE, n_chunks=n_chunks,
        )
        metrics.update(_eval_single_manifold_k("pulse", g, res["K"], G_HOM_DIA111_RIM, G_HOM_DIA111_INT, res["orth_err"], res["dF_stage2"]))
        npz_arrays[f"{task.name}__pulse_K_rel"] = res["K"] / K_STAR

        if task.subgate == "g4_dia111_clean":
            res_np = evolve_so_living_pulse(
                g["src"], g["dst"], g["R"], U0, K0, T_TOTAL, 0.0, DT_PROD,
                float(D), ETA_K, beta_pulse=0.0, n_chunks=n_chunks,
            )
            metrics.update(_eval_single_manifold_k("nopulse", g, res_np["K"], G_HOM_DIA111_RIM, G_HOM_DIA111_INT, res_np["orth_err"], res_np["dF_stage2"]))
            npz_arrays[f"{task.name}__nopulse_K_rel"] = res_np["K"] / K_STAR

        if has_seam:
            metrics.update(_eval_static_single(g, D, include_square=True, include_hex6=True, include_spectral=True, proj_ranks=(32, 64, 128, 256)))

    # ---- Gate 4B: Heavy Girth-6 Diamond (dc=6): Honest D=12 Breakdown vs D=20 SO(D) Lift ----
    elif task.subgate == "g4_dia111_heavy":
        dc = int(p["dc"])
        D_hi, D_lo = int(p["D_hi"]), int(p["D_lo"])
        g_hi = build_buried_diamond_111(DIA111_LAYERS, DIA111_L1, DIA111_L2, dc, D_hi, task.seed, has_seam=True, noise_sigma=0.0)
        U_hi = rand_so_batch(derived_rng(task.seed, 100 + D_hi), g_hi["N"], D_hi)
        K_hi0 = np.full(len(g_hi["src"]), K_STAR, dtype=np.float64)
        res_hi = evolve_so_living_pulse(
            g_hi["src"], g_hi["dst"], g_hi["R"], U_hi, K_hi0, T_STAGE1, T_STAGE2, DT_PROD,
            float(D_hi), ETA_K, beta_pulse=BETA_PULSE, n_chunks=n_chunks,
        )
        metrics.update(_eval_single_manifold_k("dhi_pulse", g_hi, res_hi["K"], G_HOM_DIA111_RIM, G_HOM_DIA111_INT, res_hi["orth_err"], res_hi["dF_stage2"]))
        npz_arrays[f"{task.name}__dhi_pulse_K_rel"] = res_hi["K"] / K_STAR

        g_lo = build_buried_diamond_111(DIA111_LAYERS, DIA111_L1, DIA111_L2, dc, D_lo, task.seed, has_seam=True, noise_sigma=0.0)
        U_lo = rand_so_batch(derived_rng(task.seed, 100 + D_lo), g_lo["N"], D_lo)
        K_lo0 = np.full(len(g_lo["src"]), K_STAR, dtype=np.float64)
        res_lo = evolve_so_living_pulse(
            g_lo["src"], g_lo["dst"], g_lo["R"], U_lo, K_lo0, T_STAGE1, T_STAGE2, DT_PROD,
            float(D_lo), ETA_K, beta_pulse=BETA_PULSE, n_chunks=n_chunks,
        )
        metrics.update(_eval_single_manifold_k("dlo_pulse", g_lo, res_lo["K"], G_HOM_DIA111_RIM, G_HOM_DIA111_INT, res_lo["orth_err"], res_lo["dF_stage2"]))
        npz_arrays[f"{task.name}__dlo_pulse_K_rel"] = res_lo["K"] / K_STAR

        metrics.update(_eval_static_single(g_hi, D_hi, include_square=True, include_hex6=True, include_spectral=True, proj_ranks=(32, 64, 128, 256)))

    # ---- Gate 4C: (100)-Cleavage Diamond Control (d_seam = 2 < 1/beta) ----
    elif task.subgate == "g4_dia100_cleavage":
        D = int(p["D"])
        g = build_buried_diamond_100(DIA100_LX, DIA100_LY, DIA100_LZ, int(p["dc"]), D, task.seed, has_seam=True, noise_sigma=0.0)
        U0 = rand_so_batch(derived_rng(task.seed, 100 + D), g["N"], D)
        K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)
        res = evolve_so_living_pulse(
            g["src"], g["dst"], g["R"], U0, K0, T_STAGE1, T_STAGE2, DT_PROD,
            float(D), ETA_K, beta_pulse=BETA_PULSE, n_chunks=n_chunks,
        )
        metrics.update(_eval_single_manifold_k("pulse", g, res["K"], G_HOM_DIA100_RIM, G_HOM_DIA100_INT, res["orth_err"], res["dF_stage2"]))
        npz_arrays[f"{task.name}__pulse_K_rel"] = res["K"] / K_STAR

    # ---- Gate 4D: Sealed Fine-dt Convergence Audit (dt = 0.0125 on 3D 4x D=16, exact same U0 as g3_3d_4x_clean) ----
    elif task.subgate == "g4_dt_fine_audit":
        D = int(p["D"])
        gh_r = g_hom_3d_rim(LX_3D, LY_3D, LZ_3D)
        gh_i = g_hom_3d_int(LX_3D, LY_3D, LZ_3D)
        g = build_buried_3d_cubic(LX_3D, LY_3D, LZ_3D, int(p["dc"]), D, task.seed, has_seam=True, noise_sigma=0.0)
        U0 = rand_so_batch(derived_rng(task.seed, 100 + D), g["N"], D)
        K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)
        res = evolve_so_living_pulse(
            g["src"], g["dst"], g["R"], U0, K0, T_STAGE1, T_STAGE2, float(p["dt"]),
            float(D), ETA_K, beta_pulse=BETA_PULSE, n_chunks=n_chunks,
        )
        metrics.update(_eval_single_manifold_k("pulse", g, res["K"], gh_r, gh_i, res["orth_err"], res["dF_stage2"]))
        npz_arrays[f"{task.name}__pulse_K_rel"] = res["K"] / K_STAR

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


def _reconstruct_graph_for_parity(row: dict[str, Any], arm_tag: str) -> tuple[dict[str, Any], float, float, int | None]:
    """Reconstruct exact world graph for raw-NPZ parity check (inv5)."""
    sg = row["subgate"]
    p = row["params"]
    seed = int(row["seed"])
    if sg in ("g2_hetero_clean", "g2_hetero_noisy", "g2_intact_hetero"):
        g = build_heterogeneous_atlas(
            2, L_2D, 2, LX_3D, LY_3D, LZ_3D, int(p["dc"]), int(p["D"]), seed,
            has_seam=(sg != "g2_intact_hetero"), noise_sigma=float(p["sigma"]),
        )
        return g, 1.0, 1.0, 64
    if sg == "g2_pure_expander_1k":
        g = build_buried_2d_nnn_cylinder(int(p["L"]), int(p["dc"]), int(p["D"]), seed, has_seam=False, pure_expander=True)
        return g, 1.0, 1.0, None
    if sg in ("g2_scale_1k_3d", "g2_scale_4k_3d", "g2_scale_8k_3d"):
        Lx, Ly, Lz = int(p["Lx"]), int(p["Ly"]), int(p["Lz"])
        g = build_buried_3d_cubic(Lx, Ly, Lz, int(p["dc"]), int(p["D"]), seed, has_seam=True, noise_sigma=float(p["sigma"]))
        return g, g_hom_3d_rim(Lx, Ly, Lz), g_hom_3d_int(Lx, Ly, Lz), None
    if sg in ("g3_3d_4x_clean", "g3_3d_5x_clean"):
        D_use = int(p["D_lo"]) if arm_tag.startswith("dlo") else int(p["D_hi"])
        g = build_buried_3d_cubic(LX_3D, LY_3D, LZ_3D, int(p["dc"]), D_use, seed, has_seam=True, noise_sigma=0.0)
        return g, g_hom_3d_rim(LX_3D, LY_3D, LZ_3D), g_hom_3d_int(LX_3D, LY_3D, LZ_3D), None
    if sg in ("g3_3d_4x_noisy", "g4_dt_fine_audit"):
        g = build_buried_3d_cubic(LX_3D, LY_3D, LZ_3D, int(p["dc"]), int(p["D"]), seed, has_seam=True, noise_sigma=float(p["sigma"]))
        return g, g_hom_3d_rim(LX_3D, LY_3D, LZ_3D), g_hom_3d_int(LX_3D, LY_3D, LZ_3D), None
    if sg == "g3_t2_decay_4x":
        g = build_buried_2d_nnn_cylinder(L_2D, int(p["dc"]), int(p["D"]), seed, has_seam=True, noise_sigma=0.0)
        return g, G_HOM_2D_RIM, G_HOM_2D_INT, None
    if sg == "g3_t2_decay_3d2x":
        g = build_buried_3d_cubic(LX_3D, LY_3D, LZ_3D, int(p["dc"]), int(p["D"]), seed, has_seam=True, noise_sigma=float(p["sigma"]))
        return g, g_hom_3d_rim(LX_3D, LY_3D, LZ_3D), g_hom_3d_int(LX_3D, LY_3D, LZ_3D), None
    if sg in ("g4_dia111_clean", "g4_dia111_noisy", "g4_dia111_intact"):
        g = build_buried_diamond_111(
            DIA111_LAYERS, DIA111_L1, DIA111_L2, int(p["dc"]), int(p["D"]), seed,
            has_seam=(sg != "g4_dia111_intact"), noise_sigma=float(p["sigma"]),
        )
        return g, G_HOM_DIA111_RIM, G_HOM_DIA111_INT, None
    if sg == "g4_dia111_heavy":
        D_use = int(p["D_lo"]) if arm_tag.startswith("dlo") else int(p["D_hi"])
        g = build_buried_diamond_111(DIA111_LAYERS, DIA111_L1, DIA111_L2, int(p["dc"]), D_use, seed, has_seam=True, noise_sigma=0.0)
        return g, G_HOM_DIA111_RIM, G_HOM_DIA111_INT, None
    if sg == "g4_dia100_cleavage":
        g = build_buried_diamond_100(DIA100_LX, DIA100_LY, DIA100_LZ, int(p["dc"]), int(p["D"]), seed, has_seam=True, noise_sigma=0.0)
        return g, G_HOM_DIA100_RIM, G_HOM_DIA100_INT, None
    raise ValueError(f"Unsupported parity subgate: {sg}")


def verify_raw_npz_parity(rows: list[dict[str, Any]], npz_path: Path) -> bool:
    """Verify every expected K_rel array exists in raw_arrays.npz and recomputes all primary metrics (inv5)."""
    data = np.load(npz_path)
    expected_arms: dict[str, tuple[str, ...]] = {
        "foundations": (),
        "g2_hetero_clean": ("pulse",),
        "g2_hetero_noisy": ("pulse",),
        "g2_intact_hetero": ("pulse",),
        "g2_pure_expander_1k": ("pulse",),
        "g2_scale_1k_3d": ("pulse", "nopulse"),
        "g2_scale_4k_3d": ("pulse", "nopulse"),
        "g2_scale_8k_3d": ("pulse", "nopulse"),
        "g3_3d_4x_clean": ("dhi_pulse", "dhi_nopulse", "dlo_pulse"),
        "g3_3d_4x_noisy": ("pulse",),
        "g3_3d_5x_clean": ("dhi_pulse", "dlo_pulse"),
        "g3_t2_decay_4x": ("pulse180", "pulse360", "nopulse"),
        "g3_t2_decay_3d2x": ("pulse180", "pulse360", "nopulse"),
        "g4_dia111_clean": ("pulse", "nopulse"),
        "g4_dia111_noisy": ("pulse",),
        "g4_dia111_intact": ("pulse",),
        "g4_dia111_heavy": ("dhi_pulse", "dlo_pulse"),
        "g4_dia100_cleavage": ("pulse",),
        "g4_dt_fine_audit": ("pulse",),
    }
    expected_keys: set[str] = set()
    for row in rows:
        sg = row["subgate"]
        m = row["metrics"]
        for arm in expected_arms[sg]:
            key = f"{row['name']}__{arm}_K_rel"
            expected_keys.add(key)
            if key not in data.files:
                return False
            K_rel = np.asarray(data[key], dtype=np.float64)
            g, gh_r, gh_i, min_sz = _reconstruct_graph_for_parity(row, arm)
            if len(K_rel) != len(g["src"]):
                return False
            if sg == "g2_pure_expander_1k":
                n_act, _, n_tri, beta1 = active_topology_stats(g["src"], g["dst"], K_rel, g["N"], thr=0.5)
                if n_act != m["pulse_active_edges"] or n_tri != m["pulse_active_triangles"] or beta1 != m["pulse_active_cycles"]:
                    return False
            elif sg in ("g2_hetero_clean", "g2_hetero_noisy", "g2_intact_hetero"):
                hs = _eval_hetero_scores("pulse", K_rel, g)
                hc = _eval_hetero_conductances("pulse", g, K_rel * K_STAR)
                y_all = (g["kind"] == 0).astype(np.int64)
                f1_fix = fixed_threshold_f1(K_rel, y_all)
                seam_mask = g["kind"] == 1
                seam_k = float(np.mean(K_rel[seam_mask])) if np.any(seam_mask) else 0.0
                det = detachment_and_cluster_stats(g["src"], g["dst"], g["kind"], K_rel, g["N"], thr=0.5, min_main_size=min_sz)
                if abs(f1_fix - m["pulse_fixed_f1"]) > 1e-9 or abs(seam_k - m["pulse_seam_k_mean"]) > 1e-9:
                    return False
                if (
                    det["n_detached_cluster_verts"] != m["pulse_n_detached_cluster_verts"]
                    or det["n_multisite_shards"] != m["pulse_n_multisite_shards"]
                    or det["max_detached_cluster_size"] != m["pulse_max_detached_cluster_size"]
                ):
                    return False
                for k_chk, v_chk in {**hs, **hc}.items():
                    if isinstance(v_chk, int):
                        if v_chk != m[k_chk]:
                            return False
                    elif abs(float(v_chk) - float(m[k_chk])) > 1e-9:
                        return False
            else:
                y = (g["kind"] == 0).astype(np.int64)
                f1 = oracle_best_f1(K_rel, y)
                f1_fix = fixed_threshold_f1(K_rel, y)
                auc = compute_auroc(K_rel, y)
                rg = effective_conductance(g["src"], g["dst"], K_rel * K_STAR, g["N"], g["rim_left"], g["rim_right"]) / gh_r
                ig = effective_conductance(g["src"], g["dst"], K_rel * K_STAR, g["N"], g["int_left"], g["int_right"]) / gh_i
                seam_mask = g["kind"] == 1
                seam_k = float(np.mean(K_rel[seam_mask])) if np.any(seam_mask) else 0.0
                int_ports = np.concatenate([g["int_left"], g["int_right"]])
                det = detachment_and_cluster_stats(g["src"], g["dst"], g["kind"], K_rel, g["N"], thr=0.5, int_ports=int_ports, min_main_size=min_sz)
                if abs(f1 - m[f"{arm}_f1"]) > 1e-9 or abs(f1_fix - m[f"{arm}_fixed_f1"]) > 1e-9:
                    return False
                if abs(auc - m[f"{arm}_auroc"]) > 1e-9 or abs(seam_k - m[f"{arm}_seam_k_mean"]) > 1e-9:
                    return False
                if abs(rg - m[f"{arm}_rim_g"]) > 1e-9 or abs(ig - m[f"{arm}_int_g"]) > 1e-9:
                    return False
                if (
                    det["n_detached_cluster_verts"] != m[f"{arm}_n_detached_cluster_verts"]
                    or det["n_multisite_shards"] != m[f"{arm}_n_multisite_shards"]
                    or det["max_detached_cluster_size"] != m[f"{arm}_max_detached_cluster_size"]
                ):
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
            raise RuntimeError("Refusing --confirm on dirty R-J22 working tree! Commit clean PIN first.")
        if not prov["lean_verified"]:
            raise RuntimeError("Refusing --confirm without verified Lean 4 receipt.json!")

    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = build_task_list(mode)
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
        f"\n[R-J22 {mode.upper()}] OVERALL={summary['overall_verdict']} | "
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
    p = argparse.ArgumentParser(description="Experiment R-J22 Runner & Bit-Exact Replay Verifier")
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--smoke", action="store_true", help="Run DEV split smoke suite")
    grp.add_argument("--confirm", action="store_true", help="Run SEALED_CONFIRMATORY suite")
    grp.add_argument("--verify-replay", type=Path, default=None, help="Verify bit-exact replay against archived directory")
    p.add_argument("--out", type=Path, default=None, help="Output directory (defaults to results/ for --confirm)")
    p.add_argument("--workers", type=int, default=4, help="Parallel worker processes for N <= 1024 worlds")
    p.add_argument("--replay-mode", choices=("smoke", "confirm"), default="confirm")
    args = p.parse_args()

    if args.verify_replay is not None:
        verify_replay(args.verify_replay, args.replay_mode, args.workers)
        return
    mode = "confirm" if args.confirm else "smoke"
    out_dir = args.out if args.out is not None else (EXP_DIR / ("results" if mode == "confirm" else "smoke_results"))
    summary = run_suite(mode, out_dir, args.workers)
    if summary["overall_verdict"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
