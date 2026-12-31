"""Reproducible CLI runner & bit-exact replay verifier for Experiment R-J21."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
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
    K_STAR,
    R_u1_cf,
    active_topology_stats,
    compute_auroc,
    detachment_and_cluster_stats,
    effective_conductance,
    evolve_so_living_pulse,
    evolve_so_naive_reference,
    evolve_so_rk2,
    fixed_threshold_f1,
    oracle_best_f1,
    static_spectral_baselines_so,
    triangle_holonomy_baseline,
)
from .score import evaluate_all
from .worlds import (
    BETA_PULSE,
    D_SO,
    DT_PROD,
    ETA_K,
    ETA_U,
    L_2D,
    LEGACY_DT,
    LEGACY_ETA_K,
    LX_3D,
    LY_3D,
    LZ_3D,
    N_SITES,
    R_EFF,
    WorldTask,
    build_buried_2d_nnn_cylinder,
    build_buried_3d_bipartite_cubic,
    build_task_list,
    rand_so_batch,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parent
PROOF_DIR = EXP_DIR.parent / "opposite_world_trap_escape_proof"

PRE_RUN_BUNDLE_FILES = (
    "experiments/geometry_of_number/opposite_world_trap_escape_proof/OppositeWorldTrapEscape.lean",
    "experiments/geometry_of_number/opposite_world_trap_escape_proof/check.py",
    "experiments/geometry_of_number/opposite_world_trap_escape_proof/receipt.json",
    "experiments/geometry_of_number/opposite_world_trap_escape_proof/README.md",
    "experiments/geometry_of_number/opposite_world_trap_escape/__init__.py",
    "experiments/geometry_of_number/opposite_world_trap_escape/PROTOCOL.md",
    "experiments/geometry_of_number/opposite_world_trap_escape/worlds.py",
    "experiments/geometry_of_number/opposite_world_trap_escape/physics.py",
    "experiments/geometry_of_number/opposite_world_trap_escape/score.py",
    "experiments/geometry_of_number/opposite_world_trap_escape/run.py",
    "experiments/geometry_of_number/opposite_world_trap_escape/test_opposite_world_trap_escape.py",
)

G_HOM_2D_RIM = (48.0 / 15.0) * K_STAR
G_HOM_2D_INT = (48.0 / 9.0) * K_STAR
G_HOM_3D_RIM = (32.0 / 7.0) * K_STAR
G_HOM_3D_INT = (32.0 / 5.0) * K_STAR


def compute_pre_run_bundle_sha256() -> tuple[str, dict[str, str]]:
    """Compute canonical SHA-256 over all 11 locked pre-run files."""
    per_file: dict[str, str] = {}
    h = hashlib.sha256()
    for rel in PRE_RUN_BUNDLE_FILES:
        data = (REPO_ROOT / rel).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        per_file[rel] = digest
        h.update(f"{rel}:{digest}\n".encode("utf-8"))
    return h.hexdigest(), per_file


def check_git_provenance() -> dict[str, Any]:
    """Inspect HEAD SHA and cleanliness of R-J21 bundle directories (without external absolute paths)."""
    head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]).decode().strip()
    porcelain = subprocess.check_output([
        "git", "-C", str(REPO_ROOT), "status", "--porcelain", "--",
        "experiments/geometry_of_number/opposite_world_trap_escape",
        "experiments/geometry_of_number/opposite_world_trap_escape_proof",
    ]).decode().strip()
    receipt = json.loads((PROOF_DIR / "receipt.json").read_text())
    lean_sha = hashlib.sha256((PROOF_DIR / "OppositeWorldTrapEscape.lean").read_bytes()).hexdigest()
    lean_verified = bool(
        receipt.get("tier") == "PROVEN (Lean 4)"
        and receipt.get("sha256") == lean_sha
        and len(receipt.get("dependencies", {})) == 6
    )
    bundle_sha, file_shas = compute_pre_run_bundle_sha256()
    return {
        "git_head": head,
        "git_bundle_clean": len(porcelain) == 0,
        "pre_run_bundle_sha256": bundle_sha,
        "pre_run_bundle_files": file_shas,
        "lean_verified": lean_verified,
        "lean_foundation_pin": receipt.get("required_foundation", ""),
        "lean_proof_sha256": lean_sha,
    }


def _run_gate1_foundations(task: WorldTask) -> dict[str, Any]:
    """Run all 8 Gate 1 mathematical, post-pulse RK2 ascent, CSR exactness & geometry checks."""
    rng = np.random.default_rng(task.seed)
    # 1. Gauss CF & K*
    ks = np.linspace(1e-6, 6.0, 2000)
    ref = ive(1, ks) / ive(0, ks)
    cf_err = float(np.max(np.abs(R_u1_cf(ks) - ref)))
    kstar_res = abs(float(R_u1_cf(K_STAR)) - 2.0 * K_STAR / R_EFF)

    # 2. Thm 1 & Thm 2 antipodal Hessian verification on SO(8)
    D = D_SO
    A = rng.standard_normal((D, D))
    Om = 0.5 * (A - A.T)
    Om /= np.linalg.norm(Om, "fro")
    eps_fd = 1e-4
    U0 = -np.eye(D)
    U_p = U0 @ expm(eps_fd * Om)
    U_m = U0 @ expm(-eps_fd * Om)
    frob_sq = float(np.sum((U0 @ Om) ** 2))

    def f_loc(U_mat: np.ndarray, w_sheet: float) -> float:
        return float((K_STAR / D) * np.trace(U_mat.T @ U0) + (w_sheet / D) * np.trace(U_mat.T @ np.eye(D)))

    # Thm 1: permanent floor eps = 0.10 K* < K*/5 -> strictly negative second derivative
    w1 = 5.0 * (0.10 * K_STAR)
    h1_num = (f_loc(U_p, w1) - 2.0 * f_loc(U0, w1) + f_loc(U_m, w1)) / (eps_fd ** 2)
    h1_th = -((K_STAR - w1) / D) * frob_sq
    h1_err = abs(h1_num - h1_th)

    # Thm 2: blind pulse beta = 0.35 > 1/5 -> strictly positive second derivative (destabilizes trap!)
    w2 = 5.0 * (BETA_PULSE * K_STAR)
    h2_num = (f_loc(U_p, w2) - 2.0 * f_loc(U0, w2) + f_loc(U_m, w2)) / (eps_fd ** 2)
    h2_th = ((w2 - K_STAR) / D) * frob_sq
    h2_err = abs(h2_num - h2_th)

    # 3. Thm 2 quartic window check
    snr_floor = 16.0 / (R_EFF ** 2 - 16.0)
    thm2_ok = bool(
        5.0 * BETA_PULSE > 1.0
        and all((25.0 / dc) / (BETA_PULSE ** 2) > snr_floor for dc in (32.0, 40.0, 48.0))
        and 48.0 < ((R_EFF ** 2 - 16.0) / 16.0) * (5.0 ** 4)
    )

    # 4. Thm 3(2) post-pulse autonomous Cayley-RK2 Free-Capital ascent & O(dt^2) order check
    g = build_buried_2d_nnn_cylinder(L_2D, 32, D_SO, task.seed + 1, has_seam=True)
    U_init = rand_so_batch(rng, N_SITES, D_SO)
    K_init = np.full(len(g["src"]), K_STAR, dtype=np.float64)
    # Run short Stage-1, apply pulse K <- max(K, 0.35 K*), then audit post-pulse autonomous RK2
    st1 = evolve_so_living_pulse(g["src"], g["dst"], g["R"], U_init, K_init, 8.0, 0.0, 0.025, ETA_U, ETA_K, beta_pulse=0.0)
    K_pulsed = np.maximum(st1["K"], BETA_PULSE * K_STAR)
    T_rk2 = 6.0
    rk2_fine = evolve_so_rk2(g["src"], g["dst"], g["R"], st1["U"], K_pulsed, T_rk2, 0.005, ETA_U, ETA_K, R_EFF)
    # Order check on T=2.0 with dt=0.02, 0.01, 0.005
    r_c = evolve_so_rk2(g["src"], g["dst"], g["R"], st1["U"], K_pulsed, 2.0, 0.02, ETA_U, ETA_K, R_EFF)
    r_m = evolve_so_rk2(g["src"], g["dst"], g["R"], st1["U"], K_pulsed, 2.0, 0.01, ETA_U, ETA_K, R_EFF)
    r_f = evolve_so_rk2(g["src"], g["dst"], g["R"], st1["U"], K_pulsed, 2.0, 0.005, ETA_U, ETA_K, R_EFF)
    err_c = float(np.max(np.abs(r_c["K"] - r_f["K"])))
    err_m = float(np.max(np.abs(r_m["K"] - r_f["K"])))
    rk2_ratio = err_m / max(err_c, 1e-15)

    # 5. Production Numba D=8 kernel vs naive np.add.at bit-exact parity
    prod_res = evolve_so_living_pulse(g["src"], g["dst"], g["R"], st1["U"], K_pulsed, 2.0, 0.0, 0.025, ETA_U, ETA_K, beta_pulse=0.0)
    naive_res = evolve_so_naive_reference(g["src"], g["dst"], g["R"], st1["U"], K_pulsed, 2.0, 0.025, ETA_U, ETA_K, R_EFF)
    pk_u_err = float(np.max(np.abs(prod_res["U"] - naive_res["U"])))
    pk_k_err = float(np.max(np.abs(prod_res["K"] - naive_res["K"])))
    g_pk = effective_conductance(g["src"], g["dst"], prod_res["K"], N_SITES, g["rim_left"], g["rim_right"])
    g_naive = effective_conductance(g["src"], g["dst"], naive_res["K"], N_SITES, g["rim_left"], g["rim_right"])
    pk_g_err = abs(g_pk - g_naive) / max(abs(g_naive), 1e-15)

    # 6. Production dt=0.025 vs RK2 dt=0.005 short-horizon agreement (T=4.0)
    T_cmp = 4.0
    prod_cmp = evolve_so_living_pulse(g["src"], g["dst"], g["R"], st1["U"], K_pulsed, T_cmp, 0.0, DT_PROD, ETA_U, ETA_K, beta_pulse=0.0)
    rk2_cmp = evolve_so_rk2(g["src"], g["dst"], g["R"], st1["U"], K_pulsed, T_cmp, 0.005, ETA_U, ETA_K, R_EFF)
    prod_k_err = float(np.max(np.abs(prod_cmp["K"] - rk2_cmp["K"])) / K_STAR)
    prod_u_err = float(np.max(np.linalg.norm(prod_cmp["U"] - rk2_cmp["U"], axis=(1, 2))))

    # 7. Thm 4: 8x8x4 bipartite 3D cubic lattice exact geometry & conductance
    g3 = build_buried_3d_bipartite_cubic(LX_3D, LY_3D, LZ_3D, 0, D_SO, task.seed + 2, has_seam=False)
    sh3 = g3["kind"] == 0
    _, _, tri3, _ = active_topology_stats(g3["src"], g3["dst"], np.ones(len(g3["src"])), N_SITES, thr=0.5)
    deg3 = np.bincount(np.concatenate([g3["src"][sh3], g3["dst"][sh3]]), minlength=N_SITES)
    ghom3_num = effective_conductance(
        g3["src"], g3["dst"], np.full(len(g3["src"]), K_STAR), N_SITES, g3["rim_left"], g3["rim_right"]
    )
    ghom3_rel_err = abs(ghom3_num - G_HOM_3D_RIM) / G_HOM_3D_RIM

    # 8. Thm 5: 1/d_s averaging vs 3x 3-cycle variance & exponential cubing
    rng_n = np.random.default_rng(task.seed + 3)
    xi = rng_n.standard_normal((50_000, 8))
    var_avg8 = float(np.var(np.mean(xi, axis=1)))
    var_tri3 = float(np.var(xi[:, 0] + xi[:, 1] - xi[:, 2]))
    sig = 0.35
    cubing_err = abs(float(np.exp(-(sig ** 2) / 2.0) ** 3) - float(np.exp(-3.0 * (sig ** 2) / 2.0)))

    return {
        "gate": task.gate,
        "subgate": task.subgate,
        "name": task.name,
        "seed": task.seed,
        "params": task.params,
        "metrics": {
            "cf_max_err": cf_err,
            "kstar_res": kstar_res,
            "thm1_hess_val": h1_num,
            "thm1_hess_err": h1_err,
            "thm2_hess_val": h2_num,
            "thm2_hess_err": h2_err,
            "thm2_quartic_ok": thm2_ok,
            "rk2_mono_violations": rk2_fine["mono_violations"],
            "rk2_bal_err": rk2_fine["bal_err"],
            "rk2_max_orth_err": rk2_fine["max_orth_err"],
            "rk2_order_ratio": rk2_ratio,
            "prod_kernel_max_u_err": pk_u_err,
            "prod_kernel_max_k_err": pk_k_err,
            "prod_kernel_g_err": pk_g_err,
            "prod_vs_rk2_k_err": prod_k_err,
            "prod_vs_rk2_u_err": prod_u_err,
            "cubic_buried_triangles": int(tri3),
            "cubic_d_bulk": int(np.max(deg3)),
            "cubic_d_rim": int(np.min(deg3)),
            "cubic_ghom_rel_err": ghom3_rel_err,
            "noise_var_ratio": var_avg8 / var_tri3,
            "cubing_id_err": cubing_err,
        },
        "npz_arrays": {},
    }


def _eval_k_metrics(
    prefix: str,
    g: dict[str, Any],
    K: np.ndarray,
    orth_err: float,
    g_hom_rim: float,
    g_hom_int: float,
    y_true: np.ndarray,
    has_sheet: bool,
) -> dict[str, Any]:
    K_rel = K / K_STAR
    rim_g = effective_conductance(g["src"], g["dst"], K, g["N"], g["rim_left"], g["rim_right"]) / g_hom_rim
    int_g = effective_conductance(g["src"], g["dst"], K, g["N"], g["int_left"], g["int_right"]) / g_hom_int
    n_act, mean_deg, n_tri, n_cyc = active_topology_stats(g["src"], g["dst"], K_rel, g["N"])
    int_ports = np.concatenate([g["int_left"], g["int_right"]])
    det = detachment_and_cluster_stats(g["src"], g["dst"], g["kind"], K_rel, g["N"], int_ports=int_ports)
    seam_mask = g["kind"] == 1
    seam_k_mean = float(np.mean(K_rel[seam_mask])) if np.any(seam_mask) else 0.0
    out: dict[str, Any] = {
        f"{prefix}_rim_g": rim_g,
        f"{prefix}_int_g": int_g,
        f"{prefix}_active_edges": n_act,
        f"{prefix}_active_mean_deg": mean_deg,
        f"{prefix}_active_triangles": n_tri,
        f"{prefix}_active_cycles": n_cyc,
        f"{prefix}_seam_k_mean": seam_k_mean,
        f"{prefix}_min_k_rel": float(np.min(K_rel)),
        f"{prefix}_orth_err": orth_err,
        f"{prefix}_n_fully_detached": det["n_fully_detached"],
        f"{prefix}_n_detached_clusters": det["n_detached_clusters"],
        f"{prefix}_n_detached_cluster_verts": det["n_detached_cluster_verts"],
        f"{prefix}_max_detached_cluster_size": det["max_detached_cluster_size"],
        f"{prefix}_n_damaged_sheet_verts": det["n_damaged_sheet_verts"],
        f"{prefix}_n_int_port_detached": det["n_int_port_detached"],
    }
    if has_sheet:
        out[f"{prefix}_f1"] = oracle_best_f1(K_rel, y_true)
        out[f"{prefix}_fixed_f1"] = fixed_threshold_f1(K_rel, y_true)
        out[f"{prefix}_auroc"] = compute_auroc(K_rel, y_true)
    return out


def _run_world_task(task: WorldTask) -> dict[str, Any]:
    """Execute one completely self-contained world task (deterministic, worker-safe)."""
    if task.gate == "gate1":
        return _run_gate1_foundations(task)

    p = task.params
    is_3d = task.subgate.startswith("g3_") or task.subgate == "g4_3d_breakdown_4x"
    pure_exp = bool(p.get("pure_expander", False))
    has_seam = bool(p.get("has_seam", True))
    sigma = float(p.get("sigma", 0.0))
    dc = int(p["dc"])
    T1 = float(p["T1"])
    T2 = float(p["T2"])
    dt = float(p["dt"])

    if is_3d:
        g = build_buried_3d_bipartite_cubic(LX_3D, LY_3D, LZ_3D, dc, D_SO, task.seed, has_seam=has_seam, noise_sigma=sigma)
        g_hom_rim, g_hom_int = G_HOM_3D_RIM, G_HOM_3D_INT
    else:
        g = build_buried_2d_nnn_cylinder(L_2D, dc, D_SO, task.seed, has_seam=has_seam, pure_expander=pure_exp, noise_sigma=sigma)
        g_hom_rim, g_hom_int = G_HOM_2D_RIM, G_HOM_2D_INT

    rng_u = np.random.default_rng(task.seed + 1)
    U0 = rand_so_batch(rng_u, g["N"], D_SO)
    K0 = np.full(len(g["src"]), K_STAR, dtype=np.float64)
    y_true = (g["kind"] == 0).astype(np.int64)
    has_sheet = not pure_exp

    metrics: dict[str, Any] = {}
    npz_arrays: dict[str, np.ndarray] = {}

    # Primary unified living_pulse arm
    res_p = evolve_so_living_pulse(
        g["src"], g["dst"], g["R"], U0, K0, T1, T2, dt, ETA_U, ETA_K, beta_pulse=BETA_PULSE
    )
    metrics.update(_eval_k_metrics("pulse", g, res_p["K"], res_p["orth_err"], g_hom_rim, g_hom_int, y_true, has_sheet))
    metrics["pulse_dF_stage2"] = float(res_p["dF_stage2"])
    npz_arrays[f"{task.name}__pulse_K_rel"] = (res_p["K"] / K_STAR).astype(np.float64)

    # Frozen-Wall-Torn control (seam removed by hand, all other bonds fixed at K*)
    if has_seam and not pure_exp:
        K_fwt = np.where(g["kind"] == 1, 0.0, K_STAR)
        metrics["fwt_rim_g"] = effective_conductance(g["src"], g["dst"], K_fwt, g["N"], g["rim_left"], g["rim_right"]) / g_hom_rim
        metrics["fwt_int_g"] = effective_conductance(g["src"], g["dst"], K_fwt, g["N"], g["int_left"], g["int_right"]) / g_hom_int

    # Optional matched causal comparators
    if p.get("run_const_floor"):
        res_cf = evolve_so_living_pulse(
            g["src"], g["dst"], g["R"], U0, K0, T1, T2, dt, ETA_U, ETA_K,
            beta_pulse=BETA_PULSE, constant_floor=True,
        )
        metrics.update(_eval_k_metrics("const_floor", g, res_cf["K"], res_cf["orth_err"], g_hom_rim, g_hom_int, y_true, has_sheet))
        npz_arrays[f"{task.name}__const_floor_K_rel"] = (res_cf["K"] / K_STAR).astype(np.float64)

    if p.get("run_legacy"):
        res_leg = evolve_so_living_pulse(
            g["src"], g["dst"], g["R"], U0, K0, T1 + T2, 0.0, LEGACY_DT, ETA_U, LEGACY_ETA_K,
            beta_pulse=0.0,
        )
        metrics.update(_eval_k_metrics("legacy", g, res_leg["K"], res_leg["orth_err"], g_hom_rim, g_hom_int, y_true, has_sheet))
        npz_arrays[f"{task.name}__legacy_K_rel"] = (res_leg["K"] / K_STAR).astype(np.float64)

    if p.get("run_slow_nopulse"):
        res_np = evolve_so_living_pulse(
            g["src"], g["dst"], g["R"], U0, K0, T1 + T2, 0.0, dt, ETA_U, ETA_K,
            beta_pulse=0.0,
        )
        metrics.update(_eval_k_metrics("slow_nopulse", g, res_np["K"], res_np["orth_err"], g_hom_rim, g_hom_int, y_true, has_sheet))
        npz_arrays[f"{task.name}__slow_nopulse_K_rel"] = (res_np["K"] / K_STAR).astype(np.float64)

    # Static spectral & triangle holonomy baselines (for every sheet-bearing world except fine-dt replay)
    if has_sheet and task.subgate != "g4_dt_fine_5x":
        spec = static_spectral_baselines_so(g["src"], g["dst"], g["R"], g["N"], D_SO)
        metrics["polar_f1"] = oracle_best_f1(spec["polar_D"], y_true)
        metrics["polar_auroc"] = compute_auroc(spec["polar_D"], y_true)
        metrics["proj8_f1"] = oracle_best_f1(spec["proj_8"], y_true)
        metrics["proj8_auroc"] = compute_auroc(spec["proj_8"], y_true)
        metrics["proj16_f1"] = oracle_best_f1(spec["proj_16"], y_true)
        metrics["proj16_auroc"] = compute_auroc(spec["proj_16"], y_true)
        metrics["proj32_f1"] = oracle_best_f1(spec["proj_32"], y_true)
        metrics["proj32_auroc"] = compute_auroc(spec["proj_32"], y_true)
        metrics["proj64_f1"] = oracle_best_f1(spec["proj_64"], y_true)
        metrics["proj64_auroc"] = compute_auroc(spec["proj_64"], y_true)
        metrics["proj128_f1"] = oracle_best_f1(spec["proj_128"], y_true)
        metrics["proj128_auroc"] = compute_auroc(spec["proj_128"], y_true)

        tri = triangle_holonomy_baseline(g["src"], g["dst"], g["R"], g["N"], D_SO)
        metrics["tri_f1"] = oracle_best_f1(tri, y_true)
        metrics["tri_auroc"] = compute_auroc(tri, y_true)

    return {
        "gate": task.gate,
        "subgate": task.subgate,
        "name": task.name,
        "seed": task.seed,
        "params": task.params,
        "metrics": metrics,
        "npz_arrays": npz_arrays,
    }


def _verify_npz_parity(rows: list[dict[str, Any]], npz_path: Path) -> bool:
    """Recompute all gate-critical metrics from saved NPZ K_rel arrays; fails if any expected key is missing."""
    data = np.load(npz_path)
    for r in rows:
        if r["gate"] == "gate1":
            continue
        p = r["params"]
        is_3d = r["subgate"].startswith("g3_") or r["subgate"] == "g4_3d_breakdown_4x"
        pure_exp = bool(p.get("pure_expander", False))
        has_seam = bool(p.get("has_seam", True))
        sigma = float(p.get("sigma", 0.0))
        dc = int(p["dc"])
        if is_3d:
            g = build_buried_3d_bipartite_cubic(LX_3D, LY_3D, LZ_3D, dc, D_SO, int(r["seed"]), has_seam=has_seam, noise_sigma=sigma)
            g_hom_rim, g_hom_int = G_HOM_3D_RIM, G_HOM_3D_INT
        else:
            g = build_buried_2d_nnn_cylinder(L_2D, dc, D_SO, int(r["seed"]), has_seam=has_seam, pure_expander=pure_exp, noise_sigma=sigma)
            g_hom_rim, g_hom_int = G_HOM_2D_RIM, G_HOM_2D_INT
        y_true = (g["kind"] == 0).astype(np.int64)
        seam_mask = g["kind"] == 1
        int_ports = np.concatenate([g["int_left"], g["int_right"]])
        expected_prefixes = ["pulse"]
        if p.get("run_const_floor"):
            expected_prefixes.append("const_floor")
        if p.get("run_legacy"):
            expected_prefixes.append("legacy")
        if p.get("run_slow_nopulse"):
            expected_prefixes.append("slow_nopulse")
        for prefix in expected_prefixes:
            key = f"{r['name']}__{prefix}_K_rel"
            if key not in data:
                return False
            K_rel = data[key]
            m = r["metrics"]
            n_act, _, n_tri, n_cyc = active_topology_stats(g["src"], g["dst"], K_rel, g["N"])
            det = detachment_and_cluster_stats(g["src"], g["dst"], g["kind"], K_rel, g["N"], int_ports=int_ports)
            g_rim = effective_conductance(g["src"], g["dst"], K_rel * K_STAR, g["N"], g["rim_left"], g["rim_right"]) / g_hom_rim
            g_int = effective_conductance(g["src"], g["dst"], K_rel * K_STAR, g["N"], g["int_left"], g["int_right"]) / g_hom_int
            seam_k = float(np.mean(K_rel[seam_mask])) if np.any(seam_mask) else 0.0
            if (
                n_act != m[f"{prefix}_active_edges"]
                or n_tri != m[f"{prefix}_active_triangles"]
                or n_cyc != m[f"{prefix}_active_cycles"]
                or det["n_detached_clusters"] != m[f"{prefix}_n_detached_clusters"]
                or det["n_detached_cluster_verts"] != m[f"{prefix}_n_detached_cluster_verts"]
                or det["n_int_port_detached"] != m[f"{prefix}_n_int_port_detached"]
            ):
                return False
            if abs(g_rim - m[f"{prefix}_rim_g"]) > 1e-12 * max(1.0, abs(m[f"{prefix}_rim_g"])):
                return False
            if abs(g_int - m[f"{prefix}_int_g"]) > 1e-12 * max(1.0, abs(m[f"{prefix}_int_g"])):
                return False
            if abs(seam_k - m[f"{prefix}_seam_k_mean"]) > 1e-12 * max(1.0, abs(m[f"{prefix}_seam_k_mean"])):
                return False
            if not pure_exp:
                if abs(oracle_best_f1(K_rel, y_true) - m[f"{prefix}_f1"]) > 1e-12:
                    return False
                if abs(compute_auroc(K_rel, y_true) - m[f"{prefix}_auroc"]) > 1e-12:
                    return False
    return True


def run_experiment(mode: str, out_dir: Path, workers: int) -> dict[str, Any]:
    """Run all tasks, write immutable artifacts + SHA-256 receipts, and score all gates."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prov = check_git_provenance()
    if mode == "confirm" and not prov["git_bundle_clean"]:
        raise RuntimeError("Refusing --confirm on dirty R-J21 bundle working tree.")
    if not prov["lean_verified"]:
        raise RuntimeError("Lean 4 receipt.json is missing or mismatched with OppositeWorldTrapEscape.lean.")

    tasks = build_task_list(mode)
    t0 = time.perf_counter()
    if workers <= 1:
        results = [_run_world_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_run_world_task, tasks))
    elapsed = time.perf_counter() - t0

    # Deterministic sorted outputs (zero worker-ordering dependence)
    rows: list[dict[str, Any]] = []
    all_npz: dict[str, np.ndarray] = {}
    for res in results:
        npz_part = res.pop("npz_arrays")
        rows.append(res)
        for k, v in npz_part.items():
            all_npz[k] = v

    jsonl_path = out_dir / "per_world.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")

    npz_path = out_dir / "raw_arrays.npz"
    np.savez(npz_path, **{k: all_npz[k] for k in sorted(all_npz.keys())})

    parity_ok = _verify_npz_parity(rows, npz_path)
    summary = evaluate_all(rows, mode, prov, parity_ok)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Deterministic receipts.sha256 (excludes timing so replay is 100% bit-exact!)
    receipts_lines = []
    for fname in ("per_world.jsonl", "raw_arrays.npz", "summary.json"):
        digest = hashlib.sha256((out_dir / fname).read_bytes()).hexdigest()
        receipts_lines.append(f"{digest}  {fname}")
    (out_dir / "receipts.sha256").write_text("\n".join(receipts_lines) + "\n", encoding="utf-8")

    print(
        f"[R-J21 {mode}] verdict={summary['verdict']} "
        f"gates={summary['gates_passed']}/{summary['gates_total']} "
        f"checks={summary['checks_passed']}/{summary['checks_total']} "
        f"invariants={summary['invariants_passed']}/{summary['invariants_total']} "
        f"elapsed={elapsed:.1f}s",
        flush=True,
    )
    return summary


def verify_replay(mode: str, archive_dir: Path, workers: int) -> None:
    """Re-run into a temporary directory and verify bit-exact SHA-256 identity across all 4 archive files."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        run_experiment(mode, tmp_dir, workers)
        mismatches = []
        for fname in ("per_world.jsonl", "raw_arrays.npz", "summary.json", "receipts.sha256"):
            h_arch = hashlib.sha256((archive_dir / fname).read_bytes()).hexdigest()
            h_new = hashlib.sha256((tmp_dir / fname).read_bytes()).hexdigest()
            if h_arch != h_new:
                mismatches.append(f"{fname}: archive={h_arch} != replay={h_new}")
        if mismatches:
            raise RuntimeError("REPLAY MISMATCH:\n" + "\n".join(mismatches))
        print("REPLAY_VERIFY_OK: 4/4 archive files bit-exact.", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment R-J21 runner")
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--smoke", action="store_true", help="Run DEV split smoke test")
    grp.add_argument("--confirm", action="store_true", help="Run SEALED confirmatory split")
    grp.add_argument("--print-bundle-sha", action="store_true", help="Print 11-file pre_run_bundle_sha256")
    p.add_argument("--out", type=Path, default=None, help="Output directory")
    p.add_argument("--verify-replay", type=Path, default=None, help="Verify bit-exact replay against archive dir")
    p.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 4))
    args = p.parse_args()

    if args.print_bundle_sha:
        sha, files = compute_pre_run_bundle_sha256()
        print(json.dumps({"pre_run_bundle_sha256": sha, "files": files}, indent=2, sort_keys=True))
        return

    mode = "confirm" if args.confirm else "smoke"
    if args.verify_replay is not None:
        verify_replay(mode, args.verify_replay, args.workers)
        return

    default_out = REPO_ROOT / "results" / "geometry_of_number" / "opposite_world_trap_escape"
    if mode == "smoke":
        default_out = default_out / "smoke_dev"
    out_dir = args.out if args.out is not None else default_out
    summary = run_experiment(mode, out_dir, args.workers)
    if summary["verdict"] != "PASS" and mode == "smoke":
        sys.exit(1)


if __name__ == "__main__":
    main()
