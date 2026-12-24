"""Confirmatory runner and bit-exact deterministic replay verifier for Experiment R-J8
(warp_gated_wave_sieve: Self-Timed Warp-Gated Wave-Crystal Capture & End-to-End Anonymous-Graph-to-Unordered-Cavity Prime Sieving)."""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.warp_gated_wave_sieve.physics import (
    LogDirichletCavityParams,
    WarpGatedWaveCrystalParams,
    audit_log_dirichlet_ode,
    audit_warp_gated_wave_crystal_ode,
    emit_crystal_overtone_wavetrain,
    eval_cavity_euler_on_graph,
    eval_log_dirichlet_chi2_sieve,
    eval_unordered_euler_readout,
    evolve_log_dirichlet_cavity,
    evolve_spatial_cascade_baseline,
    filter_pulses_at_locked_carrier,
    lock_carrier_wave,
    run_conformal_stage1,
    settle_warp_gated_wave_crystal,
    verify_first_laws,
)
from experiments.geometry_of_number.warp_gated_wave_sieve.score import evaluate_all_gates
from experiments.geometry_of_number.warp_gated_wave_sieve.worlds import (
    DEV_SEEDS,
    GATE1_ANALYTIC_SEED,
    GATE1_LOG_CAVITY_SEEDS,
    GATE1_WARP_CRYSTAL_SEEDS,
    GATE2_WARP_CAPTURE_SEEDS,
    GATE3_E2E_BRIDGE_SEEDS,
    GATE4_HORIZON_SHIFT_SEEDS,
    assert_disjoint_splits,
    make_e2e_medium_shift_world,
    make_e2e_unordered_cloud_world,
    make_manybody_anonymous_world,
)

RESULTS_DIR = REPO_ROOT / "results" / "geometry_of_number" / "warp_gated_wave_sieve"

BUNDLE_FILES: Tuple[str, ...] = (
    "experiments/geometry_of_number/warp_gated_wave_sieve/PROTOCOL.md",
    "experiments/geometry_of_number/warp_gated_wave_sieve/REPLAY.md",
    "experiments/geometry_of_number/warp_gated_wave_sieve/__init__.py",
    "experiments/geometry_of_number/warp_gated_wave_sieve/worlds.py",
    "experiments/geometry_of_number/warp_gated_wave_sieve/physics.py",
    "experiments/geometry_of_number/warp_gated_wave_sieve/score.py",
    "experiments/geometry_of_number/warp_gated_wave_sieve/run.py",
    "experiments/geometry_of_number/warp_gated_wave_sieve/test_warp_gated_wave_sieve.py",
    "experiments/geometry_of_number/warp_gated_wave_sieve_proof/WarpGatedWaveSieve.lean",
    "experiments/geometry_of_number/warp_gated_wave_sieve_proof/README.md",
    "experiments/geometry_of_number/warp_gated_wave_sieve_proof/check.py",
    "experiments/geometry_of_number/warp_gated_wave_sieve_proof/receipt.json",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def compute_bundle_digests(repo_root: Path = REPO_ROOT) -> Tuple[Dict[str, str], str]:
    per_file: Dict[str, str] = {}
    h = hashlib.sha256()
    for rel in BUNDLE_FILES:
        p = repo_root / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing bundle file: {rel}")
        d = _sha256_file(p)
        per_file[rel] = d
        h.update(f"{rel}:{d}\n".encode("utf-8"))
    return per_file, h.hexdigest()


def _git_status(repo_root: Path = REPO_ROOT) -> Tuple[str, bool]:
    head = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"]).decode().strip()
    porcelain = subprocess.check_output(["git", "-C", str(repo_root), "status", "--porcelain"]).decode().strip()
    return head, (len(porcelain) == 0)


def _sub_seed(seed: int, gate: str, tag: str) -> int:
    digest = hashlib.sha256(f"RJ8:{gate}:{seed}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2 ** 31 - 1)


def _auroc_pos_neg(pos: np.ndarray, neg: np.ndarray) -> float:
    wins = sum(float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg)) for p in pos)
    return float(wins / max(1, len(pos) * len(neg)))


def _eval_held_edges(x: np.ndarray, lam: np.ndarray, bt: np.ndarray, held_edges: np.ndarray) -> float:
    if len(held_edges) == 0:
        return 1.0
    b_phys = np.exp(0.5 * lam) * bt
    hits = 0
    for s, d, o in held_edges:
        pred = math.exp(float(lam[int(o)])) * float(x[int(s)]) + float(b_phys[int(o)])
        dists = np.abs(x - pred)
        order = np.argsort(dists, kind="mergesort")
        best = int(order[0])
        if len(dists) > 1 and float(dists[int(order[1])] - dists[best]) > 1e-12 and best == int(d):
            hits += 1
    return float(hits / len(held_edges))


def _run_gate1_wc_worker(seed: int) -> Dict[str, Any]:
    w = make_manybody_anonymous_world(seed, W=56, frac_lie=0.25, holdout_frac=0.06)
    res = audit_warp_gated_wave_crystal_ode(
        w.W, w.M_op, w.obs_edges, _sub_seed(seed, "G1WC", "audit"), WarpGatedWaveCrystalParams()
    )
    res["seed"] = int(seed)
    return res


def _run_gate1_ld_worker(seed: int) -> Dict[str, Any]:
    wg = make_manybody_anonymous_world(seed, W=56, frac_lie=0.25, holdout_frac=0.06)
    wc = make_e2e_unordered_cloud_world(seed, d_max=53, n_defects=248)
    c_params = WarpGatedWaveCrystalParams(r_batch=8)
    c_settled = settle_warp_gated_wave_crystal(
        wg.W, wg.M_op, wg.obs_edges, "warp_gated_wave_clr", _sub_seed(seed, "G1LD", "crystal"), c_params
    )
    cav_params = LogDirichletCavityParams()
    pulses = emit_crystal_overtone_wavetrain(
        c_settled["r_wave"], wc.lam0, wc.lam_rival, _sub_seed(seed, "G1LD", "pulses")
    )
    res = audit_log_dirichlet_ode(wc.tubes, pulses, wc.omega_true, cav_params)
    res["seed"] = int(seed)
    return res


def _run_gate2_worker(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    w = make_manybody_anonymous_world(seed, W=56, frac_lie=0.25, holdout_frac=0.06)
    params = WarpGatedWaveCrystalParams()
    row: Dict[str, Any] = {
        "seed": int(seed),
        "W": int(w.W),
        "E_obs": int(len(w.obs_edges)),
        "E_held": int(len(w.held_edges)),
    }
    arrays: Dict[str, np.ndarray] = {}

    ode_seed = _sub_seed(seed, "G2", "ode_init")
    # Bit-identical Stage-1 coarse crystal state shared across all CLR Stage-2 causal fork arms!
    s1_clr = run_conformal_stage1(w.W, w.M_op, w.obs_edges, "clr", ode_seed, params)

    arms = (
        "warp_gated_wave_clr",
        "ungated_washboard_clr",
        "fixed_clock_rj7_clr",
        "open_loop_no_backaction_clr",
        "frozen_k",
        "simple_leaky_pos",
        "simple_leaky_ac",
        "repelled_irls_aff",
        "scrambled_k",
    )
    for arm in arms:
        res = settle_warp_gated_wave_crystal(
            w.W, w.M_op, w.obs_edges, arm, ode_seed, params,
            s1_state=(s1_clr if arm in ("warp_gated_wave_clr", "ungated_washboard_clr", "fixed_clock_rj7_clr", "open_loop_no_backaction_clr", "scrambled_k") else None),
        )
        k_vec = res["K"]
        r_wave = res["r_wave"]
        sieve = eval_log_dirichlet_chi2_sieve(r_wave, w.perm, w.true_int)
        l_auc = 0.5 if arm == "frozen_k" else _auroc_pos_neg(k_vec[~w.is_lie], k_vec[w.is_lie])
        held_acc = _eval_held_edges(res["x"], res["lam"], res["bt"], w.held_edges)

        row[f"{arm}_lie_auroc"] = float(l_auc)
        row[f"{arm}_held_edge_acc"] = float(held_acc)
        row[f"{arm}_n_mult"] = float(res["n_mult"])
        row[f"{arm}_max_add_lam"] = float(res["max_add_lam"])
        row[f"{arm}_G_cap_final"] = float(res["G_cap_final"])
        row[f"{arm}_t_ignite"] = float(res["t_ignite"])
        for k, v in sieve.items():
            row[f"{arm}_{k}"] = float(v)
        if arm == "warp_gated_wave_clr":
            arrays[f"g2_{seed}_warp_gated_r_wave"] = r_wave
            arrays[f"g2_{seed}_warp_gated_K_edge"] = k_vec
        elif arm == "ungated_washboard_clr":
            arrays[f"g2_{seed}_ungated_r_wave"] = r_wave
        elif arm == "fixed_clock_rj7_clr":
            arrays[f"g2_{seed}_fixed_rj7_r_wave"] = r_wave

    return row, arrays


def _run_gate3_worker(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    wg = make_manybody_anonymous_world(seed, W=56, frac_lie=0.25, holdout_frac=0.06)
    wc = make_e2e_unordered_cloud_world(seed, d_max=53, n_defects=248)
    c_params = WarpGatedWaveCrystalParams()
    cav_params = LogDirichletCavityParams()

    row: Dict[str, Any] = {
        "seed": int(seed),
        "lam0": float(wc.lam0),
        "omega_true": float(wc.omega_true),
    }

    # Organ 2 locks its fundamental carrier frequency blindly onto its unordered 300-tube cloud (0 external pulses!)
    om_cloud_clr, _ = lock_carrier_wave(wc.tubes, mode="clr", params=cav_params)
    om_cloud_sim, _ = lock_carrier_wave(wc.tubes, mode="simple", params=cav_params)
    row["cloud_carrier_rel_err"] = float(abs(om_cloud_clr - wc.omega_true) / wc.omega_true)
    lam_est_clr = (2.0 * math.pi) / om_cloud_clr
    lam_est_sim = (2.0 * math.pi) / om_cloud_sim

    ode_seed = _sub_seed(seed, "G3", "organ1_init")
    p_seed = _sub_seed(seed, "G3", "wavetrain")
    s1_clr = run_conformal_stage1(wg.W, wg.M_op, wg.obs_edges, "clr", ode_seed, c_params)

    c_wg = settle_warp_gated_wave_crystal(wg.W, wg.M_op, wg.obs_edges, "warp_gated_wave_clr", ode_seed, c_params, s1_state=s1_clr)
    c_ug = settle_warp_gated_wave_crystal(wg.W, wg.M_op, wg.obs_edges, "ungated_washboard_clr", ode_seed, c_params, s1_state=s1_clr)
    c_rj = settle_warp_gated_wave_crystal(wg.W, wg.M_op, wg.obs_edges, "fixed_clock_rj7_clr", ode_seed, c_params, s1_state=s1_clr)
    c_ol = settle_warp_gated_wave_crystal(wg.W, wg.M_op, wg.obs_edges, "open_loop_no_backaction_clr", ode_seed, c_params, s1_state=s1_clr)
    c_ir = settle_warp_gated_wave_crystal(wg.W, wg.M_op, wg.obs_edges, "repelled_irls_aff", ode_seed, c_params)

    p_wg = emit_crystal_overtone_wavetrain(c_wg["r_wave"], lam_est_clr, wc.lam_rival, p_seed)
    pk_wg = filter_pulses_at_locked_carrier(p_wg, om_cloud_clr, mode="clr", params=cav_params)
    kv_wg, psi_max = evolve_log_dirichlet_cavity(wc.tubes, p_wg, pk_wg, om_cloud_clr, "clr", True, None, cav_params)
    row["e2e_warp_gated_clr_max_psi_abs"] = float(psi_max)

    kv_nomb, _ = evolve_log_dirichlet_cavity(wc.tubes, p_wg, pk_wg, om_cloud_clr, "clr", False, None, cav_params)
    kv_spat = evolve_spatial_cascade_baseline(wc.tubes, p_wg, pk_wg, om_cloud_clr, False, None, cav_params)

    p_wg_sim = emit_crystal_overtone_wavetrain(c_wg["r_wave"], lam_est_sim, wc.lam_rival, p_seed)
    pk_sim = filter_pulses_at_locked_carrier(p_wg_sim, om_cloud_sim, mode="simple", params=cav_params)
    kv_spos, _ = evolve_log_dirichlet_cavity(wc.tubes, p_wg_sim, pk_sim, om_cloud_sim, "simple_pos", True, None, cav_params)

    def _run_organ2_clr(r_wave_arm: np.ndarray) -> np.ndarray:
        pa = emit_crystal_overtone_wavetrain(r_wave_arm, lam_est_clr, wc.lam_rival, p_seed)
        pka = filter_pulses_at_locked_carrier(pa, om_cloud_clr, mode="clr", params=cav_params)
        kva, _ = evolve_log_dirichlet_cavity(wc.tubes, pa, pka, om_cloud_clr, "clr", True, None, cav_params)
        return kva

    kv_ug = _run_organ2_clr(c_ug["r_wave"])
    kv_rj = _run_organ2_clr(c_rj["r_wave"])
    kv_ol = _run_organ2_clr(c_ol["r_wave"])
    kv_ir = _run_organ2_clr(c_ir["r_wave"])

    e2e_arms = (
        ("e2e_warp_gated_clr", om_cloud_clr, kv_wg, c_wg["r_wave"]),
        ("e2e_ungated_washboard_clr", om_cloud_clr, kv_ug, c_ug["r_wave"]),
        ("e2e_fixed_clock_rj7_clr", om_cloud_clr, kv_rj, c_rj["r_wave"]),
        ("e2e_open_loop_clr", om_cloud_clr, kv_ol, c_ol["r_wave"]),
        ("e2e_repelled_irls_clr", om_cloud_clr, kv_ir, c_ir["r_wave"]),
        ("e2e_shuffled_spatial_clr", om_cloud_clr, kv_spat, c_wg["r_wave"]),
        ("e2e_no_multibounce_clr", om_cloud_clr, kv_nomb, c_wg["r_wave"]),
        ("e2e_log_simple_leaky_pos", om_cloud_sim, kv_spos, c_wg["r_wave"]),
    )
    for name, om_used, kv, rw in e2e_arms:
        ev = eval_unordered_euler_readout(
            wc.tubes, kv, om_used, wc.is_prime_tube, wc.d_max,
            wc.prime_4d_pulses, wc.smooth53_4d_pulses, wc.hard53_4d_pulses,
            wc.band_59_67_comp_pulses, wc.band_59_67_prime_pulses,
            wc.band_71_rough_pulses, wc.band_71_prime_pulses,
            params=cav_params,
        )
        gp_auc = eval_cavity_euler_on_graph(wc.tubes, kv, om_used, rw, wg.perm, 25, cav_params)
        e2e_score = 0.5 * (ev["selectivity"] + 0.5 * (ev["euler_4d_hard_auroc"] + gp_auc))
        for k, v in ev.items():
            row[f"{name}_{k}"] = float(v)
        row[f"{name}_graph_euler_auroc"] = float(gp_auc)
        row[f"{name}_e2e_score"] = float(e2e_score)

    return row, {
        f"g3_{seed}_e2e_warp_gated_K": kv_wg,
        f"g3_{seed}_e2e_open_loop_K": kv_ol,
    }


def _run_gate4_worker(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    c_params = WarpGatedWaveCrystalParams()
    cav_params = LogDirichletCavityParams()
    row: Dict[str, Any] = {"seed": int(seed)}

    # 1. Sub-panel 4A: 2 x 2 Causal Two-Organ Horizon Matrix ((W = 56 vs 68) x (D_max = 53 vs 67))
    w56 = make_manybody_anonymous_world(seed, W=56, frac_lie=0.25, holdout_frac=0.06)
    w68 = make_manybody_anonymous_world(seed + 10000, W=68, frac_lie=0.25, holdout_frac=0.06)
    c56 = settle_warp_gated_wave_crystal(w56.W, w56.M_op, w56.obs_edges, "warp_gated_wave_clr", _sub_seed(seed, "G4", "c56"), c_params)
    c68 = settle_warp_gated_wave_crystal(w68.W, w68.M_op, w68.obs_edges, "warp_gated_wave_clr", _sub_seed(seed, "G4", "c68"), c_params)
    sv68 = eval_log_dirichlet_chi2_sieve(c68["r_wave"], w68.perm, w68.true_int, n_start=35)
    row["w68_crystal_log_prime_auroc"] = float(sv68["log_prime_auroc"])
    row["w68_crystal_med_dr"] = float(sv68["med_dr"])

    cloud53 = make_e2e_unordered_cloud_world(seed, d_max=53, n_defects=248)
    cloud67 = make_e2e_unordered_cloud_world(seed, d_max=67, n_defects=294)
    om53, _ = lock_carrier_wave(cloud53.tubes, mode="clr", params=cav_params)
    om67, _ = lock_carrier_wave(cloud67.tubes, mode="clr", params=cav_params)
    lam53 = (2.0 * math.pi) / om53
    lam67 = (2.0 * math.pi) / om67

    cells = (
        ("e2e_w56_d53", c56["r_wave"], cloud53, om53, lam53, 4200.0),
        ("e2e_w56_d67_mismatch", c56["r_wave"], cloud67, om67, lam67, 5500.0),
        ("e2e_w68_d53_mismatch", c68["r_wave"], cloud53, om53, lam53, 4200.0),
        ("e2e_w68_d67", c68["r_wave"], cloud67, om67, lam67, 5500.0),
    )
    kv_68_67 = np.zeros(1, dtype=np.float64)
    for cell_name, rw, cld, om_c, lam_c, r_hor in cells:
        p_cell = emit_crystal_overtone_wavetrain(
            rw, lam_c, cld.lam_rival, _sub_seed(seed, "G4H", cell_name), r_horizon=r_hor
        )
        pk_cell = filter_pulses_at_locked_carrier(p_cell, om_c, mode="clr", params=cav_params)
        kv_cell, _ = evolve_log_dirichlet_cavity(cld.tubes, p_cell, pk_cell, om_c, "clr", True, None, cav_params)
        if cell_name == "e2e_w68_d67":
            kv_68_67 = kv_cell
        ev_c = eval_unordered_euler_readout(
            cld.tubes, kv_cell, om_c, cld.is_prime_tube, cld.d_max,
            cld.prime_4d_pulses, cld.smooth53_4d_pulses, cld.hard53_4d_pulses,
            cld.band_59_67_comp_pulses, cld.band_59_67_prime_pulses,
            cld.band_71_rough_pulses, cld.band_71_prime_pulses,
            params=cav_params,
        )
        row[f"{cell_name}_ap_purity"] = float(ev_c["ap_purity"])
        row[f"{cell_name}_basis_f1"] = float(ev_c["basis_f1"])
        row[f"{cell_name}_band_59_67_auroc"] = float(ev_c["band_59_67_auroc"])
        row[f"{cell_name}_band_71_rough_auroc"] = float(ev_c["band_71_rough_auroc"])

    # 2. Sub-panel 4B: End-to-End Two-Organ Medium Shift (lam1 -> 1.37 * lam1, ZERO oracle integer pulses!)
    sw = make_e2e_medium_shift_world(seed, d_max=45)
    row["lam1"] = float(sw.lam1)
    row["lam2"] = float(sw.lam2)

    p_ep1 = emit_crystal_overtone_wavetrain(
        c56["r_wave"], sw.lam1, sw.lam_rival1, _sub_seed(seed, "G4S", "ep1"), r_horizon=3200.0
    )
    p_ep2 = emit_crystal_overtone_wavetrain(
        c56["r_wave"], sw.lam2, sw.lam_rival2, _sub_seed(seed, "G4S", "ep2"), r_horizon=3200.0
    )
    om1, pk1 = lock_carrier_wave(p_ep1, mode="clr", params=cav_params)
    om2, pk2 = lock_carrier_wave(p_ep2, mode="clr", params=cav_params)
    row["e2e_shift_carrier_rel_err"] = float(
        max(abs(om1 - sw.omega1_true) / sw.omega1_true, abs(om2 - sw.omega2_true) / sw.omega2_true)
    )

    k1_sh, _ = evolve_log_dirichlet_cavity(
        sw.tubes, p_ep1, pk1, om1, "clr", True, None, cav_params, steps_override=cav_params.steps_shift_ep1
    )
    k2_sh, _ = evolve_log_dirichlet_cavity(
        sw.tubes, p_ep2, pk2, om2, "clr", True, k1_sh, cav_params, steps_override=cav_params.steps_shift_ep2
    )

    k1_un, _ = evolve_log_dirichlet_cavity(
        sw.tubes, p_ep1, pk1, om1, "clr_unshifted", True, None, cav_params, steps_override=cav_params.steps_shift_ep1
    )
    k2_un, _ = evolve_log_dirichlet_cavity(
        sw.tubes, p_ep2, pk2, om2, "clr_unshifted", True, k1_un, cav_params, steps_override=cav_params.steps_shift_ep2
    )

    k1_sp = evolve_spatial_cascade_baseline(
        sw.tubes, p_ep1, pk1, om1, False, None, cav_params, cav_params.dt_cav, cav_params.steps_shift_ep1
    )
    k2_sp = evolve_spatial_cascade_baseline(
        sw.tubes, p_ep2, pk2, om2, False, k1_sp, cav_params, cav_params.dt_cav, cav_params.steps_shift_ep2
    )

    shift_arms = (
        ("e2e_shift_clr", om2, k2_sh),
        ("e2e_shift_unshifted_clr", om2, k2_un),
        ("e2e_shift_frozen_ep1", om1, k1_sh),
        ("e2e_shift_shuffled_spatial_clr", om2, k2_sp),
    )
    for s_name, om_u, kv_u in shift_arms:
        ev_s = eval_unordered_euler_readout(
            sw.tubes, kv_u, om_u, sw.is_ep2_prime, sw.d_max,
            sw.prime_pulses, sw.smooth_comp_pulses, sw.hard_smooth_pulses,
            params=cav_params,
        )
        row[f"{s_name}_ep2_ap_purity"] = float(ev_s["ap_purity"])
        row[f"{s_name}_ep2_basis_f1"] = float(ev_s["basis_f1"])
        row[f"{s_name}_ep2_euler_smooth_auroc"] = float(ev_s["euler_4d_smooth_auroc"])
        row[f"{s_name}_ep2_euler_hard_auroc"] = float(ev_s["euler_4d_hard_auroc"])

    return row, {
        f"g4_{seed}_w68_r_wave": c68["r_wave"],
        f"g4_{seed}_w68_d67_K": kv_68_67,
        f"g4_{seed}_e2e_shift_K": k2_sh,
    }


def _pack_deterministic_npz(arrays: Dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    sorted_arrays = {k: arrays[k] for k in sorted(arrays.keys())}
    np.savez(buf, **sorted_arrays)
    return buf.getvalue()


def execute_experiment(
    workers: int = 8,
    smoke: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], bytes]:
    assert_disjoint_splits()
    per_file_sha, bundle_sha = compute_bundle_digests()
    git_head, git_clean = _git_status()

    # Strictly preserve sealed 1500xxx confirmatory worlds unopened during --smoke!
    # Use n = 12 DEV worlds per gate in --smoke so Holm-5/6 exact binomial sign tests have statistical power!
    analytic_seed = DEV_SEEDS[0] if smoke else GATE1_ANALYTIC_SEED
    g1_wc_seeds = DEV_SEEDS[1:2] if smoke else GATE1_WARP_CRYSTAL_SEEDS
    g1_ld_seeds = DEV_SEEDS[2:3] if smoke else GATE1_LOG_CAVITY_SEEDS
    g2_seeds = DEV_SEEDS[:12] if smoke else GATE2_WARP_CAPTURE_SEEDS
    g3_seeds = DEV_SEEDS[6:18] if smoke else GATE3_E2E_BRIDGE_SEEDS
    g4_seeds = DEV_SEEDS[12:24] if smoke else GATE4_HORIZON_SHIFT_SEEDS

    first_laws = verify_first_laws(analytic_seed)

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            g1_wc = list(ex.map(_run_gate1_wc_worker, g1_wc_seeds))
            g1_ld = list(ex.map(_run_gate1_ld_worker, g1_ld_seeds))
            g2_out = list(ex.map(_run_gate2_worker, g2_seeds))
            g3_out = list(ex.map(_run_gate3_worker, g3_seeds))
            g4_out = list(ex.map(_run_gate4_worker, g4_seeds))
    else:
        g1_wc = [_run_gate1_wc_worker(s) for s in g1_wc_seeds]
        g1_ld = [_run_gate1_ld_worker(s) for s in g1_ld_seeds]
        g2_out = [_run_gate2_worker(s) for s in g2_seeds]
        g3_out = [_run_gate3_worker(s) for s in g3_seeds]
        g4_out = [_run_gate4_worker(s) for s in g4_seeds]

    g1_wc.sort(key=lambda r: r["seed"])
    g1_ld.sort(key=lambda r: r["seed"])
    g2_out.sort(key=lambda t: t[0]["seed"])
    g3_out.sort(key=lambda t: t[0]["seed"])
    g4_out.sort(key=lambda t: t[0]["seed"])

    g2_rows = [t[0] for t in g2_out]
    g3_rows = [t[0] for t in g3_out]
    g4_rows = [t[0] for t in g4_out]

    all_arrays: Dict[str, np.ndarray] = {}
    for seq in (g2_out, g3_out, g4_out):
        for _, arr_d in seq:
            all_arrays.update(arr_d)
    npz_bytes = _pack_deterministic_npz(all_arrays)

    gate1_raw = {
        "first_laws": first_laws,
        "warp_crystal_ode": g1_wc,
        "log_dirichlet_ode": g1_ld,
    }
    raw_bundle = {
        "gate1": gate1_raw,
        "gate2": g2_rows,
        "gate3": g3_rows,
        "gate4": g4_rows,
    }
    verdict_part, summary_part = evaluate_all_gates(raw_bundle)

    verdict_doc = {
        "experiment": "R-J8",
        "slug": "warp_gated_wave_sieve",
        "title": "Self-Timed Warp-Gated Wave-Crystal Capture & End-to-End Anonymous-Graph-to-Unordered-Cavity Prime Sieving",
        "mode": "smoke" if smoke else "confirmatory",
        "git_head_at_run": git_head,
        "git_clean_at_run": git_clean,
        "pre_run_bundle_sha256": bundle_sha,
        "bundle_file_sha256": per_file_sha,
        "raw_arrays_npz_sha256": _sha256_bytes(npz_bytes),
        "verdict": verdict_part["overall_verdict"],
        **verdict_part,
        "summary": summary_part,
    }
    per_world_doc = {
        "gate2_warp_gated_wave_crystal": g2_rows,
        "gate3_end_to_end_two_organ_bridge": g3_rows,
        "gate4_causal_2x2_horizon_and_shift": g4_rows,
    }
    return verdict_doc, gate1_raw, per_world_doc, npz_bytes


def _encode_json(doc: Dict[str, Any]) -> bytes:
    return (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true", help="Execute full locked confirmatory batch (requires clean Git HEAD)")
    ap.add_argument("--verify-replay", action="store_true", help="Re-run confirmatory batch and verify bit-exact SHA-256 match against archived receipts")
    ap.add_argument("--smoke", action="store_true", help="Run DEV_SEEDS dry-run smoke test without writing results/")
    ap.add_argument("--print-bundle-sha", action="store_true", help="Print pre_run_bundle_sha256 and exit")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.print_bundle_sha:
        per_file, bundle_sha = compute_bundle_digests()
        print(json.dumps({"pre_run_bundle_sha256": bundle_sha, "files": per_file}, indent=2, sort_keys=True))
        return

    t0 = time.time()
    if args.smoke:
        verdict_doc, _, _, _ = execute_experiment(workers=args.workers, smoke=True)
        for gname, gres in verdict_doc["gates"].items():
            failed = [k for k, ok in gres["checks"].items() if not ok]
            print(f"  {gname}: pass={gres['pass']} failed_checks={failed}")
        print(
            f"[SMOKE] checks={verdict_doc['checks_passed']}/{verdict_doc['checks_total']} "
            f"gates={verdict_doc['gates_passed']}/{verdict_doc['gates_total']} "
            f"elapsed={time.time() - t0:.1f}s"
        )
        return

    if not (args.confirm or args.verify_replay):
        raise SystemExit("Specify one of --confirm, --verify-replay, --smoke, or --print-bundle-sha")

    git_head, git_clean = _git_status()
    if args.confirm and not git_clean:
        raise RuntimeError("Refusing --confirm on dirty Git working tree; commit clean PIN first!")

    verdict_doc, gate1_raw, per_world_doc, npz_bytes = execute_experiment(workers=args.workers, smoke=False)

    if args.verify_replay:
        archived_verdict = json.loads((RESULTS_DIR / "verdict.json").read_text())
        verdict_cmp = dict(verdict_doc)
        verdict_cmp["git_head_at_run"] = archived_verdict["git_head_at_run"]
        verdict_cmp["git_clean_at_run"] = archived_verdict["git_clean_at_run"]
        expected = {
            "verdict.json": _sha256_bytes(_encode_json(verdict_cmp)),
            "gate1_audit.json": _sha256_bytes(_encode_json(gate1_raw)),
            "per_world.json": _sha256_bytes(_encode_json(per_world_doc)),
            "raw_arrays.npz": _sha256_bytes(npz_bytes),
        }
        for fname, exp_sha in expected.items():
            act_sha = _sha256_file(RESULTS_DIR / fname)
            if act_sha != exp_sha:
                raise RuntimeError(f"Replay SHA-256 mismatch on {fname}: {act_sha} != {exp_sha}")
        if archived_verdict["pre_run_bundle_sha256"] != verdict_doc["pre_run_bundle_sha256"]:
            raise RuntimeError("Locked bundle SHA-256 drifted since confirmatory run!")
        print(
            f"[REPLAY VERIFIED BIT-EXACT] 4/4 archive artifacts match SHA-256 "
            f"(bundle={verdict_doc['pre_run_bundle_sha256'][:16]}..., elapsed={time.time() - t0:.1f}s)"
        )
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    files_to_write = {
        "verdict.json": _encode_json(verdict_doc),
        "gate1_audit.json": _encode_json(gate1_raw),
        "per_world.json": _encode_json(per_world_doc),
        "raw_arrays.npz": npz_bytes,
    }
    manifest_lines: List[str] = []
    for fname in ("verdict.json", "gate1_audit.json", "per_world.json", "raw_arrays.npz"):
        payload = files_to_write[fname]
        (RESULTS_DIR / fname).write_bytes(payload)
        manifest_lines.append(f"{_sha256_bytes(payload)}  {fname}")
    (RESULTS_DIR / "receipts.sha256").write_text("\n".join(manifest_lines) + "\n")
    print(
        f"[CONFIRMATORY COMPLETE] verdict={verdict_doc['verdict']} "
        f"({verdict_doc['gates_passed']}/{verdict_doc['gates_total']} gates, "
        f"{verdict_doc['checks_passed']}/{verdict_doc['checks_total']} checks, "
        f"elapsed={time.time() - t0:.1f}s)"
    )


if __name__ == "__main__":
    main()
