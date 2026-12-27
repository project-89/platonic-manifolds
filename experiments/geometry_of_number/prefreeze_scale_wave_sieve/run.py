"""Confirmatory runner and bit-exact deterministic replay verifier for Experiment R-J10
(prefreeze_scale_wave_sieve: Pre-Freeze Fluid-Phase Channel Balancing, Courant/Rouse Multi-Scale
Wave-Crystal Scaling, and Third-Rung Two-Organ Horizon Expansion)."""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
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

from experiments.geometry_of_number.prefreeze_scale_wave_sieve.physics import (
    LogDirichletCavityParams,
    PrefreezeScaleWaveCrystalParams,
    audit_log_dirichlet_ode,
    audit_prefreeze_rouse_wave_crystal_ode,
    emit_crystal_overtone_wavetrain,
    eval_cavity_euler_on_graph,
    eval_log_dirichlet_chi2_sieve,
    eval_unordered_euler_readout,
    evolve_log_dirichlet_cavity,
    evolve_spatial_cascade_baseline,
    filter_pulses_at_locked_carrier,
    lock_carrier_wave,
    lock_pulse_coherent_resonator_carrier,
    run_conformal_stage1,
    settle_prefreeze_rouse_wave_crystal,
    verify_first_laws,
)
from experiments.geometry_of_number.prefreeze_scale_wave_sieve.score import evaluate_all_gates
from experiments.geometry_of_number.prefreeze_scale_wave_sieve.worlds import (
    DEV_SEEDS,
    GATE1_ANALYTIC_SEED,
    GATE1_LOG_CAVITY_SEEDS,
    GATE1_WARP_CRYSTAL_SEEDS,
    GATE2_PREFREEZE_SEEDS,
    GATE3_E2E_BRIDGE_SEEDS,
    GATE4_THIRD_RUNG_SEEDS,
    W68_SEED_OFFSET,
    W84_SEED_OFFSET,
    assert_disjoint_splits,
    make_e2e_medium_shift_world,
    make_e2e_unordered_cloud_world,
    make_manybody_anonymous_world,
)

RESULTS_DIR = REPO_ROOT / "results" / "geometry_of_number" / "prefreeze_scale_wave_sieve"

BUNDLE_FILES: Tuple[str, ...] = (
    "experiments/geometry_of_number/prefreeze_scale_wave_sieve/PROTOCOL.md",
    "experiments/geometry_of_number/prefreeze_scale_wave_sieve/REPLAY.md",
    "experiments/geometry_of_number/prefreeze_scale_wave_sieve/__init__.py",
    "experiments/geometry_of_number/prefreeze_scale_wave_sieve/worlds.py",
    "experiments/geometry_of_number/prefreeze_scale_wave_sieve/physics.py",
    "experiments/geometry_of_number/prefreeze_scale_wave_sieve/score.py",
    "experiments/geometry_of_number/prefreeze_scale_wave_sieve/run.py",
    "experiments/geometry_of_number/prefreeze_scale_wave_sieve/test_prefreeze_scale_wave_sieve.py",
    "experiments/geometry_of_number/prefreeze_scale_wave_sieve_proof/PrefreezeScaleWaveSieve.lean",
    "experiments/geometry_of_number/prefreeze_scale_wave_sieve_proof/README.md",
    "experiments/geometry_of_number/prefreeze_scale_wave_sieve_proof/check.py",
    "experiments/geometry_of_number/prefreeze_scale_wave_sieve_proof/receipt.json",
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
    digest = hashlib.sha256(f"RJ10:{gate}:{seed}:{tag}".encode("utf-8")).digest()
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


def _run_gate1_wc_worker(task: Tuple[int, int]) -> Dict[str, Any]:
    seed, w_span = task
    w = make_manybody_anonymous_world(seed, W=w_span, frac_lie=0.25, holdout_frac=0.06)
    res = audit_prefreeze_rouse_wave_crystal_ode(
        w.W, w.M_op, w.obs_edges, _sub_seed(seed, "G1WC", f"audit_w{w_span}"), PrefreezeScaleWaveCrystalParams()
    )
    res["seed"] = int(seed)
    return res


def _run_gate1_ld_worker(seed: int) -> Dict[str, Any]:
    wg = make_manybody_anonymous_world(seed, W=56, frac_lie=0.25, holdout_frac=0.06)
    wc = make_e2e_unordered_cloud_world(seed, d_max=53, n_defects=248)
    c_params = PrefreezeScaleWaveCrystalParams(r_batch=8, allow_small_batch=True)
    c_settled = settle_prefreeze_rouse_wave_crystal(
        wg.W, wg.M_op, wg.obs_edges, "prefreeze_rouse_warp_clr", _sub_seed(seed, "G1LD", "crystal"), c_params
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
    params = PrefreezeScaleWaveCrystalParams()
    row: Dict[str, Any] = {
        "seed": int(seed),
        "W": int(w.W),
        "E_obs": int(len(w.obs_edges)),
        "E_held": int(len(w.held_edges)),
    }
    arrays: Dict[str, np.ndarray] = {}

    ode_seed = _sub_seed(seed, "G2", "ode_init")
    # Bit-identical pre-freeze Stage-1 coarse crystal state shared across Stage-2 causal forks!
    s1_pf = run_conformal_stage1(
        w.W, w.M_op, w.obs_edges, "clr", ode_seed, params, use_channel_balance=True, use_prefreeze_rouse=True
    )

    arms = (
        "prefreeze_rouse_warp_clr",
        "rj9_postfreeze_unscaled_clr",
        "ungated_washboard_clr",
        "open_loop_no_backaction_clr",
        "frozen_k",
        "simple_leaky_pos",
        "simple_leaky_ac",
        "repelled_irls_aff",
        "scrambled_k",
    )
    s1_shared_arms = (
        "prefreeze_rouse_warp_clr",
        "ungated_washboard_clr",
        "open_loop_no_backaction_clr",
        "scrambled_k",
    )
    for arm in arms:
        res = settle_prefreeze_rouse_wave_crystal(
            w.W, w.M_op, w.obs_edges, arm, ode_seed, params,
            s1_state=(s1_pf if arm in s1_shared_arms else None),
        )
        k_vec = res["K"]
        r_wave = res["r_wave"]
        sieve = eval_log_dirichlet_chi2_sieve(r_wave, w.perm, w.true_int, n_start=25)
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
        if arm == "prefreeze_rouse_warp_clr":
            arrays[f"g2_{seed}_prefreeze_rouse_r_wave"] = r_wave
            arrays[f"g2_{seed}_prefreeze_rouse_K_edge"] = k_vec
        elif arm == "rj9_postfreeze_unscaled_clr":
            arrays[f"g2_{seed}_rj9_postfreeze_r_wave"] = r_wave
        elif arm == "ungated_washboard_clr":
            arrays[f"g2_{seed}_ungated_r_wave"] = r_wave

    # Paired W = 68 crystal scaling evaluation: Courant/Rouse + pre-freeze vs R-J9 post-freeze/unscaled
    seed68 = seed + W68_SEED_OFFSET
    w68 = make_manybody_anonymous_world(seed68, W=68, frac_lie=0.25, holdout_frac=0.06)
    ode_seed68 = _sub_seed(seed68, "G2W68", "ode_init")
    row["seed_w68"] = int(seed68)

    w68_pairs = (
        ("w68_prefreeze_rouse_clr", "prefreeze_rouse_warp_clr"),
        ("w68_rj9_postfreeze_unscaled_clr", "rj9_postfreeze_unscaled_clr"),
    )
    for out_prefix, phys_arm in w68_pairs:
        res68 = settle_prefreeze_rouse_wave_crystal(
            w68.W, w68.M_op, w68.obs_edges, phys_arm, ode_seed68, params
        )
        k68 = res68["K"]
        rw68 = res68["r_wave"]
        sv68 = eval_log_dirichlet_chi2_sieve(rw68, w68.perm, w68.true_int, n_start=35)
        l68 = _auroc_pos_neg(k68[~w68.is_lie], k68[w68.is_lie])
        h68 = _eval_held_edges(res68["x"], res68["lam"], res68["bt"], w68.held_edges)

        row[f"{out_prefix}_lie_auroc"] = float(l68)
        row[f"{out_prefix}_held_edge_acc"] = float(h68)
        row[f"{out_prefix}_n_mult"] = float(res68["n_mult"])
        row[f"{out_prefix}_max_add_lam"] = float(res68["max_add_lam"])
        row[f"{out_prefix}_G_cap_final"] = float(res68["G_cap_final"])
        row[f"{out_prefix}_t_ignite"] = float(res68["t_ignite"])
        for k, v in sv68.items():
            row[f"{out_prefix}_{k}"] = float(v)
        if out_prefix == "w68_prefreeze_rouse_clr":
            arrays[f"g2_{seed}_w68_prefreeze_rouse_r_wave"] = rw68

    return row, arrays


def _run_gate3_worker(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    wg = make_manybody_anonymous_world(seed, W=56, frac_lie=0.25, holdout_frac=0.06)
    wc = make_e2e_unordered_cloud_world(seed, d_max=53, n_defects=248)
    c_params = PrefreezeScaleWaveCrystalParams()
    cav_params = LogDirichletCavityParams()

    row: Dict[str, Any] = {
        "seed": int(seed),
        "lam0": float(wc.lam0),
        "omega_true": float(wc.omega_true),
    }

    om_cloud_clr, _ = lock_carrier_wave(wc.tubes, mode="clr", params=cav_params)
    om_cloud_sim, _ = lock_carrier_wave(wc.tubes, mode="simple", params=cav_params)
    row["cloud_carrier_rel_err"] = float(abs(om_cloud_clr - wc.omega_true) / wc.omega_true)
    lam_est_clr = (2.0 * math.pi) / om_cloud_clr
    lam_est_sim = (2.0 * math.pi) / om_cloud_sim

    ode_seed = _sub_seed(seed, "G3", "organ1_init")
    p_seed = _sub_seed(seed, "G3", "wavetrain")
    s1_pf = run_conformal_stage1(
        wg.W, wg.M_op, wg.obs_edges, "clr", ode_seed, c_params, use_channel_balance=True, use_prefreeze_rouse=True
    )

    c_pf = settle_prefreeze_rouse_wave_crystal(
        wg.W, wg.M_op, wg.obs_edges, "prefreeze_rouse_warp_clr", ode_seed, c_params, s1_state=s1_pf
    )
    c_rj9 = settle_prefreeze_rouse_wave_crystal(
        wg.W, wg.M_op, wg.obs_edges, "rj9_postfreeze_unscaled_clr", ode_seed, c_params
    )
    c_ug = settle_prefreeze_rouse_wave_crystal(
        wg.W, wg.M_op, wg.obs_edges, "ungated_washboard_clr", ode_seed, c_params, s1_state=s1_pf
    )
    c_ol = settle_prefreeze_rouse_wave_crystal(
        wg.W, wg.M_op, wg.obs_edges, "open_loop_no_backaction_clr", ode_seed, c_params, s1_state=s1_pf
    )
    c_ir = settle_prefreeze_rouse_wave_crystal(
        wg.W, wg.M_op, wg.obs_edges, "repelled_irls_aff", ode_seed, c_params
    )

    p_pf = emit_crystal_overtone_wavetrain(c_pf["r_wave"], lam_est_clr, wc.lam_rival, p_seed)
    pk_pf = filter_pulses_at_locked_carrier(p_pf, om_cloud_clr, mode="clr", params=cav_params)
    kv_pf, psi_max = evolve_log_dirichlet_cavity(wc.tubes, p_pf, pk_pf, om_cloud_clr, "clr", True, None, cav_params)
    row["e2e_prefreeze_rouse_clr_max_psi_abs"] = float(psi_max)

    kv_nomb, _ = evolve_log_dirichlet_cavity(wc.tubes, p_pf, pk_pf, om_cloud_clr, "clr", False, None, cav_params)
    kv_spat = evolve_spatial_cascade_baseline(wc.tubes, p_pf, pk_pf, om_cloud_clr, False, None, cav_params)

    p_pf_sim = emit_crystal_overtone_wavetrain(c_pf["r_wave"], lam_est_sim, wc.lam_rival, p_seed)
    pk_sim = filter_pulses_at_locked_carrier(p_pf_sim, om_cloud_sim, mode="simple", params=cav_params)
    kv_spos, _ = evolve_log_dirichlet_cavity(wc.tubes, p_pf_sim, pk_sim, om_cloud_sim, "simple_pos", True, None, cav_params)

    def _run_organ2_clr(r_wave_arm: np.ndarray) -> np.ndarray:
        pa = emit_crystal_overtone_wavetrain(r_wave_arm, lam_est_clr, wc.lam_rival, p_seed)
        pka = filter_pulses_at_locked_carrier(pa, om_cloud_clr, mode="clr", params=cav_params)
        kva, _ = evolve_log_dirichlet_cavity(wc.tubes, pa, pka, om_cloud_clr, "clr", True, None, cav_params)
        return kva

    kv_rj9 = _run_organ2_clr(c_rj9["r_wave"])
    kv_ug = _run_organ2_clr(c_ug["r_wave"])
    kv_ol = _run_organ2_clr(c_ol["r_wave"])
    kv_ir = _run_organ2_clr(c_ir["r_wave"])

    e2e_arms = (
        ("e2e_prefreeze_rouse_clr", om_cloud_clr, kv_pf, c_pf["r_wave"]),
        ("e2e_rj9_postfreeze_clr", om_cloud_clr, kv_rj9, c_rj9["r_wave"]),
        ("e2e_ungated_washboard_clr", om_cloud_clr, kv_ug, c_ug["r_wave"]),
        ("e2e_open_loop_clr", om_cloud_clr, kv_ol, c_ol["r_wave"]),
        ("e2e_repelled_irls_clr", om_cloud_clr, kv_ir, c_ir["r_wave"]),
        ("e2e_shuffled_spatial_clr", om_cloud_clr, kv_spat, c_pf["r_wave"]),
        ("e2e_no_multibounce_clr", om_cloud_clr, kv_nomb, c_pf["r_wave"]),
        ("e2e_log_simple_leaky_pos", om_cloud_sim, kv_spos, c_pf["r_wave"]),
    )
    for name, om_used, kv, rw in e2e_arms:
        ev = eval_unordered_euler_readout(
            wc.tubes, kv, om_used, wc.is_prime_tube, wc.d_max,
            wc.prime_4d_pulses, wc.smooth53_4d_pulses, wc.hard53_4d_pulses,
            wc.band_71_83_comp_pulses, wc.band_71_83_prime_pulses,
            wc.band_89_rough_pulses, wc.band_89_prime_pulses,
            params=cav_params,
        )
        gp_auc = eval_cavity_euler_on_graph(wc.tubes, kv, om_used, rw, wg.perm, 25, cav_params)
        e2e_score = 0.5 * (ev["selectivity"] + 0.5 * (ev["euler_4d_hard_auroc"] + gp_auc))
        for k, v in ev.items():
            row[f"{name}_{k}"] = float(v)
        row[f"{name}_graph_euler_auroc"] = float(gp_auc)
        row[f"{name}_e2e_score"] = float(e2e_score)

    return row, {
        f"g3_{seed}_e2e_prefreeze_rouse_K": kv_pf,
        f"g3_{seed}_e2e_rj9_postfreeze_K": kv_rj9,
    }


def _run_gate4_worker(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    c_params = PrefreezeScaleWaveCrystalParams()
    cav_shift_p = LogDirichletCavityParams()
    cav_hor_p = replace(
        cav_shift_p,
        gamma_max_dir=1600.0,
        n_freq_dir=1536,
        gamma_max_euler=42000.0,
        dgamma_euler=0.50,
        sigma_bw_euler=15500.0,
    )
    seed68 = seed + W68_SEED_OFFSET
    seed84 = seed + W84_SEED_OFFSET
    row: Dict[str, Any] = {
        "seed": int(seed),
        "seed_w68": int(seed68),
        "seed_w84": int(seed84),
    }

    # 1. Organ-1 W = 68 & W = 84 Crystal Scaling (Courant/Rouse vs R-J9 post-freeze/unscaled at matched r_batch = 36)
    w68 = make_manybody_anonymous_world(seed68, W=68, frac_lie=0.25, holdout_frac=0.06)
    w84 = make_manybody_anonymous_world(seed84, W=84, frac_lie=0.25, holdout_frac=0.06)

    c68 = settle_prefreeze_rouse_wave_crystal(
        w68.W, w68.M_op, w68.obs_edges, "prefreeze_rouse_warp_clr", _sub_seed(seed, "G4", "c68"), c_params
    )
    sv68 = eval_log_dirichlet_chi2_sieve(c68["r_wave"], w68.perm, w68.true_int, n_start=35)
    row["w68_crystal_log_prime_auroc"] = float(sv68["log_prime_auroc"])
    row["w68_crystal_med_dr"] = float(sv68["med_dr"])

    c84_seed = _sub_seed(seed, "G4", "c84")
    c84 = settle_prefreeze_rouse_wave_crystal(
        w84.W, w84.M_op, w84.obs_edges, "prefreeze_rouse_warp_clr", c84_seed, c_params
    )
    c84_rj9 = settle_prefreeze_rouse_wave_crystal(
        w84.W, w84.M_op, w84.obs_edges, "rj9_postfreeze_unscaled_clr", c84_seed, c_params
    )
    for out_prefix, res84 in (
        ("w84_prefreeze_rouse_clr", c84),
        ("w84_rj9_postfreeze_unscaled_clr", c84_rj9),
    ):
        k84 = res84["K"]
        rw84 = res84["r_wave"]
        sv84 = eval_log_dirichlet_chi2_sieve(rw84, w84.perm, w84.true_int, n_start=43)
        l84 = _auroc_pos_neg(k84[~w84.is_lie], k84[w84.is_lie])
        h84 = _eval_held_edges(res84["x"], res84["lam"], res84["bt"], w84.held_edges)
        row[f"{out_prefix}_lie_auroc"] = float(l84)
        row[f"{out_prefix}_held_edge_acc"] = float(h84)
        row[f"{out_prefix}_n_mult"] = float(res84["n_mult"])
        row[f"{out_prefix}_max_add_lam"] = float(res84["max_add_lam"])
        row[f"{out_prefix}_G_cap_final"] = float(res84["G_cap_final"])
        row[f"{out_prefix}_t_ignite"] = float(res84["t_ignite"])
        for k, v in sv84.items():
            row[f"{out_prefix}_{k}"] = float(v)

    # 2. Sub-panel 4A: Third-Rung 2 x 2 Causal Horizon Matrix ((W = 68 vs 84) x (D_max = 67 [360] vs 83 [420]))
    cloud67 = make_e2e_unordered_cloud_world(seed, d_max=67, n_defects=294)
    cloud83 = make_e2e_unordered_cloud_world(seed, d_max=83, n_defects=338)
    om67, _ = lock_carrier_wave(cloud67.tubes, mode="clr", params=cav_hor_p)
    om83, _ = lock_carrier_wave(cloud83.tubes, mode="clr", params=cav_hor_p)
    lam67 = (2.0 * math.pi) / om67
    lam83 = (2.0 * math.pi) / om83

    cells = (
        ("e2e_w68_d67", "e2e_w68_d67", c68["r_wave"], cloud67, om67, lam67, 5500.0, 2400, 1600),
        ("e2e_w68_d83_mismatch", "e2e_w68_d83_mismatch", c68["r_wave"], cloud83, om83, lam83, 7600.0, 3000, 2000),
        ("e2e_w84_d67_mismatch", "e2e_w84_d67_mismatch", c84["r_wave"], cloud67, om67, lam67, 5500.0, 2400, 1600),
        ("e2e_w84_d83", "e2e_w84_d83", c84["r_wave"], cloud83, om83, lam83, 7600.0, 3000, 2000),
        ("e2e_w84_d83_rj9_unscaled", "e2e_w84_d83", c84_rj9["r_wave"], cloud83, om83, lam83, 7600.0, 3000, 2000),
    )
    kv_84_83 = np.zeros(1, dtype=np.float64)
    for cell_name, seed_tag, rw, cld, om_c, lam_c, r_hor, n_tr, n_rv in cells:
        p_cell = emit_crystal_overtone_wavetrain(
            rw, lam_c, cld.lam_rival, _sub_seed(seed, "G4H", seed_tag),
            r_horizon=r_hor, n_true_pulses=n_tr, n_rival_pulses=n_rv,
        )
        pk_cell = filter_pulses_at_locked_carrier(p_cell, om_c, mode="clr", params=cav_hor_p)
        kv_cell, _ = evolve_log_dirichlet_cavity(cld.tubes, p_cell, pk_cell, om_c, "clr", True, None, cav_hor_p)
        if cell_name == "e2e_w84_d83":
            kv_84_83 = kv_cell
        ev_c = eval_unordered_euler_readout(
            cld.tubes, kv_cell, om_c, cld.is_prime_tube, cld.d_max,
            cld.prime_4d_pulses, cld.smooth53_4d_pulses, cld.hard53_4d_pulses,
            cld.band_71_83_comp_pulses, cld.band_71_83_prime_pulses,
            cld.band_89_rough_pulses, cld.band_89_prime_pulses,
            params=cav_hor_p,
        )
        row[f"{cell_name}_ap_purity"] = float(ev_c["ap_purity"])
        row[f"{cell_name}_basis_f1"] = float(ev_c["basis_f1"])
        row[f"{cell_name}_band_71_83_auroc"] = float(ev_c["band_71_83_auroc"])
        row[f"{cell_name}_band_89_rough_auroc"] = float(ev_c["band_89_rough_auroc"])

    # 3. Sub-panel 4B: High-Span Resonator-Anchored Medium Shift (W = 68 -> D_max = 53 [364 tubes], lam1 -> 1.37*lam1)
    sw = make_e2e_medium_shift_world(seed, d_max=53)
    row["lam1"] = float(sw.lam1)
    row["lam2"] = float(sw.lam2)

    ep1_pseed = _sub_seed(seed, "G4S", "ep1")
    ep2_pseed = _sub_seed(seed, "G4S", "ep2")
    p_ep1 = emit_crystal_overtone_wavetrain(c68["r_wave"], sw.lam1, sw.lam_rival1, ep1_pseed, r_horizon=4200.0)
    p_ep2 = emit_crystal_overtone_wavetrain(c68["r_wave"], sw.lam2, sw.lam_rival2, ep2_pseed, r_horizon=4200.0)

    om1_res, pk1_res = lock_pulse_coherent_resonator_carrier(p_ep1, sw.tubes, mode="clr", params=cav_shift_p)
    om2_res, pk2_res = lock_pulse_coherent_resonator_carrier(p_ep2, sw.tubes, mode="clr", params=cav_shift_p)
    row["e2e_shift_resonator_carrier_rel_err"] = float(
        max(abs(om1_res - sw.omega1_true) / sw.omega1_true, abs(om2_res - sw.omega2_true) / sw.omega2_true)
    )

    om1_wt, pk1_wt = lock_carrier_wave(p_ep1, mode="clr", params=cav_shift_p)
    om2_wt, pk2_wt = lock_carrier_wave(p_ep2, mode="clr", params=cav_shift_p)
    row["e2e_shift_wavetrain_rj8_carrier_rel_err"] = float(
        max(abs(om1_wt - sw.omega1_true) / sw.omega1_true, abs(om2_wt - sw.omega2_true) / sw.omega2_true)
    )

    k1_res, _ = evolve_log_dirichlet_cavity(
        sw.tubes, p_ep1, pk1_res, om1_res, "clr", True, None, cav_shift_p, steps_override=cav_shift_p.steps_shift_ep1
    )
    k2_res, _ = evolve_log_dirichlet_cavity(
        sw.tubes, p_ep2, pk2_res, om2_res, "clr", True, k1_res, cav_shift_p, steps_override=cav_shift_p.steps_shift_ep2
    )

    k1_wt, _ = evolve_log_dirichlet_cavity(
        sw.tubes, p_ep1, pk1_wt, om1_wt, "clr", True, None, cav_shift_p, steps_override=cav_shift_p.steps_shift_ep1
    )
    k2_wt, _ = evolve_log_dirichlet_cavity(
        sw.tubes, p_ep2, pk2_wt, om2_wt, "clr", True, k1_wt, cav_shift_p, steps_override=cav_shift_p.steps_shift_ep2
    )

    k1_un, _ = evolve_log_dirichlet_cavity(
        sw.tubes, p_ep1, pk1_res, om1_res, "clr_unshifted", True, None, cav_shift_p, steps_override=cav_shift_p.steps_shift_ep1
    )
    k2_un, _ = evolve_log_dirichlet_cavity(
        sw.tubes, p_ep2, pk2_res, om2_res, "clr_unshifted", True, k1_un, cav_shift_p, steps_override=cav_shift_p.steps_shift_ep2
    )

    k1_sp = evolve_spatial_cascade_baseline(
        sw.tubes, p_ep1, pk1_res, om1_res, False, None, cav_shift_p, cav_shift_p.dt_cav, cav_shift_p.steps_shift_ep1
    )
    k2_sp = evolve_spatial_cascade_baseline(
        sw.tubes, p_ep2, pk2_res, om2_res, False, k1_sp, cav_shift_p, cav_shift_p.dt_cav, cav_shift_p.steps_shift_ep2
    )

    # Controlled +0.6% Organ-1 crystal scale-tilt drift-immunity fork (matched wave-train seeds)
    r_tilted = 1.006 * c68["r_wave"]
    p_ep1_tilt = emit_crystal_overtone_wavetrain(r_tilted, sw.lam1, sw.lam_rival1, ep1_pseed, r_horizon=4200.0)
    p_ep2_tilt = emit_crystal_overtone_wavetrain(r_tilted, sw.lam2, sw.lam_rival2, ep2_pseed, r_horizon=4200.0)

    om1_tr, pk1_tr = lock_pulse_coherent_resonator_carrier(p_ep1_tilt, sw.tubes, mode="clr", params=cav_shift_p)
    om2_tr, pk2_tr = lock_pulse_coherent_resonator_carrier(p_ep2_tilt, sw.tubes, mode="clr", params=cav_shift_p)
    k1_tr, _ = evolve_log_dirichlet_cavity(
        sw.tubes, p_ep1_tilt, pk1_tr, om1_tr, "clr", True, None, cav_shift_p, steps_override=cav_shift_p.steps_shift_ep1
    )
    k2_tr, _ = evolve_log_dirichlet_cavity(
        sw.tubes, p_ep2_tilt, pk2_tr, om2_tr, "clr", True, k1_tr, cav_shift_p, steps_override=cav_shift_p.steps_shift_ep2
    )

    om1_tw, pk1_tw = lock_carrier_wave(p_ep1_tilt, mode="clr", params=cav_shift_p)
    om2_tw, pk2_tw = lock_carrier_wave(p_ep2_tilt, mode="clr", params=cav_shift_p)
    k1_tw, _ = evolve_log_dirichlet_cavity(
        sw.tubes, p_ep1_tilt, pk1_tw, om1_tw, "clr", True, None, cav_shift_p, steps_override=cav_shift_p.steps_shift_ep1
    )
    k2_tw, _ = evolve_log_dirichlet_cavity(
        sw.tubes, p_ep2_tilt, pk2_tw, om2_tw, "clr", True, k1_tw, cav_shift_p, steps_override=cav_shift_p.steps_shift_ep2
    )

    shift_arms = (
        ("e2e_shift_resonator_clr", om2_res, k2_res),
        ("e2e_shift_wavetrain_only_rj8_clr", om2_wt, k2_wt),
        ("e2e_shift_unshifted_clr", om2_res, k2_un),
        ("e2e_shift_frozen_ep1", om1_res, k1_res),
        ("e2e_shift_shuffled_spatial_clr", om2_res, k2_sp),
        ("e2e_shift_tilted_resonator_clr", om2_tr, k2_tr),
        ("e2e_shift_tilted_wavetrain_rj8_clr", om2_tw, k2_tw),
    )
    for s_name, om_u, kv_u in shift_arms:
        ev_s = eval_unordered_euler_readout(
            sw.tubes, kv_u, om_u, sw.is_ep2_prime, sw.d_max,
            sw.prime_pulses, sw.smooth_comp_pulses, sw.hard_smooth_pulses,
            params=cav_shift_p,
        )
        row[f"{s_name}_ep2_ap_purity"] = float(ev_s["ap_purity"])
        row[f"{s_name}_ep2_basis_f1"] = float(ev_s["basis_f1"])
        row[f"{s_name}_ep2_euler_smooth_auroc"] = float(ev_s["euler_4d_smooth_auroc"])
        row[f"{s_name}_ep2_euler_hard_auroc"] = float(ev_s["euler_4d_hard_auroc"])

    return row, {
        f"g4_{seed}_w84_prefreeze_rouse_r_wave": c84["r_wave"],
        f"g4_{seed}_w84_rj9_unscaled_r_wave": c84_rj9["r_wave"],
        f"g4_{seed}_w84_d83_K": kv_84_83,
        f"g4_{seed}_e2e_shift_resonator_K": k2_res,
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

    # Strictly preserve sealed >= 1700000 confirmatory worlds unopened during --smoke!
    # Audit ALL THREE crystal scales (W = 56, 68, 84) in Gate 1 across both --smoke and --confirm!
    analytic_seed = DEV_SEEDS[0] if smoke else GATE1_ANALYTIC_SEED
    g1_wc_tasks: List[Tuple[int, int]] = (
        [
            (DEV_SEEDS[1], 56),
            (DEV_SEEDS[2] + W68_SEED_OFFSET, 68),
            (DEV_SEEDS[3] + W84_SEED_OFFSET, 84),
        ]
        if smoke
        else [
            (GATE1_WARP_CRYSTAL_SEEDS[0], 56),
            (GATE1_WARP_CRYSTAL_SEEDS[1], 68),
            (GATE1_WARP_CRYSTAL_SEEDS[2], 84),
        ]
    )
    g1_ld_seeds = DEV_SEEDS[4:5] if smoke else GATE1_LOG_CAVITY_SEEDS
    g2_seeds = DEV_SEEDS[:12] if smoke else GATE2_PREFREEZE_SEEDS
    g3_seeds = DEV_SEEDS[6:18] if smoke else GATE3_E2E_BRIDGE_SEEDS
    g4_seeds = DEV_SEEDS[12:20] if smoke else GATE4_THIRD_RUNG_SEEDS

    first_laws = verify_first_laws(analytic_seed)

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            # Submit longest tasks (Gate 4, then Gate 2, Gate 3, Gate 1) first to avoid straggler tails!
            f_g4 = [ex.submit(_run_gate4_worker, s) for s in g4_seeds]
            f_g2 = [ex.submit(_run_gate2_worker, s) for s in g2_seeds]
            f_g3 = [ex.submit(_run_gate3_worker, s) for s in g3_seeds]
            f_wc = [ex.submit(_run_gate1_wc_worker, t) for t in g1_wc_tasks]
            f_ld = [ex.submit(_run_gate1_ld_worker, s) for s in g1_ld_seeds]
            g1_wc = [f.result() for f in f_wc]
            g1_ld = [f.result() for f in f_ld]
            g2_out = [f.result() for f in f_g2]
            g3_out = [f.result() for f in f_g3]
            g4_out = [f.result() for f in f_g4]
    else:
        g1_wc = [_run_gate1_wc_worker(t) for t in g1_wc_tasks]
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
        "experiment": "R-J10",
        "slug": "prefreeze_scale_wave_sieve",
        "title": "Pre-Freeze Fluid-Phase Channel Balancing, Courant/Rouse Multi-Scale Wave-Crystal Scaling, and Third-Rung Two-Organ Horizon Expansion",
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
        "gate2_prefreeze_channel_balance_and_w68_rouse": g2_rows,
        "gate3_end_to_end_two_organ_bridge": g3_rows,
        "gate4_third_rung_w84_d83_horizon_and_shift": g4_rows,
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
