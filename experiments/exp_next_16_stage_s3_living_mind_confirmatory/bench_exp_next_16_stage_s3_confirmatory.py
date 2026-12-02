#!/usr/bin/env python3
"""
Process 2 Pure-Physics CPU64 Confirmatory Benchmark for `EXP-NEXT-16` (`CONV-022`):
Soft Cross-Company Coherence-Gated Pooling & Stressed Confirmatory `Stage S3` Living Mind Transplant.

Strict Zero-AI / Zero-NN / Pure Physics & Geometry:
  - ZERO PyTorch / MLX / JAX / Transformers / scikit-learn / backprop / SGD (`zero_ml_imports == True`).
  - Strictly READ-ONLY import of `Foundation`'s calibrated `d433_body.py` (`LivingMindS2Body`,
    `MetriplecticGaugeWire`, `S2BodyConfig`) — ZERO writes and ZERO `__pycache__` in `../foundation/`.
  - Strictly ZERO ground-truth labels in harvesting, donor gating, sector discovery, or prose gating.
  - Strictly ZERO `argmax` inside physical `LivingMindS2Body` recall OR candidate WTA decision!
  - Strict 10-file non-null SHA-256 lock chain + `0` cross-process parser mismatches across `1,800` records.

Four Pre-Registered Holm-3 Families (`12` Hypotheses, Exact 2^20 Paired Wilcoxon, alpha = 0.05):
  - Fam 1: Soft Coherence-Gated Cross-Company Pooling (`power=0.5, abs=0.30, rel=0.45`) on 4 real models
           + 8-donor Byzantine/Poison stress test (`H1a`, `H1b`, `H1c`).
  - Fam 2: Stressed Live `LivingMindS2Body` Transplant (`M_fast=24`, `18/24` crowding, `20 deg` recall noise,
           100% Zero-`argmax` Physical `C0` Candidate WTA) (`H2a`, `H2b`, `H2c`).
  - Fam 3: Deep Multi-Level Stacked Interruptions (`depth = 1..3`, ZERO Python stack) + `25%` FP outer
           writes + `R3` Bit-Exact Mid-Thought Depth-3 Reboot (`H3a`, `H3b`, `H3c`).
  - Fam 4: Noisy `25%`-Error Raw-Prose `CC_dirJW_p0.5` Filler Gate inside `LivingMindS2Body` across
           `400` unseen paraphrased `512-1,024`-clause stories (`H4a`, `H4b`, `H4c`).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Hashable, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np

# Portable paths strictly relative to platonic-manifolds & sibling foundation (read-only)
SCRIPT_DIR = Path(__file__).resolve().parent
PM_ROOT = SCRIPT_DIR.parents[1]
CL_ROOT = PM_ROOT.parent
EXP15_DIR = PM_ROOT / "experiments" / "exp_next_15_multimodel_harvesting"
D433_DIR = (
    CL_ROOT
    / "foundation"
    / "experiments"
    / "lm_core"
    / "organism"
    / "studies"
    / "d433_stage_s1b_s2_metriplectic_dual_task_nonabelian"
)
CACHE_DIR = SCRIPT_DIR / "cache"
PREREG_MD = SCRIPT_DIR / "PREREGISTRATION_EXP_NEXT_16_EXEC.md"
COLLECTOR_PY = SCRIPT_DIR / "collect_exp_next_16_traces.py"
BENCH_PY = SCRIPT_DIR / "bench_exp_next_16_stage_s3_confirmatory.py"
TRANSPLANT_MOD_PY = PM_ROOT / "zero_nn" / "living_mind_organ_transplant.py"
D433_BODY_PY = D433_DIR / "d433_body.py"
PINNED_D433_BODY_SHA256_PREFIX = "56193cd21d89214a"
OUT_JSON_REAL = PM_ROOT / "results" / "exp_next_16_stage_s3_living_mind_results.json"


def _snapshot_dir(root: Path) -> Tuple[Tuple[str, int, int], ...]:
    """Read-only snapshot of all recursive files `(rel_path, size, mtime_ns)` for zero-write auditing."""
    entries: List[Tuple[str, int, int]] = []
    if root.is_dir():
        for p in sorted(root.rglob("*")):
            if p.is_file():
                st = p.stat()
                entries.append((str(p.relative_to(root)), int(st.st_size), int(st.st_mtime_ns)))
    return tuple(entries)


_D433_SNAPSHOT_BEFORE = _snapshot_dir(D433_DIR)

for _p in (str(PM_ROOT), str(EXP15_DIR), str(D433_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Strictly read-only import of Foundation's calibrated d433 Living Mind body
from d433_body import LivingMindS2Body, MetriplecticGaugeWire, S2BodyConfig  # noqa: E402

# Pure-physics Zero-NN v0.11.0 & EXP-NEXT-15 unsupervised routing / statistical utilities
import bench_exp_next_15_multimodel_harvesting as exp15  # noqa: E402
import zero_nn  # noqa: E402
from zero_nn.living_mind_organ_transplant import (  # noqa: E402
    apply_angular_cue_noise,
    build_train_whitened_timecell_keys,
    embed_o_to_so_ambient,
    embed_vec_to_ambient_sphere,
    harvest_soft_gated_multimodel_bundle,
    physical_c0_candidate_wta_decision,
)
from zero_nn.multimodel_geometric_harvesting import (  # noqa: E402
    discover_prose_gauge_operators,
    harvest_multimodel_geometric_bundle,
)
from zero_nn.procrustes_gauge import real_schur_torus_basis  # noqa: E402
from zero_nn.trace_manifold_transfer import (  # noqa: E402
    fit_abelian_step_bank,
    rollout_associative_step_chain,
)

# Locked Pre-Registered Constants (ZERO tuning on seed=16000)
SEED_EXP16 = 16000
DONOR_NAMES = ["qwen3_4b", "phi4_mini", "gemma3_4b", "qwen3_06b"]
BYZ_DONOR_NAMES = [
    "byz_lazy_identity_1",
    "byz_lazy_identity_2",
    "byz_lazy_identity_3",
    "byz_constant_collapse_1",
]
FIBER_DIM = 24
AMBIENT_DIM = 64
CC_STEPS = 80
SHRINK_LAMBDA = 0.0
PRIOR_STRENGTH = 2.0
SOFT_POWER = 0.5
ABS_COH_FLOOR = 0.30
REL_COH_FLOOR = 0.45
SHARP_POWER = 4.0
MIN_TAU = 0.01
RECALL_NOISE_DEG = 20.0
WTA_N_STEPS = 160
WTA_G_RECALL = 20.0
WTA_MU_RECALL = 0.60
WTA_DRIVE_POWER = 4.0
WTA_WIN_THRESH = 0.80
PROSE_N_FOLDS = 20
PROSE_ACTION_NOISE_ETA = 0.25
FORBIDDEN_ML_MODULES = ("torch", "mlx", "mlx_lm", "transformers", "jax", "sklearn", "tensorflow", "flax")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_rev_parse(repo_dir: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()


def git_is_dirty(repo_dir: Path) -> bool:
    out = subprocess.check_output(["git", "-C", str(repo_dir), "status", "--porcelain"], text=True).strip()
    return len(out) > 0


def _unit_vec(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).ravel()
    n = float(np.linalg.norm(arr))
    return arr / n if n > eps else np.zeros_like(arr)


def _row_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, eps)


def load_traces_by_pid(path: Path) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                out[int(rec["problem_id"])] = rec
    return out


def verify_zero_argmax_in_wta_ast() -> bool:
    src = inspect.getsource(physical_c0_candidate_wta_decision)
    tree = ast.parse(src)
    forbidden = {"argmax", "argmin", "argsort", "argpartition", "sorted", "max", "min"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in forbidden:
                return False
            if isinstance(node.func, ast.Attribute) and node.func.attr in forbidden:
                return False
    return True


def dock_bundle_into_so64_wire(
    bundle: Dict[str, Any],
    *,
    is_abelian_control: bool = False,
) -> MetriplecticGaugeWire:
    """
    Isometrically dock `bundle['bank']['R_sectors']` (`O(24)`, row-vector convention `z @ R`)
    into ONE `SO(64)` `MetriplecticGaugeWire` (column-vector convention `R.T @ z`), with exact
    parity padding `det(R_64) == +1.0`.
    """
    R_sec = bundle["bank"]["R_sectors"]
    n_sec, n_mv, d, _ = R_sec.shape
    op_matrices: Dict[int, np.ndarray] = {}
    for s_idx in range(n_sec):
        for m_id in range(n_mv):
            op_id = int(s_idx) * 100 + int(m_id)
            op_matrices[op_id] = embed_o_to_so_ambient(R_sec[s_idx, m_id].T, dim_target=AMBIENT_DIM)
    return MetriplecticGaugeWire(
        dim=AMBIENT_DIM,
        op_matrices=op_matrices,
        dof_per_op=d * (d - 1) // 2,
        is_abelian_control=is_abelian_control,
    )


def build_byzantine_donor_observables(
    ref_obs: Dict[str, Any],
    shared_init: Dict[int, List[Hashable]],
) -> Dict[str, Dict[str, Any]]:
    """
    Construct 4 deterministic broken black-box donors with IDENTICAL step/path/loop counts as
    real donors (zero access to ground-truth labels — strictly using observed sector state alphabets):
      1. `byz_lazy_identity_{1,2,3}`: lazy echo donors repeating input state unchanged (`dst = src`, `R = I`).
      2. `byz_constant_collapse_1`: emits a single constant state per sector on every step.
    """
    alphabets: Dict[int, List[Hashable]] = {}
    for s in range(3):
        syms = set(shared_init.get(s, []))
        for sec, _m, src, dst in ref_obs["transitions"]:
            if int(sec) == s:
                syms.add(src)
                syms.add(dst)
        alphabets[s] = sorted(syms, key=repr)

    out: Dict[str, Dict[str, Any]] = {}
    for bname in BYZ_DONOR_NAMES:
        is_const = bname.startswith("byz_constant")
        b_trans: List[Tuple[int, int, Hashable, Hashable]] = []
        b_paths: List[Tuple[int, int, int, Hashable, Hashable]] = []
        b_loops: List[Tuple[int, List[int], Hashable]] = []
        for sec, m, src, _dst in ref_obs["transitions"]:
            s = int(sec)
            dst_b = alphabets[s][0] if is_const else src
            b_trans.append((s, int(m), src, dst_b))
        for sec, m1, m2, src, _dst in ref_obs["paths_2step"]:
            s = int(sec)
            dst_b = alphabets[s][0] if is_const else src
            b_paths.append((s, int(m1), int(m2), src, dst_b))
        for sec, mseq, src in ref_obs["closed_loops"]:
            s = int(sec)
            b_loops.append((s, list(mseq), alphabets[s][0] if is_const else src))
        out[bname] = {
            "transitions": b_trans,
            "paths_2step": b_paths,
            "closed_loops": b_loops,
            "init_symbols": shared_init,
            "expected_steps": ref_obs["expected_steps"],
        }
    return out


def run_family1_soft_gated_pooling(
    train_probs: Sequence[Dict[str, Any]],
    test_probs: Sequence[Dict[str, Any]],
    traces_by_donor: Dict[str, Dict[int, Dict[str, Any]]],
    routing: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Family 1: Soft Coherence-Gated Cross-Company Pooling (`power=0.5, abs=0.30, rel=0.45`) on
    the 4 real models (`Qwen3-4B`, `Phi-4-mini`, `Gemma-3-4B`, `Qwen3-0.6B`) + 8-donor Byzantine test.
    """
    t0 = time.perf_counter()
    pid_to_sec = routing["pid_to_sec"]
    pid_to_moves = routing["pid_to_moves"]
    sec_cents = routing["sector_centroids"]
    X_te = routing["X_test"]

    obs_tr = {
        dn: exp15.extract_donor_observables(train_probs, traces_by_donor[dn], pid_to_sec, pid_to_moves)
        for dn in DONOR_NAMES
    }
    shared_init = {s: sorted(set().union(*(obs_tr[dn]["init_symbols"][s] for dn in DONOR_NAMES)), key=repr) for s in range(3)}
    exp_steps = obs_tr[DONOR_NAMES[0]]["expected_steps"]

    # 1. Soft Coherence-Gated 4-Real-Model Pool (primary!)
    soft4 = harvest_soft_gated_multimodel_bundle(
        {dn: obs_tr[dn]["transitions"] for dn in DONOR_NAMES},
        n_sectors=3,
        n_moves=4,
        expected_steps_by_sector=exp_steps,
        donor_paths_2step={dn: obs_tr[dn]["paths_2step"] for dn in DONOR_NAMES},
        donor_closed_loops={dn: obs_tr[dn]["closed_loops"] for dn in DONOR_NAMES},
        sector_init_symbols=shared_init,
        centroids=sec_cents,
        fiber_dim=FIBER_DIM,
        cc_steps=CC_STEPS,
        shrink_lambda=SHRINK_LAMBDA,
        prior_strength=PRIOR_STRENGTH,
        power=SOFT_POWER,
        abs_coherence_floor=ABS_COH_FLOOR,
        rel_coherence_floor=REL_COH_FLOOR,
        min_tau=MIN_TAU,
        seed=16101,
    )

    # 2. Winner Mosaic & Sharp p=4 & Raw Equal Pool on the 4 real models
    harv_sharp4 = harvest_multimodel_geometric_bundle(
        {dn: obs_tr[dn]["transitions"] for dn in DONOR_NAMES},
        n_sectors=3,
        n_moves=4,
        expected_steps_by_sector=exp_steps,
        donor_paths_2step={dn: obs_tr[dn]["paths_2step"] for dn in DONOR_NAMES},
        donor_closed_loops={dn: obs_tr[dn]["closed_loops"] for dn in DONOR_NAMES},
        sector_init_symbols=shared_init,
        centroids=sec_cents,
        fiber_dim=FIBER_DIM,
        cc_steps=CC_STEPS,
        shrink_lambda=SHRINK_LAMBDA,
        prior_strength=PRIOR_STRENGTH,
        power=SHARP_POWER,
        min_tau=MIN_TAU,
        seed=16101,
    )
    harv_eq4 = harvest_multimodel_geometric_bundle(
        {dn: obs_tr[dn]["transitions"] for dn in DONOR_NAMES},
        n_sectors=3,
        n_moves=4,
        expected_steps_by_sector=exp_steps,
        donor_paths_2step={dn: obs_tr[dn]["paths_2step"] for dn in DONOR_NAMES},
        donor_closed_loops={dn: obs_tr[dn]["closed_loops"] for dn in DONOR_NAMES},
        sector_init_symbols=shared_init,
        centroids=sec_cents,
        fiber_dim=FIBER_DIM,
        cc_steps=CC_STEPS,
        shrink_lambda=SHRINK_LAMBDA,
        prior_strength=PRIOR_STRENGTH,
        power=0.0,
        min_tau=1.0,
        seed=16101,
    )

    # 3. Single-Donor Zero-NN students for all 4 real models
    single_bundles: Dict[str, Dict[str, Any]] = {}
    single_evals: Dict[str, Dict[str, Any]] = {}
    for d_i, dn in enumerate(DONOR_NAMES):
        hd = harvest_multimodel_geometric_bundle(
            {dn: obs_tr[dn]["transitions"]},
            n_sectors=3,
            n_moves=4,
            expected_steps_by_sector=exp_steps,
            donor_paths_2step={dn: obs_tr[dn]["paths_2step"]},
            donor_closed_loops={dn: obs_tr[dn]["closed_loops"]},
            sector_init_symbols=obs_tr[dn]["init_symbols"],
            centroids=sec_cents,
            fiber_dim=FIBER_DIM,
            cc_steps=CC_STEPS,
            shrink_lambda=SHRINK_LAMBDA,
            prior_strength=PRIOR_STRENGTH,
            power=SHARP_POWER,
            min_tau=MIN_TAU,
            seed=16120 + d_i,
        )
        single_bundles[dn] = hd["winner_bundle"]
        single_evals[dn] = exp15.evaluate_bundle_on_test(single_bundles[dn], test_probs, X_te, pid_to_sec, pid_to_moves)

    # 4. 8-Donor Byzantine Stress Pool (4 real models + 4 broken donors)
    byz_obs = build_byzantine_donor_observables(obs_tr[DONOR_NAMES[0]], shared_init)
    obs_8 = {**obs_tr, **byz_obs}
    all8_names = DONOR_NAMES + BYZ_DONOR_NAMES

    soft8 = harvest_soft_gated_multimodel_bundle(
        {dn: obs_8[dn]["transitions"] for dn in all8_names},
        n_sectors=3,
        n_moves=4,
        expected_steps_by_sector=exp_steps,
        donor_paths_2step={dn: obs_8[dn]["paths_2step"] for dn in all8_names},
        donor_closed_loops={dn: obs_8[dn]["closed_loops"] for dn in all8_names},
        sector_init_symbols=shared_init,
        centroids=sec_cents,
        fiber_dim=FIBER_DIM,
        cc_steps=CC_STEPS,
        shrink_lambda=SHRINK_LAMBDA,
        prior_strength=PRIOR_STRENGTH,
        power=SOFT_POWER,
        abs_coherence_floor=ABS_COH_FLOOR,
        rel_coherence_floor=REL_COH_FLOOR,
        min_tau=MIN_TAU,
        seed=16160,
    )
    harv_eq8 = harvest_multimodel_geometric_bundle(
        {dn: obs_8[dn]["transitions"] for dn in all8_names},
        n_sectors=3,
        n_moves=4,
        expected_steps_by_sector=exp_steps,
        donor_paths_2step={dn: obs_8[dn]["paths_2step"] for dn in all8_names},
        donor_closed_loops={dn: obs_8[dn]["closed_loops"] for dn in all8_names},
        sector_init_symbols=shared_init,
        centroids=sec_cents,
        fiber_dim=FIBER_DIM,
        cc_steps=CC_STEPS,
        shrink_lambda=SHRINK_LAMBDA,
        prior_strength=PRIOR_STRENGTH,
        power=0.0,
        min_tau=1.0,
        seed=16160,
    )

    all_byz_zero = all(
        soft8["weights_by_sector"][s][bn] == 0.0
        for s in range(3)
        for bn in BYZ_DONOR_NAMES
    )

    # Evaluate static bundles on held-out test (180 problems, 20 folds)
    ev_soft4 = exp15.evaluate_bundle_on_test(soft4["bundle"], test_probs, X_te, pid_to_sec, pid_to_moves)
    ev_win4 = exp15.evaluate_bundle_on_test(harv_sharp4["winner_bundle"], test_probs, X_te, pid_to_sec, pid_to_moves)
    ev_sharp4 = exp15.evaluate_bundle_on_test(harv_sharp4["fused_bundle"], test_probs, X_te, pid_to_sec, pid_to_moves)
    ev_eq4 = exp15.evaluate_bundle_on_test(harv_eq4["fused_bundle"], test_probs, X_te, pid_to_sec, pid_to_moves)
    ev_soft8 = exp15.evaluate_bundle_on_test(soft8["bundle"], test_probs, X_te, pid_to_sec, pid_to_moves)
    ev_eq8 = exp15.evaluate_bundle_on_test(harv_eq8["fused_bundle"], test_probs, X_te, pid_to_sec, pid_to_moves)

    # Pre-registered Holm-3 tests for Family 1
    h1a = exp15.combine_iut({
        f"soft4_vs_single_{dn}": exp15.exact_paired_wilcoxon(ev_soft4["fold_accs"], single_evals[dn]["fold_accs"], seed=16180 + i)
        for i, dn in enumerate(DONOR_NAMES)
    })
    h1b = exp15.exact_paired_wilcoxon(ev_soft8["fold_accs"], ev_eq8["fold_accs"], seed=16185)
    h1b["all_byzantine_weights_exact_zero"] = bool(all_byz_zero)
    h1b["favorable_direction"] = bool(h1b["favorable_direction"] and all_byz_zero)
    h1c = exp15.exact_paired_wilcoxon(ev_soft4["fold_accs"], ev_win4["fold_accs"], seed=16186)

    holm3 = exp15.apply_holm_directional({
        "H1a_soft_gated_4model_beats_every_single_donor_zeronn_IUT": h1a,
        "H1b_soft_gated_8model_byzantine_beats_raw_equal_pool": h1b,
        "H1c_soft_gated_4model_beats_winner_mosaic": h1c,
    })

    # Build Abelian SO(2)^12 control on the exact gated-in transitions of soft4 (used by Fam 2 & 3)
    R_ab_sec = np.zeros_like(soft4["bundle"]["bank"]["R_sectors"])
    max_ab_comm = 0.0
    for s in range(3):
        Z_f = soft4["bundle"]["sector_fibers"][s]["Z_fiber"]
        s2i = soft4["bundle"]["sector_fibers"][s]["state_to_idx"]
        recs_s = [
            (m, s2i[src], s2i[dst])
            for dn in soft4["gated_in_by_sector"][s]
            for sec, m, src, dst in obs_tr[dn]["transitions"]
            if sec == s and src in s2i and dst in s2i
        ]
        Zp = np.stack([Z_f[a] for _, a, _ in recs_s], axis=0)
        Zn = np.stack([Z_f[b] for _, _, b in recs_s], axis=0)
        mids_arr = np.asarray([m for m, _, _ in recs_s], dtype=np.int64)
        ab_bank = fit_abelian_step_bank(Zp, Zn, mids_arr, n_moves=4, n_sectors=1, seed=16190 + s)
        R_ab_sec[s] = ab_bank["R_sectors"][0]
        for a in range(4):
            for b in range(a + 1, 4):
                max_ab_comm = max(
                    max_ab_comm,
                    float(np.linalg.norm(R_ab_sec[s, a] @ R_ab_sec[s, b] - R_ab_sec[s, b] @ R_ab_sec[s, a], ord="fro")),
                )
    ab_bundle = {
        "sector_fibers": soft4["bundle"]["sector_fibers"],
        "bank": {**soft4["bundle"]["bank"], "R_sectors": R_ab_sec},
    }
    id_bundle = {
        "sector_fibers": soft4["bundle"]["sector_fibers"],
        "bank": {
            **soft4["bundle"]["bank"],
            "R_sectors": np.broadcast_to(np.eye(FIBER_DIM, dtype=np.float64), (3, 4, FIBER_DIM, FIBER_DIM)).copy(),
        },
    }

    res = {
        "wall_s": round(time.perf_counter() - t0, 2),
        "soft4_weights_by_sector": {str(k): v for k, v in soft4["weights_by_sector"].items()},
        "soft4_gated_in_by_sector": {str(k): v for k, v in soft4["gated_in_by_sector"].items()},
        "soft4_gated_out_by_sector": {str(k): v for k, v in soft4["gated_out_by_sector"].items()},
        "soft8_weights_by_sector": {str(k): v for k, v in soft8["weights_by_sector"].items()},
        "all_byzantine_weights_exact_zero": bool(all_byz_zero),
        "donor_coherence_matrix_8model": {
            dn: {
                str(s): {
                    "coherence_score": float(soft8["donor_scores"][dn][s]["coherence_score"]),
                    "loop_closure_score": float(soft8["donor_scores"][dn][s]["loop_closure_score"]),
                    "op_pr_delta": float(soft8["donor_scores"][dn][s]["op_pr_delta"]),
                    "non_trivial_gate": float(soft8["donor_scores"][dn][s]["non_trivial_gate"]),
                }
                for s in range(3)
            }
            for dn in all8_names
        },
        "models": {
            "soft_gated_4model": ev_soft4,
            "winner_mosaic_4model": ev_win4,
            "sharp_fused_p4_4model": ev_sharp4,
            "raw_equal_pool_4model": ev_eq4,
            "soft_gated_8model_byzantine": ev_soft8,
            "raw_equal_pool_8model_byzantine": ev_eq8,
            **{f"single_donor_{dn}": single_evals[dn] for dn in DONOR_NAMES},
        },
        "invariants": {
            "soft4_max_orth_err": float(soft4["max_orth_err"]),
            "soft8_max_orth_err": float(soft8["max_orth_err"]),
            "max_abelian_comm": float(max_ab_comm),
            "all_monotone_legal": bool(soft4["all_monotone_legal"] and soft8["all_monotone_legal"]),
        },
        "holm3": holm3,
    }
    bundles_out = {
        "soft4_bundle": soft4["bundle"],
        "abelian_bundle": ab_bundle,
        "identity_bundle": id_bundle,
        "obs_tr": obs_tr,
    }
    return res, bundles_out


def evaluate_stressed_living_mind_arm(
    arm_name: str,
    bundle: Dict[str, Any],
    test_probs: Sequence[Dict[str, Any]],
    K_test_prompts: np.ndarray,
    pid_to_sec: Dict[int, int],
    pid_to_moves: Dict[int, List[int]],
    *,
    recall_noise_deg: float = RECALL_NOISE_DEG,
    is_abelian_control: bool = False,
    shuffle_steps_seed: Optional[int] = None,
    base_seed: int = 16200,
) -> Dict[str, Any]:
    """
    Family 2 arm evaluator:
      - Tight register crowding: `M_fast = 24`, `M_outer = 16`, storing `9` reasoned problems +
        `9` random unit episodic distractors = `18 / 24 = 75%` occupancy per fold.
      - Exact geodesic angular recall cue noise (`recall_noise_deg` degrees, default `20.0 deg`).
      - 100% ZERO-`argmax` physical `C0` candidate WTA decision (`physical_c0_candidate_wta_decision`).
    """
    wire_proto = dock_bundle_into_so64_wire(bundle, is_abelian_control=is_abelian_control)
    alg_id = wire_proto.verify_algebraic_identities()

    rng_shuf = np.random.default_rng(shuffle_steps_seed) if shuffle_steps_seed is not None else None
    fibers = bundle["sector_fibers"]

    by_fold: Dict[int, List[Tuple[int, Dict[str, Any], List[int]]]] = {f: [] for f in range(20)}
    for idx_p, p in enumerate(test_probs):
        pid = int(p["problem_id"])
        mids = list(pid_to_moves[pid])
        if rng_shuf is not None and len(mids) >= 2:
            orig = list(mids)
            rng_shuf.shuffle(mids)
            if mids == orig and len(set(orig)) >= 2:
                mids = list(reversed(orig))
        by_fold[int(p["fold_id"])].append((idx_p, p, mids))

    cfg = S2BodyConfig(dim=AMBIENT_DIM, n_fast_registers=24, n_outer_registers=16, n_steps=90, gap_steps=24)

    fold_accs: List[float] = []
    dom_hits: Dict[str, List[float]] = {"d1_s3_slots": [], "d2_aff_mod13": [], "d3_dihedral_d4": []}
    total_ode_races = 0
    total_recall_races = 0
    total_recall_1lit = 0
    total_wta_races = 0
    total_wta_1lit = 0
    total_wta_abstained = 0
    max_noether_err = 0.0
    max_gap_power = 0.0
    n_oov = 0

    for fold_id in range(20):
        items = by_fold[fold_id]
        rng_fold = np.random.default_rng(base_seed + 500 + fold_id)
        wire = dock_bundle_into_so64_wire(bundle, is_abelian_control=is_abelian_control)
        body = LivingMindS2Body(cfg, seed=base_seed + fold_id, wire=wire)

        # Phase A: Bind 9 episodic distractors + 9 reasoned black-box problems into tight M_fast=24 (`18/24 = 75%` full!)
        dist_keys = _row_normalize(rng_fold.standard_normal((9, AMBIENT_DIM)))
        dist_vals = _row_normalize(rng_fold.standard_normal((9, AMBIENT_DIM)))
        for dk, dv in zip(dist_keys, dist_vals):
            body.present_and_learn(dk, dv, commit_broadcast=0.0)

        for idx_p, p, mids in items:
            pid = int(p["problem_id"])
            s = pid_to_sec[pid]
            f_info = fibers[s]
            Z_f, s2i = f_info["Z_fiber"], f_info["state_to_idx"]
            s0 = exp15.canonical_state_key(p["gt_states"][0])
            k_prompt = K_test_prompts[idx_p]
            if s0 in s2i:
                body.metriplectic_load_entity(embed_vec_to_ambient_sphere(Z_f[s2i[s0]], AMBIENT_DIM))
                for m_id in mids:
                    body.metriplectic_transport_token(int(s) * 100 + int(m_id))
                body.metriplectic_bind_clause(k_prompt, commit_broadcast=0.0)

        # Phase B: Stressed noisy-cue live C0 recall (`recall_noise_deg`) + 100% ZERO-argmax physical WTA decision!
        f_hits: List[float] = []
        for local_j, (idx_p, p, _) in enumerate(items):
            pid = int(p["problem_id"])
            s = pid_to_sec[pid]
            f_info = fibers[s]
            Z_f, s2i = f_info["Z_fiber"], f_info["state_to_idx"]
            k_noisy = apply_angular_cue_noise(K_test_prompts[idx_p], recall_noise_deg, rng_fold)
            rec = body.query_recall(k_noisy)
            y_amb = _unit_vec(rec["y_out"])

            cands_amb: List[np.ndarray] = []
            for c_st in p["candidates"]:
                ck = exp15.canonical_state_key(c_st)
                if ck in s2i:
                    cands_amb.append(embed_vec_to_ambient_sphere(Z_f[s2i[ck]], AMBIENT_DIM))
                else:
                    n_oov += 1
                    cands_amb.append(np.zeros(AMBIENT_DIM, dtype=np.float64))

            wta = physical_c0_candidate_wta_decision(
                y_amb,
                cands_amb,
                LivingMindS2Body,
                S2BodyConfig,
                seed=base_seed + 10000 + fold_id * 20 + local_j,
                win_thresh=WTA_WIN_THRESH,
                n_steps=WTA_N_STEPS,
                g_recall=WTA_G_RECALL,
                mu_recall=WTA_MU_RECALL,
                recall_drive_power=WTA_DRIVE_POWER,
            )
            total_wta_races += 1
            total_wta_1lit += int(wta["n_lit"] == 1)
            total_wta_abstained += int(wta["abstained"])
            hit = 1.0 if (wta["chosen_idx"] is not None and int(wta["chosen_idx"]) == int(p["gt_cand_idx"])) else 0.0
            f_hits.append(hit)
            dom_hits[p["domain"]].append(hit)

        fold_accs.append(float(np.mean(f_hits)))
        aud = body.audit_stats()
        total_ode_races += int(aud["total_ode_races"])
        total_recall_races += int(aud["recall_races"])
        total_recall_1lit += int(body.recall_single_lit)
        max_gap_power = max(max_gap_power, float(aud["max_gap_residual_power"]))
        max_noether_err = max(max_noether_err, float(wire.max_noether_norm_err))

    return {
        "arm": arm_name,
        "recall_noise_deg": float(recall_noise_deg),
        "overall_acc": float(np.mean(fold_accs)),
        "d1_acc": float(np.mean(dom_hits["d1_s3_slots"])),
        "d2_acc": float(np.mean(dom_hits["d2_aff_mod13"])),
        "d3_acc": float(np.mean(dom_hits["d3_dihedral_d4"])),
        "fold_accs": fold_accs,
        "test_cand_oov": int(n_oov),
        "wire_algebraic_identities": alg_id,
        "max_noether_norm_err": float(max_noether_err),
        "oscillator_audit": {
            "total_ode_races": int(total_ode_races),
            "recall_races": int(total_recall_races),
            "recall_single_lit_rate": float(total_recall_1lit / max(1, total_recall_races)),
            "wta_races": int(total_wta_races),
            "wta_single_lit_rate": float(total_wta_1lit / max(1, total_wta_races)),
            "wta_abstain_count": int(total_wta_abstained),
            "max_gap_residual_power": float(max_gap_power),
        },
    }


def run_family2_stressed_living_mind(
    bundles: Dict[str, Any],
    test_probs: Sequence[Dict[str, Any]],
    K_test_prompts: np.ndarray,
    routing: Dict[str, Any],
    teachers: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    pid_to_sec = routing["pid_to_sec"]
    pid_to_moves = routing["pid_to_moves"]

    arms = {
        "living_mind_stressed_soft_gated": evaluate_stressed_living_mind_arm(
            "living_mind_stressed_soft_gated", bundles["soft4_bundle"], test_probs, K_test_prompts, pid_to_sec, pid_to_moves,
            recall_noise_deg=RECALL_NOISE_DEG, base_seed=16200,
        ),
        "living_mind_stressed_abelian": evaluate_stressed_living_mind_arm(
            "living_mind_stressed_abelian", bundles["abelian_bundle"], test_probs, K_test_prompts, pid_to_sec, pid_to_moves,
            recall_noise_deg=RECALL_NOISE_DEG, is_abelian_control=True, base_seed=16200,
        ),
        "living_mind_stressed_step_shuffled": evaluate_stressed_living_mind_arm(
            "living_mind_stressed_step_shuffled", bundles["soft4_bundle"], test_probs, K_test_prompts, pid_to_sec, pid_to_moves,
            recall_noise_deg=RECALL_NOISE_DEG, shuffle_steps_seed=16399, base_seed=16200,
        ),
        "living_mind_stressed_identity": evaluate_stressed_living_mind_arm(
            "living_mind_stressed_identity", bundles["identity_bundle"], test_probs, K_test_prompts, pid_to_sec, pid_to_moves,
            recall_noise_deg=RECALL_NOISE_DEG, base_seed=16200,
        ),
        "living_mind_90deg_noise_control": evaluate_stressed_living_mind_arm(
            "living_mind_90deg_noise_control", bundles["soft4_bundle"], test_probs, K_test_prompts, pid_to_sec, pid_to_moves,
            recall_noise_deg=90.0, base_seed=16200,
        ),
    }

    prim = arms["living_mind_stressed_soft_gated"]
    h2a = exp15.combine_iut({
        f"stressed_lm_vs_teacher_{dn}": exp15.exact_paired_wilcoxon(prim["fold_accs"], teachers[dn]["mc6_fold_accs"], seed=16290 + i)
        for i, dn in enumerate(DONOR_NAMES)
    })
    h2b = exp15.combine_iut({
        "stressed_lm_vs_abelian": exp15.exact_paired_wilcoxon(prim["fold_accs"], arms["living_mind_stressed_abelian"]["fold_accs"], seed=16295),
        "stressed_lm_vs_step_shuffled": exp15.exact_paired_wilcoxon(prim["fold_accs"], arms["living_mind_stressed_step_shuffled"]["fold_accs"], seed=16296),
    })
    h2c = exp15.combine_iut({
        "stressed_lm_vs_90deg_noise": exp15.exact_paired_wilcoxon(prim["fold_accs"], arms["living_mind_90deg_noise_control"]["fold_accs"], seed=16297),
        "stressed_lm_vs_identity": exp15.exact_paired_wilcoxon(prim["fold_accs"], arms["living_mind_stressed_identity"]["fold_accs"], seed=16298),
    })
    holm3 = exp15.apply_holm_directional({
        "H2a_stressed_living_mind_wta_beats_all4_blackbox_llms_IUT": h2a,
        "H2b_stressed_living_mind_wta_beats_abelian_and_shuffled_IUT": h2b,
        "H2c_stressed_living_mind_wta_beats_90deg_noise_and_identity_IUT": h2c,
    })

    return {
        "wall_s": round(time.perf_counter() - t0, 2),
        "stress_config": {"M_fast": 24, "M_outer": 16, "items_per_fold": 18, "recall_noise_deg": RECALL_NOISE_DEG},
        "arms": arms,
        "holm3": holm3,
    }


def _run_stacked_episode_arm(
    bundle: Dict[str, Any],
    outer_items: List[Tuple[int, Dict[str, Any]]],
    inter_item: Tuple[int, Dict[str, Any]],
    pid_to_sec: Dict[int, int],
    pid_to_moves: Dict[int, List[int]],
    *,
    use_push_pop: bool,
    is_abelian: bool,
    seed: int,
    run_r3_reboot_check: bool = False,
) -> Dict[str, Any]:
    """
    Execute a single `depth = len(outer_items)` (`1, 2, or 3`) stacked cross-domain interruption
    episode with `3` `Q_in` distractors + `1` FP outer write (`25%` FP rate) at EVERY depth level,
    deciding ALL resumed outer answers strictly via ZERO-`argmax` physical `C0` candidate WTA!
    """
    depth = len(outer_items)
    fibers = bundle["sector_fibers"]
    rng = np.random.default_rng(int(seed))
    cfg = S2BodyConfig(dim=AMBIENT_DIM, n_fast_registers=48, n_outer_registers=24, n_steps=90, gap_steps=24)
    wire = dock_bundle_into_so64_wire(bundle, is_abelian_control=is_abelian)
    body = LivingMindS2Body(cfg, seed=int(seed), wire=wire)

    saved_partials: List[np.ndarray] = []
    saved_second_halves: List[Tuple[int, List[int], Dict[str, Any]]] = []
    all_dist_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    n_oov = 0

    # 1. Push D nested cross-domain outer problems onto `I_outer` via isometric `R_push` (ZERO Python stack!)
    for d_i, (_idx_o, po) in enumerate(outer_items):
        so = pid_to_sec[int(po["problem_id"])]
        mids = list(pid_to_moves[int(po["problem_id"])])
        mid = max(1, len(mids) // 2)
        fo = fibers[so]
        s0_o = exp15.canonical_state_key(po["gt_states"][0])
        if s0_o in fo["state_to_idx"]:
            z0 = fo["Z_fiber"][fo["state_to_idx"][s0_o]]
            body.metriplectic_load_entity(embed_vec_to_ambient_sphere(z0, AMBIENT_DIM))
        else:
            n_oov += 1
            body.metriplectic_load_entity(np.zeros(AMBIENT_DIM, dtype=np.float64))
        for m_id in mids[:mid]:
            body.metriplectic_transport_token(int(so) * 100 + int(m_id))
        saved_partials.append(wire.z_work.copy())
        saved_second_halves.append((so, mids[mid:], po))

        if use_push_pop:
            body.metriplectic_push_outer(commit_broadcast=1.0)

        # Inject 3 Q_in episodic distractors + 1 FP outer write (25% FP outer write rate!)
        for _ in range(3):
            dk = _unit_vec(rng.standard_normal(AMBIENT_DIM))
            dv = _unit_vec(rng.standard_normal(AMBIENT_DIM))
            body.present_and_learn(dk, dv, commit_broadcast=0.0)
            all_dist_pairs.append((dk, dv))
        # False-positive outer commit write (orthogonalized away from depth keys naturally in R^64)
        fp_k = _unit_vec(rng.standard_normal(AMBIENT_DIM))
        fp_v = _unit_vec(rng.standard_normal(AMBIENT_DIM))
        body.present_and_learn(fp_k, fp_v, commit_broadcast=1.0)

    # 2. Innermost interruption task B (completely overwrites active wire!)
    _idx_b, pb = inter_item
    sb = pid_to_sec[int(pb["problem_id"])]
    fb = fibers[sb]
    s0_b = exp15.canonical_state_key(pb["gt_states"][0])
    if s0_b in fb["state_to_idx"]:
        z0_b = fb["Z_fiber"][fb["state_to_idx"][s0_b]]
        body.metriplectic_load_entity(embed_vec_to_ambient_sphere(z0_b, AMBIENT_DIM))
    else:
        n_oov += 1
        body.metriplectic_load_entity(np.zeros(AMBIENT_DIM, dtype=np.float64))
    for m_id in pid_to_moves[int(pb["problem_id"])]:
        body.metriplectic_transport_token(int(sb) * 100 + int(m_id))

    # Optional Pillar R3 mid-thought reboot check right at peak depth-3 suspension!
    r3_state_diff = 0.0
    r3_readout_diff = 0.0
    r3_bytes = 0
    body_r3 = None
    if run_r3_reboot_check and use_push_pop:
        blob = body.to_bytes()
        r3_bytes = len(blob)
        body_r3 = LivingMindS2Body.from_bytes(blob)
        r3_state_diff = float(body.max_abs_state_diff(body_r3))

    # 3. Unwind all D levels strictly via LIVE zero-argmax C0 `metriplectic_pop_outer()` + finish remaining moves!
    outer_hits: List[float] = []
    pop_cosines: List[float] = []
    wta_races = 0
    wta_1lit = 0
    wta_abstained = 0
    for rev_i in reversed(range(depth)):
        so, rem_mids, po = saved_second_halves[rev_i]
        fo = fibers[so]
        Z_f, s2i = fo["Z_fiber"], fo["state_to_idx"]
        if use_push_pop:
            body.metriplectic_pop_outer()
            pop_cosines.append(float(np.dot(_unit_vec(wire.z_work), _unit_vec(saved_partials[rev_i]))))
        for m_id in rem_mids:
            body.metriplectic_transport_token(int(so) * 100 + int(m_id))
        z_fin_amb = _unit_vec(wire.z_work)

        if body_r3 is not None:
            body_r3.metriplectic_pop_outer()
            for m_id in rem_mids:
                body_r3.metriplectic_transport_token(int(so) * 100 + int(m_id))
            r3_readout_diff = max(r3_readout_diff, float(np.max(np.abs(z_fin_amb - _unit_vec(body_r3.wire.z_work)))))

        cands_amb: List[np.ndarray] = []
        for c in po["candidates"]:
            ck = exp15.canonical_state_key(c)
            if ck in s2i:
                cands_amb.append(embed_vec_to_ambient_sphere(Z_f[s2i[ck]], AMBIENT_DIM))
            else:
                n_oov += 1
                cands_amb.append(np.zeros(AMBIENT_DIM, dtype=np.float64))
        wta = physical_c0_candidate_wta_decision(
            z_fin_amb,
            cands_amb,
            LivingMindS2Body,
            S2BodyConfig,
            seed=int(seed) + 700 + rev_i,
            win_thresh=WTA_WIN_THRESH,
            n_steps=WTA_N_STEPS,
            g_recall=WTA_G_RECALL,
            mu_recall=WTA_MU_RECALL,
            recall_drive_power=WTA_DRIVE_POWER,
        )
        wta_races += 1
        wta_1lit += int(wta["n_lit"] == 1)
        wta_abstained += int(wta["abstained"])
        hit = 1.0 if (wta["chosen_idx"] is not None and int(wta["chosen_idx"]) == int(po["gt_cand_idx"])) else 0.0
        outer_hits.append(hit)

    # 4. Measure episodic distractor survival in `Q_in` alongside `I_outer`
    dist_hits = []
    for dk, dv in all_dist_pairs:
        rd = body.query_recall(dk)
        dist_hits.append(1.0 if float(np.dot(_unit_vec(rd["y_out"]), dv)) > 0.90 else 0.0)

    alg_id = wire.verify_algebraic_identities()
    aud = body.audit_stats()
    return {
        "outer_acc": float(np.mean(outer_hits)),
        "distractor_acc": float(np.mean(dist_hits)),
        "joint_dual_score": float(0.5 * (np.mean(outer_hits) + np.mean(dist_hits))),
        "min_pop_cos": float(np.min(pop_cosines)) if pop_cosines else 0.0,
        "mean_pop_cos": float(np.mean(pop_cosines)) if pop_cosines else 0.0,
        "r3_state_diff": float(r3_state_diff),
        "r3_readout_diff": float(r3_readout_diff),
        "r3_bytes": int(r3_bytes),
        "n_oov": int(n_oov),
        "max_orth_err": float(alg_id["max_orth_err"]),
        "max_det_err": float(alg_id["max_det_err"]),
        "max_noether_norm_err": float(wire.max_noether_norm_err),
        "total_ode_races": int(aud["total_ode_races"]),
        "recall_races": int(aud["recall_races"]),
        "recall_single_lit": int(body.recall_single_lit),
        "wta_races": int(wta_races),
        "wta_1lit": int(wta_1lit),
        "wta_abstained": int(wta_abstained),
    }


def run_family3_deep_stacked_multitasking_and_r3(
    bundles: Dict[str, Any],
    test_probs: Sequence[Dict[str, Any]],
    routing: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    t0 = time.perf_counter()
    pid_to_sec = routing["pid_to_sec"]
    pid_to_moves = routing["pid_to_moves"]

    by_fold: Dict[int, Dict[str, List[Tuple[int, Dict[str, Any]]]]] = {
        f: {"d1_s3_slots": [], "d2_aff_mod13": [], "d3_dihedral_d4": []} for f in range(20)
    }
    for idx_p, p in enumerate(test_probs):
        by_fold[int(p["fold_id"])][p["domain"]].append((idx_p, p))

    fold_all = {"push_pop": [], "nopush": [], "abelian": [], "identity": []}
    fold_d23 = {"push_pop": [], "nopush": [], "abelian": []}
    fold_joint = {"push_pop": [], "nopush": [], "identity": []}
    by_depth_acc: Dict[int, Dict[str, List[float]]] = {
        d: {"push_pop": [], "nopush": [], "abelian": [], "identity": []} for d in (1, 2, 3)
    }
    all_pop_cos: List[float] = []
    all_dist_acc: List[float] = []
    r3_max_state = 0.0
    r3_max_readout = 0.0
    r3_sizes: List[int] = []
    f3_max_orth = 0.0
    f3_max_det = 0.0
    f3_max_noether = 0.0
    f3_total_oov = 0
    f3_pp_ode = 0
    f3_pp_rec_races = 0
    f3_pp_rec_1lit = 0
    f3_pp_wta_races = 0
    f3_pp_wta_1lit = 0
    f3_pp_wta_abstain = 0

    for fold_id in range(20):
        bd = by_fold[fold_id]
        # 3 strictly cross-sector stacked episodes per fold:
        #   depth=1: d2 -> inter d3
        #   depth=2: d1 -> d2 -> inter d3
        #   depth=3: d1 -> d2 -> d3 -> inter d1 (every push AND interruption crosses harvested sectors!)
        episodes = [
            ([bd["d2_aff_mod13"][0]], bd["d3_dihedral_d4"][0]),
            ([bd["d1_s3_slots"][0], bd["d2_aff_mod13"][1]], bd["d3_dihedral_d4"][1]),
            ([bd["d1_s3_slots"][1], bd["d2_aff_mod13"][2], bd["d3_dihedral_d4"][2]], bd["d1_s3_slots"][2]),
        ]
        f_pp, f_np, f_ab, f_id = [], [], [], []
        f23_pp, f23_np, f23_ab = [], [], []
        fj_pp, fj_np, fj_id = [], [], []

        for ep_i, (outers, inter) in enumerate(episodes):
            depth = len(outers)
            sd = 16500 + fold_id * 30 + ep_i * 5
            r_pp = _run_stacked_episode_arm(
                bundles["soft4_bundle"], outers, inter, pid_to_sec, pid_to_moves,
                use_push_pop=True, is_abelian=False, seed=sd, run_r3_reboot_check=(depth == 3),
            )
            r_np = _run_stacked_episode_arm(
                bundles["soft4_bundle"], outers, inter, pid_to_sec, pid_to_moves,
                use_push_pop=False, is_abelian=False, seed=sd,
            )
            r_ab = _run_stacked_episode_arm(
                bundles["abelian_bundle"], outers, inter, pid_to_sec, pid_to_moves,
                use_push_pop=True, is_abelian=True, seed=sd,
            )
            r_id = _run_stacked_episode_arm(
                bundles["identity_bundle"], outers, inter, pid_to_sec, pid_to_moves,
                use_push_pop=True, is_abelian=False, seed=sd,
            )

            for r_arm in (r_pp, r_np, r_ab, r_id):
                f3_max_orth = max(f3_max_orth, r_arm["max_orth_err"])
                f3_max_det = max(f3_max_det, r_arm["max_det_err"])
                f3_max_noether = max(f3_max_noether, r_arm["max_noether_norm_err"])
                f3_total_oov += r_arm["n_oov"]
            f3_pp_ode += r_pp["total_ode_races"]
            f3_pp_rec_races += r_pp["recall_races"]
            f3_pp_rec_1lit += r_pp["recall_single_lit"]
            f3_pp_wta_races += r_pp["wta_races"]
            f3_pp_wta_1lit += r_pp["wta_1lit"]
            f3_pp_wta_abstain += r_pp["wta_abstained"]

            f_pp.append(r_pp["outer_acc"])
            f_np.append(r_np["outer_acc"])
            f_ab.append(r_ab["outer_acc"])
            f_id.append(r_id["outer_acc"])
            fj_pp.append(r_pp["joint_dual_score"])
            fj_np.append(r_np["joint_dual_score"])
            fj_id.append(r_id["joint_dual_score"])
            by_depth_acc[depth]["push_pop"].append(r_pp["outer_acc"])
            by_depth_acc[depth]["nopush"].append(r_np["outer_acc"])
            by_depth_acc[depth]["abelian"].append(r_ab["outer_acc"])
            by_depth_acc[depth]["identity"].append(r_id["outer_acc"])
            all_pop_cos.append(r_pp["min_pop_cos"])
            all_dist_acc.append(r_pp["distractor_acc"])

            if depth >= 2:
                f23_pp.append(r_pp["outer_acc"])
                f23_np.append(r_np["outer_acc"])
                f23_ab.append(r_ab["outer_acc"])
            if depth == 3:
                r3_max_state = max(r3_max_state, r_pp["r3_state_diff"])
                r3_max_readout = max(r3_max_readout, r_pp["r3_readout_diff"])
                r3_sizes.append(r_pp["r3_bytes"])

        fold_all["push_pop"].append(float(np.mean(f_pp)))
        fold_all["nopush"].append(float(np.mean(f_np)))
        fold_all["abelian"].append(float(np.mean(f_ab)))
        fold_all["identity"].append(float(np.mean(f_id)))
        fold_d23["push_pop"].append(float(np.mean(f23_pp)))
        fold_d23["nopush"].append(float(np.mean(f23_np)))
        fold_d23["abelian"].append(float(np.mean(f23_ab)))
        fold_joint["push_pop"].append(float(np.mean(fj_pp)))
        fold_joint["nopush"].append(float(np.mean(fj_np)))
        fold_joint["identity"].append(float(np.mean(fj_id)))

    h3a = exp15.exact_paired_wilcoxon(fold_all["push_pop"], fold_all["nopush"], seed=16590)
    h3b = exp15.combine_iut({
        "d23_push_pop_vs_nopush": exp15.exact_paired_wilcoxon(fold_d23["push_pop"], fold_d23["nopush"], seed=16591),
        "d23_push_pop_vs_abelian": exp15.exact_paired_wilcoxon(fold_d23["push_pop"], fold_d23["abelian"], seed=16592),
    })
    h3c = exp15.combine_iut({
        "joint_vs_nopush": exp15.exact_paired_wilcoxon(fold_joint["push_pop"], fold_joint["nopush"], seed=16593),
        "joint_vs_identity": exp15.exact_paired_wilcoxon(fold_joint["push_pop"], fold_joint["identity"], seed=16594),
    })
    holm3 = exp15.apply_holm_directional({
        "H3a_stacked_push_pop_beats_nopush_all_depths": h3a,
        "H3b_deep_d23_stacked_beats_nopush_and_abelian_IUT": h3b,
        "H3c_dual_task_joint_score_beats_nopush_and_identity_IUT": h3c,
    })

    f3_res = {
        "wall_s": round(time.perf_counter() - t0, 2),
        "n_episodes": 60,
        "fp_outer_write_rate": 0.25,
        "overall_means": {k: float(np.mean(v)) for k, v in fold_all.items()},
        "deep_d23_means": {k: float(np.mean(v)) for k, v in fold_d23.items()},
        "joint_dual_means": {k: float(np.mean(v)) for k, v in fold_joint.items()},
        "by_depth_means": {str(d): {k: float(np.mean(v)) for k, v in dm.items()} for d, dm in by_depth_acc.items()},
        "min_pop_outer_c0_restore_cos": float(np.min(all_pop_cos)),
        "mean_pop_outer_c0_restore_cos": float(np.mean(all_pop_cos)),
        "mean_episodic_distractor_survival": float(np.mean(all_dist_acc)),
        "total_oov": int(f3_total_oov),
        "invariants": {
            "max_orth_err": float(f3_max_orth),
            "max_det_err": float(f3_max_det),
            "max_noether_norm_err": float(f3_max_noether),
        },
        "oscillator_audit": {
            "primary_push_pop_total_ode_races": int(f3_pp_ode),
            "primary_push_pop_recall_races": int(f3_pp_rec_races),
            "primary_push_pop_recall_single_lit_rate": float(f3_pp_rec_1lit / max(1, f3_pp_rec_races)),
            "primary_push_pop_wta_races": int(f3_pp_wta_races),
            "primary_push_pop_wta_single_lit_rate": float(f3_pp_wta_1lit / max(1, f3_pp_wta_races)),
            "primary_push_pop_wta_abstain_count": int(f3_pp_wta_abstain),
        },
        "holm3": holm3,
    }
    r3_res = {
        "n_depth3_mid_thought_reboots_verified": len(r3_sizes),
        "max_abs_state_diff_after_reboot": float(r3_max_state),
        "max_abs_post_pop_readout_diff": float(r3_max_readout),
        "serialized_mind_size_kb": round(float(r3_sizes[0]) / 1024.0, 2) if r3_sizes else 0.0,
        "exact_zero_diff_passed": bool(len(r3_sizes) == 20 and r3_max_state == 0.0 and r3_max_readout == 0.0),
    }
    return f3_res, r3_res


def run_family4_noisy_prose_living_mind(embed_cc: Callable[[str], np.ndarray]) -> Dict[str, Any]:
    """
    Family 4: Noisy `25%`-error action transitions (`PROSE_ACTION_NOISE_ETA = 0.25`) + `90%` jittered
    English narrative fillers -> unsupervised `CC_dirJW_p0.5` filler gate -> `LivingMindS2Body`
    (`R_bg = I` native filler transparency) -> live `C0` recall -> ZERO-`argmax` physical WTA!
    `20` folds × `20` unseen paraphrased `512-1,024`-clause stories (`400` stories total).
    """
    t0 = time.perf_counter()
    s3_states = list(itertools.permutations((0, 1, 2)))
    d4_states = [(d, side) for d in exp15.D3_DIRS for side in ("up", "down")]
    cfg = S2BodyConfig(dim=AMBIENT_DIM, n_fast_registers=32, n_outer_registers=16, n_steps=90, gap_steps=24)

    test_emb_cache: Dict[str, np.ndarray] = {}
    for txt in (
        [t for t, _ in exp15.PROSE_S3_TEST_PARA]
        + [t for t, _ in exp15.PROSE_D4_TEST_PARA]
        + list(exp15.PROSE_FILLERS_TEST)
    ):
        test_emb_cache[txt] = _unit_vec(embed_cc(txt))

    fold_metrics: Dict[str, List[float]] = {
        k: [] for k in ("gated", "ungated", "abelian", "order_shuf", "identity", "deep_gated", "deep_ungated", "deep_identity", "s3_f1", "d4_f1", "f1_min")
    }
    all_filler_fp = 0
    total_native_filler_steps = 0
    total_active_gauge_steps = 0
    max_noether_err = 0.0
    max_orth_err = 0.0
    max_det_err = 0.0
    max_ab_comm = 0.0
    f4_g_ode = 0
    f4_g_rec_races = 0
    f4_g_rec_1lit = 0
    f4_g_wta_races = 0
    f4_g_wta_1lit = 0
    f4_g_wta_abstain = 0

    for fold_idx in range(PROSE_N_FOLDS):
        rng = np.random.default_rng(16700 + fold_idx)
        # All-filler false-positive guard (16 fillers only, 0 actions; exact PROSE_STREAM_LEN matching EXP-NEXT-15!)
        af_stream = []
        st_af = s3_states[0]
        for _ in range(exp15.PROSE_STREAM_LEN):
            txt = exp15.PROSE_FILLERS_TRAIN[int(rng.integers(0, len(exp15.PROSE_FILLERS_TRAIN)))]
            nxt = s3_states[int(rng.integers(0, 6))] if rng.random() < exp15.PROSE_FILLER_JITTER else st_af
            af_stream.append((txt, st_af, nxt))
            st_af = nxt
        af_pm = discover_prose_gauge_operators(
            af_stream, s3_states, embed_cc, n_clusters=16, fiber_dim=exp15.PROSE_FIBER_DIM,
            cc_steps=60, shrink_lambda=0.0, min_disp_floor=exp15.PROSE_MIN_DISP_FLOOR, seed=16750 + fold_idx,
        )
        all_filler_fp += len(af_pm["operator_cluster_ids"])

        counts = {k: 0 for k in ("gated", "ungated", "abelian", "order_shuf", "identity")}
        deep_counts = {k: 0 for k in ("deep_gated", "deep_ungated", "deep_identity")}
        f1s_fold: Dict[str, float] = {}
        n_tot, n_deep = 0, 0

        for dom_i, dom in enumerate(("s3", "d4")):
            states = s3_states if dom == "s3" else d4_states
            ops_train = exp15.PROSE_S3_OPS if dom == "s3" else exp15.PROSE_D4_OPS
            ops_test = exp15.PROSE_S3_TEST_PARA if dom == "s3" else exp15.PROSE_D4_TEST_PARA
            apply_fn = exp15._prose_s3_apply if dom == "s3" else exp15._prose_d4_apply

            # Build NOISY unsupervised raw-prose stream: 90% jittered fillers + 25% corrupted action transitions!
            stream: List[Tuple[str, Any, Any]] = []
            st = states[int(rng.integers(0, len(states)))]
            for _ in range(exp15.PROSE_STREAM_LEN):
                if rng.random() < exp15.PROSE_FILLER_FRAC:
                    txt = exp15.PROSE_FILLERS_TRAIN[int(rng.integers(0, len(exp15.PROSE_FILLERS_TRAIN)))]
                    nxt = states[int(rng.integers(0, len(states)))] if rng.random() < exp15.PROSE_FILLER_JITTER else st
                else:
                    txt, mv = ops_train[int(rng.integers(0, len(ops_train)))]
                    true_nxt = apply_fn(st, mv)
                    if rng.random() < PROSE_ACTION_NOISE_ETA:
                        wrongs = [x for x in states if x != true_nxt]
                        nxt = wrongs[int(rng.integers(0, len(wrongs)))]
                    else:
                        nxt = true_nxt
                stream.append((txt, st, nxt))
                st = nxt

            pm = discover_prose_gauge_operators(
                stream, states, embed_cc, n_clusters=exp15.PROSE_N_CLUSTERS, fiber_dim=exp15.PROSE_FIBER_DIM,
                cc_steps=exp15.PROSE_CC_STEPS, shrink_lambda=0.0, min_disp_floor=exp15.PROSE_MIN_DISP_FLOOR,
                seed=16800 + fold_idx * 10 + dom_i,
            )
            disc = pm["stream_discovery"]
            Z_f = disc["fiber"]["Z_fiber"]
            s2i = disc["fiber"]["state_to_idx"]
            D_f = Z_f.shape[1]
            cents = pm["cluster_centroids"]

            op_cids = {pm["text_to_cluster"][t] for t, _ in ops_train}
            disc_ops = set(int(c) for c in pm["operator_cluster_ids"])
            tp = len(disc_ops & op_cids)
            f1s_fold[dom] = float(2 * tp / max(1, len(disc_ops) + len(op_cids)))

            ops_gated: Dict[int, np.ndarray] = {}
            ops_ungated: Dict[int, np.ndarray] = {}
            ops_abelian: Dict[int, np.ndarray] = {}
            for c_id in range(pm["n_clusters"]):
                R_u64 = embed_o_to_so_ambient(disc["R_raw"][c_id], AMBIENT_DIM)
                ops_ungated[int(c_id)] = R_u64
                if int(c_id) in disc_ops:
                    R_g64 = embed_o_to_so_ambient(disc["R_gated"][c_id], AMBIENT_DIM)
                    ops_gated[int(c_id)] = R_g64

            active_cids = sorted(disc_ops)
            if active_cids:
                all_p, all_n, all_c = [], [], []
                for txt, src, dst in stream:
                    cid = pm["text_to_cluster"][txt]
                    if cid in disc_ops:
                        all_p.append(Z_f[s2i[src]])
                        all_n.append(Z_f[s2i[dst]])
                        all_c.append(cid)
                Zp_all = np.stack(all_p, axis=0)
                Zn_all = np.stack(all_n, axis=0)
                Q_schur = real_schur_torus_basis(exp15._polar_orth_canonical(Zp_all.T @ Zn_all))
                for cid in active_cids:
                    mask = [j for j, c in enumerate(all_c) if c == cid]
                    if mask:
                        R_row_ab = exp15.fit_abelian_torus_u1(Zp_all[mask].T @ Zn_all[mask], Q_schur)
                        ops_abelian[int(cid)] = embed_o_to_so_ambient(R_row_ab.T, AMBIENT_DIM)
                ab_keys = sorted(ops_abelian.keys())
                for i_a in range(len(ab_keys)):
                    for i_b in range(i_a + 1, len(ab_keys)):
                        Ra = ops_abelian[ab_keys[i_a]]
                        Rb = ops_abelian[ab_keys[i_b]]
                        max_ab_comm = max(max_ab_comm, float(np.linalg.norm(Ra @ Rb - Rb @ Ra, ord="fro")))

            # Dock 5 LivingMindS2Body organisms for the 10 unseen stories of this domain
            b_sd = 16850 + fold_idx * 10 + dom_i
            wire_g = MetriplecticGaugeWire(AMBIENT_DIM, ops_gated)
            wire_u = MetriplecticGaugeWire(AMBIENT_DIM, ops_ungated)
            wire_a = MetriplecticGaugeWire(AMBIENT_DIM, ops_abelian, is_abelian_control=True)
            wire_s = MetriplecticGaugeWire(AMBIENT_DIM, ops_gated)
            wire_i = MetriplecticGaugeWire(AMBIENT_DIM, {})
            for w_chk in (wire_g, wire_u, wire_a):
                wid = w_chk.verify_algebraic_identities()
                max_orth_err = max(max_orth_err, float(wid["max_orth_err"]))
                max_det_err = max(max_det_err, float(wid["max_det_err"]))
            body_g = LivingMindS2Body(cfg, seed=b_sd, wire=wire_g)
            body_u = LivingMindS2Body(cfg, seed=b_sd, wire=wire_u)
            body_a = LivingMindS2Body(cfg, seed=b_sd, wire=wire_a)
            body_s = LivingMindS2Body(cfg, seed=b_sd, wire=wire_s)
            body_i = LivingMindS2Body(cfg, seed=b_sd, wire=wire_i)

            test_cid_lut = {txt: int(np.argmax(cents @ emb)) for txt, emb in test_emb_cache.items()}
            story_keys = _row_normalize(rng.standard_normal((10, AMBIENT_DIM)))
            cands_all_amb = [embed_vec_to_ambient_sphere(Z_f[si], AMBIENT_DIM) for si in range(len(states))]
            gt_finals: List[Tuple[int, bool]] = []

            for st_idx in range(10):
                is_deep = st_idx >= 5
                T_len = 1024 if is_deep else 512
                m_ops = int(rng.integers(10, 21)) if is_deep else int(rng.integers(5, 11))
                act_pos_sorted = sorted(rng.choice(T_len, size=m_ops, replace=False).tolist())
                act_pos_set = set(act_pos_sorted)
                act_draws = [ops_test[int(rng.integers(0, len(ops_test)))] for _ in range(m_ops)]
                act_shuf = list(act_draws)
                if len(act_shuf) >= 2:
                    rng.shuffle(act_shuf)
                    if act_shuf == act_draws and len({mv for _, mv in act_draws}) >= 2:
                        act_shuf = list(reversed(act_draws))

                s_cur = states[int(rng.integers(0, len(states)))]
                z0_64 = embed_vec_to_ambient_sphere(Z_f[s2i[s_cur]], AMBIENT_DIM)
                for b in (body_g, body_u, body_a, body_s, body_i):
                    b.metriplectic_load_entity(z0_64)

                act_ptr = 0
                for t in range(T_len):
                    if t in act_pos_set:
                        txt, mv = act_draws[act_ptr]
                        txt_s, _ = act_shuf[act_ptr]
                        act_ptr += 1
                        s_cur = apply_fn(s_cur, mv)
                        cid_hat = test_cid_lut[txt]
                        cid_shuf = test_cid_lut[txt_s]
                        body_g.metriplectic_transport_token(cid_hat if cid_hat in disc_ops else -1)
                        body_u.metriplectic_transport_token(cid_hat)
                        body_a.metriplectic_transport_token(cid_hat if cid_hat in disc_ops else -1)
                        body_s.metriplectic_transport_token(cid_shuf if cid_shuf in disc_ops else -1)
                        body_i.metriplectic_transport_token(-1)
                    else:
                        txt = exp15.PROSE_FILLERS_TEST[int(rng.integers(0, len(exp15.PROSE_FILLERS_TEST)))]
                        cid_hat = test_cid_lut[txt]
                        body_g.metriplectic_transport_token(cid_hat if cid_hat in disc_ops else -1)
                        body_u.metriplectic_transport_token(cid_hat)
                        body_a.metriplectic_transport_token(cid_hat if cid_hat in disc_ops else -1)
                        body_s.metriplectic_transport_token(cid_hat if cid_hat in disc_ops else -1)
                        body_i.metriplectic_transport_token(-1)

                gt_finals.append((s2i[s_cur], is_deep))
                sk = story_keys[st_idx]
                for b in (body_g, body_u, body_a, body_s, body_i):
                    b.metriplectic_bind_clause(sk, commit_broadcast=0.0)

            # Delayed live C0 recall + 100% ZERO-argmax physical candidate WTA readout!
            for st_idx, (gt_i, is_deep) in enumerate(gt_finals):
                sk = story_keys[st_idx]
                n_tot += 1
                if is_deep:
                    n_deep += 1
                for arm_k, b_obj in (("gated", body_g), ("ungated", body_u), ("abelian", body_a), ("order_shuf", body_s), ("identity", body_i)):
                    y_rec = _unit_vec(b_obj.query_recall(sk)["y_out"])
                    wta = physical_c0_candidate_wta_decision(
                        y_rec, cands_all_amb, LivingMindS2Body, S2BodyConfig,
                        seed=16900 + fold_idx * 100 + dom_i * 50 + st_idx,
                        win_thresh=WTA_WIN_THRESH, n_steps=WTA_N_STEPS, g_recall=WTA_G_RECALL,
                        mu_recall=WTA_MU_RECALL, recall_drive_power=WTA_DRIVE_POWER,
                    )
                    ok = int(wta["chosen_idx"] is not None and int(wta["chosen_idx"]) == int(gt_i))
                    counts[arm_k] += ok
                    if arm_k == "gated":
                        f4_g_wta_races += 1
                        f4_g_wta_1lit += int(wta["n_lit"] == 1)
                        f4_g_wta_abstain += int(wta["abstained"])
                    if is_deep and arm_k in ("gated", "ungated", "identity"):
                        deep_counts[f"deep_{arm_k}"] += ok

            assert body_g.wire is not None
            total_native_filler_steps += int(body_g.wire.n_filler_steps)
            total_active_gauge_steps += int(body_g.wire.n_gauge_steps)
            for b_chk in (body_g, body_u, body_a, body_s, body_i):
                assert b_chk.wire is not None
                max_noether_err = max(max_noether_err, float(b_chk.wire.max_noether_norm_err))
            aud_g = body_g.audit_stats()
            f4_g_ode += int(aud_g["total_ode_races"])
            f4_g_rec_races += int(aud_g["recall_races"])
            f4_g_rec_1lit += int(body_g.recall_single_lit)

        for k, v in counts.items():
            fold_metrics[k].append(float(v / max(n_tot, 1)))
        for k, v in deep_counts.items():
            fold_metrics[k].append(float(v / max(n_deep, 1)))
        fold_metrics["s3_f1"].append(f1s_fold["s3"])
        fold_metrics["d4_f1"].append(f1s_fold["d4"])
        fold_metrics["f1_min"].append(min(f1s_fold["s3"], f1s_fold["d4"]))

    min_f1 = float(min(fold_metrics["f1_min"]))
    h4a = exp15.exact_paired_wilcoxon(fold_metrics["gated"], fold_metrics["ungated"], seed=16950)
    h4a["min_fold_op_f1"] = min_f1
    h4a["f1_gate_ge_095"] = bool(min_f1 >= 0.95)
    h4a["favorable_direction"] = bool(h4a["favorable_direction"] and h4a["f1_gate_ge_095"])

    h4b = exp15.combine_iut({
        "gated_vs_abelian": exp15.exact_paired_wilcoxon(fold_metrics["gated"], fold_metrics["abelian"], seed=16951),
        "gated_vs_order_shuf": exp15.exact_paired_wilcoxon(fold_metrics["gated"], fold_metrics["order_shuf"], seed=16952),
    })
    h4c = exp15.combine_iut({
        "deep_gated_vs_identity": exp15.exact_paired_wilcoxon(fold_metrics["deep_gated"], fold_metrics["deep_identity"], seed=16953),
        "deep_gated_vs_ungated": exp15.exact_paired_wilcoxon(fold_metrics["deep_gated"], fold_metrics["deep_ungated"], seed=16954),
    })
    holm3 = exp15.apply_holm_directional({
        "H4a_noisy_prose_living_mind_gated_vs_ungated_and_f1": h4a,
        "H4b_noisy_prose_living_mind_gated_vs_abelian_and_shuf_IUT": h4b,
        "H4c_noisy_prose_deep_1024_vs_identity_and_ungated_IUT": h4c,
    })

    return {
        "wall_s": round(time.perf_counter() - t0, 2),
        "n_folds": PROSE_N_FOLDS,
        "n_unseen_stories": PROSE_N_FOLDS * 20,
        "action_noise_eta": PROSE_ACTION_NOISE_ETA,
        "filler_frac": exp15.PROSE_FILLER_FRAC,
        "all_filler_fp": int(all_filler_fp),
        "min_fold_op_f1": min_f1,
        "mean_s3_f1": float(np.mean(fold_metrics["s3_f1"])),
        "mean_d4_f1": float(np.mean(fold_metrics["d4_f1"])),
        "means": {k: float(np.mean(v)) for k, v in fold_metrics.items()},
        "total_native_r_bg_identity_filler_steps": int(total_native_filler_steps),
        "total_active_gauge_steps": int(total_active_gauge_steps),
        "invariants": {
            "max_orth_err": float(max_orth_err),
            "max_det_err": float(max_det_err),
            "max_noether_norm_err": float(max_noether_err),
            "max_abelian_comm": float(max_ab_comm),
        },
        "oscillator_audit": {
            "primary_gated_total_ode_races": int(f4_g_ode),
            "primary_gated_recall_races": int(f4_g_rec_races),
            "primary_gated_recall_single_lit_rate": float(f4_g_rec_1lit / max(1, f4_g_rec_races)),
            "primary_gated_wta_races": int(f4_g_wta_races),
            "primary_gated_wta_single_lit_rate": float(f4_g_wta_1lit / max(1, f4_g_wta_races)),
            "primary_gated_wta_abstain_count": int(f4_g_wta_abstain),
        },
        "holm3": holm3,
    }


def _independently_audit_disjointness(problems: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """Independently verify zero train/test and zero EXP-NEXT-15 overlap directly from `problems_json`."""
    def _sig(p: Dict[str, Any]) -> Tuple[str, str, Tuple[str, ...]]:
        return (str(p["domain"]), json.dumps(p["gt_states"][0], sort_keys=True), tuple(str(o) for o in p["ops"]))

    p15_path = EXP15_DIR / "cache" / "exp_next_15_problems.json"
    if p15_path.exists():
        probs15 = json.loads(p15_path.read_text(encoding="utf-8"))
    else:
        import collect_exp_next_15_traces as exp15_col
        probs15 = exp15_col.generate_benchmark_problems(seed=15000)

    sigs15 = {_sig(p) for p in probs15}
    tr_sigs = {_sig(p) for p in problems if p["split"] == "train"}
    te_sigs = {_sig(p) for p in problems if p["split"] == "test"}
    return {
        "n_train": sum(1 for p in problems if p["split"] == "train"),
        "n_test": sum(1 for p in problems if p["split"] == "test"),
        "overlap_train_vs_test": len(tr_sigs & te_sigs),
        "overlap_test_vs_exp15": len(te_sigs & sigs15),
        "overlap_train_vs_exp15": len(tr_sigs & sigs15),
        "n_exp15_reference_sigs": len(sigs15),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-NEXT-16 Process 2 CPU64 Confirmatory Benchmark")
    parser.add_argument("--dry-run", action="store_true", help="Read synthetic traces from cache/dry_run/ and write dry-run JSON")
    args = parser.parse_args()

    t0 = time.perf_counter()
    in_dir = (CACHE_DIR / "dry_run") if args.dry_run else CACHE_DIR
    out_path = (CACHE_DIR / "dry_run" / "exp_next_16_dry_run_results.json") if args.dry_run else OUT_JSON_REAL
    mode = "dry_run_synthetic" if args.dry_run else "real_mlx_confirmatory"

    print("=" * 88, flush=True)
    print(f"EXP-NEXT-16 (CONV-022) PROCESS 2 PURE CPU64 CONFIRMATORY BENCHMARK (mode={mode})", flush=True)
    print("=" * 88, flush=True)

    # 1. Strict zero-ML import guard & 10-file SHA-256 verification
    ml_loaded_start = [m for m in FORBIDDEN_ML_MODULES if m in sys.modules]
    if ml_loaded_start:
        raise RuntimeError(f"Forbidden ML modules loaded: {ml_loaded_start}")

    manifest = json.loads((in_dir / "exp_next_16_traces_manifest.json").read_text(encoding="utf-8"))
    prob_path = in_dir / manifest["problems_file"]
    problems = json.loads(prob_path.read_text(encoding="utf-8"))
    train_probs = [p for p in problems if p["split"] == "train"]
    test_probs = [p for p in problems if p["split"] == "test"]

    sha_locks: Dict[str, str] = {
        "preregistration_md": sha256_file(PREREG_MD),
        "collector_py": sha256_file(COLLECTOR_PY),
        "bench_py": sha256_file(BENCH_PY),
        "living_mind_organ_transplant_py": sha256_file(TRANSPLANT_MOD_PY),
        "d433_body_py": sha256_file(D433_BODY_PY),
        "problems_json": sha256_file(prob_path),
    }
    if sha_locks["problems_json"] != manifest["problems_sha256"]:
        raise RuntimeError("problems_json SHA-256 mismatch vs manifest!")
    if not sha_locks["d433_body_py"].startswith(PINNED_D433_BODY_SHA256_PREFIX):
        raise RuntimeError(f"d433_body.py SHA-256 mismatch: {sha_locks['d433_body_py']}")

    traces_by_donor: Dict[str, Dict[int, Dict[str, Any]]] = {}
    parser_mismatches = 0
    for dn in DONOR_NAMES:
        t_path = in_dir / manifest["donors"][dn]["trace_file"]
        t_sha = sha256_file(t_path)
        if t_sha != manifest["donors"][dn]["trace_sha256"]:
            raise RuntimeError(f"Trace SHA-256 mismatch for {dn}!")
        sha_locks[f"trace_{dn}"] = t_sha
        tr_map = load_traces_by_pid(t_path)
        traces_by_donor[dn] = tr_map
        # Independent cross-process parser parity check on every single record!
        for p in problems:
            rec = tr_map[int(p["problem_id"])]
            rep_steps, rep_final = exp15.reparse_raw_trace(p, rec["raw_response"])
            if rep_steps != rec["parsed_step_states"] or rep_final != rec["parsed_final_state"]:
                parser_mismatches += 1

    # Strict 10/10 cross-process SHA-256 parity check vs Process 1 manifest!
    man_locks = manifest.get("sha256_locks", {})
    if set(man_locks.keys()) != set(sha_locks.keys()):
        raise RuntimeError(f"Manifest sha256_locks key mismatch: {sorted(man_locks.keys())} vs {sorted(sha_locks.keys())}")
    for lk, lv in sha_locks.items():
        if not lv or man_locks.get(lk) != lv:
            raise RuntimeError(f"Cross-process SHA-256 mismatch on '{lk}': P1={man_locks.get(lk)} vs P2={lv}")
    indep_disj = _independently_audit_disjointness(problems)

    print(f"[Locks] 10/10 cross-process SHA-256 locks matched | parser mismatches = {parser_mismatches}/1800 | indep_disj={indep_disj}", flush=True)

    # 2. Unsupervised sector + move routing + train-whitened CC + SO(32) time-cell keys (ZERO test leakage)
    embed_cc = exp15.load_cc_embedder()
    routing = exp15.build_unsupervised_routing(train_probs, test_probs, embed_cc)
    raud = routing["audit_diagnostics"]

    fold_slot_counters: Dict[int, int] = {}
    test_slots: List[int] = []
    for p in test_probs:
        fid = int(p["fold_id"])
        sl = fold_slot_counters.get(fid, 0)
        fold_slot_counters[fid] = sl + 1
        test_slots.append(sl)
    _, K_te_prompts, key_diag = build_train_whitened_timecell_keys(
        routing["X_train"], routing["X_test"], test_slots, sem_dim=32, dim_out=AMBIENT_DIM, eps=1e-3
    )
    teachers = {dn: exp15.evaluate_teacher_mc6_and_em(test_probs, traces_by_donor[dn]) for dn in DONOR_NAMES}
    print(f"[Routing] sector_purity={raud['train_sector_purity']:.4f}/{raud['test_sector_purity']:.4f}, unseen_move={raud['test_paraphrase_move_purity_by_sector']}", flush=True)

    # 3. Family 1 — Soft Coherence-Gated Pooling & Byzantine Stress Test
    print("\n[Family 1] Soft Coherence-Gated Cross-Company Pooling + 8-Model Byzantine Stress...", flush=True)
    fam1, bundles = run_family1_soft_gated_pooling(train_probs, test_probs, traces_by_donor, routing)
    print(
        f"  soft4={fam1['models']['soft_gated_4model']['overall_acc']*100:.2f}% | "
        f"win4={fam1['models']['winner_mosaic_4model']['overall_acc']*100:.2f}% | "
        f"soft8_byz={fam1['models']['soft_gated_8model_byzantine']['overall_acc']*100:.2f}% vs "
        f"raw_eq8_byz={fam1['models']['raw_equal_pool_8model_byzantine']['overall_acc']*100:.2f}% "
        f"(all_byz_zero={fam1['all_byzantine_weights_exact_zero']})",
        flush=True,
    )

    # 4. Family 2 — Stressed Live LivingMindS2Body Transplant (M_fast=24, 20deg noise, Zero-argmax WTA)
    print("\n[Family 2] Stressed Live `LivingMindS2Body` Transplant (M_fast=24, 20 deg noise, Zero-argmax WTA)...", flush=True)
    fam2 = run_family2_stressed_living_mind(bundles, test_probs, K_te_prompts, routing, teachers)
    p2_a = fam2["arms"]["living_mind_stressed_soft_gated"]
    print(
        f"  LM_stressed={p2_a['overall_acc']*100:.2f}% (1-lit recall={p2_a['oscillator_audit']['recall_single_lit_rate']*100:.1f}%, "
        f"WTA 1-lit={p2_a['oscillator_audit']['wta_single_lit_rate']*100:.1f}%) vs "
        f"Abelian={fam2['arms']['living_mind_stressed_abelian']['overall_acc']*100:.2f}% | "
        f"Shuf={fam2['arms']['living_mind_stressed_step_shuffled']['overall_acc']*100:.2f}% | "
        f"90deg={fam2['arms']['living_mind_90deg_noise_control']['overall_acc']*100:.2f}%",
        flush=True,
    )

    # 5. Family 3 — Deep Multi-Level Stacked Interruptions (depth=1..3, 25% FP writes) + R3 Mid-Thought Reboot
    print("\n[Family 3] Deep Stacked Multitasking (depth=1..3, 25% FP outer writes) + R3 Depth-3 Reboot...", flush=True)
    fam3, r3_audit = run_family3_deep_stacked_multitasking_and_r3(bundles, test_probs, routing)
    print(
        f"  All-depths Push/Pop={fam3['overall_means']['push_pop']*100:.2f}% vs NoPush={fam3['overall_means']['nopush']*100:.2f}% | "
        f"Deep d=2,3={fam3['deep_d23_means']['push_pop']*100:.2f}% vs Abelian={fam3['deep_d23_means']['abelian']*100:.2f}% | "
        f"min_pop_cos={fam3['min_pop_outer_c0_restore_cos']:.5f} | R3 zero_diff={r3_audit['exact_zero_diff_passed']} ({r3_audit['serialized_mind_size_kb']} KB)",
        flush=True,
    )

    # 6. Family 4 — Noisy 25%-Error Raw-Prose Ear Curing d433 inside LivingMindS2Body (400 unseen stories)
    print("\n[Family 4] Noisy 25%-Error Raw-Prose Ear -> `LivingMindS2Body` (400 unseen 512-1024-clause stories)...", flush=True)
    fam4 = run_family4_noisy_prose_living_mind(embed_cc)
    print(
        f"  Gated={fam4['means']['gated']*100:.2f}% (min_F1={fam4['min_fold_op_f1']:.4f}, all_filler_fp={fam4['all_filler_fp']}) vs "
        f"Ungated={fam4['means']['ungated']*100:.2f}% | Abelian={fam4['means']['abelian']*100:.2f}% | "
        f"OrderShuf={fam4['means']['order_shuf']*100:.2f}% | Deep1024={fam4['means']['deep_gated']*100:.2f}% vs ID={fam4['means']['deep_identity']*100:.2f}%",
        flush=True,
    )

    # 7. Final Mandatory Non-Statistical Audits & 12-Hypothesis Scorecard
    ml_loaded_end = [m for m in FORBIDDEN_ML_MODULES if m in sys.modules]
    zero_argmax_ast = verify_zero_argmax_in_wta_ast()
    git_head_p2 = git_rev_parse(PM_ROOT)
    git_dirty_p2 = git_is_dirty(PM_ROOT)
    d433_snapshot_after = _snapshot_dir(D433_DIR)
    zero_writes_to_foundation = (
        _D433_SNAPSHOT_BEFORE == d433_snapshot_after
        and sha_locks["d433_body_py"].startswith(PINNED_D433_BODY_SHA256_PREFIX)
    )
    max_orth_all = max(
        fam1["invariants"]["soft4_max_orth_err"],
        fam1["invariants"]["soft8_max_orth_err"],
        max(a["wire_algebraic_identities"]["max_orth_err"] for a in fam2["arms"].values()),
        fam3["invariants"]["max_orth_err"],
        fam4["invariants"]["max_orth_err"],
    )
    max_det_all = max(
        max(a["wire_algebraic_identities"]["max_det_err"] for a in fam2["arms"].values()),
        fam3["invariants"]["max_det_err"],
        fam4["invariants"]["max_det_err"],
    )
    max_noether_all = max(
        max(a["max_noether_norm_err"] for a in fam2["arms"].values()),
        fam3["invariants"]["max_noether_norm_err"],
        fam4["invariants"]["max_noether_norm_err"],
    )
    max_abelian_comm_all = max(
        fam1["invariants"]["max_abelian_comm"],
        fam4["invariants"]["max_abelian_comm"],
    )

    mandatory_audits = {
        "zero_ml_imports": len(ml_loaded_end) == 0,
        "git_clean_both_processes_and_head_matched": (
            (not bool(manifest["git_dirty_platonic_manifolds"]))
            and (not git_dirty_p2)
            and (str(manifest["git_head_platonic_manifolds"]) == git_head_p2)
        ),
        "all_10_sha_locks_verified": (
            len(sha_locks) == 10
            and all(bool(v) for v in sha_locks.values())
            and all(man_locks.get(k) == v for k, v in sha_locks.items())
            and sha_locks["d433_body_py"].startswith(PINNED_D433_BODY_SHA256_PREFIX)
        ),
        "zero_cross_process_parser_mismatches": parser_mismatches == 0,
        "zero_train_test_and_exp15_overlap": (
            indep_disj["overlap_train_vs_test"] == 0
            and indep_disj["overlap_test_vs_exp15"] == 0
            and indep_disj["overlap_train_vs_exp15"] == 0
            and indep_disj == manifest["disjointness_audit"]
        ),
        "unsupervised_sector_purity_100": (raud["train_sector_purity"] == 1.0 and raud["test_sector_purity"] == 1.0),
        "unseen_paraphrase_move_purity_ge_099": min(raud["test_paraphrase_move_purity_by_sector"]) >= 0.99,
        "so64_orth_err_lt_1e13": max_orth_all < 1e-13,
        "so64_det_err_lt_1e13": max_det_all < 1e-13,
        "noether_norm_err_lt_1e13": max_noether_all < 1e-13,
        "abelian_comm_lt_1e13": max_abelian_comm_all < 1e-13,
        "all_byzantine_weights_exact_zero": bool(fam1["all_byzantine_weights_exact_zero"]),
        "stressed_recall_single_lit_ge_095": p2_a["oscillator_audit"]["recall_single_lit_rate"] >= 0.95,
        "stressed_wta_single_lit_ge_095": p2_a["oscillator_audit"]["wta_single_lit_rate"] >= 0.95,
        "zero_argmax_in_wta_ast": bool(zero_argmax_ast),
        "min_pop_outer_restore_cos_ge_099": fam3["min_pop_outer_c0_restore_cos"] >= 0.99,
        "r3_depth3_mid_thought_exact_zero_diff": bool(r3_audit["exact_zero_diff_passed"]),
        "all_filler_fp_exact_zero": fam4["all_filler_fp"] == 0,
        "all_monotone_legal": bool(fam1["invariants"]["all_monotone_legal"]),
        "zero_writes_to_foundation": bool(zero_writes_to_foundation),
    }
    mandatory_audits["all_mandatory_audits_passed"] = all(mandatory_audits.values())

    scorecard: Dict[str, Any] = {}
    n_pass = 0
    for f_label, f_dict in (("fam1", fam1), ("fam2", fam2), ("fam3", fam3), ("fam4", fam4)):
        for hk, hv in f_dict["holm3"].items():
            scorecard[hk] = {"family": f_label, "p_raw": hv["p_raw"], "p_holm": hv["p_holm"], "passed": bool(hv["passed"])}
            n_pass += int(bool(hv["passed"]))

    wall_s = round(time.perf_counter() - t0, 2)
    payload = {
        "experiment": "exp_next_16_stage_s3_living_mind_confirmatory",
        "mode": mode,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "zero_nn_version": zero_nn.__version__,
        "seed": SEED_EXP16,
        "total_cpu_wall_s": wall_s,
        "git_head_platonic_manifolds": git_head_p2,
        "git_dirty_platonic_manifolds": git_dirty_p2,
        "sha256_locks": sha_locks,
        "independent_disjointness_audit": indep_disj,
        "global_invariants": {
            "max_orth_err": float(max_orth_all),
            "max_det_err": float(max_det_all),
            "max_noether_norm_err": float(max_noether_all),
            "max_abelian_comm": float(max_abelian_comm_all),
        },
        "collector_manifest_summary": manifest,
        "unsupervised_routing_audit": raud,
        "train_whitened_timecell_key_diag": key_diag,
        "blackbox_4_llm_teachers_test": {
            dn: {k: v for k, v in tv.items() if k != "mc6_fold_accs"} for dn, tv in teachers.items()
        },
        "family1_soft_gated_pooling_and_byzantine": fam1,
        "family2_stressed_living_mind_transplant": fam2,
        "family3_deep_stacked_multitasking": fam3,
        "r3_depth3_mid_thought_serialization": r3_audit,
        "family4_noisy_prose_living_mind": fam4,
        "audits": mandatory_audits,
        "scorecard": {"n_passed": n_pass, "n_total": 12, "hypotheses": scorecard},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 88, flush=True)
    print(f"EXP-NEXT-16 ({mode}) DONE in {wall_s:.2f}s | Scorecard: {n_pass}/12 PASS | Mandatory Audits: {mandatory_audits['all_mandatory_audits_passed']}", flush=True)
    print(f"Saved -> {out_path.relative_to(PM_ROOT)}", flush=True)
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()
