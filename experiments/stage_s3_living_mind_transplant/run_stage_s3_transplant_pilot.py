#!/usr/bin/env python3
"""
Stage S3 Cross-Track Pilot: Black-Box LLM Geometric Organ Transplant Into `LivingMindS2Body` (`d433`).

Strict Zero-AI / Zero-NN / Pure Physics & Geometry:
  - ZERO PyTorch / MLX / JAX / Transformers / scikit-learn / backprop / SGD.
  - Strictly READ-ONLY import of `Foundation`'s calibrated `d433_body.py` (`LivingMindS2Body` &
    `MetriplecticGaugeWire`) — ZERO writes anywhere inside `../foundation/`.
  - Strictly ZERO ground-truth labels in black-box harvesting, sector discovery, or prose filler gating.
  - Strictly LIVE coupled-oscillator `C0` Stuart-Landau ODE settling (`present_and_learn`, `query_recall`,
    `metriplectic_push_outer`, `metriplectic_pop_outer`, `metriplectic_bind_clause`) — ZERO bypass,
    ZERO `argmax` in recall, ZERO Python stack in nested interruption recovery!

Four Live Physical Transplant Pillars:
  1. Live Oscillator Black-Box Reasoning (`180` held-out `seed=15000` test problems across `20` folds):
     Transplants our unsupervised 3-company (`Alibaba Qwen3-4B` + `Microsoft Phi-4-mini` +
     `Google Gemma-3-4B`) `O(24) -> SO(64)` harvested geometry into `LivingMindS2Body` and recalls
     answers strictly through live `C0` coupled-oscillator dynamics using real `train`-whitened
     `CC_dirJW_p0.5` natural-language prompt cues.
  2. Live Interrupted Nested Multi-Domain Multitasking (`60` cross-domain nested pairs + `10` episodic
     distractors per episode): Pauses an in-flight black-box reasoning chain via `metriplectic_push_outer`
     (`I_outer` commit slots + isometric depth rotor `R_push`, ZERO Python stack), solves an interrupting
     task in a DIFFERENT harvested domain + stores 10 episodic distractors in `Q_in`, then resumes via
     live zero-`argmax` `C0` `metriplectic_pop_outer()`!
  3. Curing `d433` `Probe C`'s Pre-Parsed Harness Gap: Streams `100` unseen paraphrased `512-1,024`-clause
     English stories (`90%` novel distractors across `16` unseen narrative scenes) directly through our
     zero-backprop `CC_dirJW_p0.5` filler gate (`R_bg = I` native transparency in `MetriplecticGaugeWire`)
     and binds/recalls final states strictly through live `LivingMindS2Body` `C0` oscillator dynamics!
  4. `R3` Bit-Exact Mid-Thought Persistent Mind Serialization (`to_bytes` -> reboot -> `from_bytes`):
     Serializes the entire transplanted Living Mind (oscillator traces + live suspended `I_outer` state +
     active `MetriplecticGaugeWire`) mid-thought, verifies `max_abs_state_diff == 0.0`, and completes the
     paused black-box reasoning chain on the rebooted organism with `0.0` readout discrepancy!
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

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
D433_DIR = (
    CL_ROOT
    / "foundation"
    / "experiments"
    / "lm_core"
    / "organism"
    / "studies"
    / "d433_stage_s1b_s2_metriplectic_dual_task_nonabelian"
)
EXP15_DIR = PM_ROOT / "experiments" / "exp_next_15_multimodel_harvesting"
EXP15_CACHE = EXP15_DIR / "cache"
RESULTS_OUT = PM_ROOT / "results" / "stage_s3_living_mind_transplant_pilot.json"

for _p in (str(PM_ROOT), str(EXP15_DIR), str(D433_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Strictly read-only import of Foundation's d433 Living Mind body
from d433_body import LivingMindS2Body, MetriplecticGaugeWire, S2BodyConfig  # noqa: E402

# Reusable pure-physics Zero-NN harvesting + EXP-NEXT-15 unsupervised data loaders
import bench_exp_next_15_multimodel_harvesting as exp15  # noqa: E402
from zero_nn.multimodel_geometric_harvesting import (  # noqa: E402
    discover_prose_gauge_operators,
    harvest_multimodel_geometric_bundle,
)
from zero_nn.procrustes_gauge import real_schur_torus_basis  # noqa: E402
from zero_nn.trace_manifold_transfer import (  # noqa: E402
    fit_abelian_step_bank,
    rollout_associative_step_chain,
)


def _unit_vec(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    n = float(np.linalg.norm(v))
    return v / n if n > eps else np.zeros_like(v)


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


def embed_o_to_so64(R: np.ndarray, dim_target: int = 64) -> np.ndarray:
    """
    Exact isometric embedding `O(d) -> SO(dim_target)` (`d < dim_target`):
      R_64 = block_diag(R, [[det(R)]], I_{dim_target - d - 1})
    Guarantees:
      - `||R_64^T R_64 - I||_F == ||R^T R - I||_F < 1e-14`
      - `det(R_64) == +1.0` exact (even for odd permutations / reflections with `det(R) == -1`)
      - Zero leakage into the active `d`-dimensional fiber coordinates `[0..d-1]`.
    """
    R = np.asarray(R, dtype=np.float64)
    d = R.shape[0]
    if R.shape != (d, d) or d + 1 > dim_target:
        raise ValueError(f"Bad matrix shape {R.shape} for target dim {dim_target}")
    R64 = np.eye(dim_target, dtype=np.float64)
    R64[:d, :d] = R
    det_r = float(np.linalg.det(R))
    R64[d, d] = 1.0 if det_r >= 0.0 else -1.0
    return R64


def embed_vec_to_s63(z: np.ndarray, dim_target: int = 64) -> np.ndarray:
    z = _unit_vec(z)
    out = np.zeros(dim_target, dtype=np.float64)
    out[: len(z)] = z
    return out


def build_train_whitened_prompt_keys(
    X_train_raw: np.ndarray,
    X_test_raw: np.ndarray,
    test_fold_ids: List[int],
    *,
    sem_dim: int = 32,
    dim_out: int = 64,
    eps: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Build exact `64D` unit sensory-episode cues on `S^{63}` combining:
      - `[0:32]`: strictly train-only symmetric Mahalanobis whitened `CC_dirJW_p0.5` prompt cue
        (`W = (G_train + eps I)^{-1/2}`, ZERO test leakage!), and
      - `[32:64]`: exact `SO(32)` cyclic time-cell rotor (`R_time^slot u_0`, orthonormal across
        slots within an episode — literally Living Mind's isometric `BellTransport` time cell!).
    Two prompts in the same domain therefore share semantic geometry while remaining cleanly
    separable (`cos <= 0.50 < h_bar = 0.80`) inside live `C0` Stuart-Landau WTA races!
    """
    d_in = X_train_raw.shape[1]
    d_s = min(int(sem_dim), d_in, int(dim_out) // 2)
    d_t = int(dim_out) - d_s
    mu = np.mean(X_train_raw, axis=0, keepdims=True)
    Xc_tr = X_train_raw - mu
    Xc_te = X_test_raw - mu
    _, _, Vt = np.linalg.svd(Xc_tr, full_matrices=False)
    Vs = Vt[:d_s].T
    Z_tr = Xc_tr @ Vs
    Z_te = Xc_te @ Vs
    cov = (Z_tr.T @ Z_tr) / float(max(1, len(Z_tr)))
    evals, evecs = np.linalg.eigh(cov)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(evals, 0.0) + float(eps))
    W = (evecs * inv_sqrt[None, :]) @ evecs.T
    S_tr = _row_normalize(Z_tr @ W)
    S_te = _row_normalize(Z_te @ W)

    # Isometric cyclic time-cell rotor in SO(d_t): 16 mutually orthogonal 2D planes (exact R_time^T R_time = I)
    n_slots = d_t // 2
    slot_vecs = np.zeros((n_slots, d_t), dtype=np.float64)
    for k in range(n_slots):
        slot_vecs[k, 2 * k] = 1.0

    # Assign within-fold episode time-cell slot deterministically (0..8 for each 9-item fold)
    fold_counters: Dict[int, int] = {}
    K_te = np.zeros((len(S_te), dim_out), dtype=np.float64)
    for i, fid in enumerate(test_fold_ids):
        sl = fold_counters.get(int(fid), 0)
        fold_counters[int(fid)] = sl + 1
        K_te[i, :d_s] = S_te[i]
        K_te[i, d_s:] = slot_vecs[sl % n_slots]
    K_te = _row_normalize(K_te)

    # Audit strictly within-fold max off-diagonal cosine (what C0 actually competes against!)
    max_within_fold_cos = -1.0
    by_f: Dict[int, List[int]] = {}
    for i, fid in enumerate(test_fold_ids):
        by_f.setdefault(int(fid), []).append(i)
    for idxs in by_f.values():
        kf = K_te[idxs]
        gf = kf @ kf.T
        np.fill_diagonal(gf, -1.0)
        max_within_fold_cos = max(max_within_fold_cos, float(np.max(gf)))

    K_tr = np.zeros((len(S_tr), dim_out), dtype=np.float64)
    K_tr[:, :d_s] = S_tr
    K_tr[:, d_s] = 1.0
    K_tr = _row_normalize(K_tr)

    diag = {
        "train_n": int(len(K_tr)),
        "test_n": int(len(K_te)),
        "sem_dim": int(d_s),
        "time_cell_dim": int(d_t),
        "max_within_fold_offdiag_cos": float(max_within_fold_cos),
    }
    return K_tr, K_te, diag


def dock_bundle_into_wire(
    bundle: Dict[str, Any],
    *,
    dim_target: int = 64,
    is_abelian_control: bool = False,
) -> MetriplecticGaugeWire:
    """
    Embed all sector-move operators `R_{s,m} in O(24)` isometrically into ONE `SO(64)` `MetriplecticGaugeWire`.
    NOTE: `bank['R_sectors'][s, m]` uses row-vector right-multiplication `z_next = z @ R_op`, whereas
    `MetriplecticGaugeWire.transport_step` uses column-vector left-multiplication `z_next = R @ z`,
    so we dock exact transpose `R_op.T`!
    """
    op_matrices: Dict[int, np.ndarray] = {}
    R_sec = bundle["bank"]["R_sectors"]  # shape (n_sectors, n_moves, d, d)
    n_sec, n_mv, d, _ = R_sec.shape
    for s_idx in range(n_sec):
        for m_id in range(n_mv):
            op_id = int(s_idx) * 100 + int(m_id)
            op_matrices[op_id] = embed_o_to_so64(R_sec[s_idx, m_id].T, dim_target=dim_target)
    return MetriplecticGaugeWire(
        dim=dim_target,
        op_matrices=op_matrices,
        dof_per_op=d * (d - 1) // 2,
        is_abelian_control=is_abelian_control,
    )


def evaluate_live_oscillator_transplant(
    name: str,
    bundle: Dict[str, Any],
    test_probs: List[Dict[str, Any]],
    X_test_base: np.ndarray,
    K_test_prompts: np.ndarray,
    pid_to_sec: Dict[int, int],
    pid_to_moves: Dict[int, List[int]],
    *,
    is_abelian_control: bool = False,
    shuffle_steps_seed: int | None = None,
    base_seed: int = 16000,
) -> Dict[str, Any]:
    """
    Pillar 1: Run all 180 held-out test problems across 20 disjoint folds strictly inside live
    `LivingMindS2Body` coupled-oscillator `C0` ODE dynamics (ZERO bypass, ZERO `argmax` in recall!).
    """
    wire_proto = dock_bundle_into_wire(bundle, dim_target=64, is_abelian_control=is_abelian_control)
    alg_id = wire_proto.verify_algebraic_identities()

    rng_shuf = np.random.default_rng(shuffle_steps_seed) if shuffle_steps_seed is not None else None
    fibers = bundle["sector_fibers"]
    bank = bundle["bank"]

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

    cfg = S2BodyConfig(dim=64, n_fast_registers=64, n_outer_registers=32, n_steps=90, gap_steps=24)

    fold_accs: List[float] = []
    static_fold_accs: List[float] = []
    dom_hits: Dict[str, List[float]] = {"d1_s3_slots": [], "d2_aff_mod13": [], "d3_dihedral_d4": []}
    cos_live_vs_static: List[float] = []
    total_ode_races = 0
    total_recall_races = 0
    total_recall_single_lit = 0
    max_gap_power = 0.0
    max_noether_err = 0.0
    max_fold_key_cos = 0.0
    n_oov = 0

    for fold_id in range(20):
        items = by_fold[fold_id]
        kf = np.stack([K_test_prompts[idx_p] for idx_p, _, _ in items], axis=0)
        gf = kf @ kf.T
        np.fill_diagonal(gf, -1.0)
        max_fold_key_cos = max(max_fold_key_cos, float(np.max(gf)))

        wire = dock_bundle_into_wire(bundle, dim_target=64, is_abelian_control=is_abelian_control)
        body = LivingMindS2Body(cfg, seed=base_seed + fold_id, wire=wire)

        # Phase A: Reason every problem in the fold on LivingMind's MetriplecticGaugeWire and bind
        # its final state into LIVE coupled-oscillator memory (`C0/C1` ODE, ZERO bypass!)
        static_finals: List[np.ndarray] = []
        for idx_p, p, mids in items:
            pid = int(p["problem_id"])
            s = pid_to_sec[pid]
            f_info = fibers[s]
            Z_f = f_info["Z_fiber"]
            s2i = f_info["state_to_idx"]
            s0 = exp15.canonical_state_key(p["gt_states"][0])
            k_prompt = K_test_prompts[idx_p]

            if s0 in s2i:
                z0_24 = Z_f[s2i[s0]]
                body.metriplectic_load_entity(embed_vec_to_s63(z0_24, 64))
                for m_id in mids:
                    body.metriplectic_transport_token(int(s) * 100 + int(m_id))
                body.metriplectic_bind_clause(k_prompt, commit_broadcast=0.0)
                ro = rollout_associative_step_chain(z0_24, mids, bank, base_vec=X_test_base[idx_p])
                static_finals.append(ro["z_final"])
            else:
                static_finals.append(np.zeros(Z_f.shape[1], dtype=np.float64))

        # Phase B: Delayed Readout STRICTLY via live zero-argmax `C0` ODE `query_recall`!
        f_live_hits: List[float] = []
        f_stat_hits: List[float] = []
        for (idx_p, p, _), z_stat in zip(items, static_finals):
            pid = int(p["problem_id"])
            s = pid_to_sec[pid]
            f_info = fibers[s]
            Z_f = f_info["Z_fiber"]
            s2i = f_info["state_to_idx"]
            k_prompt = K_test_prompts[idx_p]

            rec = body.query_recall(k_prompt)
            y_live_24 = _unit_vec(rec["y_out"][: Z_f.shape[1]])
            if np.linalg.norm(z_stat) > 1e-9:
                cos_live_vs_static.append(float(np.dot(y_live_24, _unit_vec(z_stat))))

            scores_live = []
            scores_stat = []
            for c_st in p["candidates"]:
                ck = exp15.canonical_state_key(c_st)
                if ck in s2i:
                    zc = Z_f[s2i[ck]]
                    scores_live.append(float(np.dot(y_live_24, zc)))
                    scores_stat.append(float(np.dot(z_stat, zc)))
                else:
                    n_oov += 1
                    scores_live.append(-1e9)
                    scores_stat.append(-1e9)

            hit_live = 1.0 if int(np.argmax(scores_live)) == int(p["gt_cand_idx"]) else 0.0
            hit_stat = 1.0 if int(np.argmax(scores_stat)) == int(p["gt_cand_idx"]) else 0.0
            f_live_hits.append(hit_live)
            f_stat_hits.append(hit_stat)
            dom_hits[p["domain"]].append(hit_live)

        fold_accs.append(float(np.mean(f_live_hits)))
        static_fold_accs.append(float(np.mean(f_stat_hits)))
        aud = body.audit_stats()
        total_ode_races += int(aud["total_ode_races"])
        total_recall_races += int(aud["recall_races"])
        total_recall_single_lit += int(body.recall_single_lit)
        max_gap_power = max(max_gap_power, float(aud["max_gap_residual_power"]))
        max_noether_err = max(max_noether_err, float(wire.max_noether_norm_err))

    return {
        "arm": name,
        "live_oscillator_overall_acc": float(np.mean(fold_accs)),
        "static_zero_nn_ref_acc": float(np.mean(static_fold_accs)),
        "live_minus_static_pp": float((np.mean(fold_accs) - np.mean(static_fold_accs)) * 100.0),
        "live_d1_acc": float(np.mean(dom_hits["d1_s3_slots"])),
        "live_d2_acc": float(np.mean(dom_hits["d2_aff_mod13"])),
        "live_d3_acc": float(np.mean(dom_hits["d3_dihedral_d4"])),
        "fold_accs": fold_accs,
        "mean_cos_live_vs_static": float(np.mean(cos_live_vs_static)),
        "min_cos_live_vs_static": float(np.min(cos_live_vs_static)),
        "test_cand_oov": int(n_oov),
        "wire_algebraic_identities": alg_id,
        "max_noether_norm_err": float(max_noether_err),
        "max_within_fold_prompt_key_cos": float(max_fold_key_cos),
        "oscillator_audit": {
            "total_ode_races": int(total_ode_races),
            "recall_races": int(total_recall_races),
            "recall_single_lit": int(total_recall_single_lit),
            "recall_single_lit_rate": float(total_recall_single_lit / max(1, total_recall_races)),
            "max_gap_residual_power": float(max_gap_power),
        },
    }


def run_pillar2_nested_multitask_and_pillar4_r3(
    bundle: Dict[str, Any],
    test_probs: List[Dict[str, Any]],
    K_test_prompts: np.ndarray,
    pid_to_sec: Dict[int, int],
    pid_to_moves: Dict[int, List[int]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Pillar 2: Live Interrupted Nested Multi-Domain Multitasking (`60` cross-domain nested pairs +
    `10` episodic distractor memories in `Q_in`, using `metriplectic_push_outer` / `pop_outer` —
    ZERO Python stack, strictly live `C0` ODE recall!).
    Pillar 4: `R3` Bit-Exact Mid-Thought Serialization (`to_bytes` -> reboot -> `from_bytes`) tested
    live on all `20` folds right after `push_outer` + interruption!
    """
    fibers = bundle["sector_fibers"]
    by_fold: Dict[int, List[Tuple[int, Dict[str, Any]]]] = {f: [] for f in range(20)}
    for idx_p, p in enumerate(test_probs):
        by_fold[int(p["fold_id"])].append((idx_p, p))

    cfg = S2BodyConfig(dim=64, n_fast_registers=64, n_outer_registers=32, n_steps=90, gap_steps=24)

    outer_hits_nested: List[float] = []
    outer_hits_nopush: List[float] = []
    inter_hits: List[float] = []
    both_hits: List[float] = []
    distractor_hits: List[float] = []
    pop_restore_cosines: List[float] = []
    fold_outer_nested: List[float] = []
    fold_outer_nopush: List[float] = []

    r3_max_state_diff = 0.0
    r3_max_readout_diff = 0.0
    r3_blob_sizes: List[int] = []
    r3_n_checked = 0

    for fold_id in range(20):
        items = by_fold[fold_id]
        by_dom: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {
            "d1_s3_slots": [], "d2_aff_mod13": [], "d3_dihedral_d4": []
        }
        for idx_p, p in items:
            by_dom[p["domain"]].append((idx_p, p))

        pairs = [
            (by_dom["d1_s3_slots"][0], by_dom["d2_aff_mod13"][0]),
            (by_dom["d2_aff_mod13"][1], by_dom["d3_dihedral_d4"][1]),
            (by_dom["d3_dihedral_d4"][2], by_dom["d1_s3_slots"][2]),
        ]

        f_nest: List[float] = []
        f_nop: List[float] = []
        rng_ep = np.random.default_rng(17000 + fold_id)

        for pair_idx, ((idx_a, pa), (idx_b, pb)) in enumerate(pairs):
            sa = pid_to_sec[int(pa["problem_id"])]
            sb = pid_to_sec[int(pb["problem_id"])]
            mids_a = list(pid_to_moves[int(pa["problem_id"])])
            mids_b = list(pid_to_moves[int(pb["problem_id"])])
            mid = max(1, len(mids_a) // 2)

            fa = fibers[sa]
            fb = fibers[sb]
            z0_a = fa["Z_fiber"][fa["state_to_idx"][exp15.canonical_state_key(pa["gt_states"][0])]]
            z0_b = fb["Z_fiber"][fb["state_to_idx"][exp15.canonical_state_key(pb["gt_states"][0])]]

            dist_keys = _row_normalize(rng_ep.standard_normal((10, 64)))
            dist_vals = _row_normalize(rng_ep.standard_normal((10, 64)))

            # --- Arm 1: LivingMind WITH isometric `push_outer` / `pop_outer` (`I_outer (+) Q_in`) ---
            wire = dock_bundle_into_wire(bundle, dim_target=64)
            body = LivingMindS2Body(cfg, seed=17100 + fold_id * 10 + pair_idx, wire=wire)

            # 1. Start Outer Problem A, execute first half of black-box harvested moves
            body.metriplectic_load_entity(embed_vec_to_s63(z0_a, 64))
            for m_id in mids_a[:mid]:
                body.metriplectic_transport_token(int(sa) * 100 + int(m_id))
            z_partial_a = wire.z_work.copy()

            # 2. Suspend Outer A into `I_outer` commit slots via live `C0/C1` + isometric `R_push`!
            body.metriplectic_push_outer(commit_broadcast=1.0)

            # 3. Store 10 episodic distractors in `Q_in` AND completely solve Interruption Problem B!
            for dk, dv in zip(dist_keys, dist_vals):
                body.present_and_learn(dk, dv, commit_broadcast=0.0)

            body.metriplectic_load_entity(embed_vec_to_s63(z0_b, 64))
            for m_id in mids_b:
                body.metriplectic_transport_token(int(sb) * 100 + int(m_id))
            kb_key = K_test_prompts[idx_b]
            body.metriplectic_bind_clause(kb_key, commit_broadcast=0.0)

            # Pillar 4 (`R3` bit-exact mid-thought teleport): run on pair_idx == 0 of EVERY fold (20 folds!)
            body_rebooted = None
            if pair_idx == 0:
                blob = body.to_bytes()
                r3_blob_sizes.append(len(blob))
                body_rebooted = LivingMindS2Body.from_bytes(blob)
                r3_max_state_diff = max(r3_max_state_diff, float(body.max_abs_state_diff(body_rebooted)))
                r3_n_checked += 1

            # 4. Resume Outer A strictly via LIVE zero-`argmax` `C0` `metriplectic_pop_outer()`!
            body.metriplectic_pop_outer()
            z_restored_a = wire.z_work.copy()
            pop_restore_cosines.append(float(np.dot(_unit_vec(z_restored_a), _unit_vec(z_partial_a))))

            # 5. Finish remaining moves of Outer A from the live `C0`-recalled state!
            for m_id in mids_a[mid:]:
                body.metriplectic_transport_token(int(sa) * 100 + int(m_id))
            ka_key = K_test_prompts[idx_a]
            body.metriplectic_bind_clause(ka_key, commit_broadcast=0.0)

            rec_a = body.query_recall(ka_key)
            rec_b = body.query_recall(kb_key)
            ya_24 = _unit_vec(rec_a["y_out"][: fa["Z_fiber"].shape[1]])
            yb_24 = _unit_vec(rec_b["y_out"][: fb["Z_fiber"].shape[1]])

            if body_rebooted is not None:
                body_rebooted.metriplectic_pop_outer()
                for m_id in mids_a[mid:]:
                    body_rebooted.metriplectic_transport_token(int(sa) * 100 + int(m_id))
                body_rebooted.metriplectic_bind_clause(ka_key, commit_broadcast=0.0)
                rec_a2 = body_rebooted.query_recall(ka_key)
                r3_max_readout_diff = max(
                    r3_max_readout_diff,
                    float(np.max(np.abs(rec_a["y_out"] - rec_a2["y_out"]))),
                )

            sc_a = [float(np.dot(ya_24, fa["Z_fiber"][fa["state_to_idx"][exp15.canonical_state_key(c)]])) for c in pa["candidates"]]
            sc_b = [float(np.dot(yb_24, fb["Z_fiber"][fb["state_to_idx"][exp15.canonical_state_key(c)]])) for c in pb["candidates"]]
            ha = 1.0 if int(np.argmax(sc_a)) == int(pa["gt_cand_idx"]) else 0.0
            hb = 1.0 if int(np.argmax(sc_b)) == int(pb["gt_cand_idx"]) else 0.0
            outer_hits_nested.append(ha)
            inter_hits.append(hb)
            both_hits.append(1.0 if (ha > 0.5 and hb > 0.5) else 0.0)
            f_nest.append(ha)

            for dk, dv in zip(dist_keys, dist_vals):
                rd = body.query_recall(dk)
                distractor_hits.append(1.0 if float(np.dot(_unit_vec(rd["y_out"]), dv)) > 0.90 else 0.0)

            # --- Arm 2 (Negative Ablation): NO `push_outer`/`pop_outer` (Interruption B overwrites wire!) ---
            wire_np = dock_bundle_into_wire(bundle, dim_target=64)
            body_np = LivingMindS2Body(cfg, seed=17100 + fold_id * 10 + pair_idx, wire=wire_np)
            body_np.metriplectic_load_entity(embed_vec_to_s63(z0_a, 64))
            for m_id in mids_a[:mid]:
                body_np.metriplectic_transport_token(int(sa) * 100 + int(m_id))
            body_np.metriplectic_load_entity(embed_vec_to_s63(z0_b, 64))
            for m_id in mids_b:
                body_np.metriplectic_transport_token(int(sb) * 100 + int(m_id))
            for m_id in mids_a[mid:]:
                body_np.metriplectic_transport_token(int(sa) * 100 + int(m_id))
            body_np.metriplectic_bind_clause(ka_key, commit_broadcast=0.0)
            rec_np = body_np.query_recall(ka_key)
            ynp_24 = _unit_vec(rec_np["y_out"][: fa["Z_fiber"].shape[1]])
            sc_np = [float(np.dot(ynp_24, fa["Z_fiber"][fa["state_to_idx"][exp15.canonical_state_key(c)]])) for c in pa["candidates"]]
            hnp = 1.0 if int(np.argmax(sc_np)) == int(pa["gt_cand_idx"]) else 0.0
            outer_hits_nopush.append(hnp)
            f_nop.append(hnp)

        fold_outer_nested.append(float(np.mean(f_nest)))
        fold_outer_nopush.append(float(np.mean(f_nop)))

    p2_res = {
        "n_cross_domain_nested_episodes": len(outer_hits_nested),
        "n_distractors_per_episode": 10,
        "outer_task_nested_acc": float(np.mean(outer_hits_nested)),
        "outer_task_nopush_ablation_acc": float(np.mean(outer_hits_nopush)),
        "interruption_task_acc": float(np.mean(inter_hits)),
        "joint_both_correct_acc": float(np.mean(both_hits)),
        "episodic_distractor_survival_rate_cos_gt_0_9": float(np.mean(distractor_hits)),
        "mean_pop_outer_c0_restore_cos": float(np.mean(pop_restore_cosines)),
        "min_pop_outer_c0_restore_cos": float(np.min(pop_restore_cosines)),
        "wilcoxon_nested_vs_nopush": exp15.exact_paired_wilcoxon(fold_outer_nested, fold_outer_nopush, seed=17500),
    }
    p4_res = {
        "n_mid_thought_reboots_verified": int(r3_n_checked),
        "max_abs_state_diff_after_reboot": float(r3_max_state_diff),
        "max_abs_post_pop_readout_diff": float(r3_max_readout_diff),
        "serialized_mind_size_bytes": int(r3_blob_sizes[0]) if r3_blob_sizes else 0,
        "serialized_mind_size_kb": round(float(r3_blob_sizes[0]) / 1024.0, 2) if r3_blob_sizes else 0.0,
        "exact_zero_diff_passed": bool(r3_max_state_diff == 0.0 and r3_max_readout_diff == 0.0),
    }
    return p2_res, p4_res


def run_pillar3_raw_prose_ear_into_living_mind(
    embed_cc: Callable[[str], np.ndarray],
) -> Dict[str, Any]:
    """
    Pillar 3: Cure `d433` `Probe C`'s pre-parsed harness gap!
    Streams `100` unseen paraphrased `512-1,024`-clause English stories (`90%` novel unseen narrative
    fillers across `16` unseen scenes, zero clause labels, zero neural nets) through our frozen
    `CC_dirJW_p0.5` unsupervised filler gate -> `LivingMindS2Body` (`R_bg = I` native filler
    transparency in `MetriplecticGaugeWire`!) -> live `C0` oscillator binding + recall!
    """
    import itertools

    s3_states = list(itertools.permutations((0, 1, 2)))
    d4_states = [(d, side) for d in exp15.D3_DIRS for side in ("up", "down")]
    cfg = S2BodyConfig(dim=64, n_fast_registers=48, n_outer_registers=16, n_steps=90, gap_steps=24)

    gated_fold_accs: List[float] = []
    ungated_fold_accs: List[float] = []
    abelian_fold_accs: List[float] = []
    f1_scores: List[float] = []
    total_filler_steps_gated = 0
    total_gauge_steps_gated = 0
    max_noether_err = 0.0

    # Pre-cache normalized CC_dirJW embeddings for test unseen clauses
    test_emb_cache: Dict[str, np.ndarray] = {}
    for txt in (
        [t for t, _ in exp15.PROSE_S3_TEST_PARA]
        + [t for t, _ in exp15.PROSE_D4_TEST_PARA]
        + list(exp15.PROSE_FILLERS_TEST)
    ):
        test_emb_cache[txt] = _unit_vec(embed_cc(txt))

    for seed_idx in range(10):
        rng = np.random.default_rng(18000 + seed_idx)
        dom = "s3" if seed_idx % 2 == 0 else "d4"
        states = s3_states if dom == "s3" else d4_states
        ops_train = exp15.PROSE_S3_OPS if dom == "s3" else exp15.PROSE_D4_OPS
        ops_test = exp15.PROSE_S3_TEST_PARA if dom == "s3" else exp15.PROSE_D4_TEST_PARA
        apply_fn = exp15._prose_s3_apply if dom == "s3" else exp15._prose_d4_apply

        # Build unsupervised raw-prose stream (90% fillers with 3% jitter)
        stream: List[Tuple[str, Any, Any]] = []
        st = states[int(rng.integers(0, len(states)))]
        for _ in range(exp15.PROSE_STREAM_LEN):
            if rng.random() < exp15.PROSE_FILLER_FRAC:
                txt = exp15.PROSE_FILLERS_TRAIN[int(rng.integers(0, len(exp15.PROSE_FILLERS_TRAIN)))]
                if rng.random() < exp15.PROSE_FILLER_JITTER:
                    nxt = states[int(rng.integers(0, len(states)))]
                else:
                    nxt = st
            else:
                txt, mv = ops_train[int(rng.integers(0, len(ops_train)))]
                nxt = apply_fn(st, mv)
            stream.append((txt, st, nxt))
            st = nxt

        pm = discover_prose_gauge_operators(
            stream,
            states,
            embed_cc,
            n_clusters=exp15.PROSE_N_CLUSTERS,
            fiber_dim=exp15.PROSE_FIBER_DIM,
            cc_steps=exp15.PROSE_CC_STEPS,
            shrink_lambda=0.0,
            min_disp_floor=exp15.PROSE_MIN_DISP_FLOOR,
            seed=18200 + seed_idx,
        )
        disc = pm["stream_discovery"]
        Z_f = disc["fiber"]["Z_fiber"]
        s2i = disc["fiber"]["state_to_idx"]
        D_f = Z_f.shape[1]
        cents = pm["cluster_centroids"]

        op_cids = {pm["text_to_cluster"][t] for t, _ in ops_train}
        disc_ops = set(int(c) for c in pm["operator_cluster_ids"])
        tp = len(disc_ops & op_cids)
        f1 = (2.0 * tp) / max(1, len(disc_ops) + len(op_cids))
        f1_scores.append(float(f1))

        # Dock 3 LivingMindS2Body arms:
        #   (1) Filler-Gated: active clusters -> R_gated (col-vec convention), fillers -> unmapped (-1 -> R_bg = I!)
        #   (2) Ungated: ALL 20 clusters mapped to R_raw
        #   (3) Abelian SO(2)^8 control on active clusters
        ops_gated: Dict[int, np.ndarray] = {}
        ops_ungated: Dict[int, np.ndarray] = {}
        ops_abelian: Dict[int, np.ndarray] = {}
        for c_id in range(pm["n_clusters"]):
            ops_ungated[int(c_id)] = embed_o_to_so64(disc["R_raw"][c_id], 64)
            if int(c_id) in disc_ops:
                ops_gated[int(c_id)] = embed_o_to_so64(disc["R_gated"][c_id], 64)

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
                R_row_ab = exp15.fit_abelian_torus_u1(Zp_all[mask].T @ Zn_all[mask], Q_schur)
                ops_abelian[int(cid)] = embed_o_to_so64(R_row_ab.T, 64)

        body_g = LivingMindS2Body(cfg, seed=18300 + seed_idx, wire=MetriplecticGaugeWire(64, ops_gated))
        body_u = LivingMindS2Body(cfg, seed=18300 + seed_idx, wire=MetriplecticGaugeWire(64, ops_ungated))
        body_a = LivingMindS2Body(
            cfg, seed=18300 + seed_idx, wire=MetriplecticGaugeWire(64, ops_abelian, is_abelian_control=True)
        )

        # Precompute unsupervised cluster routing for test unseen paraphrased actions & novel fillers
        test_cid_lut = {txt: int(np.argmax(cents @ emb)) for txt, emb in test_emb_cache.items()}

        story_keys = _row_normalize(rng.standard_normal((10, 64)))
        gt_finals: List[int] = []
        for st_idx in range(10):
            T_len = 512 if st_idx < 5 else 1024
            m_ops = int(rng.integers(5, 11)) if st_idx < 5 else int(rng.integers(10, 21))
            act_pos = set(rng.choice(T_len, size=m_ops, replace=False).tolist())
            s_cur = states[int(rng.integers(0, len(states)))]
            z0_64 = embed_vec_to_s63(Z_f[s2i[s_cur]], 64)
            body_g.metriplectic_load_entity(z0_64)
            body_u.metriplectic_load_entity(z0_64)
            body_a.metriplectic_load_entity(z0_64)

            for t in range(T_len):
                if t in act_pos:
                    txt, mv = ops_test[int(rng.integers(0, len(ops_test)))]
                    s_cur = apply_fn(s_cur, mv)
                else:
                    txt = exp15.PROSE_FILLERS_TEST[int(rng.integers(0, len(exp15.PROSE_FILLERS_TEST)))]
                cid_hat = test_cid_lut[txt]
                body_g.metriplectic_transport_token(cid_hat if cid_hat in disc_ops else -1)
                body_u.metriplectic_transport_token(cid_hat)
                body_a.metriplectic_transport_token(cid_hat if cid_hat in disc_ops else -1)

            gt_finals.append(s2i[s_cur])
            sk = story_keys[st_idx]
            body_g.metriplectic_bind_clause(sk, commit_broadcast=0.0)
            body_u.metriplectic_bind_clause(sk, commit_broadcast=0.0)
            body_a.metriplectic_bind_clause(sk, commit_broadcast=0.0)

        hg, hu, ha_list = [], [], []
        for st_idx, gt_i in enumerate(gt_finals):
            sk = story_keys[st_idx]
            yg = _unit_vec(body_g.query_recall(sk)["y_out"][:D_f])
            yu = _unit_vec(body_u.query_recall(sk)["y_out"][:D_f])
            ya = _unit_vec(body_a.query_recall(sk)["y_out"][:D_f])
            hg.append(1.0 if int(np.argmax(Z_f @ yg)) == gt_i else 0.0)
            hu.append(1.0 if int(np.argmax(Z_f @ yu)) == gt_i else 0.0)
            ha_list.append(1.0 if int(np.argmax(Z_f @ ya)) == gt_i else 0.0)

        gated_fold_accs.append(float(np.mean(hg)))
        ungated_fold_accs.append(float(np.mean(hu)))
        abelian_fold_accs.append(float(np.mean(ha_list)))
        assert body_g.wire is not None
        total_filler_steps_gated += int(body_g.wire.n_filler_steps)
        total_gauge_steps_gated += int(body_g.wire.n_gauge_steps)
        max_noether_err = max(max_noether_err, float(body_g.wire.max_noether_norm_err))

    return {
        "n_seeds": 10,
        "n_unseen_long_stories": 100,
        "story_lengths": [512, 1024],
        "min_unsupervised_op_f1": float(np.min(f1_scores)),
        "mean_unsupervised_op_f1": float(np.mean(f1_scores)),
        "living_mind_filler_gated_acc": float(np.mean(gated_fold_accs)),
        "living_mind_ungated_acc": float(np.mean(ungated_fold_accs)),
        "living_mind_abelian_acc": float(np.mean(abelian_fold_accs)),
        "total_native_r_bg_identity_filler_steps": int(total_filler_steps_gated),
        "total_active_gauge_steps": int(total_gauge_steps_gated),
        "max_noether_norm_err": float(max_noether_err),
        "wilcoxon_gated_vs_ungated": exp15.exact_paired_wilcoxon(gated_fold_accs, ungated_fold_accs, seed=18500),
        "wilcoxon_gated_vs_abelian": exp15.exact_paired_wilcoxon(gated_fold_accs, abelian_fold_accs, seed=18501),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 84)
    print("STAGE S3 PILOT: BLACK-BOX LLM GEOMETRIC ORGAN TRANSPLANT INTO `LivingMindS2Body` (d433)")
    print("=" * 84)

    forbidden_ml = [m for m in ("torch", "mlx", "mlx_lm", "transformers", "jax", "sklearn") if m in sys.modules]
    if forbidden_ml:
        raise RuntimeError(f"Forbidden ML imports detected: {forbidden_ml}")

    # 1. Load frozen EXP-NEXT-15 problems, real 3-company traces, and frozen CC_dirJW_p0.5 embedder
    problems = json.loads((EXP15_CACHE / "exp_next_15_problems.json").read_text())
    train_probs = [p for p in problems if p["split"] == "train"]
    test_probs = [p for p in problems if p["split"] == "test"]
    traces_by_donor = {
        dn: load_traces_by_pid(EXP15_CACHE / f"exp_next_15_{dn}_traces.jsonl")
        for dn in exp15.DONOR_NAMES
    }
    embed_cc = exp15.load_cc_embedder()

    # 2. Unsupervised sector + move discovery (identical to EXP-NEXT-15, ZERO ground-truth labels!)
    routing = exp15.build_unsupervised_routing(train_probs, test_probs, embed_cc)
    pid_to_sec = routing["pid_to_sec"]
    pid_to_moves = routing["pid_to_moves"]
    sec_cents = routing["sector_centroids"]
    X_tr = routing["X_train"]
    X_te = routing["X_test"]

    # Strictly train-only symmetric Mahalanobis whitened real prompt keys + SO(32) time-cell onto S^63
    _, K_te_prompts, key_diag = build_train_whitened_prompt_keys(
        X_tr, X_te, [int(p["fold_id"]) for p in test_probs], sem_dim=32, dim_out=64, eps=1e-3
    )
    raud = routing["audit_diagnostics"]
    print(
        f"[Setup] Unsupervised purity: sector={raud['train_sector_purity']:.4f}/{raud['test_sector_purity']:.4f}, "
        f"unseen_move={raud['test_paraphrase_move_purity_by_sector']}"
    )
    print(
        f"[Setup] Train-whitened CC + SO(32) time-cell keys on S^63: "
        f"max_within_fold_offdiag_cos={key_diag['max_within_fold_offdiag_cos']:.4f}"
    )

    # 3. Harvest unsupervised black-box bundles strictly from the 270 train traces (ZERO train labels!)
    obs_tr = {
        dn: exp15.extract_donor_observables(train_probs, traces_by_donor[dn], pid_to_sec, pid_to_moves)
        for dn in exp15.DONOR_NAMES
    }
    shared_init = {s: list(set().union(*(obs_tr[dn]["init_symbols"][s] for dn in exp15.DONOR_NAMES))) for s in range(3)}
    exp_steps = obs_tr[exp15.DONOR_NAMES[0]]["expected_steps"]

    harv_win = harvest_multimodel_geometric_bundle(
        {dn: obs_tr[dn]["transitions"] for dn in exp15.DONOR_NAMES},
        n_sectors=3,
        n_moves=4,
        expected_steps_by_sector=exp_steps,
        donor_paths_2step={dn: obs_tr[dn]["paths_2step"] for dn in exp15.DONOR_NAMES},
        donor_closed_loops={dn: obs_tr[dn]["closed_loops"] for dn in exp15.DONOR_NAMES},
        sector_init_symbols=shared_init,
        centroids=sec_cents,
        fiber_dim=exp15.FIBER_DIM,
        cc_steps=exp15.CC_STEPS,
        shrink_lambda=exp15.SHRINK_LAMBDA,
        prior_strength=exp15.PRIOR_STRENGTH,
        power=exp15.COH_POWER,
        min_tau=exp15.MIN_TAU,
        seed=15301,
    )
    winner_bundle = harv_win["winner_bundle"]

    harv_eq = harvest_multimodel_geometric_bundle(
        {dn: obs_tr[dn]["transitions"] for dn in exp15.DONOR_NAMES},
        n_sectors=3,
        n_moves=4,
        expected_steps_by_sector=exp_steps,
        donor_paths_2step={dn: obs_tr[dn]["paths_2step"] for dn in exp15.DONOR_NAMES},
        donor_closed_loops={dn: obs_tr[dn]["closed_loops"] for dn in exp15.DONOR_NAMES},
        sector_init_symbols=shared_init,
        centroids=sec_cents,
        fiber_dim=exp15.FIBER_DIM,
        cc_steps=exp15.CC_STEPS,
        shrink_lambda=exp15.SHRINK_LAMBDA,
        prior_strength=exp15.PRIOR_STRENGTH,
        power=0.0,
        min_tau=1.0,
        seed=15301,
    )
    equal_pool_bundle = harv_eq["fused_bundle"]

    single_bundles: Dict[str, Dict[str, Any]] = {}
    for d_i, dn in enumerate(exp15.DONOR_NAMES):
        hd = harvest_multimodel_geometric_bundle(
            {dn: obs_tr[dn]["transitions"]},
            n_sectors=3,
            n_moves=4,
            expected_steps_by_sector=exp_steps,
            donor_paths_2step={dn: obs_tr[dn]["paths_2step"]},
            donor_closed_loops={dn: obs_tr[dn]["closed_loops"]},
            sector_init_symbols=obs_tr[dn]["init_symbols"],
            centroids=sec_cents,
            fiber_dim=exp15.FIBER_DIM,
            cc_steps=exp15.CC_STEPS,
            shrink_lambda=exp15.SHRINK_LAMBDA,
            prior_strength=exp15.PRIOR_STRENGTH,
            power=exp15.COH_POWER,
            min_tau=exp15.MIN_TAU,
            seed=15320 + d_i,
        )
        single_bundles[dn] = hd["winner_bundle"]

    # Harvested Abelian SO(2)^12 control on equal-pooled transitions
    R_ab_sec = np.zeros_like(equal_pool_bundle["bank"]["R_sectors"])
    for s in range(3):
        Z_f = equal_pool_bundle["sector_fibers"][s]["Z_fiber"]
        s2i = equal_pool_bundle["sector_fibers"][s]["state_to_idx"]
        recs_s = [
            (m, s2i[src], s2i[dst])
            for dn in exp15.DONOR_NAMES
            for sec, m, src, dst in obs_tr[dn]["transitions"]
            if sec == s and src in s2i and dst in s2i
        ]
        Zp = np.stack([Z_f[a] for _, a, _ in recs_s], axis=0)
        Zn = np.stack([Z_f[b] for _, _, b in recs_s], axis=0)
        mids_arr = np.asarray([m for m, _, _ in recs_s], dtype=np.int64)
        ab_bank = fit_abelian_step_bank(Zp, Zn, mids_arr, n_moves=4, n_sectors=1, seed=15360 + s)
        R_ab_sec[s] = ab_bank["R_sectors"][0]
    ab_bundle = {
        "sector_fibers": equal_pool_bundle["sector_fibers"],
        "bank": {**equal_pool_bundle["bank"], "R_sectors": R_ab_sec},
    }

    teachers = {dn: exp15.evaluate_teacher_mc6_and_em(test_probs, traces_by_donor[dn]) for dn in exp15.DONOR_NAMES}

    # 4. Pillar 1 — Live Oscillator Black-Box Reasoning Transplant
    print("\n[Pillar 1] Running LIVE `LivingMindS2Body` C0 ODE recall across 180 held-out test problems...")
    p1_arms = {
        "living_mind_3company_equal_pool": evaluate_live_oscillator_transplant(
            "living_mind_3company_equal_pool", equal_pool_bundle, test_probs, X_te, K_te_prompts, pid_to_sec, pid_to_moves, base_seed=16000
        ),
        "living_mind_winner_mosaic": evaluate_live_oscillator_transplant(
            "living_mind_winner_mosaic", winner_bundle, test_probs, X_te, K_te_prompts, pid_to_sec, pid_to_moves, base_seed=16100
        ),
        "living_mind_qwen3_4b_only": evaluate_live_oscillator_transplant(
            "living_mind_qwen3_4b_only", single_bundles["qwen3_4b"], test_probs, X_te, K_te_prompts, pid_to_sec, pid_to_moves, base_seed=16200
        ),
        "living_mind_phi4_mini_only": evaluate_live_oscillator_transplant(
            "living_mind_phi4_mini_only", single_bundles["phi4_mini"], test_probs, X_te, K_te_prompts, pid_to_sec, pid_to_moves, base_seed=16300
        ),
        "living_mind_gemma3_4b_only": evaluate_live_oscillator_transplant(
            "living_mind_gemma3_4b_only", single_bundles["gemma3_4b"], test_probs, X_te, K_te_prompts, pid_to_sec, pid_to_moves, base_seed=16400
        ),
        "living_mind_abelian_control": evaluate_live_oscillator_transplant(
            "living_mind_abelian_control",
            ab_bundle,
            test_probs,
            X_te,
            K_te_prompts,
            pid_to_sec,
            pid_to_moves,
            is_abelian_control=True,
            base_seed=16500,
        ),
        "living_mind_step_shuffled": evaluate_live_oscillator_transplant(
            "living_mind_step_shuffled",
            equal_pool_bundle,
            test_probs,
            X_te,
            K_te_prompts,
            pid_to_sec,
            pid_to_moves,
            shuffle_steps_seed=15399,
            base_seed=16600,
        ),
    }

    lm_eq = p1_arms["living_mind_3company_equal_pool"]
    p1_stats = {
        "lm_pool_vs_qwen3_4b_mc6": exp15.exact_paired_wilcoxon(lm_eq["fold_accs"], teachers["qwen3_4b"]["mc6_fold_accs"], seed=16900),
        "lm_pool_vs_gemma3_4b_mc6": exp15.exact_paired_wilcoxon(lm_eq["fold_accs"], teachers["gemma3_4b"]["mc6_fold_accs"], seed=16901),
        "lm_pool_vs_phi4_mini_mc6": exp15.exact_paired_wilcoxon(lm_eq["fold_accs"], teachers["phi4_mini"]["mc6_fold_accs"], seed=16902),
        "lm_pool_vs_abelian": exp15.exact_paired_wilcoxon(lm_eq["fold_accs"], p1_arms["living_mind_abelian_control"]["fold_accs"], seed=16903),
        "lm_pool_vs_shuffled": exp15.exact_paired_wilcoxon(lm_eq["fold_accs"], p1_arms["living_mind_step_shuffled"]["fold_accs"], seed=16904),
    }
    for k, a in p1_arms.items():
        print(
            f"  {k:34s} | live={a['live_oscillator_overall_acc']*100:5.2f}% "
            f"(static={a['static_zero_nn_ref_acc']*100:5.2f}%, cos={a['mean_cos_live_vs_static']:.4f}) "
            f"| D1={a['live_d1_acc']*100:4.1f}% D2={a['live_d2_acc']*100:5.1f}% D3={a['live_d3_acc']*100:4.1f}% "
            f"| 1-lit={a['oscillator_audit']['recall_single_lit_rate']*100:5.1f}% "
            f"| det_err={a['wire_algebraic_identities']['max_det_err']:.1e}"
        )

    # 5. Pillar 2 (Nested Interrupted Multitasking) & Pillar 4 (R3 Bit-Exact Reboot)
    print("\n[Pillar 2 & 4] Running LIVE `push_outer`/`pop_outer` nested multitasking + `R3` mid-thought reboots...")
    p2_res, p4_res = run_pillar2_nested_multitask_and_pillar4_r3(
        equal_pool_bundle, test_probs, K_te_prompts, pid_to_sec, pid_to_moves
    )
    print(
        f"  Outer Nested Acc = {p2_res['outer_task_nested_acc']*100:.2f}% vs No-Push Ablation = "
        f"{p2_res['outer_task_nopush_ablation_acc']*100:.2f}% "
        f"(W/T/L={p2_res['wilcoxon_nested_vs_nopush']['wins']}/{p2_res['wilcoxon_nested_vs_nopush']['ties']}/{p2_res['wilcoxon_nested_vs_nopush']['losses']}, "
        f"p={p2_res['wilcoxon_nested_vs_nopush']['p_raw']:.2e}) | "
        f"Interrupt Acc = {p2_res['interruption_task_acc']*100:.2f}% | "
        f"Pop C0 Restore Cos = {p2_res['mean_pop_outer_c0_restore_cos']:.5f} | "
        f"10-Distractor Survival = {p2_res['episodic_distractor_survival_rate_cos_gt_0_9']*100:.1f}%"
    )
    print(
        f"  R3 Mid-Thought Reboot ({p4_res['n_mid_thought_reboots_verified']} folds, "
        f"{p4_res['serialized_mind_size_kb']} KB): state_diff={p4_res['max_abs_state_diff_after_reboot']:.1e}, "
        f"post_pop_readout_diff={p4_res['max_abs_post_pop_readout_diff']:.1e}"
    )

    # 6. Pillar 3 (Curing d433's Raw-Prose Harness Gap inside LivingMindS2Body)
    print("\n[Pillar 3] Running LIVE `LivingMindS2Body` on 100 unseen paraphrased 512-1024-clause stories...")
    p3_res = run_pillar3_raw_prose_ear_into_living_mind(embed_cc)
    print(
        f"  LivingMind Filler-Gated = {p3_res['living_mind_filler_gated_acc']*100:.2f}% "
        f"(min F1 = {p3_res['min_unsupervised_op_f1']:.4f}, native R_bg=I filler steps = "
        f"{p3_res['total_native_r_bg_identity_filler_steps']:,}) vs "
        f"Ungated = {p3_res['living_mind_ungated_acc']*100:.2f}% | "
        f"Abelian = {p3_res['living_mind_abelian_acc']*100:.2f}%"
    )

    forbidden_ml_after = [m for m in ("torch", "mlx", "mlx_lm", "transformers", "jax", "sklearn") if m in sys.modules]
    wall_s = time.perf_counter() - t0
    payload = {
        "experiment": "stage_s3_living_mind_blackbox_organ_transplant_pilot",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(wall_s, 2),
        "zero_ml_imports": len(forbidden_ml_after) == 0,
        "d433_body_sha256": hashlib.sha256((D433_DIR / "d433_body.py").read_bytes()).hexdigest(),
        "unsupervised_purity": raud,
        "train_whitened_prompt_key_diag": key_diag,
        "blackbox_4b_llm_teachers_test": {
            dn: {k: v for k, v in tv.items() if k != "mc6_fold_accs"} for dn, tv in teachers.items()
        },
        "pillar1_live_oscillator_transplant": {"arms": p1_arms, "wilcoxon": p1_stats},
        "pillar2_live_nested_interrupted_multitasking": p2_res,
        "pillar3_raw_prose_ear_curing_d433_harness": p3_res,
        "pillar4_r3_mid_thought_serialization": p4_res,
    }
    RESULTS_OUT.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved verified receipt -> {RESULTS_OUT.relative_to(PM_ROOT)} ({wall_s:.2f}s CPU64, zero_ml_imports={payload['zero_ml_imports']})")


if __name__ == "__main__":
    main()
