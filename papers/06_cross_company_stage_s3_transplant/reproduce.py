#!/usr/bin/env python3
"""
1-Command CPU Reproducibility Verifier for Paper 6 (v1.2.0):
  "Cross-Company Black-Box Geometric Harvesting, Soft Coherence-Gated
   Rival-Operator Cancellation, and Confirmatory Stage S3 Living Mind
   Organ Transplantation"

Runs in < 0.5 s internal compute (~0.09 s internal / ~1.0 s end-to-end wall time including
Python/NumPy import; pure NumPy + SciPy, zero GPU, zero ML imports).
Verifies four live analytical invariant suites via installed `zero_nn` (`>= 0.11.0`;
Paper 6's frozen receipts were executed on `zero_nn v0.10.0 @ c21d5599bb2f` and
`v0.11.0 @ 2eb1ee929c33`) AND audits pinned 12-hex SHA-256 prefixes and exact headline
numerical assertions across all 3 frozen JSON receipts archived in `../../results/`:
  1. `exp_next_15_multimodel_harvesting_results.json` (`CONV-021` / `EXP-NEXT-15`)
  2. `stage_s3_living_mind_transplant_pilot.json` (`Stage S3` Exploratory Pilot)
  3. `exp_next_16_stage_s3_living_mind_results.json` (`CONV-022` / `EXP-NEXT-16`)
Pass `--allow-missing-artifacts` only when running standalone outside a full repo checkout.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

# Resolve `zero_nn` via relative repository layout (zero hardcoded machine paths)
HERE = Path(__file__).resolve().parent
CANDIDATES = [
    HERE.parents[1],  # platonic-manifolds root
    HERE.parents[2] if len(HERE.parents) > 2 else HERE,
]
for cand in CANDIDATES:
    if (cand / "zero_nn").is_dir():
        sys.path.insert(0, str(cand))
        break

import zero_nn
from zero_nn import (
    apply_angular_cue_noise,
    build_train_whitened_timecell_keys,
    embed_o_to_so_ambient,
    embed_vec_to_ambient_sphere,
    fit_procrustes_orthogonal,
    harvest_soft_gated_multimodel_bundle,
    physical_c0_candidate_wta_decision,
    rollout_associative_step_chain,
    row_l2_normalize,
    score_donor_sector_coherence,
    select_multimodel_precision_fisher_schedule,
)

FORBIDDEN_ML_MODULES = ("torch", "mlx", "mlx_lm", "transformers", "jax", "tensorflow", "sklearn")
FORBIDDEN_WTA_CALLS = {"argmax", "argmin", "argsort", "argpartition", "partition", "sorted"}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _s3_apply(state: Tuple[int, int, int], move_id: int) -> Tuple[int, int, int]:
    a, b, c = state
    if move_id == 0:  # swap_01
        return (b, a, c)
    if move_id == 1:  # swap_12
        return (a, c, b)
    if move_id == 2:  # swap_02
        return (c, b, a)
    if move_id == 3:  # rotate_fwd
        return (c, a, b)
    return state


def _audit_ast_node_zero_argmax(node: ast.AST) -> List[str]:
    violations: List[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in FORBIDDEN_WTA_CALLS:
            violations.append(f"name:{sub.id}")
        elif isinstance(sub, ast.Attribute) and sub.attr in FORBIDDEN_WTA_CALLS:
            violations.append(f"attr:{sub.attr}")
        elif isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name) and sub.func.id in ("max", "min"):
                for kw in sub.keywords:
                    if kw.arg == "key":
                        violations.append(f"call:{sub.func.id}(key=...)")
    return violations


def _audit_wta_ast_zero_argmax(fn: Callable[..., Any]) -> Tuple[bool, List[str]]:
    src = inspect.getsource(fn)
    tree = ast.parse(src)
    violations = _audit_ast_node_zero_argmax(tree)
    return (len(violations) == 0), violations


def _audit_d433_body_full_ast(body_path: Path) -> Tuple[bool, int, List[str], List[str]]:
    """Read-only full-file AST audit of d433_body.py (zero imports/writes)."""
    required_methods = ("present_and_learn", "query_recall", "_integrate_c0_ode", "_physical_mouth_readout")
    src = body_path.read_text(encoding="utf-8")
    n_lines = len(src.splitlines())
    tree = ast.parse(src)
    found: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "LivingMindS2Body":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in required_methods:
                    found.append(item.name)
    violations = _audit_ast_node_zero_argmax(tree)
    ok = (set(found) == set(required_methods)) and (len(violations) == 0)
    return ok, n_lines, sorted(found), violations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify Paper 6 (v1.2.0) analytical invariants and 3 frozen JSON receipts."
    )
    parser.add_argument(
        "--allow-missing-artifacts",
        action="store_true",
        help="Skip Step [5] JSON & optional d433_body AST checks outside a full repo checkout.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("=" * 88)
    print(
        f"PAPER 6 (v1.2.0) — CROSS-COMPANY HARVESTING & STAGE S3 VERIFIER "
        f"(installed zero_nn v{zero_nn.__version__})"
    )
    print("  [provenance] Frozen Paper 6 receipts executed on zero_nn v0.10.0 @ c21d5599 & v0.11.0 @ 2eb1ee92")
    print("=" * 88)

    # Zero-ML runtime guard
    loaded_ml = [m for m in FORBIDDEN_ML_MODULES if m in sys.modules]
    assert not loaded_ml, f"Forbidden ML modules loaded: {loaded_ml}"

    rng = np.random.default_rng(16006)
    s3_states = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]

    # ------------------------------------------------------------------
    # [1] Soft Coherence-Gated Cross-Company Pooling, Super-Critical
    #     Rival-Operator Cancellation (eta = 0.55 > 0.50) & Byzantine Rejection
    # ------------------------------------------------------------------
    # Each of 3 companies has a super-critical 55% coherent rival error (exceeding Wave 17-B's
    # single-donor eta = 1/2 cliff!) toward a DISTINCT company-specific rival move, plus 2
    # Byzantine broken donors (lazy identity & rank-1 constant collapse).
    donor_trans: Dict[str, List[Tuple[int, int, Any, Any]]] = {
        "company_a": [],
        "company_b": [],
        "company_c": [],
        "byz_lazy_identity": [],
        "byz_constant_collapse": [],
    }
    for rep in range(20):
        for st in s3_states:
            for mid in range(4):
                true_dst = _s3_apply(st, mid)
                is_err = rep < 11  # exact 11/20 = 55% > 50% single-donor polar cliff!
                for c_idx, cname in enumerate(("company_a", "company_b", "company_c")):
                    rival_mid = (mid + c_idx + 1) % 4
                    dst = _s3_apply(st, rival_mid) if is_err else true_dst
                    donor_trans[cname].append((0, mid, st, dst))
                donor_trans["byz_lazy_identity"].append((0, mid, st, st))
                donor_trans["byz_constant_collapse"].append((0, mid, st, s3_states[0]))

    def _eval_s3_rollout(res_b: Dict[str, Any]) -> Tuple[int, int, float]:
        fib = res_b["bundle"]["sector_fibers"][0]
        Z_f = fib["Z_fiber"]
        s2i = fib["state_to_idx"]
        bank = res_b["bundle"]["bank"]
        ok, tot = 0, 0
        max_ae = 0.0
        for st in s3_states:
            for seq in ([0, 1, 3], [3, 2, 0], [1, 3, 2]):
                st_gt = st
                for m in seq:
                    st_gt = _s3_apply(st_gt, m)
                ro = rollout_associative_step_chain(Z_f[s2i[st]], seq, bank)
                max_ae = max(max_ae, float(ro["associativity_err"]))
                if int(np.argmax(Z_f @ ro["z_final"])) == s2i[st_gt]:
                    ok += 1
                tot += 1
        return ok, tot, max_ae

    res_soft = harvest_soft_gated_multimodel_bundle(
        donor_trans,
        n_sectors=1,
        n_moves=4,
        fiber_dim=16,
        cc_steps=40,
        power=0.5,
        abs_coherence_floor=0.30,
        rel_coherence_floor=0.45,
        seed=16011,
    )
    w_s0 = res_soft["weights_by_sector"][0]
    assert w_s0["byz_lazy_identity"] == 0.0, f"Lazy identity not zeroed: {w_s0['byz_lazy_identity']}"
    assert w_s0["byz_constant_collapse"] == 0.0, f"Constant collapse not zeroed: {w_s0['byz_constant_collapse']}"
    assert all(w_s0[c] > 0.5 for c in ("company_a", "company_b", "company_c"))
    assert res_soft["max_orth_err"] < 1e-13
    assert res_soft["all_monotone_legal"] is True

    # Each individual super-critical company fails alone; the soft-gated pool recovers 18/18 (100%)!
    single_scores = []
    for cname in ("company_a", "company_b", "company_c"):
        res_s = harvest_soft_gated_multimodel_bundle(
            {cname: donor_trans[cname]}, n_sectors=1, n_moves=4, fiber_dim=16, cc_steps=40, seed=16011
        )
        ok_s, tot_s, _ = _eval_s3_rollout(res_s)
        single_scores.append(ok_s)
        assert ok_s <= 6, f"Expected single super-critical donor to fail cliff, got {ok_s}/{tot_s}"

    n_ok, n_tot, max_assoc_err = _eval_s3_rollout(res_soft)
    assert n_ok == n_tot and max_assoc_err < 1e-13

    # Verify general polar perturbation bound ||polar(A I + Delta) - I||_2 <= 2||Delta||_2 / A
    # on a non-symmetric S_3 3-cycle perturbation, and exact polar(A I + Delta_sym) == I when symmetric!
    P_3cyc = np.zeros((6, 6), dtype=np.float64)
    P_inv = np.zeros((6, 6), dtype=np.float64)
    s2i_loc = {s: idx for idx, s in enumerate(s3_states)}
    for st in s3_states:
        P_3cyc[s2i_loc[_s3_apply(st, 3)], s2i_loc[st]] = 1.0  # 3-cycle (non-symmetric)
        P_inv[s2i_loc[_s3_apply(st, 0)], s2i_loc[st]] = 1.0   # transposition (symmetric involution)
    A_pert, b_pert = 0.6, 0.4
    U_ns = fit_procrustes_orthogonal(A_pert * np.eye(6) + b_pert * P_3cyc)
    U_sym = fit_procrustes_orthogonal(A_pert * np.eye(6) + b_pert * P_inv)
    ns_op_err = float(np.linalg.norm(U_ns - np.eye(6), ord=2))
    sym_op_err = float(np.linalg.norm(U_sym - np.eye(6), ord=2))
    assert sym_op_err < 1e-13 and ns_op_err <= (2.0 * b_pert / A_pert) + 1e-12

    print("\n[1] Soft Coherence-Gated Synthetic Rival Cancellation (eta=0.55), Polar Bound & Byzantine Rejection:")
    print(
        f"    Gated-in weights: A={w_s0['company_a']:.3f}, B={w_s0['company_b']:.3f}, C={w_s0['company_c']:.3f} | "
        f"Byzantine weights: lazy={w_s0['byz_lazy_identity']:.1f}, collapse={w_s0['byz_constant_collapse']:.1f}"
    )
    print(
        f"    Super-critical single donors={single_scores}/18 -> Soft-Gated Pool={n_ok}/{n_tot} (100.0%) | "
        f"orth={res_soft['max_orth_err']:.2e} | assoc={max_assoc_err:.2e} | monotone={res_soft['all_monotone_legal']}"
    )
    print(
        f"    Polar bound (A=0.6, ||Delta||=0.4): symmetric ||U-I||_2={sym_op_err:.2e} (<1e-13) | "
        f"non-sym 3-cycle ||U-I||_2={ns_op_err:.4f} <= 2||Delta||/A={2.0*b_pert/A_pert:.4f}"
    )

    # ------------------------------------------------------------------
    # [2] Exact Parity-Padded O(24) -> SO(64) Isometric Docking &
    #     Exact Geodesic Angular Cue Noise (`zero_nn v0.11.0`)
    # ------------------------------------------------------------------
    R_proper = fit_procrustes_orthogonal(rng.standard_normal((24, 24)))
    if np.linalg.det(R_proper) < 0:
        R_proper[:, 0] *= -1.0
    R_improper = R_proper.copy()
    R_improper[:, 0] *= -1.0  # det == -1.0 (reflection / odd permutation)
    assert np.linalg.det(R_proper) > 0.99 and np.linalg.det(R_improper) < -0.99

    I64 = np.eye(64, dtype=np.float64)
    max_so64_orth = 0.0
    max_so64_det = 0.0
    max_noether_err = 0.0
    max_leak_err = 0.0
    for R_src in (R_proper, R_improper):
        R_amb = embed_o_to_so_ambient(R_src, dim_target=64)
        max_so64_orth = max(max_so64_orth, float(np.linalg.norm(R_amb.T @ R_amb - I64, ord="fro")))
        max_so64_det = max(max_so64_det, abs(float(np.linalg.det(R_amb)) - 1.0))
        z24 = row_l2_normalize(rng.standard_normal((1, 24)))[0]
        z64 = embed_vec_to_ambient_sphere(z24, dim_target=64)
        y64 = R_amb @ z64
        max_noether_err = max(max_noether_err, abs(float(np.linalg.norm(y64)) - float(np.linalg.norm(z64))))
        max_leak_err = max(max_leak_err, float(np.linalg.norm(y64[24:])))
        assert float(np.linalg.norm(y64[:24] - (R_src @ z24))) < 1e-13
    assert max_so64_orth < 1e-13 and max_so64_det < 1e-13 and max_noether_err < 1e-13 and max_leak_err == 0.0

    # Geodesic angular cue noise at 20 deg and 90 deg
    v_cue = row_l2_normalize(rng.standard_normal((1, 64)))[0]
    max_ang_err = 0.0
    for deg in (20.0, 90.0):
        v_n = apply_angular_cue_noise(v_cue, deg, rng)
        cos_got = float(np.dot(v_cue, v_n))
        cos_exp = math.cos(math.radians(deg))
        max_ang_err = max(max_ang_err, abs(cos_got - cos_exp), abs(float(np.linalg.norm(v_n)) - 1.0))
    assert max_ang_err < 1e-13

    print("\n[2] Exact Parity-Padded O(24) -> SO(64) Isometric Docking & Geodesic Cue Noise:")
    print(
        f"    SO(64) orth_err={max_so64_orth:.2e} (<1e-13) | |det - 1|={max_so64_det:.2e} (<1e-13) | "
        f"Noether={max_noether_err:.2e} | out-of-fiber leak={max_leak_err:.1e}"
    )
    print(f"    Geodesic angular cue noise (20 deg & 90 deg): max_cos_and_norm_err={max_ang_err:.2e} (<1e-13)")

    # ------------------------------------------------------------------
    # [3] Strictly Train-Whitened SO(32) Time-Cell Keys &
    #     AST Zero-argmax Verification on `physical_c0_candidate_wta_decision`
    # ------------------------------------------------------------------
    X_tr = rng.standard_normal((90, 48))
    X_te_dup = np.tile(rng.standard_normal((1, 48)), (16, 1))  # identical semantic prompt across 16 slots
    slots = list(range(16))
    K_tr, K_te, k_diag = build_train_whitened_timecell_keys(X_tr, X_te_dup, slots, sem_dim=32, dim_out=64, eps=1e-3)
    assert k_diag["sem_dim"] == 32 and k_diag["time_cell_dim"] == 32 and k_diag["n_orthogonal_slots"] == 16
    key_norm_err = float(np.max(np.abs(np.linalg.norm(K_te, axis=1) - 1.0)))
    G_te = K_te @ K_te.T
    off_diag_max = float(np.max(np.abs(G_te - np.eye(16))))
    # Even identical semantic cues in distinct slots have exact cos == 0.50 (time-cell orthogonality)
    assert key_norm_err < 1e-13 and abs(off_diag_max - 0.5) < 1e-12

    # Verify zero test leakage: mutating X_te_dup[1:] leaves K_te[0] bit-for-bit identical
    X_te_pert = X_te_dup.copy()
    X_te_pert[1:] += 7.5 * rng.standard_normal((15, 48))
    _, K_te_pert, _ = build_train_whitened_timecell_keys(X_tr, X_te_pert, slots, sem_dim=32, dim_out=64, eps=1e-3)
    leak_diff = float(np.max(np.abs(K_te[0] - K_te_pert[0])))
    assert leak_diff == 0.0

    # AST audit: strictly zero argmax/argmin/argsort/sorted inside physical_c0_candidate_wta_decision
    # AND read-only AST audit of LivingMindS2Body live C0 recall path when sibling foundation/ is present.
    wta_clean, wta_viols = _audit_wta_ast_zero_argmax(physical_c0_candidate_wta_decision)
    assert wta_clean, f"WTA AST violation: {wta_viols}"

    body_path = (
        HERE.parents[2]
        / "foundation/experiments/lm_core/organism/studies/"
        / "d433_stage_s1b_s2_metriplectic_dual_task_nonabelian/d433_body.py"
    )
    if body_path.exists():
        body_ok, body_lines, body_methods, body_viols = _audit_d433_body_full_ast(body_path)
        assert body_ok, f"d433_body full-file AST violation: found={body_methods}, viols={body_viols}"
        body_msg = f"PASS (full file {body_lines:,} lines incl. {', '.join(body_methods)}; violations=0)"
    else:
        body_msg = "SKIP (sibling foundation/ checkout not present)"

    print("\n[3] Train-Whitened SO(32) Time-Cell Keys & Zero-argmax Physical C0 AST Audit:")
    print(
        f"    Key unit-norm err={key_norm_err:.2e} | identical-prompt cross-slot cos={off_diag_max:.6f} (exact 0.50) | "
        f"test-leakage diff={leak_diff:.1e}"
    )
    print(f"    AST zero-argmax check on physical_c0_candidate_wta_decision: PASS (violations={len(wta_viols)})")
    print(f"    AST zero-argmax check on full d433_body.py: {body_msg}")

    # ------------------------------------------------------------------
    # [4] Single-Pass Closed-Loop Holonomy & Multi-Model Sherman-Morrison
    #     Precision-Weighted Fisher Routing (`zero_nn v0.10.0`)
    # ------------------------------------------------------------------
    clean_tr, noisy_tr, col_tr = [], [], []
    clean_p2, noisy_p2 = [], []
    clean_loops, noisy_loops = [], []
    for st in s3_states:
        for m1 in range(4):
            s1 = _s3_apply(st, m1)
            for _ in range(3):
                clean_tr.append((0, m1, st, s1))
                col_tr.append((0, m1, st, s3_states[0]))
                # 65% corrupted transitions in noisy donor
                w_pool = [x for x in s3_states if x != s1]
                s1_bad = w_pool[int(rng.integers(0, len(w_pool)))] if rng.random() < 0.65 else s1
                noisy_tr.append((0, m1, st, s1_bad))
            # 2-step & closed loop (involution m1, m1 returns to st for moves 0, 1, 2)
            m2 = m1 if m1 < 3 else 3
            s2 = _s3_apply(s1, m2)
            clean_p2.append((0, m1, m2, st, s2))
            noisy_p2.append((0, m1, m2, st, s3_states[int(rng.integers(0, 6))]))
            if m1 < 3:
                clean_loops.append((0, [m1, m1], st))
                noisy_loops.append((0, [m1, m1], st))

    sc_clean = score_donor_sector_coherence(
        clean_tr, n_sectors=1, n_moves=4, paths_2step=clean_p2, closed_loops=clean_loops, fiber_dim=16, cc_steps=40, seed=16021
    )
    sc_noisy = score_donor_sector_coherence(
        noisy_tr, n_sectors=1, n_moves=4, paths_2step=noisy_p2, closed_loops=noisy_loops, fiber_dim=16, cc_steps=40, seed=16022
    )
    sc_col = score_donor_sector_coherence(
        col_tr, n_sectors=1, n_moves=4, closed_loops=clean_loops, fiber_dim=16, cc_steps=40, seed=16023
    )
    det_c = sc_clean["sector_details"][0]
    det_n = sc_noisy["sector_details"][0]
    det_k = sc_col["sector_details"][0]
    assert det_c["loop_closure_score"] > 0.999 and det_c["mean_loop_holonomy_err"] < 1e-12
    assert det_c["coherence_score"] > 0.95 and det_n["coherence_score"] < 0.45
    assert det_k["coherence_score"] == 0.0 and det_k["non_trivial_gate"] == 0.0
    assert sc_clean["max_orth_err"] < 1e-13

    # Multi-model Sherman-Morrison precision-weighted Fisher schedule
    X_pr = row_l2_normalize(rng.standard_normal((90, 16)))
    sec_ids = [i // 30 for i in range(90)]
    taus_mm = np.array(
        [
            [0.85, 0.05, 0.10],  # donor 0 dominates sector 0
            [0.05, 0.05, 0.05],  # donor 1 weak everywhere -> should get 0 active calls!
            [0.10, 0.80, 0.75],  # donor 2 dominates sectors 1 & 2
        ],
        dtype=np.float64,
    )
    warm_pairs = [(d_i, s * 30 + k) for s in range(3) for d_i in range(3) for k in range(3)]
    sched = select_multimodel_precision_fisher_schedule(
        X_pr, sec_ids, ["donor_0", "donor_1", "donor_2"], taus_mm, total_budget=60, warm_pairs=warm_pairs, eps_reg=1.0
    )
    assert sched["sm_telescoping_err"] < 1e-12
    # Weak donor 1 receives strictly 0 active calls beyond its 9 warm calls
    assert int(np.sum(sched["counts_matrix"][1])) == 9

    print("\n[4] Single-Pass Closed-Loop Holonomy & Multi-Model Sherman-Morrison Fisher:")
    print(
        f"    Clean S_3: COH={det_c['coherence_score']:.4f}, loop_cos={det_c['loop_closure_score']:.6f}, "
        f"hol_err={det_c['mean_loop_holonomy_err']:.2e}"
    )
    print(
        f"    Noisy S_3: COH={det_n['coherence_score']:.4f} | Constant-Collapse: COH={det_k['coherence_score']:.4f} (exact 0) | "
        f"SM telescoping err={sched['sm_telescoping_err']:.2e} (<1e-12, weak active=0)"
    )

    # ------------------------------------------------------------------
    # [5] Pinned 12-Hex SHA-256 & Exact Headline Audit of All 3 Frozen JSONs
    # ------------------------------------------------------------------
    res_dir = HERE.parents[1] / "results"
    artifact_checks: Dict[str, Tuple[str, str, Callable[[Dict[str, Any]], bool]]] = {
        "exp_next_15_multimodel_harvesting_results.json": (
            "59446d4c7eba",
            "CONV-021 (9/12 Holm, 16/16 audits): Prose 100% (F1=1.0, 0 drift), Loop 0.868 vs 0.506, Mosaic 62.78% (59.8KB) > 3 LLMs, Equal Pool 73.33% discovery, Routed-270 62.78%",
            lambda d: d["scorecard"]["hypotheses_passed"] == 9
            and d["scorecard"]["hypotheses_total"] == 12
            and d["audits"]["all_mandatory_audits_passed"] is True
            and d["git_dirty_platonic_manifolds"] is False
            and abs(d["family1_raw_prose_operator_discovery"]["means"]["gated"] - 1.0) < 1e-12
            and abs(d["family1_raw_prose_operator_discovery"]["min_fold_op_f1"] - 1.0) < 1e-12
            and d["family1_raw_prose_operator_discovery"]["all_filler_fp"] == 0
            and d["family1_raw_prose_operator_discovery"]["invariants"]["max_base_drift_gated"] == 0.0
            and abs(d["family2_multimodel_tomography_and_holonomy"]["holm3"]["H2b_oof_loop_holonomy_and_2step_separate_top_vs_bottom_cells_IUT"]["mean_x"] - 0.8681910738116999) < 1e-9
            and abs(d["family3_multimodel_geometric_harvesting"]["models"]["harvested_winner_mosaic"]["overall_acc"] - (113.0 / 180.0)) < 1e-9
            and abs(d["family3_multimodel_geometric_harvesting"]["models"]["harvested_precision_fused"]["overall_acc"] - (119.0 / 180.0)) < 1e-9
            and abs(d["family3_multimodel_geometric_harvesting"]["models"]["unweighted_pooled_multidonor"]["overall_acc"] - (132.0 / 180.0)) < 1e-9
            and abs(d["family4_equal_budget_multimodel_fisher"]["models"]["routed_multimodel_fisher_270"]["overall_acc"] - (113.0 / 180.0)) < 1e-9
            and d["family4_equal_budget_multimodel_fisher"]["sm_telescoping_err_routed"] < 1e-12,
        ),
        "stage_s3_living_mind_transplant_pilot.json": (
            "d38dcf144145",
            "Stage S3 Pilot: Live 3-Company Body 73.33% (0.0 pp vs static, 100% 1-lit), Nested d=1 75.0% vs 15.0% (100% dist. surv.), Prose Ear 100% (75,663 R_bg=I), R3 20/20 0.0 diff (644.68 KB)",
            lambda d: d["zero_ml_imports"] is True
            and abs(d["pillar1_live_oscillator_transplant"]["arms"]["living_mind_3company_equal_pool"]["live_oscillator_overall_acc"] - (132.0 / 180.0)) < 1e-9
            and d["pillar1_live_oscillator_transplant"]["arms"]["living_mind_3company_equal_pool"]["live_minus_static_pp"] == 0.0
            and abs(d["pillar2_live_nested_interrupted_multitasking"]["outer_task_nested_acc"] - 0.75) < 1e-9
            and abs(d["pillar2_live_nested_interrupted_multitasking"]["outer_task_nopush_ablation_acc"] - 0.15) < 1e-9
            and abs(d["pillar3_raw_prose_ear_curing_d433_harness"]["living_mind_filler_gated_acc"] - 1.0) < 1e-12
            and d["pillar3_raw_prose_ear_curing_d433_harness"]["total_native_r_bg_identity_filler_steps"] == 75663
            and d["pillar4_r3_mid_thought_serialization"]["n_mid_thought_reboots_verified"] == 20
            and d["pillar4_r3_mid_thought_serialization"]["max_abs_state_diff_after_reboot"] == 0.0
            and d["pillar4_r3_mid_thought_serialization"]["max_abs_post_pop_readout_diff"] == 0.0,
        ),
        "exp_next_16_stage_s3_living_mind_results.json": (
            "a36a06ad198d",
            "CONV-022 (12/12 Holm, 20/20 audits): Soft-Gated 75.56% (Byz 75.56% vs 16.67%), Stressed Body 75.00% (0-argmax WTA), Stacked d=1..3 85.00% & R3 20/20 (596.3 KB), 25%-Noisy Prose 91.50% (deep 86.50%)",
            lambda d: d["scorecard"]["n_passed"] == 12
            and d["scorecard"]["n_total"] == 12
            and d["audits"]["all_mandatory_audits_passed"] is True
            and d["git_dirty_platonic_manifolds"] is False
            and d["git_head_platonic_manifolds"].startswith("2eb1ee9")
            and abs(d["family1_soft_gated_pooling_and_byzantine"]["models"]["soft_gated_4model"]["overall_acc"] - (136.0 / 180.0)) < 1e-9
            and abs(d["family1_soft_gated_pooling_and_byzantine"]["models"]["soft_gated_8model_byzantine"]["overall_acc"] - (136.0 / 180.0)) < 1e-9
            and abs(d["family1_soft_gated_pooling_and_byzantine"]["models"]["raw_equal_pool_8model_byzantine"]["overall_acc"] - (30.0 / 180.0)) < 1e-9
            and d["family1_soft_gated_pooling_and_byzantine"]["all_byzantine_weights_exact_zero"] is True
            and abs(d["family2_stressed_living_mind_transplant"]["arms"]["living_mind_stressed_soft_gated"]["overall_acc"] - 0.75) < 1e-9
            and abs(d["family3_deep_stacked_multitasking"]["overall_means"]["push_pop"] - 0.85) < 1e-9
            and abs(d["family3_deep_stacked_multitasking"]["joint_dual_means"]["push_pop"] - 0.925) < 1e-9
            and d["r3_depth3_mid_thought_serialization"]["n_depth3_mid_thought_reboots_verified"] == 20
            and d["r3_depth3_mid_thought_serialization"]["max_abs_state_diff_after_reboot"] == 0.0
            and d["r3_depth3_mid_thought_serialization"]["max_abs_post_pop_readout_diff"] == 0.0
            and abs(d["r3_depth3_mid_thought_serialization"]["serialized_mind_size_kb"] - 596.3) < 1e-6
            and abs(d["family4_noisy_prose_living_mind"]["means"]["gated"] - 0.915) < 1e-9
            and abs(d["family4_noisy_prose_living_mind"]["means"]["deep_gated"] - 0.865) < 1e-9
            and abs(d["family4_noisy_prose_living_mind"]["min_fold_op_f1"] - 1.0) < 1e-12
            and d["family4_noisy_prose_living_mind"]["all_filler_fp"] == 0
            and d["family4_noisy_prose_living_mind"]["total_native_r_bg_identity_filler_steps"] == 302859
            and d["global_invariants"]["max_orth_err"] < 1e-13
            and d["global_invariants"]["max_det_err"] < 1e-13
            and d["global_invariants"]["max_noether_norm_err"] < 1e-13
            and d["global_invariants"]["max_abelian_comm"] < 1e-13,
        ),
    }

    print("\n[5] Pinned 12-Hex SHA-256 & Exact Headline Audit of All 3 Frozen Archival JSONs (2 Audited + 1 Exploratory Pilot):")
    verified = 0
    for fname, (sha_prefix, desc, check_fn) in artifact_checks.items():
        p = res_dir / fname
        if not p.exists():
            if args.allow_missing_artifacts:
                print(f"    [SKIP] {fname} (not present; --allow-missing-artifacts)")
                continue
            raise FileNotFoundError(f"Required frozen artifact missing: {p}")
        digest = _sha256_file(p)
        assert digest.startswith(sha_prefix), f"SHA-256 mismatch for {fname}: expected {sha_prefix}.., got {digest[:12]}.."
        data = json.loads(p.read_text(encoding="utf-8"))
        assert check_fn(data), f"Headline assertion failed for {fname}: {desc}"
        verified += 1
        print(f"    [PASS] {fname} (sha256:{digest[:12]}..) — {desc}")
    if not args.allow_missing_artifacts:
        assert verified == len(artifact_checks)

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 84)
    print(f"ALL 4 ANALYTICAL INVARIANT SUITES + {verified}/{len(artifact_checks)} FROZEN JSON AUDITS PASSED IN {elapsed:.2f}s!")
    print("=" * 84)


if __name__ == "__main__":
    main()
