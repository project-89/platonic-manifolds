"""Deterministic confirmatory production driver and bit-exact replay verifier for Experiment R-J3.

Pins single-threaded BLAS BEFORE importing NumPy/SciPy for bit-exact determinism across `-B` and `-B -O`.
"""
from __future__ import annotations

import os

# Pin single-threaded BLAS strictly before NumPy/SciPy import!
for _env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env] = "1"

import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Tuple
import zipfile

import numpy as np
import scipy

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.llm_prime_microscope.extract import (
    CONFIRMATORY_INTEGERS,
    DEPTH_FRACTIONS,
    DEV_MAX_INTEGER,
    sha256_file,
)
from experiments.geometry_of_number.llm_prime_microscope.geometry import (
    build_decimal_basis,
    prepare_train_test_spheres,
    residualize,
    unit_rows,
)
from experiments.geometry_of_number.llm_operator_bridge.extract_extra import (
    CONFIRMATORY_SIX_MODELS,
    LOCKED_RJ2_NPZ_SHA256,
)
from experiments.geometry_of_number.llm_operator_bridge.operators import (
    build_decimal_pair10_basis,
    eval_cross_model_operator_conjugation,
    eval_gate3_freedman_lane,
    eval_single_model_operator_geometry,
    fit_model_operators,
)
from experiments.geometry_of_number.llm_operator_bridge.physics import (
    MATCHED_K_INIT,
    audit_joint_first_laws_and_equivariance,
    run_joint_bridge_arm,
)
from experiments.geometry_of_number.llm_operator_bridge.score import score_rj3

RESULTS_DIR = REPO_ROOT / "results" / "geometry_of_number" / "llm_operator_bridge"
PROOF_DIR = REPO_ROOT / "experiments" / "geometry_of_number" / "llm_operator_bridge_proof"

# Pre-registered bundle files hashed into pre_run_bundle_sha256 (all code, proofs, protocols, and shared primitives)
BUNDLE_FILES: Tuple[str, ...] = (
    "experiments/geometry_of_number/llm_operator_bridge/__init__.py",
    "experiments/geometry_of_number/llm_operator_bridge/extract_extra.py",
    "experiments/geometry_of_number/llm_operator_bridge/operators.py",
    "experiments/geometry_of_number/llm_operator_bridge/physics.py",
    "experiments/geometry_of_number/llm_operator_bridge/score.py",
    "experiments/geometry_of_number/llm_operator_bridge/run.py",
    "experiments/geometry_of_number/llm_operator_bridge/test_llm_operator_bridge.py",
    "experiments/geometry_of_number/llm_operator_bridge/PROTOCOL.md",
    "experiments/geometry_of_number/llm_operator_bridge/REPLAY.md",
    "experiments/geometry_of_number/llm_operator_bridge_proof/PlatonicOperatorBridge.lean",
    "experiments/geometry_of_number/llm_operator_bridge_proof/check.py",
    "experiments/geometry_of_number/llm_operator_bridge_proof/README.md",
    "experiments/geometry_of_number/llm_operator_bridge_proof/receipt.json",
    "experiments/geometry_of_number/llm_prime_microscope/extract.py",
    "experiments/geometry_of_number/llm_prime_microscope/geometry.py",
    "experiments/geometry_of_number/llm_prime_microscope/physics.py",
    "experiments/geometry_of_number/prime_ladder_phase/__init__.py",
    "experiments/geometry_of_number/prime_ladder_phase/physics.py",
)

DETERMINISTIC_ARTIFACTS: Tuple[str, ...] = (
    "raw_results.json",
    "summary.json",
    "verdict.json",
    "raw_arrays.npz",
)

# Pre-registered hyperparameters (calibrated strictly on DEV 1..200)
K_OP: int = 16
LAM_RIDGE: float = 1.0
DEPTH_F050_SLOT: int = 2  # DEPTH_FRACTIONS = (0.00, 0.25, 0.50, 0.75, 1.00)
DEPTH_F000_SLOT: int = 0
N_PERM_G2: int = 2000
N_PERM_G3: int = 3000
K_LIVING: int = 12
R_CLR_DEC: float = 10.0
W_OP_BRIDGE: float = 0.35
LAM_CONJ_BRIDGE: float = 0.25
LIVING_OP_NAMES: Tuple[str, ...] = ("+1", "+10", "x2")
G4_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("olmo2_7b_base", "qwen25_7b_base"),
    ("llama31_8b_base", "mistral_7b_v03"),
    ("llama31_8b_base", "falcon3_7b_base"),
    ("olmo2_7b_base", "gemma2_9b_base"),
)
G4_ARMS: Tuple[str, ...] = (
    "procrustes_point",
    "frozen_op_bridge",
    "live_point",
    "live_conj_only",
    "live_op_bridge",
)
G4_N_REPS: int = 5
G4_CORRUPT_FRAC: float = 0.40
G4_N_BOOT: int = 4000


def compute_bundle_sha256() -> Tuple[str, Dict[str, str]]:
    per_file: Dict[str, str] = {}
    h = hashlib.sha256()
    for rel in sorted(BUNDLE_FILES):
        p = REPO_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing bundle file: {rel}")
        d = sha256_file(p)
        per_file[rel] = d
        h.update(f"{rel}:{d}\n".encode("utf-8"))
    return h.hexdigest(), per_file


def write_deterministic_npz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    """Write a bit-exact deterministic ZIP/NPZ archive (fixed timestamp 1980-01-01, sorted keys)."""
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for key in sorted(arrays.keys()):
            buf = io.BytesIO()
            np.save(buf, np.ascontiguousarray(arrays[key]), allow_pickle=False)
            zi = zipfile.ZipInfo(filename=f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            zf.writestr(zi, buf.getvalue())


def write_canonical_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def load_six_model_cache(cache_dir: Path) -> Tuple[Dict[str, Dict[str, object]], Dict[str, object]]:
    """Load and cryptographically verify all 6 confirmatory model `.npz` files (201..999)."""
    mpath = cache_dir / "extraction_manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Missing extraction_manifest.json in {cache_dir}")
    ext_manifest = json.loads(mpath.read_text(encoding="utf-8"))

    expected_ints = np.array(CONFIRMATORY_INTEGERS, dtype=np.int32)
    models: Dict[str, Dict[str, object]] = {}
    rj2_sha_ok = True
    all_finite = True
    all_tok_ok = True

    for spec in CONFIRMATORY_SIX_MODELS:
        tag = spec["tag"]
        npz_path = cache_dir / f"{tag}_confirm_201_999.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing confirmatory archive: {npz_path}")
        actual_sha = sha256_file(npz_path)
        meta = ext_manifest["models"][tag]
        if meta["npz_sha256"] != actual_sha:
            raise RuntimeError(f"Manifest SHA-256 mismatch for {tag}: {actual_sha} != {meta['npz_sha256']}")
        if tag in LOCKED_RJ2_NPZ_SHA256 and actual_sha != LOCKED_RJ2_NPZ_SHA256[tag]:
            rj2_sha_ok = False
        if meta["snapshot_revision"] != spec["revision"]:
            raise RuntimeError(f"Revision mismatch for {tag}: {meta['snapshot_revision']} != {spec['revision']}")

        dat = np.load(npz_path)
        ints = dat["integers"]
        if not np.array_equal(ints, expected_ints):
            raise RuntimeError(f"Integer grid mismatch in {tag}")
        H_p1 = dat["H_p_integer"].astype(np.float64)
        H_p2 = dat["H_p_number"].astype(np.float64)
        tl_p1 = dat["tok_len_p_integer"].astype(np.int64)
        tl_p2 = dat["tok_len_p_number"].astype(np.int64)
        if not (bool(np.all(np.isfinite(H_p1))) and bool(np.all(np.isfinite(H_p2)))):
            all_finite = False
        for pk in ("p_integer", "p_number"):
            if not bool(meta["prompts"][pk]["tokenizer_class_verified"]):
                all_tok_ok = False
        models[tag] = {
            "spec": spec,
            "sha256": actual_sha,
            "meta": meta,
            "H_p1": H_p1,
            "H_p2": H_p2,
            "tl_p1": tl_p1,
            "tl_p2": tl_p2,
        }

    custody = {
        "n_models": len(models),
        "n_integers": len(CONFIRMATORY_INTEGERS),
        "min_integer": int(CONFIRMATORY_INTEGERS[0]),
        "max_integer": int(CONFIRMATORY_INTEGERS[-1]),
        "dev_max_integer": int(DEV_MAX_INTEGER),
        "all_finite": all_finite,
        "all_tokenizer_verified": all_tok_ok,
        "rj2_four_sha256_match": rj2_sha_ok,
        "device": ext_manifest.get("device", "unknown"),
        "torch_version": ext_manifest.get("torch_version", "unknown"),
        "transformers_version": ext_manifest.get("transformers_version", "unknown"),
        "model_npz_sha256": {t: models[t]["sha256"] for t in sorted(models.keys())},
        "model_revisions": {t: models[t]["spec"]["revision"] for t in sorted(models.keys())},
    }
    return models, custody


def verify_lean_proof(foundation_dir: Path) -> Dict[str, object]:
    """Run check.py under `-B -O` against the clean pinned Foundation worktree."""
    cmd = [sys.executable, "-B", "-O", str(PROOF_DIR / "check.py"), "--foundation", str(foundation_dir)]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Lean proof check failed (rc={res.returncode}):\n{res.stdout}")
    receipt = json.loads((PROOF_DIR / "receipt.json").read_text(encoding="utf-8"))
    return {
        "verified": True,
        "declaration_count": int(receipt["declaration_count"]),
        "sorry_count": int(receipt["sorry_count"]),
        "proof_sha256": receipt["sha256"],
        "required_foundation": receipt["required_foundation"],
    }


def paired_bootstrap_ci(diffs: np.ndarray, n_boot: int, seed: int) -> List[float]:
    """Deterministic paired bootstrap 95% CI on mean(diffs)."""
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(diffs[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


def run_all_gates(cache_dir: Path, foundation_dir: Path) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    """Execute all 4 pre-registered R-J3 gates deterministically and return `(raw_results, raw_arrays)`."""
    models, custody = load_six_model_cache(cache_dir)
    ns = np.array(CONFIRMATORY_INTEGERS, dtype=np.int64)
    model_tags = [spec["tag"] for spec in CONFIRMATORY_SIX_MODELS]
    pair_tuples = list(itertools.combinations(model_tags, 2))
    pair_keys = [f"{a}__vs__{b}" for a, b in pair_tuples]

    # Precompute exact orthonormal confound bases per model (p_integer)
    Q_dec: Dict[str, np.ndarray] = {}
    Q_pair10: Dict[str, np.ndarray] = {}
    for t in model_tags:
        Q_dec[t] = build_decimal_basis(ns, models[t]["tl_p1"])
        Q_pair10[t] = build_decimal_pair10_basis(ns, models[t]["tl_p1"])

    raw_arrays: Dict[str, np.ndarray] = {"integers": ns.astype(np.int32)}

    # =========================================================================
    # GATE 1: Lean, Custody, Zero-Leakage Audit, Q_dec_pair10 Audit, First Laws & Equivariance
    # =========================================================================
    print("[R-J3] Running Gate 1 (Lean 4, custody, zero-leakage, Q_dec_pair10, RK2+Simpson & O(12) equivariance)...", flush=True)
    lean_info = verify_lean_proof(foundation_dir)

    # Zero-leakage test: perturb held-out test rows by 1000x and verify exact 0.0 difference in
    # train residuals, train PCA, train internal operators, and cross-model Procrustes Q
    X_o = models["olmo2_7b_base"]["H_p1"][DEPTH_F050_SLOT]
    X_q = models["qwen25_7b_base"]["H_p1"][DEPTH_F050_SLOT]
    rng_g1 = np.random.default_rng(1001)
    perm_g1 = rng_g1.permutation(len(ns))
    tr_g1, te_g1 = np.sort(perm_g1[:480]), np.sort(perm_g1[480:])
    ZA1, _, ZB1, _ = prepare_train_test_spheres(X_o, X_q, tr_g1, te_g1, K_LIVING, Q_dec["olmo2_7b_base"], Q_dec["qwen25_7b_base"])
    ops_a1, _ = fit_model_operators(ZA1, ns[tr_g1], LIVING_OP_NAMES, lam=LAM_RIDGE, kind="ridge")
    X_o_pert = X_o.copy()
    X_q_pert = X_q.copy()
    X_o_pert[te_g1] = X_o_pert[te_g1] * 1000.0 + 77.0
    X_q_pert[te_g1] = X_q_pert[te_g1] * -1000.0 - 33.0
    ZA2, _, ZB2, _ = prepare_train_test_spheres(X_o_pert, X_q_pert, tr_g1, te_g1, K_LIVING, Q_dec["olmo2_7b_base"], Q_dec["qwen25_7b_base"])
    ops_a2, _ = fit_model_operators(ZA2, ns[tr_g1], LIVING_OP_NAMES, lam=LAM_RIDGE, kind="ridge")
    leak_diff = max(
        float(np.max(np.abs(ZA1 - ZA2))),
        float(np.max(np.abs(ZB1 - ZB2))),
        max(float(np.max(np.abs(ops_a1[op] - ops_a2[op]))) for op in LIVING_OP_NAMES),
    )

    # Q_dec_pair10 algebraic audit
    Qp = Q_pair10["olmo2_7b_base"]
    Qd = Q_dec["olmo2_7b_base"]
    q_ortho_err = float(np.max(np.abs(Qp.T @ Qp - np.eye(Qp.shape[1]))))
    q_dec_proj = float(np.max(np.abs(residualize(Qd, Qp))))
    v_mod4 = ((ns % 4) == 0).astype(np.float64)[:, None]
    v_mod8 = ((ns % 8) == 0).astype(np.float64)[:, None]
    mod4_rel = float(np.linalg.norm(residualize(v_mod4, Qp)) / np.linalg.norm(v_mod4))
    mod8_rel = float(np.linalg.norm(residualize(v_mod8, Qp)) / np.linalg.norm(v_mod8))

    # Real-LLM first-law RK2 + Simpson balance (BOTH live and frozen, matched K_init=0.60) + O(12) two-path equivariance
    # Using BOTH per-link w_op=0.35 AND label-free lam_conj=0.25 so every physics term is simultaneously verified!
    ops_b1, _ = fit_model_operators(ZB1, ns[tr_g1], LIVING_OP_NAMES, lam=LAM_RIDGE, kind="ridge")
    M1 = len(tr_g1)
    n_lie1 = int(round(G4_CORRUPT_FRAC * M1))
    lie1 = np.sort(np.random.default_rng(1002).choice(M1, size=n_lie1, replace=False))
    ZB1_cor = ZB1.copy()
    for li in lie1:
        ZB1_cor[li] = ZB1[M1 - 1 - int(li)]
    ZA1_ops = [unit_rows(ZA1 @ ops_a1[op]) for op in LIVING_OP_NAMES]
    ZB1_ops = [unit_rows(ZB1_cor @ ops_b1[op]) for op in LIVING_OP_NAMES]
    ode_audit = audit_joint_first_laws_and_equivariance(
        ZA1, ZB1_cor, ZA1_ops, ZB1_ops,
        [ops_a1[op] for op in LIVING_OP_NAMES],
        [ops_b1[op] for op in LIVING_OP_NAMES],
        w_op=W_OP_BRIDGE, lam_conj=LAM_CONJ_BRIDGE, r_clr=R_CLR_DEC,
        seed=1003, K_init=MATCHED_K_INIT, T_end=16.0, dt=0.02,
    )

    gate1 = {
        "lean_proof": lean_info,
        "custody": custody,
        "leakage_audit": {"max_abs_diff_under_test_perturbation": leak_diff},
        "q_dec_pair10_audit": {
            "rank": int(Qp.shape[1]),
            "free_dims": int(len(ns) - Qp.shape[1]),
            "max_ortho_err": q_ortho_err,
            "q_dec_max_proj": q_dec_proj,
            "mod4_rel_residual": mod4_rel,
            "mod8_rel_residual": mod8_rel,
        },
        "ode_first_laws": ode_audit,
    }

    # =========================================================================
    # GATE 2: Single-Model Operator Geometry, Affine Weyl Clash & 15-Pair Conjugation
    # =========================================================================
    print("[R-J3] Running Gate 2 (6-model Weyl clash + so(16) commutant + 15-pair conjugation)...", flush=True)
    sm_raw_p1: Dict[str, Dict[str, object]] = {}
    sm_raw_p2: Dict[str, Dict[str, object]] = {}
    for idx, t in enumerate(model_tags):
        res_p1 = eval_single_model_operator_geometry(
            models[t]["H_p1"][DEPTH_F050_SLOT], ns, k=K_OP, lam=LAM_RIDGE,
            Q_basis=None, n_perm=N_PERM_G2, seed=2000 + 10 * idx,
        )
        raw_arrays[f"g2_weyl_clash_{t}_p1"] = res_p1["weyl"]["ridge"].pop("clash_diff_vec")
        raw_arrays[f"g2_weyl_target_{t}_p1"] = res_p1["weyl"]["ridge"].pop("target_diff_vec")
        res_p1["weyl"]["ortho"].pop("clash_diff_vec")
        res_p1["weyl"]["ortho"].pop("target_diff_vec")
        sm_raw_p1[t] = res_p1

        res_p2 = eval_single_model_operator_geometry(
            models[t]["H_p2"][DEPTH_F050_SLOT], ns, k=K_OP, lam=LAM_RIDGE,
            Q_basis=None, n_perm=N_PERM_G2, seed=2100 + 10 * idx,
        )
        res_p2["weyl"]["ridge"].pop("clash_diff_vec")
        res_p2["weyl"]["ridge"].pop("target_diff_vec")
        res_p2["weyl"]["ortho"].pop("clash_diff_vec")
        res_p2["weyl"]["ortho"].pop("target_diff_vec")
        sm_raw_p2[t] = res_p2

    # 15-pair cross-model operator conjugation across RAW, DEC-ORTH, DEC2-ORTH (zero-leakage 60/40 split)
    perm_g2 = np.random.default_rng(2500).permutation(len(ns))
    tr_g2, te_g2 = np.sort(perm_g2[:480]), np.sort(perm_g2[480:])
    cross_conj: Dict[str, Dict[str, object]] = {"raw": {}, "dec_orth": {}, "dec2_orth": {}}
    for c_idx, cond in enumerate(("raw", "dec_orth", "dec2_orth")):
        for p_idx, ((ta, tb), pk) in enumerate(zip(pair_tuples, pair_keys)):
            QA = None if cond == "raw" else (Q_dec[ta] if cond == "dec_orth" else Q_pair10[ta])
            QB = None if cond == "raw" else (Q_dec[tb] if cond == "dec_orth" else Q_pair10[tb])
            cross_conj[cond][pk] = eval_cross_model_operator_conjugation(
                models[ta]["H_p1"][DEPTH_F050_SLOT],
                models[tb]["H_p1"][DEPTH_F050_SLOT],
                ns, tr_g2, te_g2, k=K_OP, lam=LAM_RIDGE, Q_A=QA, Q_B=QB,
                op_names=("+1", "x2"), n_shuf=N_PERM_G2, seed=2600 + 100 * c_idx + p_idx,
            )

    gate2 = {
        "model_tags": model_tags,
        "pair_keys": pair_keys,
        "single_model_raw_p_integer": sm_raw_p1,
        "single_model_raw_p_number": sm_raw_p2,
        "cross_model_conjugation": cross_conj,
    }

    # =========================================================================
    # GATE 3: Nonlinear Digit-Pair Control Q_dec_pair10 Across All 6 Labs (Freedman-Lane)
    # =========================================================================
    print("[R-J3] Running Gate 3 (nonlinear Q_dec_pair10 Freedman-Lane re-projected control across all 6 labs)...", flush=True)
    g3_models: Dict[str, Dict[str, object]] = {}
    for idx, t in enumerate(model_tags):
        X50 = models[t]["H_p1"][DEPTH_F050_SLOT]
        g3_models[t] = eval_gate3_freedman_lane(
            X50, Q_pair10[t], ns, moduli=(4, 7, 8, 11, 12, 13),
            beta_infonce=8.0, n_perm=N_PERM_G3, seed=3000 + 20 * idx,
        )

    # Layer-0 exact zero-signal control for all 4 digit-by-digit models
    l0_ctrl: Dict[str, Dict[str, object]] = {}
    for idx, spec in enumerate(CONFIRMATORY_SIX_MODELS):
        if spec["tokenizer_class"] != "digit_by_digit":
            continue
        t = spec["tag"]
        X0 = models[t]["H_p1"][DEPTH_F000_SLOT]
        res0 = eval_gate3_freedman_lane(
            X0, Q_pair10[t], ns, moduli=(4, 7, 8, 11, 12, 13),
            beta_infonce=8.0, n_perm=100, seed=3500 + idx,
        )
        l0_ctrl[t] = {
            "rel_residual_norm": float(res0["rel_residual_norm"]),
            "zero_signal_annihilated": bool(res0["zero_signal_annihilated"]),
            "auroc_nonsq": float(res0["cop30"]["auroc_nonsq"]),
            "p_auroc_nonsq": float(res0["cop30"]["p_auroc_nonsq"]),
        }

    gate3 = {
        "model_tags": model_tags,
        "models_f050_pair10": g3_models,
        "layer0_digit_zero_controls": l0_ctrl,
    }

    # =========================================================================
    # GATE 4: Zero-Clamp Living CliffordCLR + Operator Bridge (DEC-ORTH, 4 Pairs x 2 Regimes x 5 Reps)
    # =========================================================================
    print("[R-J3] Running Gate 4 (5-arm matched-K_init=0.60 living operator bridge across 4 cross-lab pairs)...", flush=True)
    g4_pair_keys = [f"{a}__vs__{b}" for a, b in G4_PAIRS]
    perm_g4 = np.random.default_rng(4000).permutation(len(ns))
    tr_g4, te_g4 = np.sort(perm_g4[:480]), np.sort(perm_g4[480:])
    ns_tr_g4 = ns[tr_g4]
    M_g4 = len(tr_g4)
    n_lie_g4 = int(round(G4_CORRUPT_FRAC * M_g4))

    g4_regimes: Dict[str, Dict[str, object]] = {}
    for r_idx, regime in enumerate(("mirror", "random_derange")):
        reg_pairs: Dict[str, Dict[str, object]] = {}
        agg_br_minus_proc_vecs: List[np.ndarray] = []
        agg_cj_minus_proc_vecs: List[np.ndarray] = []

        for p_idx, ((ta, tb), pk) in enumerate(zip(G4_PAIRS, g4_pair_keys)):
            ZA_tr, ZA_te, ZB_tr, ZB_te = prepare_train_test_spheres(
                models[ta]["H_p1"][DEPTH_F050_SLOT],
                models[tb]["H_p1"][DEPTH_F050_SLOT],
                tr_g4, te_g4, K_LIVING, Q_dec[ta], Q_dec[tb],
            )
            # Fit internal model operators STRICTLY on each model's own train set (ZERO cross-model labels!)
            ops_A_dict, op_counts = fit_model_operators(ZA_tr, ns_tr_g4, LIVING_OP_NAMES, lam=LAM_RIDGE, kind="ridge")
            ops_B_dict, _ = fit_model_operators(ZB_tr, ns_tr_g4, LIVING_OP_NAMES, lam=LAM_RIDGE, kind="ridge")
            ops_A_list = [ops_A_dict[op] for op in LIVING_OP_NAMES]
            ops_B_list = [ops_B_dict[op] for op in LIVING_OP_NAMES]
            ZA_ops = [unit_rows(ZA_tr @ A) for A in ops_A_list]

            rep_records: List[Dict[str, Dict[str, float]]] = []
            br_minus_proc_vecs: List[np.ndarray] = []
            cj_minus_proc_vecs: List[np.ndarray] = []

            for rep in range(G4_N_REPS):
                rng_c = np.random.default_rng(4100 + 1000 * r_idx + 100 * p_idx + rep)
                lie = np.sort(rng_c.choice(M_g4, size=n_lie_g4, replace=False))
                ZB_cor = ZB_tr.copy()
                if regime == "mirror":
                    for li in lie:
                        ZB_cor[li] = ZB_tr[M_g4 - 1 - int(li)]
                else:
                    pl = lie.copy()
                    while np.any(pl == lie):
                        pl = rng_c.permutation(lie)
                    ZB_cor[lie] = ZB_tr[pl]
                is_true = np.ones(M_g4, dtype=bool)
                is_true[lie] = False
                ZB_ops = [unit_rows(ZB_cor @ B) for B in ops_B_list]

                arm_res: Dict[str, Dict[str, object]] = {}
                for a_idx, arm in enumerate(G4_ARMS):
                    arm_res[arm] = run_joint_bridge_arm(
                        ZA_tr, ZB_cor, ZA_te, ZB_te, is_true,
                        ZA_ops=ZA_ops, ZB_ops=ZB_ops, ops_A=ops_A_list, ops_B=ops_B_list,
                        arm=arm, r_clr=R_CLR_DEC,
                        seed=4500 + 1000 * r_idx + 100 * p_idx + 10 * rep + a_idx,
                        w_op_bridge=W_OP_BRIDGE, lam_conj_bridge=LAM_CONJ_BRIDGE,
                        K_init=MATCHED_K_INIT, T_end=32.0, dt=0.02,
                    )

                br_minus_proc_vecs.append(arm_res["live_op_bridge"]["cos_vec"] - arm_res["procrustes_point"]["cos_vec"])
                cj_minus_proc_vecs.append(arm_res["live_conj_only"]["cos_vec"] - arm_res["procrustes_point"]["cos_vec"])

                if rep == 0:
                    for arm in G4_ARMS:
                        raw_arrays[f"g4_{regime}_{pk}_{arm}_cos_rep0"] = arm_res[arm]["cos_vec"]
                        raw_arrays[f"g4_{regime}_{pk}_{arm}_score_rep0"] = arm_res[arm]["score_tr"]
                        raw_arrays[f"g4_{regime}_{pk}_{arm}_c_rep0"] = arm_res[arm]["c_tr"]
                    raw_arrays[f"g4_{regime}_{pk}_is_true_rep0"] = is_true.astype(np.int8)

                rep_clean: Dict[str, Dict[str, float]] = {}
                for arm in G4_ARMS:
                    d = arm_res[arm]
                    rep_clean[arm] = {
                        "held_cos": float(d["held_cos"]),
                        "held_top1": float(d["held_top1"]),
                        "held_top5": float(d["held_top5"]),
                        "lie_auc": float(d["lie_auc"]),
                        "align_lie_auc": float(d["align_lie_auc"]),
                        "rival_gt_4_over_r": float(d["rival_gt_4_over_r"]),
                        "true_gt_4_over_r": float(d["true_gt_4_over_r"]),
                        "K_true_mean": float(d["K_true_mean"]),
                        "K_lie_mean": float(d["K_lie_mean"]),
                        "K_ratio": float(d["K_ratio"]),
                        "F_end": float(d["F_end"]),
                    }
                rep_records.append(rep_clean)

            # Average across the 5 corruption-draw replicates per item for pair-level paired bootstrap CI
            mean_item_br_dp = np.mean(np.stack(br_minus_proc_vecs, axis=0), axis=0)
            mean_item_cj_dp = np.mean(np.stack(cj_minus_proc_vecs, axis=0), axis=0)
            agg_br_minus_proc_vecs.append(mean_item_br_dp)
            agg_cj_minus_proc_vecs.append(mean_item_cj_dp)

            arm_means: Dict[str, Dict[str, float]] = {}
            for arm in G4_ARMS:
                keys_m = list(rep_records[0][arm].keys())
                arm_means[arm] = {k_m: float(np.mean([r[arm][k_m] for r in rep_records])) for k_m in keys_m}

            reg_pairs[pk] = {
                "op_train_counts": op_counts,
                "arm_means": arm_means,
                "replicates": rep_records,
                "ci95_bridge_minus_proc": paired_bootstrap_ci(mean_item_br_dp, G4_N_BOOT, seed=4800 + 100 * r_idx + p_idx),
                "ci95_conj_minus_proc": paired_bootstrap_ci(mean_item_cj_dp, G4_N_BOOT, seed=4900 + 100 * r_idx + p_idx),
            }
            print(
                f"  [G4 | {regime:14s} | {pk}] proc={arm_means['procrustes_point']['held_cos']:.4f} "
                f"frz={arm_means['frozen_op_bridge']['held_cos']:.4f} "
                f"pt={arm_means['live_point']['held_cos']:.4f} "
                f"conj={arm_means['live_conj_only']['held_cos']:.4f} "
                f"br={arm_means['live_op_bridge']['held_cos']:.4f} | "
                f"riv {arm_means['live_point']['rival_gt_4_over_r']:.3f}->{arm_means['live_op_bridge']['rival_gt_4_over_r']:.3f} | "
                f"K_rat {arm_means['live_point']['K_ratio']:.1f}x->{arm_means['live_op_bridge']['K_ratio']:.1f}x",
                flush=True,
            )

        # Aggregate item-paired bootstrap across all 4 pairs (mean across 4 pairs per test item)
        agg_item_br = np.mean(np.stack(agg_br_minus_proc_vecs, axis=0), axis=0)
        agg_item_cj = np.mean(np.stack(agg_cj_minus_proc_vecs, axis=0), axis=0)
        g4_regimes[regime] = {
            "pairs": reg_pairs,
            "aggregate_ci95_bridge_minus_proc": paired_bootstrap_ci(agg_item_br, G4_N_BOOT, seed=4950 + r_idx),
            "aggregate_ci95_conj_minus_proc": paired_bootstrap_ci(agg_item_cj, G4_N_BOOT, seed=4960 + r_idx),
        }

    gate4 = {
        "pair_keys": g4_pair_keys,
        "arms": list(G4_ARMS),
        "op_names": list(LIVING_OP_NAMES),
        "K_init": MATCHED_K_INIT,
        "r_clr": R_CLR_DEC,
        "w_op_bridge": W_OP_BRIDGE,
        "lam_conj_bridge": LAM_CONJ_BRIDGE,
        "n_replicates": G4_N_REPS,
        "corrupt_frac": G4_CORRUPT_FRAC,
        "regimes": g4_regimes,
    }

    raw = {
        "experiment": "R-J3",
        "gate1": gate1,
        "gate2": gate2,
        "gate3": gate3,
        "gate4": gate4,
    }
    return raw, raw_arrays


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment R-J3 deterministic confirmatory driver & bit-exact replay verifier.")
    ap.add_argument("--mode", required=True, choices=["production", "replay"])
    ap.add_argument("--cache-dir", required=True, type=Path, help="Unified 6-model confirmatory 201..999 cache directory.")
    ap.add_argument(
        "--foundation",
        type=Path,
        default=REPO_ROOT.parent / "wt-foundation-faithful-capital",
        help="Clean Foundation worktree pinned to 18f6765b378fb3f6eda61cf53f9e10a4984bac7b.",
    )
    args = ap.parse_args()

    t0 = time.time()
    bundle_sha, bundle_files_sha = compute_bundle_sha256()

    if args.mode == "production":
        # Enforce spotless clean Git HEAD before production confirmatory run!
        porcelain = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"]).decode().strip()
        if porcelain:
            raise RuntimeError(f"Refusing confirmatory production run on dirty Git tree:\n{porcelain}")
        pin_commit = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]).decode().strip()

        raw, raw_arrays = run_all_gates(args.cache_dir.resolve(), args.foundation.resolve())
        summary, verdict = score_rj3(raw)

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        write_canonical_json(RESULTS_DIR / "raw_results.json", raw)
        write_canonical_json(RESULTS_DIR / "summary.json", summary)
        write_canonical_json(RESULTS_DIR / "verdict.json", verdict)
        write_deterministic_npz(RESULTS_DIR / "raw_arrays.npz", raw_arrays)

        art_shas = {name: sha256_file(RESULTS_DIR / name) for name in DETERMINISTIC_ARTIFACTS}
        # Strict determinism: NO wall_seconds or timestamps in manifest.json!
        manifest = {
            "experiment": "R-J3",
            "mode": "production",
            "execution_pin_commit": pin_commit,
            "pre_run_bundle_sha256": bundle_sha,
            "bundle_files_sha256": bundle_files_sha,
            "deterministic_artifacts_sha256": art_shas,
            "activation_inputs": {
                "device": raw["gate1"]["custody"]["device"],
                "torch_version": raw["gate1"]["custody"]["torch_version"],
                "transformers_version": raw["gate1"]["custody"]["transformers_version"],
                "python_version": ".".join(map(str, sys.version_info[:3])),
                "numpy_version": np.__version__,
                "scipy_version": scipy.__version__,
                "model_npz_sha256": raw["gate1"]["custody"]["model_npz_sha256"],
                "model_revisions": raw["gate1"]["custody"]["model_revisions"],
            },
        }
        write_canonical_json(RESULTS_DIR / "manifest.json", manifest)

        receipt_lines = [f"{sha256_file(RESULTS_DIR / name)}  {name}" for name in (*DETERMINISTIC_ARTIFACTS, "manifest.json")]
        (RESULTS_DIR / "receipts.sha256").write_text("\n".join(receipt_lines) + "\n", encoding="utf-8")

        elapsed = round(time.time() - t0, 2)
        print(
            f"\nR-J3 PRODUCTION COMPLETE in {elapsed}s | overall_pass={verdict['overall_pass']} "
            f"| gates={verdict['gates_passed']}/4 | checks={verdict['checks_passed']}/{verdict['checks_total']} "
            f"| PIN={pin_commit[:12]} | bundle={bundle_sha[:12]}",
            flush=True,
        )
        return

    # =========================================================================
    # BIT-EXACT REPLAY MODE
    # =========================================================================
    archived_manifest = json.loads((RESULTS_DIR / "manifest.json").read_text(encoding="utf-8"))
    if archived_manifest["pre_run_bundle_sha256"] != bundle_sha:
        raise RuntimeError(
            f"Bundle SHA-256 drift detected during replay: {bundle_sha} != {archived_manifest['pre_run_bundle_sha256']}"
        )
    raw, raw_arrays = run_all_gates(args.cache_dir.resolve(), args.foundation.resolve())
    summary, verdict = score_rj3(raw)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        write_canonical_json(tmp_dir / "raw_results.json", raw)
        write_canonical_json(tmp_dir / "summary.json", summary)
        write_canonical_json(tmp_dir / "verdict.json", verdict)
        write_deterministic_npz(tmp_dir / "raw_arrays.npz", raw_arrays)

        art_shas = {name: sha256_file(tmp_dir / name) for name in DETERMINISTIC_ARTIFACTS}
        replay_manifest = {
            "experiment": "R-J3",
            "mode": "production",
            "execution_pin_commit": archived_manifest["execution_pin_commit"],
            "pre_run_bundle_sha256": bundle_sha,
            "bundle_files_sha256": bundle_files_sha,
            "deterministic_artifacts_sha256": art_shas,
            "activation_inputs": {
                "device": raw["gate1"]["custody"]["device"],
                "torch_version": raw["gate1"]["custody"]["torch_version"],
                "transformers_version": raw["gate1"]["custody"]["transformers_version"],
                "python_version": ".".join(map(str, sys.version_info[:3])),
                "numpy_version": np.__version__,
                "scipy_version": scipy.__version__,
                "model_npz_sha256": raw["gate1"]["custody"]["model_npz_sha256"],
                "model_revisions": raw["gate1"]["custody"]["model_revisions"],
            },
        }
        write_canonical_json(tmp_dir / "manifest.json", replay_manifest)
        receipt_lines = [f"{sha256_file(tmp_dir / name)}  {name}" for name in (*DETERMINISTIC_ARTIFACTS, "manifest.json")]
        (tmp_dir / "receipts.sha256").write_text("\n".join(receipt_lines) + "\n", encoding="utf-8")

        all_six = (*DETERMINISTIC_ARTIFACTS, "manifest.json", "receipts.sha256")
        for name in all_six:
            b_new = (tmp_dir / name).read_bytes()
            b_arc = (RESULTS_DIR / name).read_bytes()
            if b_new != b_arc:
                raise RuntimeError(
                    f"BIT-EXACT REPLAY MISMATCH on {name}: "
                    f"replayed={hashlib.sha256(b_new).hexdigest()} != archived={hashlib.sha256(b_arc).hexdigest()}"
                )

    elapsed = round(time.time() - t0, 2)
    print(f"REPLAY 100% BIT-EXACT in {elapsed}s | 6/6 artifacts verified", flush=True)


if __name__ == "__main__":
    main()
