"""Deterministic confirmatory production driver and bit-exact replay verifier for Experiment R-J2.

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
    CONFIRMATORY_MODELS,
    DEPTH_FRACTIONS,
    DEV_MAX_INTEGER,
    sha256_file,
)
from experiments.geometry_of_number.llm_prime_microscope.geometry import (
    build_decimal_basis,
    build_extended_basis,
    coprime30_wave_sieve_eval,
    eval_procrustes_split,
    max_abs_confound_proj,
    prepare_train_test_spheres,
    residualize,
    residualize_and_unit,
    subharmonic_mult_clustering,
)
from experiments.geometry_of_number.llm_prime_microscope.physics import (
    audit_living_ode_first_laws,
    run_living_platonic_arm,
)
from experiments.geometry_of_number.llm_prime_microscope.score import (
    bootstrap_auc_diff_ci,
    bootstrap_ci_mean,
    evaluate_all_gates,
    exact_sign_test_greater,
    make_mirror_pair_clusters,
)

RESULTS_DIR = REPO_ROOT / "results" / "geometry_of_number" / "llm_prime_microscope"

BUNDLE_FILES: Tuple[str, ...] = (
    "experiments/geometry_of_number/llm_prime_microscope/PROTOCOL.md",
    "experiments/geometry_of_number/llm_prime_microscope/REPLAY.md",
    "experiments/geometry_of_number/llm_prime_microscope/__init__.py",
    "experiments/geometry_of_number/llm_prime_microscope/extract.py",
    "experiments/geometry_of_number/llm_prime_microscope/geometry.py",
    "experiments/geometry_of_number/llm_prime_microscope/physics.py",
    "experiments/geometry_of_number/llm_prime_microscope/run.py",
    "experiments/geometry_of_number/llm_prime_microscope/score.py",
    "experiments/geometry_of_number/llm_prime_microscope/test_llm_prime_microscope.py",
    "experiments/geometry_of_number/llm_prime_microscope_proof/PlatonicPrimeMicroscope.lean",
    "experiments/geometry_of_number/llm_prime_microscope_proof/README.md",
    "experiments/geometry_of_number/llm_prime_microscope_proof/check.py",
    "experiments/geometry_of_number/llm_prime_microscope_proof/receipt.json",
    "experiments/geometry_of_number/prime_ladder_phase/__init__.py",
    "experiments/geometry_of_number/prime_ladder_phase/physics.py",
)

PRIMARY_SPLIT_SEED = 20260201
GATE2_PCA_K = 16
GATE2_N_SHUF = 9999
GATE3_MULT_N_PERM = 4999
GATE3_COP30_N_PERM = 9999
GATE4_PCA_K = 12
GATE4_CORRUPT_FRAC = 0.40
GATE4_R_RAW = 10.0
GATE4_R_DEC = 12.0
GATE4_N_CORRUPT_REPS = 5


def compute_bundle_digests(root: Path) -> Tuple[Dict[str, str], str]:
    per_file = {}
    h = hashlib.sha256()
    for rel in sorted(BUNDLE_FILES):
        p = root / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing locked bundle file: {rel}")
        d = sha256_file(p)
        per_file[rel] = d
        h.update(f"{rel}:{d}\n".encode("utf-8"))
    return per_file, h.hexdigest()


def git_head_and_clean(root: Path) -> Tuple[str, bool]:
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"]).decode().strip()
    porcelain = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"]).decode().strip()
    return head, (porcelain == "")


def canonical_json(obj: object) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"


def load_and_verify_activations(act_dir: Path) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, object]]:
    mpath = act_dir / "extraction_manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Missing extraction_manifest.json in {act_dir}")
    ext_manifest = json.loads(mpath.read_text())
    if ext_manifest.get("split") != "CONFIRMATORY_201_TO_999":
        raise RuntimeError(f"Unexpected activation split: {ext_manifest.get('split')}")

    expected_ns = np.array(CONFIRMATORY_INTEGERS, dtype=np.int32)
    data: Dict[str, Dict[str, np.ndarray]] = {}
    verified_digests: Dict[str, str] = {}
    verified_revisions: Dict[str, str] = {}

    for spec in CONFIRMATORY_MODELS:
        tag = spec["tag"]
        minfo = ext_manifest["models"][tag]
        actual_rev = minfo.get("snapshot_revision")
        if actual_rev != spec["revision"]:
            raise RuntimeError(
                f"Snapshot revision mismatch for {tag}: got {actual_rev} != pinned {spec['revision']}"
            )
        verified_revisions[tag] = actual_rev
        npz_path = act_dir / minfo["npz_filename"]
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing activation archive: {npz_path}")
        actual_sha = sha256_file(npz_path)
        if actual_sha != minfo["npz_sha256"]:
            raise RuntimeError(f"SHA-256 mismatch on {npz_path.name}: {actual_sha} != {minfo['npz_sha256']}")
        verified_digests[tag] = actual_sha
        arc = np.load(npz_path)
        ns = arc["integers"]
        if not np.array_equal(ns, expected_ns):
            raise RuntimeError(f"Integer grid mismatch in {tag}")
        for pkey in ("p_integer", "p_number"):
            H = arc[f"H_{pkey}"]
            if H.shape[0] != len(DEPTH_FRACTIONS) or H.shape[1] != len(expected_ns):
                raise RuntimeError(f"Unexpected shape for {tag} {pkey}: {H.shape}")
            if not bool(np.all(np.isfinite(H))):
                raise RuntimeError(f"Non-finite values in {tag} {pkey}")
        data[tag] = {
            "integers": ns,
            "layer_indices": arc["layer_indices"],
            "H_p_integer": arc["H_p_integer"],
            "tok_len_p_integer": arc["tok_len_p_integer"],
            "H_p_number": arc["H_p_number"],
            "tok_len_p_number": arc["tok_len_p_number"],
        }

    # Deterministic activation provenance metadata (intentionally omits wall-clock timestamps!)
    return data, {
        "model_npz_sha256": verified_digests,
        "model_revisions": verified_revisions,
        "device": ext_manifest.get("device"),
        "torch_version": ext_manifest.get("torch_version"),
        "transformers_version": ext_manifest.get("transformers_version"),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
    }


def make_primary_split(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Fixed deterministic 400-train / 399-test partition of 201..999 (zero overlap)."""
    rng = np.random.default_rng(PRIMARY_SPLIT_SEED)
    perm = rng.permutation(n)
    tr = np.sort(perm[:400])
    te = np.sort(perm[400:])
    if len(set(tr.tolist()) & set(te.tolist())) != 0 or len(tr) + len(te) != n:
        raise RuntimeError("Invalid train/test partition.")
    return tr, te


def make_corrupted_target(ZB_tr: np.ndarray, corrupt_frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Structured order-reversed mirror corruption on round(corrupt_frac * M) training sites.

    Replaces corrupted site `i` with its mirror partner `ZB_tr[M - 1 - i]` (falling back to
    `(i + 1) % M` only if `M` is odd and `i` is the exact midpoint). Note that when site `i` is
    corrupted while its mirror partner `M - 1 - i` is uncorrupted, the target row `ZB_tr[M - 1 - i]`
    appears twice in `ZB_cor`; this creates a structured non-random rival pairing (not a pure
    orthogonal rival map) whose mirror-pair correlation structure is preserved in Gate 4's
    mirror-pair-clustered bootstrap.
    """
    M = ZB_tr.shape[0]
    n_lie = int(round(corrupt_frac * M))
    rng = np.random.default_rng(seed)
    lie_idx = np.sort(rng.choice(M, size=n_lie, replace=False))
    ZB_cor = ZB_tr.copy()
    for li in lie_idx:
        partner = (M - 1) - int(li)
        if partner == int(li):
            partner = (int(li) + 1) % M
        ZB_cor[li] = ZB_tr[partner]
    is_true = np.ones(M, dtype=bool)
    is_true[lie_idx] = False
    return ZB_cor, is_true


def execute_experiment(data: Dict[str, Dict[str, np.ndarray]]) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    ns = np.array(CONFIRMATORY_INTEGERS, dtype=np.int64)
    N = len(ns)
    tr_idx, te_idx = make_primary_split(N)
    model_tags = [spec["tag"] for spec in CONFIRMATORY_MODELS]
    tok_class = {spec["tag"]: spec["tokenizer_class"] for spec in CONFIRMATORY_MODELS}

    # Precompute exact linear decimal & extended confound bases per model/prompt
    Q_dec_int = {m: build_decimal_basis(ns, data[m]["tok_len_p_integer"]) for m in model_tags}
    Q_ext_int = {m: build_extended_basis(ns, data[m]["tok_len_p_integer"]) for m in model_tags}
    Q_ext_num = {m: build_extended_basis(ns, data[m]["tok_len_p_number"]) for m in model_tags}
    Q_dec_num = {m: build_decimal_basis(ns, data[m]["tok_len_p_number"]) for m in model_tags}

    basis_ranks = {
        m: {
            "Q_dec_p_integer_rank": int(Q_dec_int[m].shape[1]),
            "Q_ext_p_integer_rank": int(Q_ext_int[m].shape[1]),
            "Q_dec_p_number_rank": int(Q_dec_num[m].shape[1]),
            "Q_ext_p_number_rank": int(Q_ext_num[m].shape[1]),
        }
        for m in model_tags
    }

    saved_arrays: Dict[str, np.ndarray] = {
        "integers": ns.astype(np.int32),
        "tr_idx": tr_idx.astype(np.int32),
        "te_idx": te_idx.astype(np.int32),
    }

    # ==================== GATE 2: CROSS-MODEL PLATONIC MANIFOLD ====================
    d00_slot = 0  # depth = 0.00
    d50_slot = 2  # depth = 0.50 (pre-registered primary half-depth)

    pairs_raw_d50: Dict[str, object] = {}
    pairs_dec_d50: Dict[str, object] = {}
    cross_tok_d50_vs_d00: Dict[str, object] = {}
    depth_curve_pairs: Dict[str, Dict[str, Dict[str, float]]] = {}
    max_ortho_err = 0.0
    max_gram_err = 0.0

    for pair_idx, (mA, mB) in enumerate(itertools.combinations(model_tags, 2)):
        pkey = f"{mA}__vs__{mB}"
        XA50 = data[mA]["H_p_integer"][d50_slot].astype(np.float64)
        XB50 = data[mB]["H_p_integer"][d50_slot].astype(np.float64)

        r_raw = eval_procrustes_split(
            XA50, XB50, tr_idx, te_idx, k=GATE2_PCA_K, shuf_seed=1000 + pair_idx, n_shuf=GATE2_N_SHUF
        )
        r_dec = eval_procrustes_split(
            XA50, XB50, tr_idx, te_idx, k=GATE2_PCA_K, shuf_seed=2000 + pair_idx,
            Q_dec_A=Q_dec_int[mA], Q_dec_B=Q_dec_int[mB], n_shuf=GATE2_N_SHUF,
        )
        max_ortho_err = max(max_ortho_err, float(r_raw["ortho_err"]), float(r_dec["ortho_err"]))
        max_gram_err = max(max_gram_err, float(r_raw["gram_inv_err"]), float(r_dec["gram_inv_err"]))

        diff_raw = r_raw["cos_vec"] - r_raw["cos_shuf_vec"]
        st_raw = exact_sign_test_greater(diff_raw)
        ci_raw = bootstrap_ci_mean(diff_raw, seed=3000 + pair_idx)
        pairs_raw_d50[pkey] = {
            **st_raw,
            "ci95_lo": ci_raw[0],
            "ci95_hi": ci_raw[1],
            "p_shuf_perm": float(r_raw["p_shuf_perm"]),
            "n_shuf_perm": int(r_raw["n_shuf_perm"]),
            "shuf_perm_mean_cos": float(r_raw["shuf_perm_mean_cos"]),
            "shuf_perm_max_cos": float(r_raw["shuf_perm_max_cos"]),
            "cos_held": float(r_raw["cos_held"]),
            "cos_shuf": float(r_raw["cos_shuf"]),
            "top1_held": float(r_raw["top1_held"]),
            "top5_held": float(r_raw["top5_held"]),
            "top1_shuf": float(r_raw["top1_shuf"]),
            "top5_shuf": float(r_raw["top5_shuf"]),
            "rank_used": int(r_raw["rank_used"]),
        }

        diff_dec = r_dec["cos_vec"] - r_dec["cos_shuf_vec"]
        st_dec = exact_sign_test_greater(diff_dec)
        ci_dec = bootstrap_ci_mean(diff_dec, seed=4000 + pair_idx)
        pairs_dec_d50[pkey] = {
            **st_dec,
            "ci95_lo": ci_dec[0],
            "ci95_hi": ci_dec[1],
            "p_shuf_perm": float(r_dec["p_shuf_perm"]),
            "n_shuf_perm": int(r_dec["n_shuf_perm"]),
            "shuf_perm_mean_cos": float(r_dec["shuf_perm_mean_cos"]),
            "shuf_perm_max_cos": float(r_dec["shuf_perm_max_cos"]),
            "cos_held": float(r_dec["cos_held"]),
            "cos_shuf": float(r_dec["cos_shuf"]),
            "top1_held": float(r_dec["top1_held"]),
            "top5_held": float(r_dec["top5_held"]),
            "top1_shuf": float(r_dec["top1_shuf"]),
            "top5_shuf": float(r_dec["top5_shuf"]),
            "rank_used": int(r_dec["rank_used"]),
        }
        saved_arrays[f"g2_raw_cos_{pkey}"] = r_raw["cos_vec"]
        saved_arrays[f"g2_raw_cos_shuf_{pkey}"] = r_raw["cos_shuf_vec"]
        saved_arrays[f"g2_dec_cos_{pkey}"] = r_dec["cos_vec"]
        saved_arrays[f"g2_dec_cos_shuf_{pkey}"] = r_dec["cos_shuf_vec"]

        # Full 5-depth diagnostic curve
        depth_curve_pairs[pkey] = {}
        for d_slot, d_frac in enumerate(DEPTH_FRACTIONS):
            XAd = data[mA]["H_p_integer"][d_slot].astype(np.float64)
            XBd = data[mB]["H_p_integer"][d_slot].astype(np.float64)
            rr = eval_procrustes_split(XAd, XBd, tr_idx, te_idx, k=GATE2_PCA_K, shuf_seed=5000 + 10 * pair_idx + d_slot)
            rd = eval_procrustes_split(
                XAd, XBd, tr_idx, te_idx, k=GATE2_PCA_K, shuf_seed=6000 + 10 * pair_idx + d_slot,
                Q_dec_A=Q_dec_int[mA], Q_dec_B=Q_dec_int[mB],
            )
            depth_curve_pairs[pkey][f"{d_frac:.2f}"] = {
                "raw_cos": float(rr["cos_held"]),
                "raw_top1": float(rr["top1_held"]),
                "dec_cos": float(rd["cos_held"]),
                "dec_top1": float(rd["top1_held"]),
            }
            if d_slot == d00_slot and tok_class[mA] != tok_class[mB]:
                saved_arrays[f"g2_d00_raw_cos_{pkey}"] = rr["cos_vec"]
                diff_emerge = r_raw["cos_vec"] - rr["cos_vec"]
                st_em = exact_sign_test_greater(diff_emerge)
                ci_em = bootstrap_ci_mean(diff_emerge, seed=7000 + pair_idx)
                cross_tok_d50_vs_d00[pkey] = {
                    **st_em,
                    "ci95_lo": ci_em[0],
                    "ci95_hi": ci_em[1],
                    "cos_d50": float(r_raw["cos_held"]),
                    "cos_d00": float(rr["cos_held"]),
                }

    # Neutral prompt invariance (p_integer vs p_number, DEC-ORTH, d=0.50)
    prompt_inv_dec: Dict[str, object] = {}
    for m_idx, m in enumerate(model_tags):
        X1 = data[m]["H_p_integer"][d50_slot].astype(np.float64)
        X2 = data[m]["H_p_number"][d50_slot].astype(np.float64)
        rp = eval_procrustes_split(
            X1, X2, tr_idx, te_idx, k=GATE2_PCA_K, shuf_seed=8000 + m_idx,
            Q_dec_A=Q_dec_int[m], Q_dec_B=Q_dec_num[m], n_shuf=GATE2_N_SHUF,
        )
        diff_p = rp["cos_vec"] - rp["cos_shuf_vec"]
        st_p = exact_sign_test_greater(diff_p)
        ci_p = bootstrap_ci_mean(diff_p, seed=8500 + m_idx)
        saved_arrays[f"g2_prompt_cos_{m}"] = rp["cos_vec"]
        saved_arrays[f"g2_prompt_cos_shuf_{m}"] = rp["cos_shuf_vec"]
        prompt_inv_dec[m] = {
            **st_p,
            "ci95_lo": ci_p[0],
            "ci95_hi": ci_p[1],
            "p_shuf_perm": float(rp["p_shuf_perm"]),
            "n_shuf_perm": int(rp["n_shuf_perm"]),
            "shuf_perm_mean_cos": float(rp["shuf_perm_mean_cos"]),
            "shuf_perm_max_cos": float(rp["shuf_perm_max_cos"]),
            "cos_held": float(rp["cos_held"]),
            "cos_shuf": float(rp["cos_shuf"]),
            "top1_held": float(rp["top1_held"]),
        }

    # ==================== GATE 3: WAVE-SIEVE & COPRIME-30 ARCHITECTURE ====================
    subharmonic_dec_d50: Dict[str, object] = {}
    cop30_dec_d50: Dict[str, object] = {}
    cop30_ext_d50: Dict[str, object] = {}
    cop30_dec_d00: Dict[str, object] = {}
    cop30_ext_p_number_d50: Dict[str, object] = {}
    depth_curve_cop30: Dict[str, Dict[str, Dict[str, float]]] = {}
    post_unit_confound_proj: Dict[str, float] = {}

    for m_idx, m in enumerate(model_tags):
        X50 = data[m]["H_p_integer"][d50_slot].astype(np.float64)
        X00 = data[m]["H_p_integer"][d00_slot].astype(np.float64)
        X50_num = data[m]["H_p_number"][d50_slot].astype(np.float64)

        X50_dec_u, _, ann50_dec = residualize_and_unit(X50, Q_dec_int[m])
        X50_ext_u, _, ann50_ext = residualize_and_unit(X50, Q_ext_int[m])
        X00_dec_u, _, ann00_dec = residualize_and_unit(X00, Q_dec_int[m])
        X50_num_ext_u, _, ann50_num = residualize_and_unit(X50_num, Q_ext_num[m])

        post_unit_confound_proj[m] = max_abs_confound_proj(X50_dec_u, Q_dec_int[m])

        subharmonic_dec_d50[m] = subharmonic_mult_clustering(
            X50_dec_u, ns, moduli=(4, 7, 8, 11, 12, 13), n_perm=GATE3_MULT_N_PERM, seed=9000 + m_idx
        )
        cop30_dec_d50[m] = coprime30_wave_sieve_eval(
            X50_dec_u, ns, n_perm=GATE3_COP30_N_PERM, seed=9100 + m_idx, zero_signal_annihilated=ann50_dec
        )
        cop30_ext_d50[m] = coprime30_wave_sieve_eval(
            X50_ext_u, ns, n_perm=GATE3_COP30_N_PERM, seed=9200 + m_idx, zero_signal_annihilated=ann50_ext
        )
        cop30_dec_d00[m] = coprime30_wave_sieve_eval(
            X00_dec_u, ns, n_perm=GATE3_COP30_N_PERM, seed=9300 + m_idx, zero_signal_annihilated=ann00_dec
        )
        cop30_ext_p_number_d50[m] = coprime30_wave_sieve_eval(
            X50_num_ext_u, ns, n_perm=GATE3_COP30_N_PERM, seed=9400 + m_idx, zero_signal_annihilated=ann50_num
        )

        depth_curve_cop30[m] = {}
        for d_slot, d_frac in enumerate(DEPTH_FRACTIONS):
            Xd_ext_u, _, ann_d = residualize_and_unit(
                data[m]["H_p_integer"][d_slot].astype(np.float64), Q_ext_int[m]
            )
            res_d = coprime30_wave_sieve_eval(Xd_ext_u, ns, n_perm=0, zero_signal_annihilated=ann_d)
            depth_curve_cop30[m][f"{d_frac:.2f}"] = {
                "auroc_all": float(res_d["auroc_all"]),
                "auroc_nonsq": float(res_d["auroc_nonsq"]),
                "loo_acc": float(res_d["loo_acc"]),
                "iso_c_minus_p": float(res_d["infonce_dens_diff_c_minus_p"]),
                "zero_signal_annihilated": bool(res_d["zero_signal_annihilated"]),
            }

    # ==================== GATE 4: ZERO-CLAMP LIVING CLIFFORD-CLR ALIGNMENT ====================
    primary_specs = [
        ("olmo_qwen_raw", "olmo2_7b_base", "qwen25_7b_base", "raw", GATE4_R_RAW),
        ("olmo_qwen_dec", "olmo2_7b_base", "qwen25_7b_base", "dec", GATE4_R_DEC),
        ("llama_mistral_raw", "llama31_8b_base", "mistral_7b_v03", "raw", GATE4_R_RAW),
        ("llama_mistral_dec", "llama31_8b_base", "mistral_7b_v03", "dec", GATE4_R_DEC),
    ]
    primary_conditions: Dict[str, object] = {}
    ode_audits: Dict[str, Dict[str, float]] = {}
    mirror_clusters = make_mirror_pair_clusters(len(tr_idx))

    for c_idx, (ckey, mA, mB, space, r_clr) in enumerate(primary_specs):
        XA = data[mA]["H_p_integer"][d50_slot].astype(np.float64)
        XB = data[mB]["H_p_integer"][d50_slot].astype(np.float64)
        QA = Q_dec_int[mA] if space == "dec" else None
        QB = Q_dec_int[mB] if space == "dec" else None

        ZA_tr, ZA_te, ZB_tr, ZB_te = prepare_train_test_spheres(
            XA, XB, tr_idx, te_idx, k=GATE4_PCA_K, Q_dec_A=QA, Q_dec_B=QB
        )
        ZB_cor, is_true = make_corrupted_target(ZB_tr, GATE4_CORRUPT_FRAC, seed=11000 + c_idx)

        # Gate 1 deterministic first-law & RK2 refinement audit on this exact real-LLM problem
        ode_audits[ckey] = audit_living_ode_first_laws(ZA_tr, ZB_cor, r_clr=r_clr, seed=12000 + c_idx)

        arms_out: Dict[str, Dict[str, float]] = {}
        arms_raw: Dict[str, Dict[str, object]] = {}
        for mode in ("live", "frozen", "discrete", "procrustes_closed"):
            res = run_living_platonic_arm(
                ZA_tr, ZB_cor, ZA_te, ZB_te, is_true,
                mode=mode, r_clr=r_clr, seed=13000 + c_idx,
            )
            arms_raw[mode] = res
            arms_out[mode] = {
                k: float(v) for k, v in res.items() if k not in ("cos_vec", "top1_vec", "score_tr", "c_tr")
            }

        # Clean 0% corruption diagnostic (non-degradation reference)
        clean_live = run_living_platonic_arm(
            ZA_tr, ZB_tr, ZA_te, ZB_te, np.ones(len(tr_idx), dtype=bool),
            mode="live", r_clr=r_clr, seed=14000 + c_idx,
        )
        clean_proc = run_living_platonic_arm(
            ZA_tr, ZB_tr, ZA_te, ZB_te, np.ones(len(tr_idx), dtype=bool),
            mode="procrustes_closed", r_clr=r_clr, seed=14000 + c_idx,
        )

        # Paired conditional item-level inference across the 399 strictly held-out unseen integers
        diff_cos = arms_raw["live"]["cos_vec"] - arms_raw["procrustes_closed"]["cos_vec"]
        st_cos = exact_sign_test_greater(diff_cos)
        ci_cos = bootstrap_ci_mean(diff_cos, seed=15000 + c_idx)
        st_cos["ci95_lo"], st_cos["ci95_hi"] = ci_cos

        diff_top1 = arms_raw["live"]["top1_vec"] - arms_raw["procrustes_closed"]["top1_vec"]
        st_top1 = exact_sign_test_greater(diff_top1)
        ci_top1 = bootstrap_ci_mean(diff_top1, seed=16000 + c_idx)
        st_top1["ci95_lo"], st_top1["ci95_hi"] = ci_top1

        # Mirror-pair-clustered bootstrap preserving mirror-pair dependence
        auc_vs_disc = bootstrap_auc_diff_ci(
            arms_raw["live"]["score_tr"],
            arms_raw["discrete"]["score_tr"],
            is_true,
            seed=17000 + c_idx,
            clusters=mirror_clusters,
        )
        align_auc_vs_disc = bootstrap_auc_diff_ci(
            arms_raw["live"]["c_tr"],
            arms_raw["discrete"]["c_tr"],
            is_true,
            seed=17500 + c_idx,
            clusters=mirror_clusters,
        )
        align_auc_vs_proc = bootstrap_auc_diff_ci(
            arms_raw["live"]["c_tr"],
            arms_raw["procrustes_closed"]["c_tr"],
            is_true,
            seed=17800 + c_idx,
            clusters=mirror_clusters,
        )

        # Independent corruption-draw refitting companion audit (R=5 draws; rep 0 = primary)
        rep_rows: List[Dict[str, float]] = []
        for rep_i in range(GATE4_N_CORRUPT_REPS):
            if rep_i == 0:
                rl, rd, rp = arms_raw["live"], arms_raw["discrete"], arms_raw["procrustes_closed"]
            else:
                ZB_r, it_r = make_corrupted_target(ZB_tr, GATE4_CORRUPT_FRAC, seed=11000 + 100 * rep_i + c_idx)
                rl = run_living_platonic_arm(ZA_tr, ZB_r, ZA_te, ZB_te, it_r, mode="live", r_clr=r_clr, seed=13000 + 100 * rep_i + c_idx)
                rd = run_living_platonic_arm(ZA_tr, ZB_r, ZA_te, ZB_te, it_r, mode="discrete", r_clr=r_clr, seed=13000 + 100 * rep_i + c_idx)
                rp = run_living_platonic_arm(ZA_tr, ZB_r, ZA_te, ZB_te, it_r, mode="procrustes_closed", r_clr=r_clr, seed=13000 + 100 * rep_i + c_idx)
            rep_rows.append({
                "rep": int(rep_i),
                "corrupt_seed": int(11000 + 100 * rep_i + c_idx),
                "live_cos": float(rl["held_cos"]),
                "proc_cos": float(rp["held_cos"]),
                "disc_cos": float(rd["held_cos"]),
                "cos_gain_vs_proc": float(rl["held_cos"] - rp["held_cos"]),
                "live_top1": float(rl["held_top1"]),
                "proc_top1": float(rp["held_top1"]),
                "top1_gain_vs_proc": float(rl["held_top1"] - rp["held_top1"]),
                "live_lie_auc": float(rl["lie_auc"]),
                "disc_lie_auc": float(rd["lie_auc"]),
                "live_align_auc": float(rl["align_lie_auc"]),
                "disc_align_auc": float(rd["align_lie_auc"]),
                "proc_align_auc": float(rp["align_lie_auc"]),
                "live_K_ratio": float(rl["K_ratio"]),
            })

        corruption_replicates = {
            "n_replicates": GATE4_N_CORRUPT_REPS,
            "n_live_gt_proc_cos": int(sum(1 for r in rep_rows if r["cos_gain_vs_proc"] > 0.0)),
            "n_live_gt_proc_top1": int(sum(1 for r in rep_rows if r["top1_gain_vs_proc"] > 0.0)),
            "n_live_gt_disc_auc": int(sum(1 for r in rep_rows if r["live_lie_auc"] > r["disc_lie_auc"])),
            "n_live_gt_disc_align_auc": int(sum(1 for r in rep_rows if r["live_align_auc"] > r["disc_align_auc"])),
            "cos_gain_min": float(min(r["cos_gain_vs_proc"] for r in rep_rows)),
            "cos_gain_mean": float(np.mean([r["cos_gain_vs_proc"] for r in rep_rows])),
            "cos_gain_max": float(max(r["cos_gain_vs_proc"] for r in rep_rows)),
            "live_auc_min": float(min(r["live_lie_auc"] for r in rep_rows)),
            "live_auc_mean": float(np.mean([r["live_lie_auc"] for r in rep_rows])),
            "live_K_ratio_min": float(min(r["live_K_ratio"] for r in rep_rows)),
            "replicates": rep_rows,
        }

        # Complete raw arrays for clean-room summary recomputation across all arms
        saved_arrays[f"g4_{ckey}_live_cos"] = arms_raw["live"]["cos_vec"]
        saved_arrays[f"g4_{ckey}_proc_cos"] = arms_raw["procrustes_closed"]["cos_vec"]
        saved_arrays[f"g4_{ckey}_disc_cos"] = arms_raw["discrete"]["cos_vec"]
        saved_arrays[f"g4_{ckey}_froz_cos"] = arms_raw["frozen"]["cos_vec"]
        saved_arrays[f"g4_{ckey}_live_top1"] = arms_raw["live"]["top1_vec"]
        saved_arrays[f"g4_{ckey}_proc_top1"] = arms_raw["procrustes_closed"]["top1_vec"]
        saved_arrays[f"g4_{ckey}_disc_top1"] = arms_raw["discrete"]["top1_vec"]
        saved_arrays[f"g4_{ckey}_froz_top1"] = arms_raw["frozen"]["top1_vec"]
        saved_arrays[f"g4_{ckey}_live_K"] = arms_raw["live"]["score_tr"]
        saved_arrays[f"g4_{ckey}_disc_K"] = arms_raw["discrete"]["score_tr"]
        saved_arrays[f"g4_{ckey}_live_c_tr"] = arms_raw["live"]["c_tr"]
        saved_arrays[f"g4_{ckey}_disc_c_tr"] = arms_raw["discrete"]["c_tr"]
        saved_arrays[f"g4_{ckey}_froz_c_tr"] = arms_raw["frozen"]["c_tr"]
        saved_arrays[f"g4_{ckey}_proc_c_tr"] = arms_raw["procrustes_closed"]["c_tr"]
        saved_arrays[f"g4_{ckey}_is_true"] = is_true.astype(np.int8)

        primary_conditions[ckey] = {
            "pair": f"{mA}__vs__{mB}",
            "space": space,
            "r_clr": r_clr,
            "corrupt_frac": GATE4_CORRUPT_FRAC,
            "n_train": int(len(tr_idx)),
            "n_corrupt": int(np.sum(~is_true)),
            "n_held": int(len(te_idx)),
            "arms": arms_out,
            "clean_diag": {
                "live_cos": float(clean_live["held_cos"]),
                "live_top1": float(clean_live["held_top1"]),
                "proc_cos": float(clean_proc["held_cos"]),
                "proc_top1": float(clean_proc["held_top1"]),
            },
            "cos_vs_procrustes": st_cos,
            "top1_vs_procrustes": st_top1,
            "auc_vs_discrete": auc_vs_disc,
            "align_auc_vs_discrete": align_auc_vs_disc,
            "align_auc_vs_procrustes": align_auc_vs_proc,
            "corruption_replicates": corruption_replicates,
        }

    # ==================== GATE 1: NUMERICAL & ISOLATION AUDITS ====================
    max_proj_err = 0.0
    max_idemp_err = 0.0
    for m in model_tags:
        Qm = Q_dec_int[m]
        Pperp = np.eye(N, dtype=np.float64) - Qm @ Qm.T
        max_idemp_err = max(max_idemp_err, float(np.max(np.abs(Pperp @ Pperp - Pperp))))
        X50 = data[m]["H_p_integer"][d50_slot].astype(np.float64)
        Xp = residualize(X50, Qm)
        max_proj_err = max(max_proj_err, float(np.max(np.abs(Qm.T @ Xp))))

    # Layer-0 digit-by-digit zero leakage check
    rel_l0 = {}
    for m in ("qwen25_7b_base", "mistral_7b_v03"):
        X0 = data[m]["H_p_integer"][d00_slot].astype(np.float64)
        X0_res = residualize(X0, Q_dec_int[m])
        rel_l0[m] = float(np.linalg.norm(X0_res) / max(np.linalg.norm(X0), 1e-12))

    # Bit-exact held-out isolation check: wildly perturb all 399 te_idx rows -> 0.0 diff on ZA_tr, ZB_tr
    XA_test = data["olmo2_7b_base"]["H_p_integer"][d50_slot].astype(np.float64)
    XB_test = data["qwen25_7b_base"]["H_p_integer"][d50_slot].astype(np.float64)
    ZA_tr_1, _, ZB_tr_1, _ = prepare_train_test_spheres(
        XA_test, XB_test, tr_idx, te_idx, k=GATE2_PCA_K,
        Q_dec_A=Q_dec_int["olmo2_7b_base"], Q_dec_B=Q_dec_int["qwen25_7b_base"],
    )
    rng_iso = np.random.default_rng(99999)
    XA_pert = XA_test.copy()
    XB_pert = XB_test.copy()
    XA_pert[te_idx] += rng_iso.normal(0.0, 50.0, size=XA_pert[te_idx].shape)
    XB_pert[te_idx] += rng_iso.normal(0.0, 50.0, size=XB_pert[te_idx].shape)
    ZA_tr_2, _, ZB_tr_2, _ = prepare_train_test_spheres(
        XA_pert, XB_pert, tr_idx, te_idx, k=GATE2_PCA_K,
        Q_dec_A=Q_dec_int["olmo2_7b_base"], Q_dec_B=Q_dec_int["qwen25_7b_base"],
    )
    perturb_max_diff = float(max(np.max(np.abs(ZA_tr_1 - ZA_tr_2)), np.max(np.abs(ZB_tr_1 - ZB_tr_2))))

    gate1_out = {
        "n_integers": int(N),
        "min_integer": int(ns.min()),
        "max_integer": int(ns.max()),
        "dev_overlap_count": int(np.sum(ns <= DEV_MAX_INTEGER)),
        "all_models_finite": True,
        "basis_ranks": basis_ranks,
        "max_confound_proj_err": max_proj_err,
        "max_projector_idemp_err": max_idemp_err,
        "post_unit_max_confound_proj": post_unit_confound_proj,
        "qwen25_L0_dec_rel_norm": rel_l0["qwen25_7b_base"],
        "mistral_L0_dec_rel_norm": rel_l0["mistral_7b_v03"],
        "train_only_perturb_max_diff": perturb_max_diff,
        "max_procrustes_ortho_err": max_ortho_err,
        "max_procrustes_gram_inv_err": max_gram_err,
        "ode_audits": ode_audits,
    }

    raw = {
        "experiment": "R-J2",
        "split": "CONFIRMATORY_201_TO_999",
        "primary_split_seed": PRIMARY_SPLIT_SEED,
        "models": CONFIRMATORY_MODELS,
        "depth_fractions": list(DEPTH_FRACTIONS),
        "gate1": gate1_out,
        "gate2": {
            "pairs_raw_d50": pairs_raw_d50,
            "pairs_dec_d50": pairs_dec_d50,
            "cross_tok_d50_vs_d00": cross_tok_d50_vs_d00,
            "prompt_invariance_dec_d50": prompt_inv_dec,
            "depth_curve_pairs": depth_curve_pairs,
        },
        "gate3": {
            "subharmonic_dec_d50": subharmonic_dec_d50,
            "cop30_dec_d50": cop30_dec_d50,
            "cop30_ext_d50": cop30_ext_d50,
            "cop30_dec_d00": cop30_dec_d00,
            "cop30_ext_p_number_d50": cop30_ext_p_number_d50,
            "depth_curve_cop30": depth_curve_cop30,
        },
        "gate4": {
            "primary_conditions": primary_conditions,
        },
    }
    return raw, saved_arrays


def write_deterministic_bundle(
    out_dir: Path,
    raw: Dict[str, object],
    verdict: Dict[str, object],
    summary: Dict[str, object],
    saved_arrays: Dict[str, np.ndarray],
    pin_commit: str,
    bundle_per_file: Dict[str, str],
    bundle_sha: str,
    act_meta: Dict[str, object],
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_results.json"
    verdict_path = out_dir / "verdict.json"
    summary_path = out_dir / "summary.json"
    npz_path = out_dir / "raw_arrays.npz"
    manifest_path = out_dir / "manifest.json"
    receipts_path = out_dir / "receipts.sha256"

    raw_path.write_text(canonical_json(raw))
    verdict_path.write_text(canonical_json(verdict))
    summary_path.write_text(canonical_json(summary))

    with zipfile.ZipFile(npz_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for k in sorted(saved_arrays.keys()):
            buf = io.BytesIO()
            np.save(buf, saved_arrays[k], allow_pickle=False)
            zi = zipfile.ZipInfo(f"{k}.npy", date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            zf.writestr(zi, buf.getvalue())

    det_shas = {
        "raw_results.json": sha256_file(raw_path),
        "verdict.json": sha256_file(verdict_path),
        "summary.json": sha256_file(summary_path),
        "raw_arrays.npz": sha256_file(npz_path),
    }

    manifest = {
        "experiment": "R-J2",
        "mode": "production",
        "execution_pin_commit": pin_commit,
        "pre_run_bundle_sha256": bundle_sha,
        "bundle_files_sha256": bundle_per_file,
        "activation_inputs": act_meta,
        "deterministic_artifacts_sha256": det_shas,
    }
    manifest_path.write_text(canonical_json(manifest))

    receipt_lines = [
        f"{sha256_file(out_dir / fname)}  {fname}"
        for fname in ("raw_results.json", "verdict.json", "summary.json", "raw_arrays.npz", "manifest.json")
    ]
    receipts_path.write_text("\n".join(receipt_lines) + "\n")
    return {
        fname: sha256_file(out_dir / fname)
        for fname in ("raw_results.json", "verdict.json", "summary.json", "raw_arrays.npz", "manifest.json", "receipts.sha256")
    }


def main():
    ap = argparse.ArgumentParser(description="R-J2 Platonic Prime Microscope production driver & bit-exact replay.")
    ap.add_argument("--mode", choices=["production", "replay"], required=True)
    ap.add_argument(
        "--act-cache",
        type=Path,
        default=Path(os.environ.get("RJ2_ACT_CACHE", "")),
        help="Directory holding SHA-256 verified confirmatory 201..999 .npz files + extraction_manifest.json.",
    )
    ap.add_argument("--allow-dirty", action="store_true", help="Forbidden in confirmatory production/replay unless explicitly debugging.")
    args = ap.parse_args()

    if not str(args.act_cache) or not args.act_cache.exists():
        raise FileNotFoundError(f"Valid --act-cache directory is required (got: {args.act_cache})")

    head, is_clean = git_head_and_clean(REPO_ROOT)
    bundle_per_file, bundle_sha = compute_bundle_digests(REPO_ROOT)

    if args.mode == "production":
        if not is_clean and not args.allow_dirty:
            raise RuntimeError("Dirty Git working tree! Commit clean PIN before running confirmatory production.")
        pin_commit = head
        t0 = time.time()
        data, act_meta = load_and_verify_activations(args.act_cache.resolve())
        raw, saved_arrays = execute_experiment(data)
        verdict, summary = evaluate_all_gates(raw)
        write_deterministic_bundle(
            RESULTS_DIR, raw, verdict, summary, saved_arrays,
            pin_commit=pin_commit,
            bundle_per_file=bundle_per_file,
            bundle_sha=bundle_sha,
            act_meta=act_meta,
        )
        wall = round(time.time() - t0, 3)
        telemetry = {
            "platform": sys.platform,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "wall_seconds": wall,
        }
        (RESULTS_DIR / "runtime_telemetry.json").write_text(canonical_json(telemetry))
        print(
            f"PRODUCTION COMPLETE in {wall:.2f}s | overall_pass={verdict['overall_pass']} | "
            f"gates={verdict['n_gates_passed']}/{verdict['n_gates_total']} | "
            f"checks={verdict['n_checks_passed']}/{verdict['n_checks_total']} | "
            f"pin={pin_commit[:12]} | bundle={bundle_sha[:12]}",
            flush=True,
        )
    else:
        if not is_clean and not args.allow_dirty:
            raise RuntimeError("Dirty Git working tree during replay!")
        archived_manifest = json.loads((RESULTS_DIR / "manifest.json").read_text())
        if archived_manifest["pre_run_bundle_sha256"] != bundle_sha:
            raise RuntimeError(
                f"Bundle SHA mismatch during replay: current={bundle_sha} != archived={archived_manifest['pre_run_bundle_sha256']}"
            )
        pin_commit = archived_manifest["execution_pin_commit"]
        rc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "merge-base", "--is-ancestor", pin_commit, head]
        ).returncode
        if rc != 0:
            raise RuntimeError(f"Current HEAD {head} is not a descendant of execution_pin_commit {pin_commit}")

        t0 = time.time()
        data, act_meta = load_and_verify_activations(args.act_cache.resolve())
        if act_meta["model_npz_sha256"] != archived_manifest["activation_inputs"]["model_npz_sha256"]:
            raise RuntimeError("Activation archive SHA-256 mismatch vs archived manifest!")
        raw, saved_arrays = execute_experiment(data)
        verdict, summary = evaluate_all_gates(raw)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            replayed_shas = write_deterministic_bundle(
                tmp_dir, raw, verdict, summary, saved_arrays,
                pin_commit=pin_commit,
                bundle_per_file=bundle_per_file,
                bundle_sha=bundle_sha,
                act_meta=act_meta,
            )
            mismatches = []
            for fname, rsha in replayed_shas.items():
                asha = sha256_file(RESULTS_DIR / fname)
                if rsha != asha:
                    mismatches.append((fname, rsha, asha))
            if mismatches:
                raise RuntimeError(f"BIT-EXACT REPLAY MISMATCH: {mismatches}")

        wall = round(time.time() - t0, 3)
        print(
            f"REPLAY 100% BIT-EXACT in {wall:.2f}s | pin={pin_commit[:12]} | "
            f"bundle={bundle_sha[:12]} | 6/6 artifacts verified",
            flush=True,
        )


if __name__ == "__main__":
    main()
