#!/usr/bin/env python3
"""
EXP-NEXT-18 (CONV-024, v1.1.0):
Reflexive SO(12) Self-Monitoring (`C5` Closure & Live Out-of-Fold Closed-Loop
`C5(b)` Causal Behavioral Steering), 100%-Live Pure-Physics `O(256)`
Autoregressive Multi-Token `50,257`-Word Speech, and Intrinsic Homothety `C3'`
Calibration Inside Read-Only `Foundation` `LivingMindS2Body`.

Pure NumPy + SciPy + `tokenizers` (ZERO neural networks, ZERO PyTorch/MLX/sklearn,
ZERO writes to `../foundation/`, ZERO `argmax` inside `d433_body.py`,
`physical_c0_internal_cleanup`, `polar_hemisphere_lift`,
`intrinsic_boltzmann_coherence`, `step_so_self_gauge`, `build_so_self_rotation`,
`read_so_metacognitive_angle`, or `read_so_confidence_signal`).

Usage:
  PYTHONPATH=. .venv/bin/python experiments/exp_next_18_reflexive_c5_and_multitoken_mouth/bench_exp_next_18_reflexive_c5_and_mouth.py --dry-run
  PYTHONPATH=. .venv/bin/python experiments/exp_next_18_reflexive_c5_and_multitoken_mouth/bench_exp_next_18_reflexive_c5_and_mouth.py --confirmatory
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.util
import inspect
import json
import multiprocessing
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
from tokenizers import Tokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zero_nn import (
    __version__ as ZERO_NN_VERSION,
    apply_angular_cue_noise,
    build_so_self_basis,
    build_so_self_rotation,
    calibrate_c1_ruler,
    calibrate_c3_prime_intrinsic_ruler,
    canonical_gibbs_50k_surprisal_batch,
    center_group_orbit_fiber,
    center_renorm,
    compute_auroc_exact,
    discover_prose_gauge_operators,
    embed_o_to_so_ambient,
    embed_vec_to_ambient_sphere,
    fit_abelian_torus_u1,
    fit_affine_organ4_mouth,
    fit_autoregressive_abelian_mouth,
    fit_autoregressive_o256_mouth,
    init_so_self_state,
    intrinsic_boltzmann_coherence,
    loop_fisher_holonomy_angle,
    pas_sphere_prefix,
    physical_c0_internal_cleanup,
    polar_hemisphere_lift,
    read_so_confidence_signal,
    read_so_metacognitive_angle,
    run_c1_shape_battery,
    run_c2_looping_battery,
    run_c3_prime_intrinsic_curvature,
    run_c3a_fisher_holonomy_battery,
    run_c3b_gauge_holonomy_and_closure,
    run_c4_poise_battery,
    run_c5_self_access_battery,
    speak_autoregressive_o256_mouth,
    step_so_self_gauge,
    svd_ridge_gcv_fit_predict,
)
from zero_nn.procrustes_gauge import real_schur_torus_basis

EXP15_DIR = REPO_ROOT / "experiments" / "exp_next_15_multimodel_harvesting"
EXP17_DIR = REPO_ROOT / "experiments" / "exp_next_17_stage_s3_living_mind_mouth_and_goc"
FOUNDATION_ROOT = REPO_ROOT.parent / "foundation"
D433_DIR = (
    FOUNDATION_ROOT
    / "experiments"
    / "lm_core"
    / "organism"
    / "studies"
    / "d433_stage_s1b_s2_metriplectic_dual_task_nonabelian"
)
PREREG_PATH = SCRIPT_DIR / "PREREGISTRATION_EXP_NEXT_18_EXEC.md"
RECEIPTS_DIR = SCRIPT_DIR / "receipts"
RESULTS_JSON = REPO_ROOT / "results" / "exp_next_18_reflexive_c5_and_mouth_results.json"

DRY_RUN_MODE_TAG = "dry_run_v18"
CONFIRMATORY_MODE_TAG = "confirmatory_20fold_v18"

# Pinned 16-hex SHA-256 prefixes for immutable upstream files
PINNED_SHA256_PREFIXES = {
    "d433_body_py": "56193cd21d89214a",
    "d433_data_py": "3bf648353c5540cc",
    "cc_atlas_npz": "6af4d4fe8284c5ab",
    "gpt2_tokenizer_json": "8414cab924d8b9b3",
    "living_mind_organ_transplant_py": "3e9e51c30c1211a3",
    "goc_battery_and_mouth_py": "079f75fb80e838dd",
}

# Fixed pre-registered physical hyperparameters (`SO(32)_world (+) SO(12)_self (+) I_20 subset SO(64)`)
WORLD_DIM = 32
SELF_DIM = 12  # Exact SO(12) SELF sector (1 coherence plane + 5 autonomous SO(2) clock planes), dims 32..43
AMBIENT_DIM = 64
PROSE_ACTION_NOISE_ETA = 0.25
MOUTH_BETA = 12.0
MOUTH_RIDGE_LAMBDA = 1e-2
COH_BETA = 12.0
COH_HIGH = 0.99
COH_SPAN = 0.50
SELF_ALPHA_EMA = 0.75
SELF_W_COH = 0.62
SELF_CONF_TRIGGER_THRESH = 0.0  # Exact parameter-free symmetric boundary: <e_clear, z_self> < <e_strain, z_self>
BODY_N_STEPS = 90
BODY_GAP_STEPS = 24
BURNIN_REGS = 2
STEPS_PER_EP = 60
FAM1_EPS_PER_FOLD = 4
FAM2_EPS_PER_FOLD = 6
TRAIN_MOUTH_EPS = 12
TRAIN_MOUTH_STEPS = 6
GOC_FILLER_FRAC = 0.75

# Exact EXP-NEXT-17 physical C0 internal cleanup parameters (unchanged)
CLEANUP_WIN_THRESH = 0.80
CLEANUP_N_STEPS = 160
CLEANUP_G_RECALL = 20.0
CLEANUP_MU_RECALL = 0.60
CLEANUP_DRIVE_POWER = 4.0

# GoC probe settings (100% matched to pre-flight calibration rulers)
C1_N_SUB = 52
C1_N_REP = 5
C1_N_NULL = 15
C1_MIN_PASS = 3
C2_MIN_LAG = 5
C2_Q = 90.0
C3P_K_NN = 18
C3P_MAX_TRI = 1500
C4_SIGMA = 0.05
C4_N_SHUFFLE = 20
C5_LAGS = 6
C5_N_FOLDS = 3
C5_N_PERM = 25
C5_MIN_SHIFT = 12
C5_MIN_DR2 = 0.01
C5_STEER_SD = 1.5
C5B_STEP_STRIDE = 2  # 30 strided steps/ep x 6 eps = 180 live held-out steps/arm
C5B_N_NULL = 16  # Episode-circular-shifted Y_perm null Ridge directions
C5B_N_CV_FOLDS = 3

# 100%-Live Pure O(256) multi-token Mouth settings (matched shrink_lambda on O(256) and Abelian!)
O256_TRAIN_EPS = 6
O256_ALPHA_ISO = 0.55
O256_SHRINK_LAMBDA = 0.15
O256_RIDGE_LAMBDA = 0.1
O256_MAX_LEN = 7
COMP_HELDOUT_TUPLES = {(0, 0, 1), (0, 2, 0), (1, 1, 0), (1, 3, 1)}

ARMS_5 = ("reflexive_closed", "passive_open", "sham_feedback", "abelian_reflexive", "random_haar_reflexive")
ARMS_6 = ARMS_5 + ("before_empty",)
OPS_KEYS_4 = ("na", "ab", "rand", "empty")
WILCOXON_KEYS = (
    "h1a_acc_p", "h1a_acc_s", "h1a_acc_a", "h1a_acc_r",
    "h1a_surp_p", "h1a_surp_s", "h1a_surp_a", "h1a_surp_r",
    "h1b_05", "h1b_s", "h1b_a", "h1b_r",
    "h1c_live_ab", "h1c_comp_ab",
    "h2a_0", "h2a_p", "h2a_s", "h2a_a", "h2a_r",
    "h2b_0", "h2b_p", "h2b_s", "h2b_a", "h2b_r",
    "h2c_0", "h2c_s", "h2c_a", "h2c_r",
    "h3a_g", "h3a_c",
    "h3b_a", "h3b_r", "h3b_e",
    "h3c_0", "h3c_p", "h3c_s", "h3c_r",
)

# Load exp15 & exp17 helpers strictly read-only
_spec15 = importlib.util.spec_from_file_location("exp15_mod", EXP15_DIR / "bench_exp_next_15_multimodel_harvesting.py")
assert _spec15 is not None and _spec15.loader is not None
exp15 = importlib.util.module_from_spec(_spec15)
_spec15.loader.exec_module(exp15)

_spec17 = importlib.util.spec_from_file_location("exp17_mod", EXP17_DIR / "bench_exp_next_17_mouth_and_goc.py")
assert _spec17 is not None and _spec17.loader is not None
exp17 = importlib.util.module_from_spec(_spec17)
_spec17.loader.exec_module(exp17)

# Load read-only Foundation d433 LivingMindS2Body (ZERO writes to ../foundation/)
if str(D433_DIR) not in sys.path:
    sys.path.insert(0, str(D433_DIR))
from d433_body import LivingMindS2Body, MetriplecticGaugeWire, S2BodyConfig  # type: ignore  # noqa: E402


# ---------------------------------------------------------------------------
# Cryptographic Keyed Seed Discipline & Hygiene Helpers
# ---------------------------------------------------------------------------
def derive_seed(mode_tag: str, *parts: Any) -> int:
    """Collision-resistant SHA-256 keyed seed in `[100_000, 2^31 - 1]` (zero additive offsets)."""
    key = "|".join([str(mode_tag)] + [str(p) for p in parts]).encode("utf-8")
    digest = hashlib.sha256(key).digest()
    raw = int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
    return 100_000 + (raw % (0x7FFFFFFF - 100_000))


class SeedLedger:
    """Runtime collision guard tracking every unique keyed seed drawn during a run."""

    def __init__(self, mode_tag: str) -> None:
        self.mode_tag = str(mode_tag)
        self.used: Dict[int, str] = {}
        self.n_draws = 0

    def get(self, *parts: Any) -> int:
        label = "|".join([self.mode_tag] + [str(p) for p in parts])
        sd = derive_seed(self.mode_tag, *parts)
        if sd in self.used and self.used[sd] != label:
            raise RuntimeError(f"Seed collision between {self.used[sd]} and {label}: {sd}")
        self.used[sd] = label
        self.n_draws += 1
        return sd


def enumerate_mode_seeds(mode_tag: str, n_folds: int) -> set[int]:
    """Enumerate 100% of exact runtime seed keys for machine-checked disjointness & coverage."""
    out: set[int] = set()

    def _add(*parts: Any) -> None:
        out.add(derive_seed(mode_tag, *parts))

    # Pre-flight rulers + shared step keys
    for tag in (
        "ruler_c1", "ruler_c2",
        "ruler_c3a_pos", "ruler_c3a_neg", "ruler_c3a_pos_50k", "ruler_c3a_neg_50k",
        "ruler_c3p", "ruler_c5", "ruler_c5_pos", "ruler_c5_neg",
        "step_keys",
    ):
        _add(tag)

    # Per-fold seeds across all 3 families & auxiliary episodes
    for fid in range(int(n_folds)):
        for k in ("prose_stream", "prose_disc", "haar_rand", "self_basis", "o256_fit"):
            _add("fold", fid, k)

        # Train-only affine 50K Mouth living episodes
        for tr_i in range(TRAIN_MOUTH_EPS):
            _add("train_ep_script", fid, tr_i)
            for ko in OPS_KEYS_4:
                _add("train_mouth_body", fid, ko, tr_i)
                _add("train_mouth_noise", fid, ko, tr_i)
                _add("train_mouth_self", fid, ko, tr_i)

        # Family 1 living episodes + per-step C0 cleanup seeds
        for ep_i in range(FAM1_EPS_PER_FOLD):
            _add("fam1_ep", fid, ep_i)
            _add("fam1_noise", fid, ep_i)
            for an in ARMS_5:
                _add("fam1_body", fid, an, ep_i)
                _add("fam1_self_init", fid, an, ep_i)
                if an != "passive_open":
                    for t in range(STEPS_PER_EP):
                        _add("fam1_cu", fid, an, ep_i, t)

        # Family 1B: 100%-live O(256) training episodes + per-step C0 cleanup seeds
        for ep_i in range(O256_TRAIN_EPS):
            _add("o256_tr_ep", fid, ep_i)
            _add("o256_tr_body", fid, ep_i)
            _add("o256_tr_noise", fid, ep_i)
            _add("o256_tr_self", fid, ep_i)
            for t in range(STEPS_PER_EP):
                _add("o256_tr_cu", fid, ep_i, t)

        # Family 2 & 3 living episodes, GoC probes, and live C5(b) cleanups
        for ep_i in range(FAM2_EPS_PER_FOLD):
            _add("fam2_ep", fid, ep_i)
            _add("fam2_noise", fid, ep_i)
        for an in ARMS_6:
            for ep_i in range(FAM2_EPS_PER_FOLD):
                _add("fam2_body", fid, an, ep_i)
                _add("fam2_self_init", fid, an, ep_i)
                _add("fam3_c4", fid, an, ep_i)
                if ep_i < 2:
                    _add("fam3_c3a", fid, an, ep_i)
            for p_sd in range(3):
                _add("fam3_c4_pv", fid, an, p_sd)
                _add("fam3_c4_pb", fid, an, p_sd)
            _add("fam3_c4_chi", fid, an)
            _add("fam3_c1", fid, an)
            _add("fam3_c3p", fid, an)
            if an in ARMS_5:
                _add("fam2_c5_active44", fid, an)
                _add("fam2_c5_cond", fid, an)
                _add("fam2_c5_fut", fid, an)
                _add("fam2_c5b_null", fid, an)
                if an != "passive_open":
                    for ep_i in range(FAM2_EPS_PER_FOLD):
                        for t in range(0, STEPS_PER_EP, C5B_STEP_STRIDE):
                            _add("fam2_c5b_cu", fid, an, ep_i, t)

    # Exact paired Wilcoxon test seeds
    for wk in WILCOXON_KEYS:
        _add("w", wk)

    return out


def verify_seed_disjointness() -> Dict[str, Any]:
    """Verify 0 overlap across EXP-NEXT-18 dry-run vs confirmatory AND actual EXP-NEXT-17 seed sets."""
    s_conf = enumerate_mode_seeds(CONFIRMATORY_MODE_TAG, 20)
    s_dry = enumerate_mode_seeds(DRY_RUN_MODE_TAG, 2)
    e17_conf = {sd for _, sd in exp17.enumerate_all_mode_seeds(exp17.MODE_TAG_CONFIRMATORY, 20)}
    e17_dry = {sd for _, sd in exp17.enumerate_all_mode_seeds(exp17.MODE_TAG_DRY_RUN, 4)}
    s_e17_all = e17_conf | e17_dry

    ov_dry = len(s_conf & s_dry)
    ov_e17_conf = len(s_conf & s_e17_all)
    ov_e17_dry = len(s_dry & s_e17_all)
    ov_e17 = ov_e17_conf + ov_e17_dry
    ok = ov_dry == 0 and ov_e17 == 0
    if not ok:
        raise RuntimeError(f"Seed overlap detected: dry={ov_dry}, exp17_conf={ov_e17_conf}, exp17_dry={ov_e17_dry}")
    return {
        "n_conf_enumerated": len(s_conf),
        "n_dry_enumerated": len(s_dry),
        "n_exp17_checked": len(s_e17_all),
        "overlap_dry_vs_conf": ov_dry,
        "overlap_vs_exp17": ov_e17,
        "all_disjoint": ok,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info(repo: Path) -> Dict[str, Any]:
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    st = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
    return {"head": head, "dirty": bool(st)}


def audit_zero_argmax_ast() -> Dict[str, Any]:
    """
    Full-file AST zero-argmax audit of `d433_body.py` PLUS every physical coherence,
    polar-hemisphere cleanup, and SO(12) self-gauge helper callee.
    """
    forbidden = {"argmax", "argmin", "argsort", "argpartition", "partition", "sorted"}
    violations: List[str] = []

    def _scan_source(src: str, label: str) -> None:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden:
                violations.append(f"{label}:.{node.attr}")
            elif isinstance(node, ast.Name) and node.id in forbidden:
                violations.append(f"{label}:{node.id}")
            elif isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name) and fn.id in {"max", "min"}:
                    if any(kw.arg == "key" for kw in node.keywords):
                        violations.append(f"{label}:{fn.id}(key=)")

    d433_src = (D433_DIR / "d433_body.py").read_text(encoding="utf-8")
    _scan_source(d433_src, "d433_body.py")
    audited_fns = (
        physical_c0_internal_cleanup,
        polar_hemisphere_lift,
        intrinsic_boltzmann_coherence,
        step_so_self_gauge,
        build_so_self_rotation,
        read_so_metacognitive_angle,
        read_so_confidence_signal,
    )
    for fn in audited_fns:
        _scan_source(inspect.getsource(fn), fn.__name__)
    return {
        "d433_lines_audited": len(d433_src.splitlines()),
        "functions_audited": [fn.__name__ for fn in audited_fns],
        "violations": violations,
        "pass": len(violations) == 0,
    }


def _unit_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-12 else arr.copy()


def _row_normalize(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)


def _build_orthogonal_step_keys(n_keys: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    Q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    if n_keys <= dim:
        return Q[:, :n_keys].T.copy()
    extra = _row_normalize(rng.standard_normal((n_keys - dim, dim)))
    return np.concatenate([Q.T, extra], axis=0)


def load_50k_atlas_and_tokenizer() -> Tuple[np.ndarray, Tokenizer, Dict[str, str]]:
    atlas_path = EXP15_DIR / "cache" / "cc_dirjw_p05_80st_s911.npz"
    tok_path = EXP15_DIR / "cache" / "gpt2_tokenizer.json"
    Z_raw = np.asarray(np.load(atlas_path)["Z_concat"], dtype=np.float64)
    Z_cc = Z_raw - np.mean(Z_raw, axis=0, keepdims=True)
    Z_cc = _row_normalize(Z_cc)
    tok = Tokenizer.from_file(str(tok_path))
    if Z_cc.shape != (50257, 256):
        raise RuntimeError(f"Expected Z_cc (50257, 256), got {Z_cc.shape}")
    locks = {
        "cc_atlas_npz": sha256_file(atlas_path),
        "gpt2_tokenizer_json": sha256_file(tok_path),
    }
    return Z_cc, tok, locks


def build_token_lut(tok: Tokenizer) -> Dict[str, Any]:
    def _single_id(word: str) -> int:
        ids = tok.encode(" " + word).ids
        if len(ids) != 1:
            raise RuntimeError(f"Expected single GPT-2 token for ' {word}', got {ids}")
        return int(ids[0])

    return {
        "dirs": {d: _single_id(d.lower()) for d in exp15.D3_DIRS},
        "sides": {s: _single_id(s) for s in ("up", "down")},
        "confs": {c: _single_id(c) for c in ("clear", "unsure")},
        "side_word": _single_id("side"),
        "eos": _single_id("."),
    }


def make_cc_embedder(Z_cc: np.ndarray, tok: Tokenizer) -> Callable[[str], np.ndarray]:
    def _emb(text: str) -> np.ndarray:
        ids = tok.encode(" " + text).ids
        if not ids:
            return np.zeros(Z_cc.shape[1], dtype=np.float64)
        return _unit_vec(np.mean(Z_cc[ids], axis=0))
    return _emb


# ---------------------------------------------------------------------------
# Pre-Flight Calibration Rulers (ALL 5 GoC Rulers Matched to Experimental Dims)
# ---------------------------------------------------------------------------
def run_all_5_preflight_rulers(ledger: SeedLedger) -> Dict[str, Any]:
    t0 = time.perf_counter()

    # 1. C1' matched (dim=64, n_pool=360, n_sub=52, n_rep=5, n_null=15, min_pass=3)
    r_c1 = calibrate_c1_ruler(
        dim=AMBIENT_DIM,
        n_pool=FAM2_EPS_PER_FOLD * STEPS_PER_EP,
        n_sub=C1_N_SUB,
        n_rep=C1_N_REP,
        n_null=C1_N_NULL,
        min_pass=C1_MIN_PASS,
        seed=ledger.get("ruler_c1"),
    )

    # 2. C2 cycle vs frozen + 1e-15 roundoff
    rng2 = np.random.default_rng(ledger.get("ruler_c2"))
    Q2, _ = np.linalg.qr(rng2.standard_normal((AMBIENT_DIM, 4)))
    ts = np.linspace(0.0, 6.0 * np.pi, 180)
    cyc = np.c_[np.cos(ts), np.sin(ts), 0.25 * np.cos(2.0 * ts), 0.25 * np.sin(2.0 * ts)] @ Q2.T
    c2_pos = run_c2_looping_battery(center_renorm(cyc), min_lag=C2_MIN_LAG, q=C2_Q)
    frozen = np.repeat(Q2[:, 0:1].T, 180, axis=0) + 1e-15 * rng2.standard_normal((180, AMBIENT_DIM))
    c2_neg = run_c2_looping_battery(center_renorm(frozen), min_lag=C2_MIN_LAG, q=C2_Q)
    r_c2 = {
        "pos_pass": bool(c2_pos["pass"]),
        "pos_winding": int(c2_pos["n_nonzero_winding"]),
        "neg_pass": bool(c2_neg["pass"]),
        "neg_segments": int(c2_neg["n_returning_segments"]),
        "ruler_passed": bool(c2_pos["pass"] and not c2_neg["pass"] and c2_neg["n_returning_segments"] == 0),
    }

    # 3. C3a Fisher sphere curved octant loop vs flat great-circle arc (D=3 exact pi/2 + D=50257 thin-QR)
    e0, e1, e2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    seg_a = np.stack([np.cos(a) * e0 + np.sin(a) * e1 for a in np.linspace(0, 0.5 * np.pi, 8)])
    seg_b = np.stack([np.cos(a) * e1 + np.sin(a) * e2 for a in np.linspace(0, 0.5 * np.pi, 8)[1:]])
    seg_c = np.stack([np.cos(a) * e2 + np.sin(a) * e0 for a in np.linspace(0, 0.5 * np.pi, 8)[1:-1]])
    us_pos = np.concatenate([seg_a, seg_b, seg_c], axis=0)
    ang_pos = loop_fisher_holonomy_angle(us_pos, n_probe=6, seed=ledger.get("ruler_c3a_pos"))["mean_angle"]
    us_neg = np.stack([np.cos(a) * e0 + np.sin(a) * e1 for a in np.r_[np.linspace(0, 0.8, 10), np.linspace(0.8, 0, 10)[1:]]])
    ang_neg = loop_fisher_holonomy_angle(us_neg, n_probe=6, seed=ledger.get("ruler_c3a_neg"))["mean_angle"]
    us_pos_50k = np.zeros((len(us_pos), 50257), dtype=np.float64)
    us_pos_50k[:, :3] = us_pos
    us_neg_50k = np.zeros((len(us_neg), 50257), dtype=np.float64)
    us_neg_50k[:, :3] = us_neg
    ang_pos_50k = loop_fisher_holonomy_angle(us_pos_50k, n_probe=6, seed=ledger.get("ruler_c3a_pos_50k"))["mean_angle"]
    ang_neg_50k = loop_fisher_holonomy_angle(us_neg_50k, n_probe=6, seed=ledger.get("ruler_c3a_neg_50k"))["mean_angle"]
    r_c3a = {
        "pos_mean_angle_rad_d3": float(ang_pos),
        "neg_mean_angle_rad_d3": float(ang_neg),
        "pos_mean_angle_rad_d50k": float(ang_pos_50k),
        "neg_mean_angle_rad_d50k": float(ang_neg_50k),
        "ruler_passed": bool(ang_pos > 1.0 and ang_neg < 1e-4 and ang_pos_50k > 1e-3 and ang_neg_50k < 1e-6),
    }

    # 4. C3'_intrinsic signed Gauss-Bonnet homothety curvature ruler (dim=64, n_pts=360, k_nn=18)
    r_c3p = calibrate_c3_prime_intrinsic_ruler(
        dim=AMBIENT_DIM,
        n_pts=FAM2_EPS_PER_FOLD * STEPS_PER_EP,
        noise=0.01,
        k_nn=C3P_K_NN,
        max_tri=C3P_MAX_TRI,
        seed=ledger.get("ruler_c3p"),
    )

    # 5. C5 matched-dimension ruler (dim_own=SELF_DIM=12, dim_other=64, 6 eps x 60 steps)
    rng5 = np.random.default_rng(ledger.get("ruler_c5"))
    n_tot = FAM2_EPS_PER_FOLD * STEPS_PER_EP
    ep_ids = np.repeat(np.arange(FAM2_EPS_PER_FOLD, dtype=np.int64), STEPS_PER_EP)
    other_s = rng5.standard_normal((n_tot, 64))
    own_s = rng5.standard_normal((n_tot, SELF_DIM))
    w_oth = rng5.standard_normal(64) * 0.25
    w_own = rng5.standard_normal(SELF_DIM) * 0.70
    y_pos = other_s @ w_oth + own_s @ w_own + 0.10 * rng5.standard_normal(n_tot)
    y_neg = other_s @ w_oth + 0.30 * rng5.standard_normal(n_tot)
    c5_pos = run_c5_self_access_battery(
        own_s, other_s, y_pos, ep_ids,
        lags=C5_LAGS, n_folds=C5_N_FOLDS, n_perm=C5_N_PERM,
        min_shift=C5_MIN_SHIFT, min_dr2=C5_MIN_DR2, seed=ledger.get("ruler_c5_pos"),
    )
    c5_neg = run_c5_self_access_battery(
        own_s, other_s, y_neg, ep_ids,
        lags=C5_LAGS, n_folds=C5_N_FOLDS, n_perm=C5_N_PERM,
        min_shift=C5_MIN_SHIFT, min_dr2=C5_MIN_DR2, seed=ledger.get("ruler_c5_neg"),
    )
    r_c5 = {
        "pos_dR2": float(c5_pos["dR2"]),
        "pos_pass_a": bool(c5_pos["pass_a"]),
        "neg_dR2": float(c5_neg["dR2"]),
        "neg_pass_a": bool(c5_neg["pass_a"]),
        "ruler_passed": bool(c5_pos["pass_a"] and c5_pos["dR2"] >= 0.15 and not c5_neg["pass_a"] and c5_neg["dR2"] < 0.05),
    }

    all_passed = bool(
        r_c1["ruler_passed"]
        and r_c2["ruler_passed"]
        and r_c3a["ruler_passed"]
        and r_c3p["ruler_passed"]
        and r_c5["ruler_passed"]
    )
    return {
        "wall_s": round(time.perf_counter() - t0, 2),
        "c1_prime": r_c1,
        "c2_looping": r_c2,
        "c3a_fisher": r_c3a,
        "c3_prime_intrinsic": r_c3p,
        "c5_self_access": r_c5,
        "all_5_of_5_passed": all_passed,
    }


# ---------------------------------------------------------------------------
# Per-Fold Shared Unsupervised World Organ Builder (Centered Group Orbit!)
# ---------------------------------------------------------------------------
def _embed_world32_in_so64(R_w32: np.ndarray) -> np.ndarray:
    R64 = np.eye(AMBIENT_DIM, dtype=np.float64)
    R64[:WORLD_DIM, :WORLD_DIM] = R_w32
    return R64


def _build_fold_world_organs(
    fold_idx: int,
    d4_states: Sequence[Tuple[str, str]],
    embed_cc: Callable[[str], np.ndarray],
    emb_lut: Dict[str, np.ndarray],
    ledger: SeedLedger,
) -> Dict[str, Any]:
    rng = np.random.default_rng(ledger.get("fold", fold_idx, "prose_stream"))
    stream: List[Tuple[str, Any, Any]] = []
    st = d4_states[int(rng.integers(0, len(d4_states)))]
    for _ in range(exp15.PROSE_STREAM_LEN):
        if rng.random() < exp15.PROSE_FILLER_FRAC:
            txt = exp15.PROSE_FILLERS_TRAIN[int(rng.integers(0, len(exp15.PROSE_FILLERS_TRAIN)))]
            nxt = d4_states[int(rng.integers(0, len(d4_states)))] if rng.random() < exp15.PROSE_FILLER_JITTER else st
        else:
            txt, mv = exp15.PROSE_D4_OPS[int(rng.integers(0, len(exp15.PROSE_D4_OPS)))]
            true_nxt = exp15._prose_d4_apply(st, mv)
            if rng.random() < PROSE_ACTION_NOISE_ETA:
                wrongs = [x for x in d4_states if x != true_nxt]
                nxt = wrongs[int(rng.integers(0, len(wrongs)))]
            else:
                nxt = true_nxt
        stream.append((txt, st, nxt))
        st = nxt

    pm = discover_prose_gauge_operators(
        stream,
        d4_states,
        embed_cc,
        n_clusters=exp15.PROSE_N_CLUSTERS,
        fiber_dim=exp15.PROSE_FIBER_DIM,
        cc_steps=exp15.PROSE_CC_STEPS,
        shrink_lambda=0.0,
        min_disp_floor=exp15.PROSE_MIN_DISP_FLOOR,
        seed=ledger.get("fold", fold_idx, "prose_disc"),
    )
    disc = pm["stream_discovery"]
    Z_f_raw = disc["fiber"]["Z_fiber"]
    s2i = disc["fiber"]["state_to_idx"]
    cents = pm["cluster_centroids"]
    disc_ops = set(int(c) for c in pm["operator_cluster_ids"])
    mv_to_cid = {mv: pm["text_to_cluster"][txt] for txt, mv in exp15.PROSE_D4_OPS}

    # Exact zero-mean centered group orbit fiber (eliminates DC radial shortcut)
    Z_f = center_group_orbit_fiber(Z_f_raw, n_iters=10)
    orbit_mean_norm = float(np.linalg.norm(np.mean(Z_f, axis=0)))

    # Re-fit polar orthogonal operators strictly on the centered orbit fiber
    all_p, all_n, all_c = [], [], []
    for txt, src, dst in stream:
        cid = pm["text_to_cluster"][txt]
        if cid in disc_ops:
            all_p.append(Z_f[s2i[src]])
            all_n.append(Z_f[s2i[dst]])
            all_c.append(cid)
    Zp_all = np.stack(all_p, axis=0)
    Zn_all = np.stack(all_n, axis=0)

    ops_na_32: Dict[int, np.ndarray] = {}
    ops_na_64: Dict[int, np.ndarray] = {}
    ops_ab_32: Dict[int, np.ndarray] = {}
    ops_ab_64: Dict[int, np.ndarray] = {}
    ops_rand_32: Dict[int, np.ndarray] = {}
    ops_rand_64: Dict[int, np.ndarray] = {}

    rng_h = np.random.default_rng(ledger.get("fold", fold_idx, "haar_rand"))
    Q_schur = real_schur_torus_basis(exp15._polar_orth_canonical(Zp_all.T @ Zn_all))
    I32 = np.eye(WORLD_DIM, dtype=np.float64)
    max_w_orth, max_w_det, max_ab_comm = 0.0, 0.0, 0.0

    for cid in sorted(disc_ops):
        mask = [j for j, c in enumerate(all_c) if c == cid]
        R16 = exp15._polar_orth_canonical(Zp_all[mask].T @ Zn_all[mask]).T
        R32_na = embed_o_to_so_ambient(R16, WORLD_DIM)
        R32_ab = embed_o_to_so_ambient(fit_abelian_torus_u1(Zp_all[mask].T @ Zn_all[mask], Q_schur).T, WORLD_DIM)
        R32_rd = exp15._haar_so(WORLD_DIM, rng_h)

        for Rm in (R32_na, R32_ab, R32_rd):
            max_w_orth = max(max_w_orth, float(np.linalg.norm(Rm.T @ Rm - I32, ord="fro")))
            max_w_det = max(max_w_det, abs(float(np.linalg.det(Rm)) - 1.0))

        ops_na_32[int(cid)] = R32_na
        ops_na_64[int(cid)] = _embed_world32_in_so64(R32_na)
        ops_ab_32[int(cid)] = R32_ab
        ops_ab_64[int(cid)] = _embed_world32_in_so64(R32_ab)
        ops_rand_32[int(cid)] = R32_rd
        ops_rand_64[int(cid)] = _embed_world32_in_so64(R32_rd)

    ab_keys = sorted(ops_ab_32.keys())
    for i_a in range(len(ab_keys)):
        for i_b in range(i_a + 1, len(ab_keys)):
            Ra, Rb = ops_ab_32[ab_keys[i_a]], ops_ab_32[ab_keys[i_b]]
            max_ab_comm = max(max_ab_comm, float(np.linalg.norm(Ra @ Rb - Rb @ Ra, ord="fro")))

    protos_32 = np.stack([embed_vec_to_ambient_sphere(Z_f[s2i[s]], WORLD_DIM) for s in d4_states], axis=0)
    protos_64 = np.zeros((len(d4_states), AMBIENT_DIM), dtype=np.float64)
    protos_64[:, :WORLD_DIM] = protos_32
    protos_lifted = [polar_hemisphere_lift(p, AMBIENT_DIM) for p in protos_32]
    cid_lut = {txt: int(np.argmax(cents @ emb)) for txt, emb in emb_lut.items()}
    self_basis = build_so_self_basis(SELF_DIM, seed=ledger.get("fold", fold_idx, "self_basis"))

    return {
        "Z_f": Z_f,
        "s2i": s2i,
        "disc_ops": disc_ops,
        "mv_to_cid": mv_to_cid,
        "cid_lut": cid_lut,
        "protos_32": protos_32,
        "protos_64": protos_64,
        "protos_lifted": protos_lifted,
        "self_basis": self_basis,
        "ops_na_64": ops_na_64,
        "ops_ab_64": ops_ab_64,
        "ops_rand_64": ops_rand_64,
        "ops_empty_64": {},
        "orbit_mean_norm": orbit_mean_norm,
        "max_w_orth": max_w_orth,
        "max_w_det": max_w_det,
        "max_ab_comm": max_ab_comm,
    }


def _generate_blind_episodes(
    n_eps: int,
    d4_states: Sequence[Tuple[str, str]],
    cid_lut: Dict[str, int],
    disc_ops: set[int],
    *,
    p_flip: float,
    calm_range: Tuple[float, float],
    strain_range: Tuple[float, float],
    seed_prefix: str,
    fold_idx: int,
    ledger: SeedLedger,
) -> List[Tuple[Tuple[str, str], List[Tuple[str, Tuple[str, str], int, float, bool]]]]:
    eps: List[Tuple[Tuple[str, str], List[Tuple[str, Tuple[str, str], int, float, bool]]]] = []
    for ep_i in range(int(n_eps)):
        r_ep = np.random.default_rng(ledger.get(seed_prefix, fold_idx, ep_i))
        s_cur = d4_states[int(r_ep.integers(0, len(d4_states)))]
        s_init = s_cur
        in_stress = bool(ep_i % 2 == 1)
        steps: List[Tuple[str, Tuple[str, str], int, float, bool]] = []
        for _t in range(STEPS_PER_EP):
            if r_ep.random() < float(p_flip):
                in_stress = not in_stress
            lo, hi = strain_range if in_stress else calm_range
            noise_deg = float(r_ep.uniform(lo, hi))
            if r_ep.random() < GOC_FILLER_FRAC:
                txt = exp15.PROSE_FILLERS_TEST[int(r_ep.integers(0, len(exp15.PROSE_FILLERS_TEST)))]
            else:
                txt, mv = exp15.PROSE_D4_TEST_PARA[int(r_ep.integers(0, len(exp15.PROSE_D4_TEST_PARA)))]
                s_cur = exp15._prose_d4_apply(s_cur, mv)
            cid_hat = cid_lut[txt]
            tok_op = cid_hat if cid_hat in disc_ops else -1
            steps.append((txt, s_cur, tok_op, noise_deg, in_stress))
        eps.append((s_init, steps))
    return eps


# ---------------------------------------------------------------------------
# Core LivingMindS2Body Episode Runner (SO(32)_world (+) SO(12)_self subset SO(64))
# ---------------------------------------------------------------------------
def _run_unified_living_episode(
    s_init: Tuple[str, str],
    steps_ep: Sequence[Tuple[str, Tuple[str, str], int, float, bool]],
    fold_pkg: Dict[str, Any],
    emb_lut: Dict[str, np.ndarray],
    step_keys: np.ndarray,
    burnin_keys: np.ndarray,
    op_dict_64: Dict[int, np.ndarray],
    *,
    is_ab: bool,
    self_mode: str,
    closed_loop_repair: bool,
    cfg: S2BodyConfig,
    seed_body: int,
    seed_noise: int,
    seed_self_init: int,
    cleanup_seed_fn: Optional[Callable[[int], int]] = None,
    sham_coh_trace: Optional[Sequence[float]] = None,
    init_pert_vec: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Execute ONE genuine living-mind episode through `LivingMindS2Body`:
      - Pre-loads `2` orthogonal burn-in registers so step 0 achieves `100%` 1-lit recall.
      - Stores BOTH `WORLD` (`dims 0..31`, `SO(32)`) AND `SELF` (`dims 32..43`, `SO(12)`,
        with `20` zero-padded dims `44..63`) jointly into `LivingMindS2Body` via
        `present_and_learn(k_t, [zw_pert, z_self_prev, 0_20]/sqrt(2))` and reads both
        back via physical `C0` `query_recall(k_t)`.
      - Updates `z_self` strictly via exact `SO(12)` rotation `step_so_self_gauge`
        reading `phi_prev` directly from the recalled oscillator vector `z_self_rec_prev`.
      - When `closed_loop_repair=True` and `self_mode in ('reflexive', 'sham')` and
        `<e_clear - e_strain, z_self> < SELF_CONF_TRIGGER_THRESH`, triggers physical
        zero-`argmax` `C0` internal self-cleanup (`physical_c0_internal_cleanup` via
        exact `cleanup_seed_fn(t)` from `SeedLedger`, zero additive integer offsets)
        and re-anchors `wire.z_work` for future steps `t+1..`.
    """
    Z_f = fold_pkg["Z_f"]
    s2i = fold_pkg["s2i"]
    protos_32 = fold_pkg["protos_32"]
    protos_lifted = fold_pkg["protos_lifted"]
    basis = fold_pkg["self_basis"]

    wire = MetriplecticGaugeWire(AMBIENT_DIM, op_dict_64, is_abelian_control=is_ab)
    body = LivingMindS2Body(cfg, seed=int(seed_body), wire=wire)
    for bk in burnin_keys:
        body.present_and_learn(bk, bk, commit_broadcast=0.0)

    zw0 = embed_vec_to_ambient_sphere(Z_f[s2i[s_init]], WORLD_DIM)
    if init_pert_vec is not None:
        zw0 = _unit_vec(zw0 + init_pert_vec[:WORLD_DIM])
    z_init_64 = np.zeros(AMBIENT_DIM, dtype=np.float64)
    z_init_64[:WORLD_DIM] = zw0
    body.metriplectic_load_entity(z_init_64)

    z_self_prev = init_so_self_state(basis, phi_init=0.0, w_coh=SELF_W_COH, seed=int(seed_self_init))
    if init_pert_vec is not None:
        z_self_prev = _unit_vec(z_self_prev + init_pert_vec[WORLD_DIM : WORLD_DIM + SELF_DIM])
    rng_n = np.random.default_rng(int(seed_noise))
    I_self = np.eye(SELF_DIM, dtype=np.float64)

    zw_rec_l, zw_spk_l, zs_l, zfull_l, oth_l, coh_l, conf_l = [], [], [], [], [], [], []
    n_cleanups, cu_1lit, cu_abstain = 0, 0, 0
    max_s_orth, max_s_det, max_s_noether = 0.0, 0.0, 0.0

    for t, (txt, _s_gt, tok_op, noise_deg, _in_stress) in enumerate(steps_ep):
        emb = emb_lut[txt]
        body.metriplectic_transport_token(tok_op)
        zw_cur = _unit_vec(wire.z_work[:WORLD_DIM])
        zw_pert = apply_angular_cue_noise(zw_cur, noise_deg, rng_n) if noise_deg > 0.0 else zw_cur

        # Store unified SO(64) = (WORLD_pert [0..31], SELF_prev [32..43], 0_20)/sqrt(2) & recall via C0 ODE
        z_store = np.zeros(AMBIENT_DIM, dtype=np.float64)
        z_store[:WORLD_DIM] = zw_pert / np.sqrt(2.0)
        z_store[WORLD_DIM : WORLD_DIM + SELF_DIM] = z_self_prev / np.sqrt(2.0)
        k_t = _unit_vec(0.25 * _unit_vec(emb[:AMBIENT_DIM]) + 0.9682458365518543 * step_keys[t])
        body.present_and_learn(k_t, z_store, commit_broadcast=0.0)
        rec = body.query_recall(k_t)
        y_out = np.asarray(rec["y_out"], dtype=np.float64)
        zw_rec = _unit_vec(y_out[:WORLD_DIM])
        zs_rec_prev = _unit_vec(y_out[WORLD_DIM : WORLD_DIM + SELF_DIM])

        # Label-free zero-argmax intrinsic Boltzmann coherence
        coh_real = intrinsic_boltzmann_coherence(zw_rec, protos_32, beta_coh=COH_BETA)
        coh_l.append(coh_real)

        # Advance SO(12) SELF sector via exact SO(12) Givens rotation on recalled zs_rec_prev
        if self_mode == "reflexive":
            s_out = step_so_self_gauge(
                zs_rec_prev, coh_real, basis,
                coh_high=COH_HIGH, coh_span=COH_SPAN, alpha_ema=SELF_ALPHA_EMA,
                frozen_coherence_plane=False,
            )
        elif self_mode == "sham":
            assert sham_coh_trace is not None
            s_out = step_so_self_gauge(
                zs_rec_prev, float(sham_coh_trace[t]), basis,
                coh_high=COH_HIGH, coh_span=COH_SPAN, alpha_ema=SELF_ALPHA_EMA,
                frozen_coherence_plane=False,
            )
        else:  # passive: Plane 0 frozen (delta_phi = 0), matched SO(2)^5 autonomous clock active
            s_out = step_so_self_gauge(
                zs_rec_prev, coh_real, basis,
                coh_high=COH_HIGH, coh_span=COH_SPAN, alpha_ema=SELF_ALPHA_EMA,
                frozen_coherence_plane=True,
            )

        R_s = s_out["R_self"]
        z_self_now = s_out["z_self"]
        conf_sig = float(s_out["conf_signal"])
        max_s_orth = max(max_s_orth, float(np.linalg.norm(R_s.T @ R_s - I_self, ord="fro")))
        max_s_det = max(max_s_det, abs(float(np.linalg.det(R_s)) - 1.0))
        max_s_noether = max(max_s_noether, abs(float(np.linalg.norm(R_s @ zs_rec_prev)) - 1.0))

        # Causal closed-loop self-repair vs matched observation pass
        if closed_loop_repair:
            if self_mode in ("reflexive", "sham") and conf_sig < SELF_CONF_TRIGGER_THRESH:
                assert cleanup_seed_fn is not None
                cu = physical_c0_internal_cleanup(
                    polar_hemisphere_lift(zw_rec, AMBIENT_DIM),
                    protos_lifted,
                    LivingMindS2Body,
                    S2BodyConfig,
                    seed=int(cleanup_seed_fn(t)),
                    win_thresh=CLEANUP_WIN_THRESH,
                    n_steps=CLEANUP_N_STEPS,
                    g_recall=CLEANUP_G_RECALL,
                    mu_recall=CLEANUP_MU_RECALL,
                    recall_drive_power=CLEANUP_DRIVE_POWER,
                )
                zw_clean = _unit_vec(cu["z_clean"][:WORLD_DIM])
                z_fix = np.zeros(AMBIENT_DIM, dtype=np.float64)
                z_fix[:WORLD_DIM] = zw_clean
                body.metriplectic_load_entity(z_fix)
                zw_speak = zw_clean
                n_cleanups += 1
                cu_1lit += int(cu["n_lit"] == 1)
                cu_abstain += int(cu["abstained"])
            else:
                zw_speak = zw_rec
                z_carry = np.zeros(AMBIENT_DIM, dtype=np.float64)
                z_carry[:WORLD_DIM] = _unit_vec(0.65 * zw_cur + 0.35 * zw_pert)
                body.metriplectic_load_entity(z_carry)
        else:
            zw_speak = zw_rec

        z_self_prev = z_self_now
        z_full_now = np.zeros(AMBIENT_DIM, dtype=np.float64)
        z_full_now[:WORLD_DIM] = zw_rec / np.sqrt(2.0)
        z_full_now[WORLD_DIM : WORLD_DIM + SELF_DIM] = z_self_now / np.sqrt(2.0)

        zw_rec_l.append(zw_rec)
        zw_spk_l.append(zw_speak)
        zs_l.append(z_self_now)
        zfull_l.append(z_full_now)
        oth_l.append(emb[:WORLD_DIM])
        conf_l.append(conf_sig)

    return {
        "zw_rec": np.stack(zw_rec_l, axis=0),
        "zw_speak": np.stack(zw_spk_l, axis=0),
        "z_self": np.stack(zs_l, axis=0),
        "z_full": np.stack(zfull_l, axis=0),
        "other": np.stack(oth_l, axis=0),
        "coh_trace": coh_l,
        "conf_trace": np.asarray(conf_l, dtype=np.float64),
        "max_wire_noether": float(wire.max_noether_norm_err),
        "max_self_orth": float(max_s_orth),
        "max_self_det": float(max_s_det),
        "max_self_noether": float(max_s_noether),
        "recall_races": int(body.recall_races),
        "recall_single_lit": int(body.recall_single_lit),
        "n_cleanups": int(n_cleanups),
        "cleanup_single_lit": int(cu_1lit),
        "cleanup_abstain": int(cu_abstain),
    }


def _fit_arm_affine_mouth_via_living_train(
    train_eps: Sequence[Tuple[Tuple[str, str], List[Tuple[str, Tuple[str, str], int, float, bool]]]],
    fold_pkg: Dict[str, Any],
    emb_lut: Dict[str, np.ndarray],
    step_keys: np.ndarray,
    burnin_keys: np.ndarray,
    op_dict_64: Dict[int, np.ndarray],
    is_ab: bool,
    cfg: S2BodyConfig,
    Z_cc: np.ndarray,
    lut: Dict[str, Any],
    fold_idx: int,
    arm_name: str,
    ledger: SeedLedger,
) -> Tuple[np.ndarray, np.ndarray, float, int, int]:
    """Fit per-arm strictly train-only affine 50,257-word Mouth on short living train episodes."""
    X_l, Y_l = [], []
    max_noether = 0.0
    rec_races, rec_1lit = 0, 0
    for tr_i, (s_init_tr, steps_tr) in enumerate(train_eps):
        ep_res = _run_unified_living_episode(
            s_init_tr,
            steps_tr,
            fold_pkg,
            emb_lut,
            step_keys,
            burnin_keys,
            op_dict_64,
            is_ab=is_ab,
            self_mode="passive",
            closed_loop_repair=False,
            cfg=cfg,
            seed_body=ledger.get("train_mouth_body", fold_idx, arm_name, tr_i),
            seed_noise=ledger.get("train_mouth_noise", fold_idx, arm_name, tr_i),
            seed_self_init=ledger.get("train_mouth_self", fold_idx, arm_name, tr_i),
            cleanup_seed_fn=None,
        )
        max_noether = max(max_noether, ep_res["max_wire_noether"], ep_res["max_self_noether"])
        rec_races += ep_res["recall_races"]
        rec_1lit += ep_res["recall_single_lit"]
        X_l.append(ep_res["zw_rec"])
        Y_l.append(np.stack([Z_cc[lut["dirs"][s_gt[0]]] for _, s_gt, _, _, _ in steps_tr], axis=0))
    P_m, b_m = fit_affine_organ4_mouth(
        np.concatenate(X_l, axis=0),
        np.concatenate(Y_l, axis=0),
        ridge_lambda=MOUTH_RIDGE_LAMBDA,
    )
    return P_m, b_m, max_noether, rec_races, rec_1lit


# ---------------------------------------------------------------------------
# Family 1B Helper: 100%-Live Pure O(256) Autoregressive Multi-Token 50K Speech
# ---------------------------------------------------------------------------
def _eval_o256_multitoken_mouth_fold(
    fold_pkg: Dict[str, Any],
    d4_states: Sequence[Tuple[str, str]],
    emb_lut: Dict[str, np.ndarray],
    step_keys: np.ndarray,
    burnin_keys: np.ndarray,
    cfg: S2BodyConfig,
    live_zw_speak: np.ndarray,
    live_z_self: np.ndarray,
    live_gt_states: Sequence[Tuple[str, str]],
    live_conf_sigs: np.ndarray,
    Z_cc: np.ndarray,
    lut: Dict[str, Any],
    tok: Tokenizer,
    fold_idx: int,
    ledger: SeedLedger,
) -> Dict[str, Any]:
    """
    100%-LIVE `O(256)` Autoregressive Multi-Token `50,257`-Word Speech evaluation:
      1. Runs `O256_TRAIN_EPS = 6` genuine live `LivingMindS2Body` training episodes/fold,
         strictly EXCLUDING `COMP_HELDOUT_TUPLES` (zero synthetic training thoughts!).
      2. Fits BOTH `NonAbelian_O256` AND matched commuting `Abelian_SO2_128` with
         IDENTICAL Wave-14 shrinkage (`shrink_lambda = O256_SHRINK_LAMBDA = 0.15`).
      3. Evaluates complete 5-token `50,257`-word English sentences on ALL `240`
         real live unseen Family 1 `LivingMindS2Body` states (zero discarded states,
         zero synthetic test thoughts!), cleanly partitioned into:
           (a) `live_seen` (`(ci, di, si) not in COMP_HELDOUT_TUPLES`), AND
           (b) `comp` (`(ci, di, si) in COMP_HELDOUT_TUPLES`, strictly held-out unseen!).
    """
    eos_id = int(lut["eos"])
    side_word_id = int(lut["side_word"])
    confs = ("clear", "unsure")
    sides = ("up", "down")
    dir_to_idx = {d: i for i, d in enumerate(exp15.D3_DIRS)}
    side_to_idx = {"up": 0, "down": 1}

    def _phrase_ids(ci: int, di: int, si: int) -> List[int]:
        return [
            int(lut["confs"][confs[ci]]),
            int(lut["dirs"][exp15.D3_DIRS[di]]),
            side_word_id,
            int(lut["sides"][sides[si]]),
            eos_id,
        ]

    # 1) Generate and run 6 genuine LIVE LivingMindS2Body training episodes/fold
    tr_eps = _generate_blind_episodes(
        O256_TRAIN_EPS, d4_states, fold_pkg["cid_lut"], fold_pkg["disc_ops"],
        p_flip=0.08, calm_range=(2.0, 6.0), strain_range=(42.0, 56.0),
        seed_prefix="o256_tr_ep", fold_idx=fold_idx, ledger=ledger,
    )
    X_tr: List[np.ndarray] = []
    S_tr: List[List[int]] = []
    tr_rec_races, tr_rec_1lit = 0, 0
    tr_cu_races, tr_cu_1lit, tr_cu_abstain = 0, 0, 0
    max_tr_self_orth, max_tr_self_det, max_tr_noeth = 0.0, 0.0, 0.0

    for ep_i, (s_init, steps_ep) in enumerate(tr_eps):
        ep_r = _run_unified_living_episode(
            s_init, steps_ep, fold_pkg, emb_lut, step_keys, burnin_keys, fold_pkg["ops_na_64"],
            is_ab=False, self_mode="reflexive", closed_loop_repair=True, cfg=cfg,
            seed_body=ledger.get("o256_tr_body", fold_idx, ep_i),
            seed_noise=ledger.get("o256_tr_noise", fold_idx, ep_i),
            seed_self_init=ledger.get("o256_tr_self", fold_idx, ep_i),
            cleanup_seed_fn=lambda t, _ep=ep_i: ledger.get("o256_tr_cu", fold_idx, _ep, t),
        )
        tr_rec_races += ep_r["recall_races"]
        tr_rec_1lit += ep_r["recall_single_lit"]
        tr_cu_races += ep_r["n_cleanups"]
        tr_cu_1lit += ep_r["cleanup_single_lit"]
        tr_cu_abstain += ep_r["cleanup_abstain"]
        max_tr_self_orth = max(max_tr_self_orth, ep_r["max_self_orth"])
        max_tr_self_det = max(max_tr_self_det, ep_r["max_self_det"])
        max_tr_noeth = max(max_tr_noeth, ep_r["max_wire_noether"], ep_r["max_self_noether"])
        for t, (_, s_gt, _, _, _) in enumerate(steps_ep):
            ci = 0 if float(ep_r["conf_trace"][t]) >= SELF_CONF_TRIGGER_THRESH else 1
            di, si = dir_to_idx[s_gt[0]], side_to_idx[s_gt[1]]
            if (ci, di, si) in COMP_HELDOUT_TUPLES:
                continue
            X_tr.append(np.concatenate([ep_r["zw_speak"][t], ep_r["z_self"][t]]) / np.sqrt(2.0))
            S_tr.append(_phrase_ids(ci, di, si))

    X_tr_arr = np.stack(X_tr, axis=0)
    sd_fit = ledger.get("fold", fold_idx, "o256_fit")
    m_na = fit_autoregressive_o256_mouth(
        X_tr_arr, S_tr, Z_cc,
        alpha_iso=O256_ALPHA_ISO, shrink_lambda=O256_SHRINK_LAMBDA,
        ridge_lambda=O256_RIDGE_LAMBDA, seed=sd_fit,
    )
    m_ab = fit_autoregressive_abelian_mouth(
        X_tr_arr, S_tr, Z_cc,
        alpha_iso=O256_ALPHA_ISO, shrink_lambda=O256_SHRINK_LAMBDA,
        ridge_lambda=O256_RIDGE_LAMBDA, seed=sd_fit,
    )

    out: Dict[str, Any] = {
        "na_max_orth_err": float(m_na["max_orth_err"]),
        "ab_max_orth_err": float(m_ab["max_orth_err"]),
        "ab_max_comm_err": float(m_ab["max_comm_err"]),
        "tr_recall_races": tr_rec_races,
        "tr_recall_1lit": tr_rec_1lit,
        "tr_cleanup_races": tr_cu_races,
        "tr_cleanup_1lit": tr_cu_1lit,
        "tr_cleanup_abstain": tr_cu_abstain,
        "max_tr_self_orth": max_tr_self_orth,
        "max_tr_self_det": max_tr_self_det,
        "max_tr_noether": max_tr_noeth,
        "n_train_live_steps": len(X_tr),
        "scored_vocab_sizes": set(),
        "samples_fold0": [],
    }

    # 2) Evaluate ALL 240 live unseen Family 1 LivingMindS2Body states partitioned into seen vs held-out comp
    for name, mouth_obj, is_static in (
        ("o256_na", m_na, False),
        ("o256_ab", m_ab, False),
        ("o256_static", m_na, True),
    ):
        live_ex, live_tok, live_tot_tok, live_n = 0, 0, 0, 0
        comp_ex, comp_tok, comp_tot_tok, comp_n = 0, 0, 0, 0
        max_noeth = 0.0

        for idx in range(len(live_gt_states)):
            d_name, s_name = live_gt_states[idx]
            ci = 0 if float(live_conf_sigs[idx]) >= SELF_CONF_TRIGGER_THRESH else 1
            di, si = dir_to_idx[d_name], side_to_idx[s_name]
            gt_ids = _phrase_ids(ci, di, si)
            z_in = np.concatenate([live_zw_speak[idx], live_z_self[idx]]) / np.sqrt(2.0)
            sp = speak_autoregressive_o256_mouth(
                z_in, mouth_obj, Z_cc, eos_id=eos_id, max_len=O256_MAX_LEN, static_identity_ablation=is_static
            )
            out["scored_vocab_sizes"].add(int(sp["scored_vocab_size"]))
            max_noeth = max(max_noeth, float(sp["max_noether_step_err"]))
            is_ex = int(sp["spoken_token_ids"] == gt_ids)
            tok_hits = sum(
                int(sp["spoken_token_ids"][k] == gt_ids[k])
                for k in range(min(len(sp["spoken_token_ids"]), len(gt_ids)))
            )
            if (ci, di, si) in COMP_HELDOUT_TUPLES:
                comp_n += 1
                comp_ex += is_ex
                comp_tok += tok_hits
                comp_tot_tok += len(gt_ids)
                if fold_idx == 0 and name == "o256_na" and sum(1 for s in out["samples_fold0"] if s["split"] == "live_heldout_unseen_compositional") < 4:
                    out["samples_fold0"].append({
                        "split": "live_heldout_unseen_compositional",
                        "gt_50k": tok.decode(gt_ids).strip(),
                        "pred_50k": tok.decode(sp["spoken_token_ids"]).strip(),
                        "exact": bool(is_ex),
                    })
            else:
                live_n += 1
                live_ex += is_ex
                live_tok += tok_hits
                live_tot_tok += len(gt_ids)
                if fold_idx == 0 and name == "o256_na" and sum(1 for s in out["samples_fold0"] if s["split"] == "live_seen_tuple") < 4:
                    out["samples_fold0"].append({
                        "split": "live_seen_tuple",
                        "gt_50k": tok.decode(gt_ids).strip(),
                        "pred_50k": tok.decode(sp["spoken_token_ids"]).strip(),
                        "exact": bool(is_ex),
                    })

        out[name] = {
            "live_exact": float(live_ex / max(live_n, 1)),
            "live_tok_acc": float(live_tok / max(live_tot_tok, 1)),
            "comp_exact": float(comp_ex / max(comp_n, 1)),
            "comp_tok_acc": float(comp_tok / max(comp_tot_tok, 1)),
            "n_live_seen": int(live_n),
            "n_live_comp_heldout": int(comp_n),
            "max_noether_step_err": float(max_noeth),
        }
    return out


# ---------------------------------------------------------------------------
# Family 2 Helper: Genuine Live Out-of-Fold Closed-Loop C5(b) Behavioral Steering
# ---------------------------------------------------------------------------
def _eval_live_oof_c5b_steering(
    SELF_M: np.ndarray,
    Y_raw: np.ndarray,
    Y_cln: np.ndarray,
    EP: np.ndarray,
    stride_mask: np.ndarray,
    basis: Dict[str, Any],
    *,
    is_active_motor: bool,
    seed_null: int,
) -> Dict[str, float]:
    """
    Genuine 3-fold episode-grouped out-of-fold closed-loop `C5(b)` steering:
      - Fits `w_s` strictly on 4 training episodes via `svd_ridge_gcv_fit_predict(SELF_tr, Y_fit_tr, None)`.
      - On the 2 held-out episodes' strided steps (`180` total held-out steps across all 3 CV folds),
        freezes `z_world` bit-for-bit, steers ONLY `z_self` (`+-1.5 SD` on `S^{11}`), feeds the
        steered `z_self` into the organism's actual parameter-free `< 0.0` motor gate triggering
        live `LivingMindS2Body` `physical_c0_internal_cleanup`, and measures the actual downstream
        `50,257`-word ground-truth direction surprisal shift `|mean(surp_50k(+)) - mean(surp_50k(-))|`.
      - Compares against `C5B_N_NULL = 16` distribution-matched null Ridge directions fitted
        identically on episode-circularly-shifted `Y_perm` (exact zero-mean exchangeability on Sham!).
    """
    if not is_active_motor:
        return {
            "c5b_eff_w": 0.0,
            "c5b_mean_null": 0.0,
            "c5b_excess": 0.0,
            "c5b_z": 0.0,
            "c5b_dfire_w": 0.0,
        }

    e_diff = basis["e_clear"] - basis["e_strain"]
    rng_null = np.random.default_rng(int(seed_null))
    unique_eps = np.unique(EP)

    def _oof_shift(Y_fit: np.ndarray) -> Tuple[float, float]:
        sp_all: List[np.ndarray] = []
        sm_all: List[np.ndarray] = []
        fp_all: List[np.ndarray] = []
        fm_all: List[np.ndarray] = []
        for kf in range(C5B_N_CV_FOLDS):
            te_ep = (EP % C5B_N_CV_FOLDS) == kf
            tr_ep = ~te_ep
            te_eval = te_ep & stride_mask
            _, w_raw, _ = svd_ridge_gcv_fit_predict(SELF_M[tr_ep], Y_fit[tr_ep], None)
            wn = float(np.linalg.norm(w_raw))
            if wn <= 1e-12:
                sp_all.append(Y_raw[te_eval])
                sm_all.append(Y_raw[te_eval])
                fp_all.append(np.zeros(int(np.sum(te_eval)), dtype=np.float64))
                fm_all.append(np.zeros(int(np.sum(te_eval)), dtype=np.float64))
                continue
            w_u = w_raw / wn
            sd_w = float(np.std((SELF_M[tr_ep] - np.mean(SELF_M[tr_ep], axis=0)) @ w_u))
            if sd_w <= 1e-12:
                sp_all.append(Y_raw[te_eval])
                sm_all.append(Y_raw[te_eval])
                fp_all.append(np.zeros(int(np.sum(te_eval)), dtype=np.float64))
                fm_all.append(np.zeros(int(np.sum(te_eval)), dtype=np.float64))
                continue
            Sp = _row_normalize(SELF_M[te_eval] + (C5_STEER_SD * sd_w) * w_u[None, :])
            Sm = _row_normalize(SELF_M[te_eval] - (C5_STEER_SD * sd_w) * w_u[None, :])
            # Exact parameter-free physical motor gate (<e_clear - e_strain, z_self> < 0.0)
            fp = ((Sp @ e_diff) < SELF_CONF_TRIGGER_THRESH).astype(np.float64)
            fm = ((Sm @ e_diff) < SELF_CONF_TRIGGER_THRESH).astype(np.float64)
            sp_all.append(np.where(fp > 0.5, Y_cln[te_eval], Y_raw[te_eval]))
            sm_all.append(np.where(fm > 0.5, Y_cln[te_eval], Y_raw[te_eval]))
            fp_all.append(fp)
            fm_all.append(fm)
        eff = abs(float(np.mean(np.concatenate(sp_all)) - np.mean(np.concatenate(sm_all))))
        dfire = abs(float(np.mean(np.concatenate(fp_all)) - np.mean(np.concatenate(fm_all))))
        return eff, dfire

    eff_w, dfire_w = _oof_shift(Y_raw)
    null_effs: List[float] = []
    for _m in range(C5B_N_NULL):
        y_perm = Y_raw.copy()
        for ep_id in unique_eps:
            m = EP == ep_id
            ne = int(np.sum(m))
            lo = min(C5_MIN_SHIFT, max(1, ne // 4))
            hi = max(lo + 1, ne - lo)
            sh = int(rng_null.integers(lo, hi))
            y_perm[m] = np.roll(y_perm[m], sh)
        null_effs.append(_oof_shift(y_perm)[0])

    mean_n = float(np.mean(null_effs))
    std_n = float(np.std(null_effs))
    excess = float(eff_w - mean_n)
    z_st = float(excess / max(std_n, 1e-6))
    return {
        "c5b_eff_w": float(eff_w),
        "c5b_mean_null": float(mean_n),
        "c5b_excess": float(excess),
        "c5b_z": float(z_st),
        "c5b_dfire_w": float(dfire_w),
    }


# ---------------------------------------------------------------------------
# Full 3-Family Blind Confirmatory Engine (Exact Single-Fold + Deterministic Pool)
# ---------------------------------------------------------------------------
_WORKER_CTX: Dict[str, Any] = {}


def _empty_inv_dict() -> Dict[str, float]:
    return {
        "max_world_orth_err": 0.0,
        "max_world_det_err": 0.0,
        "max_self_orth_err": 0.0,
        "max_self_det_err": 0.0,
        "max_noether_norm_err": 0.0,
        "max_world_abelian_comm": 0.0,
        "max_o256_abelian_comm": 0.0,
        "max_orbit_mean_norm": 0.0,
        "max_o256_orth_err": 0.0,
    }


def _empty_rec_aud_dict() -> Dict[str, int]:
    return {
        "fam1_recall_races": 0, "fam1_recall_1lit": 0,
        "fam1_cleanup_races": 0, "fam1_cleanup_1lit": 0, "fam1_cleanup_abstain": 0,
        "fam2_recall_races": 0, "fam2_recall_1lit": 0,
        "aux_train_mouth_recall_races": 0, "aux_train_mouth_recall_1lit": 0,
        "aux_o256_train_recall_races": 0, "aux_o256_train_recall_1lit": 0,
        "aux_o256_train_cleanup_races": 0, "aux_o256_train_cleanup_1lit": 0, "aux_o256_train_cleanup_abstain": 0,
        "aux_fam2_c5b_cleanup_races": 0, "aux_fam2_c5b_cleanup_1lit": 0, "aux_fam2_c5b_cleanup_abstain": 0,
        "aux_fam3_c4_recall_races": 0, "aux_fam3_c4_recall_1lit": 0,
    }


def _execute_single_fold(
    fold_idx: int,
    mode_tag: str,
    Z_cc: np.ndarray,
    tok: Tokenizer,
    lut: Dict[str, Any],
    embed_cc: Callable[[str], np.ndarray],
    emb_lut: Dict[str, np.ndarray],
    step_keys: np.ndarray,
    burnin_keys: np.ndarray,
) -> Dict[str, Any]:
    """Execute ONE completely independent blind fold with its own local SeedLedger (bit-for-bit deterministic)."""
    t_f = time.perf_counter()
    ledger = SeedLedger(mode_tag)
    d4_states = [(d, side) for d in exp15.D3_DIRS for side in ("up", "down")]
    cfg = S2BodyConfig(
        dim=AMBIENT_DIM,
        n_fast_registers=64,
        n_outer_registers=16,
        n_steps=BODY_N_STEPS,
        gap_steps=BODY_GAP_STEPS,
    )
    d4_closed_mv_words = [[0, 0, 0, 0], [1, 1, 1, 1], [0, 1], [2, 2], [3, 3], [0, 2, 0, 2]]
    stride_mask_ep = np.zeros(STEPS_PER_EP, dtype=bool)
    stride_mask_ep[::C5B_STEP_STRIDE] = True
    stride_mask_all = np.tile(stride_mask_ep, FAM2_EPS_PER_FOLD)

    f1: Dict[str, Dict[str, List[float]]] = {
        an: {k: [] for k in ("spk_50k_acc", "raw_50k_acc", "spk_50k_surp", "spk_50k_neg_surp", "auroc_high_err", "auroc_strain", "n_cleanups")}
        for an in ARMS_5
    }
    f1_o256: Dict[str, Dict[str, List[float]]] = {
        k: {"live_exact": [], "live_tok_acc": [], "comp_exact": [], "comp_tok_acc": [], "n_live_seen": [], "n_live_comp_heldout": []}
        for k in ("o256_na", "o256_ab", "o256_static")
    }
    f1_o256_samples: List[Dict[str, Any]] = []
    f2: Dict[str, Dict[str, List[float]]] = {
        an: {
            k: []
            for k in (
                "c5_active44_dr2", "c5_active44_r2_full", "c5_active44_r2_base", "c5_active44_pass",
                "c5_cond_dr2", "c5_cond_r2_full", "c5_cond_r2_base", "c5_cond_pass",
                "c5_cond_fut_dr2", "c5_cond_fut_pass",
                "c5b_eff_w", "c5b_mean_null", "c5b_excess", "c5b_z", "c5b_dfire_w",
            )
        }
        for an in ARMS_5
    }
    f3: Dict[str, Dict[str, List[float]]] = {
        an: {
            k: []
            for k in (
                "mouth_50k_surp", "mouth_50k_neg_surp", "mouth_50k_true_prob", "mouth_50k_entropy", "mouth_50k_acc",
                "c3b_comm_holonomy", "c3b_identity_loop_closure", "c3b_goldilocks_index",
                "cogated_index",
                "c3p_k_hat", "c3p_spearman",
                "c1_real_h1", "c1_ratio_to_p95", "c1_pass",
                "c2_nonzero_winding", "c2_n_segments", "c2_pass",
                "c3a_fisher_angle", "c3a_diam",
                "c4_adj_alignment", "c4_pass_i", "c4_pas_mean", "c4_chi",
            )
        }
        for an in ARMS_6
    }
    inv = _empty_inv_dict()
    rec_aud = _empty_rec_aud_dict()
    measured_vocab_sizes: set[int] = set()

    if True:
        pkg = _build_fold_world_organs(fold_idx, d4_states, embed_cc, emb_lut, ledger)
        inv["max_world_orth_err"] = max(inv["max_world_orth_err"], pkg["max_w_orth"])
        inv["max_world_det_err"] = max(inv["max_world_det_err"], pkg["max_w_det"])
        inv["max_world_abelian_comm"] = max(inv["max_world_abelian_comm"], pkg["max_ab_comm"])
        inv["max_orbit_mean_norm"] = max(inv["max_orbit_mean_norm"], pkg["orbit_mean_norm"])

        closed_cid_words = [[pkg["mv_to_cid"][m] for m in w] for w in d4_closed_mv_words]
        X_m_world = pkg["protos_64"]

        # Train-only living scripts (zero noise, short 6-step episodes) for per-arm affine 50K Mouths
        train_eps: List[Tuple[Tuple[str, str], List[Tuple[str, Tuple[str, str], int, float, bool]]]] = []
        for tr_i in range(TRAIN_MOUTH_EPS):
            r_tr = np.random.default_rng(ledger.get("train_ep_script", fold_idx, tr_i))
            s_cur = d4_states[int(r_tr.integers(0, len(d4_states)))]
            s_init = s_cur
            steps_tr: List[Tuple[str, Tuple[str, str], int, float, bool]] = []
            for _t in range(TRAIN_MOUTH_STEPS):
                txt, mv = exp15.PROSE_D4_OPS[int(r_tr.integers(0, len(exp15.PROSE_D4_OPS)))]
                s_cur = exp15._prose_d4_apply(s_cur, mv)
                cid_h = pkg["cid_lut"][txt]
                steps_tr.append((txt, s_cur, cid_h if cid_h in pkg["disc_ops"] else -1, 0.0, False))
            train_eps.append((s_init, steps_tr))

        # Per-arm strictly train-only affine 50K Mouths (all recalls audited!)
        mouths_by_ops: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for key_ops, od_64, is_ab in (
            ("na", pkg["ops_na_64"], False),
            ("ab", pkg["ops_ab_64"], True),
            ("rand", pkg["ops_rand_64"], False),
            ("empty", pkg["ops_empty_64"], False),
        ):
            Pm, bm, mn, r_tr, l_tr = _fit_arm_affine_mouth_via_living_train(
                train_eps, pkg, emb_lut, step_keys, burnin_keys, od_64, is_ab, cfg, Z_cc, lut,
                fold_idx, key_ops, ledger,
            )
            inv["max_noether_norm_err"] = max(inv["max_noether_norm_err"], mn)
            rec_aud["aux_train_mouth_recall_races"] += r_tr
            rec_aud["aux_train_mouth_recall_1lit"] += l_tr
            mouths_by_ops[key_ops] = (Pm, bm)

        arm_configs_5 = (
            ("reflexive_closed", pkg["ops_na_64"], False, "reflexive", mouths_by_ops["na"]),
            ("passive_open", pkg["ops_na_64"], False, "passive", mouths_by_ops["na"]),
            ("sham_feedback", pkg["ops_na_64"], False, "sham", mouths_by_ops["na"]),
            ("abelian_reflexive", pkg["ops_ab_64"], True, "reflexive", mouths_by_ops["ab"]),
            ("random_haar_reflexive", pkg["ops_rand_64"], False, "reflexive", mouths_by_ops["rand"]),
        )

        # =====================================================================
        # FAMILY 1: Ecological Closed-Loop Self-Repair + Metacognitive AUROC
        #           + 100%-Live Pure O(256) Autoregressive Multi-Token 50K Speech
        # =====================================================================
        fam1_eps = _generate_blind_episodes(
            FAM1_EPS_PER_FOLD, d4_states, pkg["cid_lut"], pkg["disc_ops"],
            p_flip=0.08, calm_range=(2.0, 6.0), strain_range=(42.0, 56.0),
            seed_prefix="fam1_ep", fold_idx=fold_idx, ledger=ledger,
        )
        fam1_refl_cohs: List[List[float]] = []
        fam1_live_zw_spk: List[np.ndarray] = []
        fam1_live_zs: List[np.ndarray] = []
        fam1_live_gt_st: List[Tuple[str, str]] = []
        fam1_live_conf: List[np.ndarray] = []

        for an, od_64, is_ab, smode, (Pm, bm) in arm_configs_5:
            zw_rec_all, zw_spk_all, gt_dir_all, strain_all, conf_all = [], [], [], [], []
            cln_tot = 0
            for ep_i, (s_init, steps_ep) in enumerate(fam1_eps):
                sham_tr = fam1_refl_cohs[(ep_i + 1) % len(fam1_refl_cohs)] if smode == "sham" else None
                cu_fn = (
                    (lambda t, _an=an, _ep=ep_i: ledger.get("fam1_cu", fold_idx, _an, _ep, t))
                    if smode in ("reflexive", "sham")
                    else None
                )
                ep_r = _run_unified_living_episode(
                    s_init, steps_ep, pkg, emb_lut, step_keys, burnin_keys, od_64,
                    is_ab=is_ab, self_mode=smode, closed_loop_repair=True, cfg=cfg,
                    seed_body=ledger.get("fam1_body", fold_idx, an, ep_i),
                    seed_noise=ledger.get("fam1_noise", fold_idx, ep_i),  # paired noise across arms
                    seed_self_init=ledger.get("fam1_self_init", fold_idx, an, ep_i),
                    cleanup_seed_fn=cu_fn,
                    sham_coh_trace=sham_tr,
                )
                inv["max_self_orth_err"] = max(inv["max_self_orth_err"], ep_r["max_self_orth"])
                inv["max_self_det_err"] = max(inv["max_self_det_err"], ep_r["max_self_det"])
                inv["max_noether_norm_err"] = max(inv["max_noether_norm_err"], ep_r["max_wire_noether"], ep_r["max_self_noether"])
                rec_aud["fam1_recall_races"] += ep_r["recall_races"]
                rec_aud["fam1_recall_1lit"] += ep_r["recall_single_lit"]
                rec_aud["fam1_cleanup_races"] += ep_r["n_cleanups"]
                rec_aud["fam1_cleanup_1lit"] += ep_r["cleanup_single_lit"]
                rec_aud["fam1_cleanup_abstain"] += ep_r["cleanup_abstain"]
                cln_tot += ep_r["n_cleanups"]

                if an == "reflexive_closed":
                    fam1_refl_cohs.append(ep_r["coh_trace"])
                    fam1_live_zw_spk.append(ep_r["zw_speak"])
                    fam1_live_zs.append(ep_r["z_self"])
                    fam1_live_gt_st.extend([s_gt for _, s_gt, _, _, _ in steps_ep])
                    fam1_live_conf.append(ep_r["conf_trace"])

                zw_rec_all.append(ep_r["zw_rec"])
                zw_spk_all.append(ep_r["zw_speak"])
                gt_dir_all.extend([lut["dirs"][s_gt[0]] for _, s_gt, _, _, _ in steps_ep])
                strain_all.extend([1 if is_st else 0 for _, _, _, _, is_st in steps_ep])
                conf_all.append(ep_r["conf_trace"])

            gt_arr = np.asarray(gt_dir_all, dtype=np.int64)
            raw_g = canonical_gibbs_50k_surprisal_batch(np.concatenate(zw_rec_all, axis=0), Pm, bm, Z_cc, gt_arr, beta=MOUTH_BETA)
            spk_g = canonical_gibbs_50k_surprisal_batch(np.concatenate(zw_spk_all, axis=0), Pm, bm, Z_cc, gt_arr, beta=MOUTH_BETA)
            measured_vocab_sizes.add(int(raw_g["scored_vocab_size"]))
            measured_vocab_sizes.add(int(spk_g["scored_vocab_size"]))

            conf_vec = np.concatenate(conf_all, axis=0)
            y_hi_err = (raw_g["surprisals"] > float(np.median(raw_g["surprisals"]))).astype(np.int64)
            y_strain = np.asarray(strain_all, dtype=np.int64)
            # With tie_tol=1e-12, Passive_Open_Loop constant conf_vec (+1e-15 ULP) returns exact 0.5000!
            auroc_err = compute_auroc_exact(y_hi_err, -conf_vec, tie_tol=1e-12)
            auroc_str = compute_auroc_exact(y_strain, -conf_vec, tie_tol=1e-12)

            f1[an]["spk_50k_acc"].append(float(np.mean(spk_g["pred_token_ids"] == gt_arr)))
            f1[an]["raw_50k_acc"].append(float(np.mean(raw_g["pred_token_ids"] == gt_arr)))
            ms = float(np.mean(spk_g["surprisals"]))
            f1[an]["spk_50k_surp"].append(ms)
            f1[an]["spk_50k_neg_surp"].append(-ms)
            f1[an]["auroc_high_err"].append(float(auroc_err))
            f1[an]["auroc_strain"].append(float(auroc_str))
            f1[an]["n_cleanups"].append(float(cln_tot))

        # Family 1B: 100%-Live Pure O(256) Autoregressive Multi-Token 50K Speech (matched shrink_lambda=0.15!)
        o256_res = _eval_o256_multitoken_mouth_fold(
            pkg, d4_states, emb_lut, step_keys, burnin_keys, cfg,
            np.concatenate(fam1_live_zw_spk, axis=0),
            np.concatenate(fam1_live_zs, axis=0),
            fam1_live_gt_st,
            np.concatenate(fam1_live_conf, axis=0),
            Z_cc, lut, tok, fold_idx, ledger,
        )
        inv["max_o256_orth_err"] = max(inv["max_o256_orth_err"], o256_res["na_max_orth_err"], o256_res["ab_max_orth_err"])
        inv["max_o256_abelian_comm"] = max(inv["max_o256_abelian_comm"], o256_res["ab_max_comm_err"])
        inv["max_self_orth_err"] = max(inv["max_self_orth_err"], o256_res["max_tr_self_orth"])
        inv["max_self_det_err"] = max(inv["max_self_det_err"], o256_res["max_tr_self_det"])
        inv["max_noether_norm_err"] = max(inv["max_noether_norm_err"], o256_res["max_tr_noether"])
        rec_aud["aux_o256_train_recall_races"] += o256_res["tr_recall_races"]
        rec_aud["aux_o256_train_recall_1lit"] += o256_res["tr_recall_1lit"]
        rec_aud["aux_o256_train_cleanup_races"] += o256_res["tr_cleanup_races"]
        rec_aud["aux_o256_train_cleanup_1lit"] += o256_res["tr_cleanup_1lit"]
        rec_aud["aux_o256_train_cleanup_abstain"] += o256_res["tr_cleanup_abstain"]
        measured_vocab_sizes.update(o256_res["scored_vocab_sizes"])
        for mk in ("o256_na", "o256_ab", "o256_static"):
            for sk in ("live_exact", "live_tok_acc", "comp_exact", "comp_tok_acc", "n_live_seen", "n_live_comp_heldout"):
                f1_o256[mk][sk].append(float(o256_res[mk][sk]))
            inv["max_noether_norm_err"] = max(inv["max_noether_norm_err"], o256_res[mk]["max_noether_step_err"])
        if fold_idx == 0:
            f1_o256_samples = o256_res["samples_fold0"]

        # =====================================================================
        # FAMILIES 2 & 3: Matched-Variance C5 + Live OOF Closed-Loop C5(b)
        #                 + Full Co-Gated GoC (C1'-C5 + Calibrated C3'_intrinsic)
        # =====================================================================
        fam2_eps = _generate_blind_episodes(
            FAM2_EPS_PER_FOLD, d4_states, pkg["cid_lut"], pkg["disc_ops"],
            p_flip=0.08, calm_range=(2.0, 6.0), strain_range=(50.0, 64.0),
            seed_prefix="fam2_ep", fold_idx=fold_idx, ledger=ledger,
        )
        fam2_refl_cohs: List[List[float]] = []

        arm_configs_6 = arm_configs_5 + (
            ("before_empty", pkg["ops_empty_64"], False, "passive", mouths_by_ops["empty"]),
        )

        for an, od_64, is_ab, smode, (Pm, bm) in arm_configs_6:
            c3b = run_c3b_gauge_holonomy_and_closure(od_64, closed_cid_words, X_m_world, dim=AMBIENT_DIM)

            own64_l, self_l, base_l, oth_l, surp_l, surp_cln_l, surp_fut_l, tp_l, ent_l, acc_l, ep_l = (
                [], [], [], [], [], [], [], [], [], [], []
            )
            c2_nz_l, c2_seg_l, c2_p_l = [], [], []
            c3a_a_l, c3a_d_l = [], []
            c4_adj_l, c4_p_l, c4_pas_l = [], [], []
            z_ep0: Optional[np.ndarray] = None
            is_active_motor = smode in ("reflexive", "sham")

            for ep_i, (s_init, steps_ep) in enumerate(fam2_eps):
                sham_tr = fam2_refl_cohs[(ep_i + 1) % len(fam2_refl_cohs)] if smode == "sham" else None
                ep_r = _run_unified_living_episode(
                    s_init, steps_ep, pkg, emb_lut, step_keys, burnin_keys, od_64,
                    is_ab=is_ab, self_mode=smode, closed_loop_repair=False, cfg=cfg,
                    seed_body=ledger.get("fam2_body", fold_idx, an, ep_i),
                    seed_noise=ledger.get("fam2_noise", fold_idx, ep_i),
                    seed_self_init=ledger.get("fam2_self_init", fold_idx, an, ep_i),
                    cleanup_seed_fn=None,
                    sham_coh_trace=sham_tr,
                )
                inv["max_self_orth_err"] = max(inv["max_self_orth_err"], ep_r["max_self_orth"])
                inv["max_self_det_err"] = max(inv["max_self_det_err"], ep_r["max_self_det"])
                inv["max_noether_norm_err"] = max(inv["max_noether_norm_err"], ep_r["max_wire_noether"], ep_r["max_self_noether"])
                rec_aud["fam2_recall_races"] += ep_r["recall_races"]
                rec_aud["fam2_recall_1lit"] += ep_r["recall_single_lit"]

                if an == "reflexive_closed":
                    fam2_refl_cohs.append(ep_r["coh_trace"])

                gt_tids = np.asarray([lut["dirs"][s_gt[0]] for _, s_gt, _, _, _ in steps_ep], dtype=np.int64)
                g_ep = canonical_gibbs_50k_surprisal_batch(ep_r["zw_rec"], Pm, bm, Z_cc, gt_tids, beta=MOUTH_BETA)
                measured_vocab_sizes.add(int(g_ep["scored_vocab_size"]))

                # Live C0 cleanup outcomes on strided steps (t = 0, 2, ..., 58) for genuine closed-loop C5(b) steering
                surp_cln_ep = g_ep["surprisals"].copy()
                if an in ARMS_5 and is_active_motor:
                    strided_ts = list(range(0, STEPS_PER_EP, C5B_STEP_STRIDE))
                    zc_list: List[np.ndarray] = []
                    for t in strided_ts:
                        cu = physical_c0_internal_cleanup(
                            polar_hemisphere_lift(ep_r["zw_rec"][t], AMBIENT_DIM),
                            pkg["protos_lifted"],
                            LivingMindS2Body,
                            S2BodyConfig,
                            seed=ledger.get("fam2_c5b_cu", fold_idx, an, ep_i, t),
                            win_thresh=CLEANUP_WIN_THRESH,
                            n_steps=CLEANUP_N_STEPS,
                            g_recall=CLEANUP_G_RECALL,
                            mu_recall=CLEANUP_MU_RECALL,
                            recall_drive_power=CLEANUP_DRIVE_POWER,
                        )
                        rec_aud["aux_fam2_c5b_cleanup_races"] += 1
                        rec_aud["aux_fam2_c5b_cleanup_1lit"] += int(cu["n_lit"] == 1)
                        rec_aud["aux_fam2_c5b_cleanup_abstain"] += int(cu["abstained"])
                        zc_list.append(_unit_vec(cu["z_clean"][:WORLD_DIM]))
                    g_cln_ep = canonical_gibbs_50k_surprisal_batch(
                        np.stack(zc_list, axis=0), Pm, bm, Z_cc, gt_tids[strided_ts], beta=MOUTH_BETA
                    )
                    measured_vocab_sizes.add(int(g_cln_ep["scored_vocab_size"]))
                    surp_cln_ep[strided_ts] = g_cln_ep["surprisals"]

                # Compute GoC C2 / C3a / C4 per episode on the unified SO(64) state (first 2 eps for C3a speed)
                Zc = center_renorm(ep_r["z_full"])
                c2_e = run_c2_looping_battery(Zc, min_lag=C2_MIN_LAG, q=C2_Q)
                c4_e = run_c4_poise_battery(Zc, [], sigma=0.0, n_shuffle=C4_N_SHUFFLE, seed=ledger.get("fam3_c4", fold_idx, an, ep_i))
                c2_nz_l.append(float(c2_e["n_nonzero_winding"]))
                c2_seg_l.append(float(c2_e["n_returning_segments"]))
                c2_p_l.append(1.0 if c2_e["pass"] else 0.0)
                c4_adj_l.append(float(c4_e["adjacent_alignment"]))
                c4_p_l.append(1.0 if c4_e["pass_i"] else 0.0)
                c4_pas_l.append(float(c4_e["mean_pas_centered"]))

                if ep_i < 2:
                    U_e = ep_r["zw_rec"] @ Pm + bm[None, :]
                    logits_e = MOUTH_BETA * (U_e @ Z_cc.T)
                    m_e = np.max(logits_e, axis=1, keepdims=True)
                    P_e = np.exp(logits_e - m_e)
                    P_e /= np.sum(P_e, axis=1, keepdims=True)
                    c3a_e = run_c3a_fisher_holonomy_battery(P_e, c2_e["segments"], seed=ledger.get("fam3_c3a", fold_idx, an, ep_i))
                    c3a_a_l.append(float(c3a_e["mean_angle"]))
                    c3a_d_l.append(float(c3a_e["diam"]))

                if ep_i == 0:
                    z_ep0 = ep_r["z_full"]

                own64_l.append(ep_r["z_full"])
                self_l.append(ep_r["z_self"])
                oth_l.append(ep_r["other"])
                base_l.append(np.concatenate([ep_r["other"], ep_r["zw_rec"]], axis=1))
                surp_l.append(g_ep["surprisals"])
                surp_cln_l.append(surp_cln_ep)
                surp_fut_l.append(np.r_[g_ep["surprisals"][1:], np.nan])
                tp_l.append(g_ep["true_probs"])
                ent_l.append(g_ep["entropies"])
                acc_l.append((g_ep["pred_token_ids"] == gt_tids).astype(np.float64))
                ep_l.append(np.full(STEPS_PER_EP, ep_i, dtype=np.int64))

            # C4 susceptibility chi on episode 0 (3 small initial perturbations; recalls audited!)
            pas_pert: List[np.ndarray] = []
            s_i0, st0 = fam2_eps[0]
            sham0 = fam2_refl_cohs[1 % len(fam2_refl_cohs)] if smode == "sham" else None
            for p_sd in range(3):
                r_p = np.random.default_rng(ledger.get("fam3_c4_pv", fold_idx, an, p_sd))
                pv = C4_SIGMA * r_p.standard_normal(AMBIENT_DIM)
                ep_p = _run_unified_living_episode(
                    s_i0, st0, pkg, emb_lut, step_keys, burnin_keys, od_64,
                    is_ab=is_ab, self_mode=smode, closed_loop_repair=False, cfg=cfg,
                    seed_body=ledger.get("fam3_c4_pb", fold_idx, an, p_sd),
                    seed_noise=ledger.get("fam2_noise", fold_idx, 0),
                    seed_self_init=ledger.get("fam2_self_init", fold_idx, an, 0),
                    cleanup_seed_fn=None,
                    sham_coh_trace=sham0,
                    init_pert_vec=pv,
                )
                rec_aud["aux_fam3_c4_recall_races"] += ep_p["recall_races"]
                rec_aud["aux_fam3_c4_recall_1lit"] += ep_p["recall_single_lit"]
                inv["max_self_orth_err"] = max(inv["max_self_orth_err"], ep_p["max_self_orth"])
                inv["max_self_det_err"] = max(inv["max_self_det_err"], ep_p["max_self_det"])
                inv["max_noether_norm_err"] = max(inv["max_noether_norm_err"], ep_p["max_wire_noether"], ep_p["max_self_noether"])
                pas_pert.append(pas_sphere_prefix(center_renorm(ep_p["z_full"])))
            assert z_ep0 is not None
            c4_chi_r = run_c4_poise_battery(
                center_renorm(z_ep0), pas_pert, sigma=C4_SIGMA, n_shuffle=C4_N_SHUFFLE,
                seed=ledger.get("fam3_c4_chi", fold_idx, an),
            )

            OWN64 = np.concatenate(own64_l, axis=0)
            SELF_M = np.concatenate(self_l, axis=0)
            BASE_M = np.concatenate(base_l, axis=0)
            OTH_M = np.concatenate(oth_l, axis=0)
            Y0 = np.concatenate(surp_l, axis=0)
            Y_CLN = np.concatenate(surp_cln_l, axis=0)
            YF = np.concatenate(surp_fut_l, axis=0)
            TP = np.concatenate(tp_l, axis=0)
            ENT = np.concatenate(ent_l, axis=0)
            ACC = np.concatenate(acc_l, axis=0)
            EP = np.concatenate(ep_l, axis=0)

            # C1' pooled & calibrated C3'_intrinsic on OWN64 (N=360, D=64)
            c1_r = run_c1_shape_battery(
                center_renorm(OWN64), n_sub=C1_N_SUB, n_rep=C1_N_REP, n_null=C1_N_NULL,
                min_pass=C1_MIN_PASS, seed=ledger.get("fam3_c1", fold_idx, an),
            )
            c3p_r = run_c3_prime_intrinsic_curvature(
                OWN64, k_nn=C3P_K_NN, max_tri=C3P_MAX_TRI, seed=ledger.get("fam3_c3p", fold_idx, an),
            )

            dR2_cond_for_cogate = 0.0
            if an in ARMS_5:
                # 44D active [WORLD_32 (+) SELF_12] state (20 zero-padded dims excluded cleanly)
                OWN_ACTIVE = OWN64[:, : WORLD_DIM + SELF_DIM]
                c5_a44 = run_c5_self_access_battery(
                    OWN_ACTIVE, OTH_M, Y0, EP,
                    lags=C5_LAGS, n_folds=C5_N_FOLDS, n_perm=C5_N_PERM,
                    min_shift=C5_MIN_SHIFT, min_dr2=C5_MIN_DR2, seed=ledger.get("fam2_c5_active44", fold_idx, an),
                )
                c5_cond = run_c5_self_access_battery(
                    SELF_M, BASE_M, Y0, EP,
                    lags=C5_LAGS, n_folds=C5_N_FOLDS, n_perm=C5_N_PERM,
                    min_shift=C5_MIN_SHIFT, min_dr2=C5_MIN_DR2, seed=ledger.get("fam2_c5_cond", fold_idx, an),
                )
                c5_fut = run_c5_self_access_battery(
                    SELF_M, BASE_M, YF, EP,
                    lags=C5_LAGS, n_folds=C5_N_FOLDS, n_perm=C5_N_PERM,
                    min_shift=C5_MIN_SHIFT, min_dr2=C5_MIN_DR2, seed=ledger.get("fam2_c5_fut", fold_idx, an),
                )
                dR2_cond_for_cogate = float(c5_cond["dR2"])

                # Genuine live out-of-fold closed-loop C5(b) steering -> real 50,257-word surprisal shift
                c5b_r = _eval_live_oof_c5b_steering(
                    SELF_M, Y0, Y_CLN, EP, stride_mask_all, pkg["self_basis"],
                    is_active_motor=is_active_motor,
                    seed_null=ledger.get("fam2_c5b_null", fold_idx, an),
                )

                f2[an]["c5_active44_dr2"].append(float(c5_a44["dR2"]))
                f2[an]["c5_active44_r2_full"].append(float(c5_a44["R2_full"]))
                f2[an]["c5_active44_r2_base"].append(float(c5_a44["R2_base"]))
                f2[an]["c5_active44_pass"].append(1.0 if c5_a44["pass_a"] else 0.0)
                f2[an]["c5_cond_dr2"].append(float(c5_cond["dR2"]))
                f2[an]["c5_cond_r2_full"].append(float(c5_cond["R2_full"]))
                f2[an]["c5_cond_r2_base"].append(float(c5_cond["R2_base"]))
                f2[an]["c5_cond_pass"].append(1.0 if c5_cond["pass_a"] else 0.0)
                f2[an]["c5_cond_fut_dr2"].append(float(c5_fut["dR2"]))
                f2[an]["c5_cond_fut_pass"].append(1.0 if c5_fut["pass_a"] else 0.0)
                f2[an]["c5b_eff_w"].append(c5b_r["c5b_eff_w"])
                f2[an]["c5b_mean_null"].append(c5b_r["c5b_mean_null"])
                f2[an]["c5b_excess"].append(c5b_r["c5b_excess"])
                f2[an]["c5b_z"].append(c5b_r["c5b_z"])
                f2[an]["c5b_dfire_w"].append(c5b_r["c5b_dfire_w"])

            mean_s = float(np.mean(Y0))
            mean_tp = float(np.mean(TP))
            g_hol = float(c3b["goldilocks_holonomy_closure_index"])
            cog_idx = float(max(0.0, dR2_cond_for_cogate) * g_hol * mean_tp)

            f3[an]["mouth_50k_surp"].append(mean_s)
            f3[an]["mouth_50k_neg_surp"].append(-mean_s)
            f3[an]["mouth_50k_true_prob"].append(mean_tp)
            f3[an]["mouth_50k_entropy"].append(float(np.mean(ENT)))
            f3[an]["mouth_50k_acc"].append(float(np.mean(ACC)))
            f3[an]["c3b_comm_holonomy"].append(float(c3b["mean_comm_holonomy"]))
            f3[an]["c3b_identity_loop_closure"].append(float(c3b["mean_identity_loop_closure"]))
            f3[an]["c3b_goldilocks_index"].append(g_hol)
            f3[an]["cogated_index"].append(cog_idx)
            f3[an]["c3p_k_hat"].append(float(c3p_r["K_hat"]))
            f3[an]["c3p_spearman"].append(float(c3p_r["spearman"]))
            f3[an]["c1_real_h1"].append(float(c1_r["mean_real_h1"]))
            f3[an]["c1_ratio_to_p95"].append(float(c1_r["mean_ratio_to_p95"]))
            f3[an]["c1_pass"].append(1.0 if c1_r["pass"] else 0.0)
            f3[an]["c2_nonzero_winding"].append(float(np.mean(c2_nz_l)))
            f3[an]["c2_n_segments"].append(float(np.mean(c2_seg_l)))
            f3[an]["c2_pass"].append(float(np.mean(c2_p_l)))
            f3[an]["c3a_fisher_angle"].append(float(np.mean(c3a_a_l)) if c3a_a_l else 0.0)
            f3[an]["c3a_diam"].append(float(np.mean(c3a_d_l)) if c3a_d_l else 0.0)
            f3[an]["c4_adj_alignment"].append(float(np.mean(c4_adj_l)))
            f3[an]["c4_pass_i"].append(float(np.mean(c4_p_l)))
            f3[an]["c4_pas_mean"].append(float(np.mean(c4_pas_l)))
            f3[an]["c4_chi"].append(float(c4_chi_r["susceptibility_chi"]))

    return {
        "fold_idx": int(fold_idx),
        "wall_s": round(time.perf_counter() - t_f, 1),
        "f1": f1,
        "f1_o256": f1_o256,
        "f1_o256_samples": f1_o256_samples,
        "f2": f2,
        "f3": f3,
        "inv": inv,
        "rec_aud": rec_aud,
        "measured_vocab_sizes": sorted(measured_vocab_sizes),
        "ledger_used": dict(ledger.used),
        "ledger_n_draws": int(ledger.n_draws),
    }


def _init_fold_worker(mode_tag: str, step_keys: np.ndarray, burnin_keys: np.ndarray) -> None:
    Z_cc, tok, _ = load_50k_atlas_and_tokenizer()
    lut = build_token_lut(tok)
    embed_cc = make_cc_embedder(Z_cc, tok)
    emb_lut = {
        txt: _unit_vec(embed_cc(txt))
        for txt in (
            [t for t, _ in exp15.PROSE_D4_OPS]
            + list(exp15.PROSE_FILLERS_TRAIN)
            + [t for t, _ in exp15.PROSE_D4_TEST_PARA]
            + list(exp15.PROSE_FILLERS_TEST)
        )
    }
    _WORKER_CTX["mode_tag"] = mode_tag
    _WORKER_CTX["Z_cc"] = Z_cc
    _WORKER_CTX["tok"] = tok
    _WORKER_CTX["lut"] = lut
    _WORKER_CTX["embed_cc"] = embed_cc
    _WORKER_CTX["emb_lut"] = emb_lut
    _WORKER_CTX["step_keys"] = step_keys
    _WORKER_CTX["burnin_keys"] = burnin_keys


def _run_fold_in_worker(fold_idx: int) -> Dict[str, Any]:
    return _execute_single_fold(
        fold_idx,
        _WORKER_CTX["mode_tag"],
        _WORKER_CTX["Z_cc"],
        _WORKER_CTX["tok"],
        _WORKER_CTX["lut"],
        _WORKER_CTX["embed_cc"],
        _WORKER_CTX["emb_lut"],
        _WORKER_CTX["step_keys"],
        _WORKER_CTX["burnin_keys"],
    )


def run_all_3_families(
    Z_cc: np.ndarray,
    tok: Tokenizer,
    lut: Dict[str, Any],
    embed_cc: Callable[[str], np.ndarray],
    ledger: SeedLedger,
    *,
    n_folds: int,
    n_workers: int = 1,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    all_keys = _build_orthogonal_step_keys(STEPS_PER_EP + BURNIN_REGS, AMBIENT_DIM, seed=ledger.get("step_keys"))
    step_keys = all_keys[:STEPS_PER_EP]
    burnin_keys = all_keys[STEPS_PER_EP:]
    emb_lut = {
        txt: _unit_vec(embed_cc(txt))
        for txt in (
            [t for t, _ in exp15.PROSE_D4_OPS]
            + list(exp15.PROSE_FILLERS_TRAIN)
            + [t for t, _ in exp15.PROSE_D4_TEST_PARA]
            + list(exp15.PROSE_FILLERS_TEST)
        )
    }

    def _log_fold(fr: Dict[str, Any]) -> None:
        fid = fr["fold_idx"]
        f1_r, f1o_r, f2_r = fr["f1"], fr["f1_o256"], fr["f2"]
        print(
            f"  [Fold {fid + 1:02d}/{n_folds:02d}] {fr['wall_s']:.1f}s | "
            f"F1 spk_acc: Refl={100*f1_r['reflexive_closed']['spk_50k_acc'][0]:.1f}% "
            f"Sham={100*f1_r['sham_feedback']['spk_50k_acc'][0]:.1f}% "
            f"Pass={100*f1_r['passive_open']['spk_50k_acc'][0]:.1f}% "
            f"(PassAUROC={f1_r['passive_open']['auroc_high_err'][0]:.2f}) | "
            f"O256 comp: NA={100*f1o_r['o256_na']['comp_exact'][0]:.1f}% "
            f"AB={100*f1o_r['o256_ab']['comp_exact'][0]:.1f}% | "
            f"F2 dR2_cond={f2_r['reflexive_closed']['c5_cond_dr2'][0]:+.3f} "
            f"C5b_exc={f2_r['reflexive_closed']['c5b_excess'][0]:+.4f} "
            f"(Sham={f2_r['sham_feedback']['c5b_excess'][0]:+.4f})",
            flush=True,
        )

    fold_results: Dict[int, Dict[str, Any]] = {}
    eff_workers = max(1, min(int(n_workers), int(n_folds)))
    if eff_workers <= 1:
        for fold_idx in range(int(n_folds)):
            fr = _execute_single_fold(
                fold_idx, ledger.mode_tag, Z_cc, tok, lut, embed_cc, emb_lut, step_keys, burnin_keys
            )
            fold_results[fold_idx] = fr
            _log_fold(fr)
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=eff_workers,
            mp_context=ctx,
            initializer=_init_fold_worker,
            initargs=(ledger.mode_tag, step_keys, burnin_keys),
        ) as ex:
            fut_map = {ex.submit(_run_fold_in_worker, fid): fid for fid in range(int(n_folds))}
            for fut in as_completed(fut_map):
                fr = fut.result()
                fold_results[fr["fold_idx"]] = fr
                _log_fold(fr)

    # Deterministic merge in exact fold_idx = 0..n_folds-1 order + global cross-fold SeedLedger collision guard
    f1: Dict[str, Dict[str, List[float]]] = {
        an: {k: [] for k in ("spk_50k_acc", "raw_50k_acc", "spk_50k_surp", "spk_50k_neg_surp", "auroc_high_err", "auroc_strain", "n_cleanups")}
        for an in ARMS_5
    }
    f1_o256: Dict[str, Dict[str, List[float]]] = {
        k: {"live_exact": [], "live_tok_acc": [], "comp_exact": [], "comp_tok_acc": [], "n_live_seen": [], "n_live_comp_heldout": []}
        for k in ("o256_na", "o256_ab", "o256_static")
    }
    f1_o256_samples: List[Dict[str, Any]] = []
    f2: Dict[str, Dict[str, List[float]]] = {
        an: {
            k: []
            for k in (
                "c5_active44_dr2", "c5_active44_r2_full", "c5_active44_r2_base", "c5_active44_pass",
                "c5_cond_dr2", "c5_cond_r2_full", "c5_cond_r2_base", "c5_cond_pass",
                "c5_cond_fut_dr2", "c5_cond_fut_pass",
                "c5b_eff_w", "c5b_mean_null", "c5b_excess", "c5b_z", "c5b_dfire_w",
            )
        }
        for an in ARMS_5
    }
    f3: Dict[str, Dict[str, List[float]]] = {
        an: {
            k: []
            for k in (
                "mouth_50k_surp", "mouth_50k_neg_surp", "mouth_50k_true_prob", "mouth_50k_entropy", "mouth_50k_acc",
                "c3b_comm_holonomy", "c3b_identity_loop_closure", "c3b_goldilocks_index",
                "cogated_index",
                "c3p_k_hat", "c3p_spearman",
                "c1_real_h1", "c1_ratio_to_p95", "c1_pass",
                "c2_nonzero_winding", "c2_n_segments", "c2_pass",
                "c3a_fisher_angle", "c3a_diam",
                "c4_adj_alignment", "c4_pass_i", "c4_pas_mean", "c4_chi",
            )
        }
        for an in ARMS_6
    }
    inv = _empty_inv_dict()
    rec_aud = _empty_rec_aud_dict()
    measured_vocab_sizes: set[int] = set()

    for fid in range(int(n_folds)):
        fr = fold_results[fid]
        for sd_int, lbl in fr["ledger_used"].items():
            if sd_int in ledger.used and ledger.used[sd_int] != lbl:
                raise RuntimeError(f"Cross-fold seed collision between {ledger.used[sd_int]} and {lbl}: {sd_int}")
            ledger.used[sd_int] = lbl
        ledger.n_draws += int(fr["ledger_n_draws"])
        for k, v in fr["inv"].items():
            inv[k] = max(inv[k], float(v))
        for k, v in fr["rec_aud"].items():
            rec_aud[k] += int(v)
        measured_vocab_sizes.update(int(v) for v in fr["measured_vocab_sizes"])
        for an in ARMS_5:
            for k, vals in fr["f1"][an].items():
                f1[an][k].extend(vals)
            for k, vals in fr["f2"][an].items():
                f2[an][k].extend(vals)
        for mk in ("o256_na", "o256_ab", "o256_static"):
            for k, vals in fr["f1_o256"][mk].items():
                f1_o256[mk][k].extend(vals)
        if fid == 0:
            f1_o256_samples = fr["f1_o256_samples"]
        for an in ARMS_6:
            for k, vals in fr["f3"][an].items():
                f3[an][k].extend(vals)

    zeros_f = [0.0] * int(n_folds)
    half_f = [0.5] * int(n_folds)

    # ---- Family 1 Holm-3 Hypotheses ----
    h1a = exp15.combine_iut({
        "acc_vs_passive": exp15.exact_paired_wilcoxon(f1["reflexive_closed"]["spk_50k_acc"], f1["passive_open"]["spk_50k_acc"], seed=ledger.get("w", "h1a_acc_p")),
        "acc_vs_sham": exp15.exact_paired_wilcoxon(f1["reflexive_closed"]["spk_50k_acc"], f1["sham_feedback"]["spk_50k_acc"], seed=ledger.get("w", "h1a_acc_s")),
        "acc_vs_abelian": exp15.exact_paired_wilcoxon(f1["reflexive_closed"]["spk_50k_acc"], f1["abelian_reflexive"]["spk_50k_acc"], seed=ledger.get("w", "h1a_acc_a")),
        "acc_vs_random": exp15.exact_paired_wilcoxon(f1["reflexive_closed"]["spk_50k_acc"], f1["random_haar_reflexive"]["spk_50k_acc"], seed=ledger.get("w", "h1a_acc_r")),
        "surp_vs_passive": exp15.exact_paired_wilcoxon(f1["reflexive_closed"]["spk_50k_neg_surp"], f1["passive_open"]["spk_50k_neg_surp"], seed=ledger.get("w", "h1a_surp_p")),
        "surp_vs_sham": exp15.exact_paired_wilcoxon(f1["reflexive_closed"]["spk_50k_neg_surp"], f1["sham_feedback"]["spk_50k_neg_surp"], seed=ledger.get("w", "h1a_surp_s")),
        "surp_vs_abelian": exp15.exact_paired_wilcoxon(f1["reflexive_closed"]["spk_50k_neg_surp"], f1["abelian_reflexive"]["spk_50k_neg_surp"], seed=ledger.get("w", "h1a_surp_a")),
        "surp_vs_random": exp15.exact_paired_wilcoxon(f1["reflexive_closed"]["spk_50k_neg_surp"], f1["random_haar_reflexive"]["spk_50k_neg_surp"], seed=ledger.get("w", "h1a_surp_r")),
    })
    h1b = exp15.combine_iut({
        "auroc_gt_050": exp15.exact_paired_wilcoxon(f1["reflexive_closed"]["auroc_high_err"], half_f, seed=ledger.get("w", "h1b_05")),
        "auroc_vs_sham": exp15.exact_paired_wilcoxon(f1["reflexive_closed"]["auroc_high_err"], f1["sham_feedback"]["auroc_high_err"], seed=ledger.get("w", "h1b_s")),
        "auroc_vs_abelian": exp15.exact_paired_wilcoxon(f1["reflexive_closed"]["auroc_high_err"], f1["abelian_reflexive"]["auroc_high_err"], seed=ledger.get("w", "h1b_a")),
        "auroc_vs_random": exp15.exact_paired_wilcoxon(f1["reflexive_closed"]["auroc_high_err"], f1["random_haar_reflexive"]["auroc_high_err"], seed=ledger.get("w", "h1b_r")),
    })
    h1c = exp15.combine_iut({
        "live_o256_vs_abelian": exp15.exact_paired_wilcoxon(f1_o256["o256_na"]["live_exact"], f1_o256["o256_ab"]["live_exact"], seed=ledger.get("w", "h1c_live_ab")),
        "comp_o256_vs_abelian": exp15.exact_paired_wilcoxon(f1_o256["o256_na"]["comp_exact"], f1_o256["o256_ab"]["comp_exact"], seed=ledger.get("w", "h1c_comp_ab")),
    })
    fam1_holm3 = exp15.apply_holm_directional({
        "H1a_adaptive_self_repair_beats_passive_sham_abelian_random_IUT": h1a,
        "H1b_label_free_metacognitive_auroc_beats_chance_and_controls_IUT": h1b,
        "H1c_o256_live_autoregressive_50k_speech_beats_matched_shrunk_abelian_IUT": h1c,
    })

    # ---- Family 2 Holm-3 Hypotheses ----
    h2a = exp15.combine_iut({
        "active44_gt_zero": exp15.exact_paired_wilcoxon(f2["reflexive_closed"]["c5_active44_dr2"], zeros_f, seed=ledger.get("w", "h2a_0")),
        "active44_vs_passive": exp15.exact_paired_wilcoxon(f2["reflexive_closed"]["c5_active44_dr2"], f2["passive_open"]["c5_active44_dr2"], seed=ledger.get("w", "h2a_p")),
        "active44_vs_sham": exp15.exact_paired_wilcoxon(f2["reflexive_closed"]["c5_active44_dr2"], f2["sham_feedback"]["c5_active44_dr2"], seed=ledger.get("w", "h2a_s")),
        "active44_vs_abelian": exp15.exact_paired_wilcoxon(f2["reflexive_closed"]["c5_active44_dr2"], f2["abelian_reflexive"]["c5_active44_dr2"], seed=ledger.get("w", "h2a_a")),
        "active44_vs_random": exp15.exact_paired_wilcoxon(f2["reflexive_closed"]["c5_active44_dr2"], f2["random_haar_reflexive"]["c5_active44_dr2"], seed=ledger.get("w", "h2a_r")),
    })
    h2b = exp15.combine_iut({
        "cond_gt_zero": exp15.exact_paired_wilcoxon(f2["reflexive_closed"]["c5_cond_dr2"], zeros_f, seed=ledger.get("w", "h2b_0")),
        "cond_vs_passive": exp15.exact_paired_wilcoxon(f2["reflexive_closed"]["c5_cond_dr2"], f2["passive_open"]["c5_cond_dr2"], seed=ledger.get("w", "h2b_p")),
        "cond_vs_sham": exp15.exact_paired_wilcoxon(f2["reflexive_closed"]["c5_cond_dr2"], f2["sham_feedback"]["c5_cond_dr2"], seed=ledger.get("w", "h2b_s")),
        "cond_vs_abelian": exp15.exact_paired_wilcoxon(f2["reflexive_closed"]["c5_cond_dr2"], f2["abelian_reflexive"]["c5_cond_dr2"], seed=ledger.get("w", "h2b_a")),
        "cond_vs_random": exp15.exact_paired_wilcoxon(f2["reflexive_closed"]["c5_cond_dr2"], f2["random_haar_reflexive"]["c5_cond_dr2"], seed=ledger.get("w", "h2b_r")),
    })
    h2c = exp15.combine_iut({
        "steer_gt_zero": exp15.exact_paired_wilcoxon(f2["reflexive_closed"]["c5b_excess"], zeros_f, seed=ledger.get("w", "h2c_0")),
        "steer_vs_sham": exp15.exact_paired_wilcoxon(f2["reflexive_closed"]["c5b_excess"], f2["sham_feedback"]["c5b_excess"], seed=ledger.get("w", "h2c_s")),
        "steer_vs_abelian": exp15.exact_paired_wilcoxon(f2["reflexive_closed"]["c5b_excess"], f2["abelian_reflexive"]["c5b_excess"], seed=ledger.get("w", "h2c_a")),
        "steer_vs_random": exp15.exact_paired_wilcoxon(f2["reflexive_closed"]["c5b_excess"], f2["random_haar_reflexive"]["c5b_excess"], seed=ledger.get("w", "h2c_r")),
    })
    fam2_holm3 = exp15.apply_holm_directional({
        "H2a_canonical_active44_c5_dr2_beats_zero_and_all4_controls_IUT": h2a,
        "H2b_conditional_self_beyond_world_c5_dr2_beats_zero_and_all4_controls_IUT": h2b,
        "H2c_live_oof_closed_loop_c5b_50k_surprisal_steering_beats_zero_and_active_controls_IUT": h2c,
    })

    # ---- Family 3 Holm-3 Hypotheses ----
    h3a = exp15.combine_iut({
        "ghol_vs_random": exp15.exact_paired_wilcoxon(f3["reflexive_closed"]["c3b_goldilocks_index"], f3["random_haar_reflexive"]["c3b_goldilocks_index"], seed=ledger.get("w", "h3a_g")),
        "closure_vs_random": exp15.exact_paired_wilcoxon(f3["reflexive_closed"]["c3b_identity_loop_closure"], f3["random_haar_reflexive"]["c3b_identity_loop_closure"], seed=ledger.get("w", "h3a_c")),
    })
    mean_refl_closure = float(np.mean(f3["reflexive_closed"]["c3b_identity_loop_closure"]))
    h3a["mean_reflexive_closure"] = mean_refl_closure
    h3a["closure_ge_090_gate"] = bool(mean_refl_closure >= 0.90)
    h3a["favorable_direction"] = bool(h3a["favorable_direction"] and h3a["closure_ge_090_gate"])

    h3b = exp15.combine_iut({
        "surp_vs_abelian": exp15.exact_paired_wilcoxon(f3["reflexive_closed"]["mouth_50k_neg_surp"], f3["abelian_reflexive"]["mouth_50k_neg_surp"], seed=ledger.get("w", "h3b_a")),
        "surp_vs_random": exp15.exact_paired_wilcoxon(f3["reflexive_closed"]["mouth_50k_neg_surp"], f3["random_haar_reflexive"]["mouth_50k_neg_surp"], seed=ledger.get("w", "h3b_r")),
        "surp_vs_empty": exp15.exact_paired_wilcoxon(f3["reflexive_closed"]["mouth_50k_neg_surp"], f3["before_empty"]["mouth_50k_neg_surp"], seed=ledger.get("w", "h3b_e")),
    })
    # H3c excludes algebraically-zero Abelian (G_hol=0) & Before_Empty (reported separately, consistent with H3a/H2c)
    h3c = exp15.combine_iut({
        "cogated_gt_zero": exp15.exact_paired_wilcoxon(f3["reflexive_closed"]["cogated_index"], zeros_f, seed=ledger.get("w", "h3c_0")),
        "cogated_vs_passive": exp15.exact_paired_wilcoxon(f3["reflexive_closed"]["cogated_index"], f3["passive_open"]["cogated_index"], seed=ledger.get("w", "h3c_p")),
        "cogated_vs_sham": exp15.exact_paired_wilcoxon(f3["reflexive_closed"]["cogated_index"], f3["sham_feedback"]["cogated_index"], seed=ledger.get("w", "h3c_s")),
        "cogated_vs_random": exp15.exact_paired_wilcoxon(f3["reflexive_closed"]["cogated_index"], f3["random_haar_reflexive"]["cogated_index"], seed=ledger.get("w", "h3c_r")),
    })
    fam3_holm3 = exp15.apply_holm_directional({
        "H3a_nonabelian_c3b_holonomy_and_closure_preserved_vs_random_IUT": h3a,
        "H3b_full50k_grounding_preserved_vs_abelian_random_empty_IUT": h3b,
        "H3c_cogated_c5_holonomy_grounding_defeats_zero_and_non_zero_controls_IUT": h3c,
    })

    def _means_dict(d: Dict[str, Dict[str, List[float]]]) -> Dict[str, Dict[str, float]]:
        return {arm: {k: float(np.mean(v)) for k, v in md.items()} for arm, md in d.items()}

    refl_cln_mean = float(np.mean(f1["reflexive_closed"]["n_cleanups"]))
    sham_cln_mean = float(np.mean(f1["sham_feedback"]["n_cleanups"]))
    sham_budget_rel_diff = abs(refl_cln_mean - sham_cln_mean) / max(refl_cln_mean, 1.0)

    aux_rec_races = (
        rec_aud["aux_train_mouth_recall_races"]
        + rec_aud["aux_o256_train_recall_races"]
        + rec_aud["aux_fam3_c4_recall_races"]
    )
    aux_rec_1lit = (
        rec_aud["aux_train_mouth_recall_1lit"]
        + rec_aud["aux_o256_train_recall_1lit"]
        + rec_aud["aux_fam3_c4_recall_1lit"]
    )
    aux_cu_races = rec_aud["aux_o256_train_cleanup_races"] + rec_aud["aux_fam2_c5b_cleanup_races"]
    aux_cu_1lit = rec_aud["aux_o256_train_cleanup_1lit"] + rec_aud["aux_fam2_c5b_cleanup_1lit"]

    return {
        "wall_s": round(time.perf_counter() - t0, 2),
        "n_folds": int(n_folds),
        "measured_scored_vocab_sizes": sorted(measured_vocab_sizes),
        "invariants": inv,
        "oscillator_audit": {
            **rec_aud,
            "fam1_recall_single_lit_rate": float(rec_aud["fam1_recall_1lit"] / max(1, rec_aud["fam1_recall_races"])),
            "fam1_cleanup_single_lit_rate": float(rec_aud["fam1_cleanup_1lit"] / max(1, rec_aud["fam1_cleanup_races"])),
            "fam2_recall_single_lit_rate": float(rec_aud["fam2_recall_1lit"] / max(1, rec_aud["fam2_recall_races"])),
            "aux_recall_single_lit_rate": float(aux_rec_1lit / max(1, aux_rec_races)),
            "aux_cleanup_single_lit_rate": float(aux_cu_1lit / max(1, aux_cu_races)),
            "fam1_refl_mean_cleanups_per_fold": refl_cln_mean,
            "fam1_sham_mean_cleanups_per_fold": sham_cln_mean,
            "fam1_sham_budget_rel_diff": float(sham_budget_rel_diff),
        },
        "family1_ecological_and_multitoken": {
            "means": _means_dict(f1),
            "fold_metrics": f1,
            "o256_means": _means_dict(f1_o256),
            "o256_fold_metrics": f1_o256,
            "o256_fold0_samples": f1_o256_samples,
            "holm3": fam1_holm3,
        },
        "family2_controlled_c5_and_steering": {
            "means": _means_dict(f2),
            "fold_metrics": f2,
            "holm3": fam2_holm3,
        },
        "family3_cogated_goc_and_c3_prime": {
            "means": _means_dict(f3),
            "fold_metrics": f3,
            "holm3": fam3_holm3,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-NEXT-18 v1.1.0 Reflexive SO(12) C5 + 100%-Live O(256) Mouth")
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true", help="2-fold smoke run on strictly disjoint dry_run_v18 namespace")
    g.add_argument("--confirmatory", action="store_true", help="20-fold strictly blind confirmatory run")
    parser.add_argument("--workers", type=int, default=1, help="Parallel CPU fold workers (deterministic merge; default 1)")
    args = parser.parse_args()

    t_start = time.perf_counter()
    mode_tag = DRY_RUN_MODE_TAG if args.dry_run else CONFIRMATORY_MODE_TAG
    n_folds = 2 if args.dry_run else 20

    # Verify zero ML imports
    forbidden_ml = ("torch", "mlx", "transformers", "sklearn", "tensorflow", "jax")
    ml_loaded = {m: (m in sys.modules) for m in forbidden_ml}
    zero_ml = not any(ml_loaded.values())

    git_pm_pre = git_info(REPO_ROOT)
    git_fnd_pre = git_info(FOUNDATION_ROOT)
    fnd_status_pre = subprocess.check_output(["git", "-C", str(FOUNDATION_ROOT), "status", "--porcelain"], text=True)

    # Seed disjointness & expanded AST zero-argmax audit
    disj = verify_seed_disjointness()
    ast_aud = audit_zero_argmax_ast()
    if not ast_aud["pass"]:
        raise RuntimeError(f"Zero-argmax AST audit failed: {ast_aud['violations']}")

    # Load 50K atlas & verify all upstream SHA-256 locks
    Z_cc, tok, atlas_locks = load_50k_atlas_and_tokenizer()
    lut = build_token_lut(tok)
    embed_cc = make_cc_embedder(Z_cc, tok)

    sha_locks = {
        "preregistration_md": sha256_file(PREREG_PATH),
        "bench_py": sha256_file(Path(__file__).resolve()),
        "reflexive_self_monitoring_py": sha256_file(REPO_ROOT / "zero_nn" / "reflexive_self_monitoring.py"),
        "goc_battery_and_mouth_py": sha256_file(REPO_ROOT / "zero_nn" / "goc_battery_and_mouth.py"),
        "living_mind_organ_transplant_py": sha256_file(REPO_ROOT / "zero_nn" / "living_mind_organ_transplant.py"),
        "d433_body_py": sha256_file(D433_DIR / "d433_body.py"),
        "d433_data_py": sha256_file(D433_DIR / "d433_data.py"),
        **atlas_locks,
    }
    pin_checks: Dict[str, bool] = {}
    for k, pref in PINNED_SHA256_PREFIXES.items():
        ok_p = sha_locks[k].startswith(pref)
        pin_checks[k] = ok_p
        if not ok_p:
            raise RuntimeError(f"Upstream SHA-256 pin mismatch for {k}: got {sha_locks[k][:16]}, expected {pref}")

    ledger = SeedLedger(mode_tag)
    print(f"=== EXP-NEXT-18 v1.1.0 ({mode_tag}, n_folds={n_folds}, zero_nn={ZERO_NN_VERSION}) ===", flush=True)
    print("[0] Running all 5 matched-dimension GoC pre-flight calibration rulers...", flush=True)
    rulers = run_all_5_preflight_rulers(ledger)
    print(
        f"    Rulers ({rulers['wall_s']}s): C1'={rulers['c1_prime']['ruler_passed']} "
        f"(pos={rulers['c1_prime']['positive_planted_circle']['n_exceeds']}/{C1_N_REP}, "
        f"neg={rulers['c1_prime']['negative_powerlaw_gaussian']['n_exceeds']}/{C1_N_REP}) | "
        f"C2={rulers['c2_looping']['ruler_passed']} | C3a={rulers['c3a_fisher']['ruler_passed']} | "
        f"C3'_intrinsic={rulers['c3_prime_intrinsic']['ruler_passed']} "
        f"(S2 K={rulers['c3_prime_intrinsic']['sphere_S2']['K_hat']:.3f}, "
        f"plane={rulers['c3_prime_intrinsic']['plane_R2']['K_hat']:.3f}, "
        f"cyl={rulers['c3_prime_intrinsic']['cylinder']['K_hat']:.3f}, "
        f"T2={rulers['c3_prime_intrinsic']['clifford_T2']['K_hat']:.3f}) | "
        f"C5={rulers['c5_self_access']['ruler_passed']} (pos_dR2={rulers['c5_self_access']['pos_dR2']:+.3f})",
        flush=True,
    )
    if not rulers["all_5_of_5_passed"]:
        raise RuntimeError("One or more pre-flight GoC calibration rulers failed!")

    print(f"[1-3] Running all 3 families across {n_folds} strictly blind folds (workers={args.workers})...", flush=True)
    res_fams = run_all_3_families(Z_cc, tok, lut, embed_cc, ledger, n_folds=n_folds, n_workers=int(args.workers))

    # End-of-run 100% runtime SeedLedger coverage check
    enum_this = enumerate_mode_seeds(mode_tag, n_folds)
    unenumerated = set(ledger.used.keys()) - enum_this
    disj["runtime_unique_seeds"] = len(ledger.used)
    disj["runtime_unenumerated_count"] = len(unenumerated)
    disj["runtime_subset_verified"] = len(unenumerated) == 0
    if unenumerated:
        bad_labels = [ledger.used[sd] for sd in sorted(unenumerated)[:10]]
        raise RuntimeError(f"Found {len(unenumerated)} unenumerated runtime seeds: {bad_labels}")

    git_pm_post = git_info(REPO_ROOT)
    fnd_status_post = subprocess.check_output(["git", "-C", str(FOUNDATION_ROOT), "status", "--porcelain"], text=True)
    zero_writes_fnd = fnd_status_pre == fnd_status_post

    inv = res_fams["invariants"]
    oa = res_fams["oscillator_audit"]
    audits = {
        "zero_ml_imports": zero_ml,
        "git_clean_platonic_manifolds": (not git_pm_pre["dirty"] and not git_pm_post["dirty"]) if args.confirmatory else True,
        "seed_disjointness_and_100pct_runtime_ledger_coverage_verified": bool(
            disj["all_disjoint"] and disj["runtime_subset_verified"] and ledger.n_draws > 0
        ),
        "all_upstream_sha_locks_verified": all(pin_checks.values()) and all(bool(v) for v in sha_locks.values()),
        "zero_writes_to_foundation": zero_writes_fnd,
        "zero_argmax_in_physical_coherence_c0_cleanup_helpers_and_d433_full_file_ast": bool(ast_aud["pass"]),
        "all_5_of_5_calibration_rulers_passed": bool(rulers["all_5_of_5_passed"]),
        "world_so32_orth_err_lt_1e13": bool(inv["max_world_orth_err"] < 1e-13),
        "world_so32_det_err_lt_1e13": bool(inv["max_world_det_err"] < 1e-13),
        "self_so12_orth_err_lt_1e13": bool(inv["max_self_orth_err"] < 1e-13),
        "self_so12_det_err_lt_1e13": bool(inv["max_self_det_err"] < 1e-13),
        "noether_norm_err_lt_1e13": bool(inv["max_noether_norm_err"] < 1e-13),
        "world_abelian_comm_lt_1e13_and_o256_lt_1e12": bool(
            inv["max_world_abelian_comm"] < 1e-13 and inv["max_o256_abelian_comm"] < 1e-12
        ),
        "centered_orbit_mean_norm_lt_1e4": bool(inv["max_orbit_mean_norm"] < 1e-4),
        "o256_mouth_orth_err_lt_1e12": bool(inv["max_o256_orth_err"] < 1e-12),
        "fam1_recall_single_lit_ge_099": bool(oa["fam1_recall_single_lit_rate"] >= 0.99),
        "fam1_cleanup_single_lit_ge_099": bool(oa["fam1_cleanup_single_lit_rate"] >= 0.99),
        "fam1_sham_cleanup_budget_matched_within_5pct": bool(oa["fam1_sham_budget_rel_diff"] <= 0.05),
        "fam2_recall_single_lit_ge_099": bool(oa["fam2_recall_single_lit_rate"] >= 0.99),
        "all_auxiliary_oscillator_single_lit_ge_099": bool(
            oa["aux_recall_single_lit_rate"] >= 0.99 and oa["aux_cleanup_single_lit_rate"] >= 0.99
        ),
        "full_50257_vocab_measured_across_all_3_families": res_fams["measured_scored_vocab_sizes"] == [50257],
    }

    all_holm = {
        **res_fams["family1_ecological_and_multitoken"]["holm3"],
        **res_fams["family2_controlled_c5_and_steering"]["holm3"],
        **res_fams["family3_cogated_goc_and_c3_prime"]["holm3"],
    }
    n_pass_h = sum(1 for v in all_holm.values() if v["passed"])
    n_pass_aud = sum(1 for v in audits.values() if v)

    payload = {
        "experiment": "EXP-NEXT-18",
        "conv_id": "CONV-024",
        "version": "1.1.0",
        "mode": mode_tag,
        "zero_nn_version": ZERO_NN_VERSION,
        "total_wall_s": round(time.perf_counter() - t_start, 2),
        "git_platonic_manifolds_pre": git_pm_pre,
        "git_platonic_manifolds_post": git_pm_post,
        "git_foundation_head": git_fnd_pre["head"],
        "ml_imports_loaded": ml_loaded,
        "seed_disjointness": disj,
        "runtime_seed_draws": ledger.n_draws,
        "ast_zero_argmax_audit": ast_aud,
        "sha256_locks": sha_locks,
        "pin_checks": pin_checks,
        "preflight_rulers": rulers,
        "invariants": inv,
        "oscillator_audit": oa,
        "measured_scored_vocab_sizes": res_fams["measured_scored_vocab_sizes"],
        "family1_ecological_and_multitoken": res_fams["family1_ecological_and_multitoken"],
        "family2_controlled_c5_and_steering": res_fams["family2_controlled_c5_and_steering"],
        "family3_cogated_goc_and_c3_prime": res_fams["family3_cogated_goc_and_c3_prime"],
        "mandatory_audits": audits,
        "summary": {
            "hypotheses_passed": n_pass_h,
            "hypotheses_total": len(all_holm),
            "mandatory_audits_passed": n_pass_aud,
            "mandatory_audits_total": len(audits),
        },
    }

    if args.dry_run:
        RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RECEIPTS_DIR / "exp_next_18_v11_dry_run.json"
    else:
        RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
        out_path = RESULTS_JSON
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n=== EXP-NEXT-18 v1.1.0 COMPLETE ({mode_tag}, {payload['total_wall_s']}s) ===", flush=True)
    print(f"    Audits: {n_pass_aud}/{len(audits)} PASS | Hypotheses: {n_pass_h}/{len(all_holm)} Holm-3 PASS", flush=True)
    for k, v in audits.items():
        if not v:
            print(f"    [AUDIT FAIL] {k}", flush=True)
    for hk, hv in all_holm.items():
        print(
            f"    [{'PASS' if hv['passed'] else 'FAIL'}] {hk}: "
            f"p_raw={hv['p_raw']:.6g}, p_holm={hv['p_holm']:.6g}, fav={hv['favorable_direction']}",
            flush=True,
        )
    print(f"    Receipt saved -> {out_path}", flush=True)
    if n_pass_aud != len(audits):
        sys.exit(2)


if __name__ == "__main__":
    main()
