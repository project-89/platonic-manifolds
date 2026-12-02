#!/usr/bin/env python3
"""
Pure-Physics CPU64 Confirmatory Benchmark for `EXP-NEXT-17` (`CONV-023`, v2.1.0):
Closed-Loop `50,257`-Word `Organ 4` Open-Vocabulary English Mouth & Ruler-Calibrated
`Geometry-of-Consciousness` (`C1'–C5`) Living Mind Organ-Transplant Battery.

Strict Zero-AI / Zero-NN / Pure Physics & Geometry:
  - ZERO PyTorch / MLX / JAX / Transformers / scikit-learn / ripser (`zero_ml_imports == True`).
  - Strictly READ-ONLY import of `Foundation`'s calibrated `d433_body.py` (`LivingMindS2Body`,
    `MetriplecticGaugeWire`, `S2BodyConfig`) — ZERO writes and ZERO new `__pycache__` anywhere in
    `../foundation/` (verified via `git status` + `lm_core` recursive snapshot + SHA-256 pins).
  - Strictly ZERO test candidate lists at Mouth decoding across ALL 3 families (every scoring call
    measures `scored_vocab_size == 50,257` directly from the returned score/probability array).
  - Strictly per-arm train-only analytical `50,257`-word Mouths (`fit_analytical_organ4_mouth`)
    across ALL 3 families — no control arm is handicapped by sharing the transplanted arm's Mouth.
  - Strictly ZERO `argmax`/`amax`/`argsort`/`sort`/`getattr` across `physical_c0_internal_cleanup`
    AND the entire 1,612-line `d433_body.py` file (full-file read-only AST verification).
  - Strictly collision-free SHA-256 keyed seed derivation (`derive_seed`) with machine-checked
    pre-flight `verify_seed_disjointness()` asserting zero internal reuse, zero dry-run/confirmatory
    overlap, and zero overlap with legacy `[0, 99999]` additive seed blocks.
  - Pre-loaded `2` orthogonal burn-in registers in Family 3 living episodes so step `0` achieves
    clean single-lit recall and `Before_Empty` stays genuinely frozen (`center_renorm` guard active).
  - Strictly 9 non-tautological, genuinely falsifiable confirmatory hypotheses (3 Holm-3 families);
    algebraic identities (`Before_Empty = 0`, `Abelian < 1e-13`) and secondary `GoC` diagnostics
    (`C1'`, `C2`, `C3a`, `C3'`, `C4`, `C5-T2`, `C5b`) are reported candidly without spin.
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
import textwrap
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
from tokenizers import Tokenizer

# Portable paths strictly relative to platonic-manifolds & sibling foundation (read-only)
SCRIPT_DIR = Path(__file__).resolve().parent
PM_ROOT = SCRIPT_DIR.parents[1]
CL_ROOT = PM_ROOT.parent
FOUNDATION_ROOT = CL_ROOT / "foundation"
LM_CORE_DIR = FOUNDATION_ROOT / "experiments" / "lm_core"
EXP15_DIR = PM_ROOT / "experiments" / "exp_next_15_multimodel_harvesting"
EXP16_DIR = PM_ROOT / "experiments" / "exp_next_16_stage_s3_living_mind_confirmatory"
EXP16_RESULTS_JSON = PM_ROOT / "results" / "exp_next_16_stage_s3_living_mind_results.json"
D433_DIR = LM_CORE_DIR / "organism" / "studies" / "d433_stage_s1b_s2_metriplectic_dual_task_nonabelian"
PREREG_MD = SCRIPT_DIR / "PREREGISTRATION_EXP_NEXT_17_EXEC.md"
BENCH_PY = SCRIPT_DIR / "bench_exp_next_17_mouth_and_goc.py"
GOC_MOD_PY = PM_ROOT / "zero_nn" / "goc_battery_and_mouth.py"
TRANSPLANT_MOD_PY = PM_ROOT / "zero_nn" / "living_mind_organ_transplant.py"
D433_BODY_PY = D433_DIR / "d433_body.py"
D433_DATA_PY = D433_DIR / "d433_data.py"
CC_ATLAS_NPZ = EXP15_DIR / "cache" / "cc_dirjw_p05_80st_s911.npz"
GPT2_TOK_JSON = EXP15_DIR / "cache" / "gpt2_tokenizer.json"
OUT_JSON_REAL = PM_ROOT / "results" / "exp_next_17_stage_s3_mouth_and_goc_results.json"
OUT_JSON_DRY_V21 = SCRIPT_DIR / "receipts" / "exp_next_17_v21_dry_run.json"

# Tracked upstream SHA-256 prefix pins (verified against disk AND tracked EXP-NEXT-16 JSON)
PINNED_SHA256_PREFIXES: Dict[str, str] = {
    "exp16_results_json": "a36a06ad198d8f88",
    "living_mind_organ_transplant_py": "3e9e51c30c1211a3",
    "d433_body_py": "56193cd21d89214a",
    "d433_data_py": "3bf648353c5540cc",
    "cc_atlas_npz": "6af4d4fe8284c5ab",
    "gpt2_tokenizer_json": "8414cab924d8b9b3",
}


def _snapshot_dir(root: Path) -> Tuple[Tuple[str, int, int], ...]:
    entries: List[Tuple[str, int, int]] = []
    if root.is_dir():
        for p in sorted(root.rglob("*")):
            if p.is_file():
                st = p.stat()
                entries.append((str(p.relative_to(root)), int(st.st_size), int(st.st_mtime_ns)))
    return tuple(entries)


def _git_status_text(repo_dir: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo_dir), "status", "--porcelain"], text=True)


_LM_CORE_SNAPSHOT_BEFORE = _snapshot_dir(LM_CORE_DIR)
_FOUNDATION_GIT_STATUS_BEFORE = _git_status_text(FOUNDATION_ROOT)

for _p in (str(PM_ROOT), str(EXP15_DIR), str(EXP16_DIR), str(D433_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Strictly read-only import of Foundation's calibrated d433 Living Mind body
from d433_body import LivingMindS2Body, MetriplecticGaugeWire, S2BodyConfig  # noqa: E402

import bench_exp_next_15_multimodel_harvesting as exp15  # noqa: E402
import zero_nn  # noqa: E402
from zero_nn.goc_battery_and_mouth import (  # noqa: E402
    calibrate_c1_ruler,
    calibrate_c3_prime_curvature_ruler,
    center_renorm,
    fit_analytical_organ4_mouth,
    loop_fisher_holonomy_angle,
    mouth_full_vocab_distribution_batch,
    pas_sphere_prefix,
    physical_c0_internal_cleanup,
    run_c1_shape_battery,
    run_c2_looping_battery,
    run_c3a_fisher_holonomy_battery,
    run_c3b_gauge_holonomy_and_closure,
    run_c4_poise_battery,
    run_c5_self_access_battery,
    sample_cov_matched_directions,
    speak_organ4_50k_mouth,
)
from zero_nn.living_mind_organ_transplant import (  # noqa: E402
    apply_angular_cue_noise,
    build_train_whitened_timecell_keys,
    embed_o_to_so_ambient,
    embed_vec_to_ambient_sphere,
    harvest_soft_gated_multimodel_bundle,
)
from zero_nn.multimodel_geometric_harvesting import discover_prose_gauge_operators  # noqa: E402
from zero_nn.procrustes_gauge import real_schur_torus_basis  # noqa: E402
from zero_nn.trace_manifold_transfer import fit_abelian_step_bank  # noqa: E402

# Pre-Registered Locked Constants (v2.1.0: SHA-256 keyed collision-free seed namespaces!)
MODE_TAG_CONFIRMATORY = "confirmatory_v21"
MODE_TAG_DRY_RUN = "dry_run_v21"
DONOR_NAMES = ["qwen3_4b", "phi4_mini", "gemma3_4b", "qwen3_06b"]
FIBER_DIM = 24
AMBIENT_DIM = 64
CC_STEPS = 80
SOFT_POWER = 0.5
ABS_COH_FLOOR = 0.30
REL_COH_FLOOR = 0.45
MIN_TAU = 0.01
RECALL_NOISE_DEG = 20.0
MOUTH_RIDGE_LAMBDA = 1e-4
MOUTH_BETA = 12.0
CLEANUP_N_STEPS = 160
CLEANUP_GAP_STEPS = 12
CLEANUP_G_RECALL = 20.0
CLEANUP_MU_RECALL = 0.60
CLEANUP_DRIVE_POWER = 4.0
CLEANUP_WIN_THRESH = 0.80
FAM2_N_FAST_REGISTERS = 32
PROSE_ACTION_NOISE_ETA = 0.25

# Family 3 GoC Living-Mind Oscillator Battery Constants (100% parity with calibration rulers & prereg)
GOC_EPS_PER_FOLD = 6
GOC_STEPS_PER_EP = 60
GOC_BURNIN_REGS = 2  # 2 orthogonal background anchors loaded before step 0 -> 100% step-0 single-lit!
GOC_TRAIN_EPS_PER_FOLD = 20
GOC_TRAIN_STEPS_PER_EP = 6
GOC_FILLER_FRAC = 0.75  # natural i.i.d. narrative prose filler (~15 active ops/60 steps; NO alternating t%2 artifact!)
GOC_BODY_N_STEPS = 90
GOC_BODY_GAP_STEPS = 24
GOC_C1_DIM = 64
GOC_C1_N_POOL = GOC_EPS_PER_FOLD * GOC_STEPS_PER_EP  # 360
GOC_C1_N_SUB = 48
GOC_C1_N_REP = 3
GOC_C1_N_NULL = 10
GOC_C1_MIN_PASS = 2
GOC_C1_AMP_SCALE = 2.0
GOC_C2_MIN_LAG = 5
GOC_C2_Q = 90.0
GOC_C4_SIGMA = 0.05
GOC_C4_N_SHUFFLE = 20
GOC_C5_LAGS = 6
GOC_C5_N_PERM = 25
GOC_C5_STEER_ALPHA = 2.0
GOC_C5_STEER_N_RAND = 12
GOC_C5_STEER_STRIDE = 12  # 30 living steps/fold spanning all 6 episodes (vectorized over all 50,257 words)

LEGACY_SEED_FLOOR = 100_000
FORBIDDEN_ML_MODULES = ("torch", "mlx", "mlx_lm", "transformers", "jax", "sklearn", "tensorflow", "flax", "ripser")


def derive_seed(mode_tag: str, family: str, site: str, *coords: Any) -> int:
    """
    Collision-free deterministic 31-bit integer seed derived via SHA-256 over the full
    `(protocol, mode_tag, family, site, *coords)` tuple, mapped strictly above `LEGACY_SEED_FLOOR`
    (`>= 100,000`) so it can never intersect prior additive integer blocks (`15000..29999`).
    """
    key = "|".join(["exp17_v21", str(mode_tag), str(family), str(site)] + [str(c) for c in coords])
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    raw = int.from_bytes(digest[:4], "little") & 0x7FFFFFFF
    return LEGACY_SEED_FLOOR + (raw % 2_000_000_000)


class SeedLedger:
    """Tracks every derived seed actually used at runtime to guarantee 100% enumerated disjointness."""

    def __init__(self, mode_tag: str) -> None:
        self.mode_tag = str(mode_tag)
        self.used: List[Tuple[str, int]] = []

    def get(self, family: str, site: str, *coords: Any) -> int:
        s = derive_seed(self.mode_tag, family, site, *coords)
        label = "|".join([family, site] + [str(c) for c in coords])
        self.used.append((label, s))
        return s


def enumerate_all_mode_seeds(mode_tag: str, n_folds: int) -> List[Tuple[str, int]]:
    """Enumerate EVERY seed drawn across Pre-Flight Rulers and Families 1–3 for machine-checked disjointness."""
    out: List[Tuple[str, int]] = []

    def _add(fam: str, site: str, *coords: Any) -> None:
        lbl = "|".join([fam, site] + [str(c) for c in coords])
        out.append((lbl, derive_seed(mode_tag, fam, site, *coords)))

    # Pre-Flight Rulers
    for s_name in ("rng", "c1_ruler", "c3a_oct", "c3a_gc", "c3p_ruler", "c5_pos", "c5_neg"):
        _add("preflight", s_name)

    # Family 1
    for s in range(3):
        _add("fam1", "abelian_fit", s)
    _add("fam1", "haar_rand")
    f1_arms = (
        "mouth_50k_soft_gated_raw_slots",
        "mouth_50k_before_empty_raw",
        "mouth_50k_abelian_raw",
        "mouth_50k_random_haar_raw",
        "mouth_50k_soft_gated_c0_cleanup",
    )
    for arm in f1_arms:
        for fid in range(n_folds):
            _add("fam1", "fold_rng", arm, fid)
            _add("fam1", "body", arm, fid)
            if arm == "mouth_50k_soft_gated_c0_cleanup":
                for local_j in range(9):
                    _add("fam1", "cleanup", arm, fid, local_j)
    for stat_k in ("h1a_empty", "h1a_abelian", "h1a_random", "h1b_cleanup", "h1c_qwen3_4b", "h1c_phi4_mini", "h1c_gemma3_4b", "h1c_qwen3_06b"):
        _add("fam1", "wilcoxon", stat_k)

    # Family 2
    for fid in range(n_folds):
        _add("fam2", "fold_rng", fid)
        _add("fam2", "all_filler_disc", fid)
        for dom_i in range(2):
            _add("fam2", "prose_disc", fid, dom_i)
            _add("fam2", "mouth_fit_rng", fid, dom_i)
            for ak in ("gated", "ungated", "empty", "abelian", "order_shuf", "random_haar"):
                _add("fam2", "body", fid, dom_i, ak)
            for st_idx in range(10):
                for cu_k in ("gated", "abelian", "order_shuf", "random_haar"):
                    _add("fam2", "cleanup", fid, dom_i, st_idx, cu_k)
    for stat_k in ("h2a_ungated", "h2a_empty", "h2b_abelian", "h2b_shuf", "h2c_empty", "h2c_random"):
        _add("fam2", "wilcoxon", stat_k)

    # Family 3
    _add("fam3", "step_keys")
    f3_arms = ("transplanted_nonabelian", "before_empty", "abelian_flat", "random_haar")
    for fid in range(n_folds):
        _add("fam3", "fold_rng", fid)
        _add("fam3", "prose_disc", fid)
        for tr_i in range(GOC_TRAIN_EPS_PER_FOLD):
            _add("fam3", "train_ep_script", fid, tr_i)
        for ep_i in range(GOC_EPS_PER_FOLD):
            _add("fam3", "test_ep_script", fid, ep_i)
        for an in f3_arms:
            for tr_i in range(GOC_TRAIN_EPS_PER_FOLD):
                _add("fam3", "train_ep_body", fid, an, tr_i)
            for ep_i in range(GOC_EPS_PER_FOLD):
                _add("fam3", "test_ep_body", fid, an, ep_i)
                _add("fam3", "c3a_ep", fid, an, ep_i)
                _add("fam3", "c4_ep", fid, an, ep_i)
            for p_sd in range(5):
                _add("fam3", "c4_pert_vec", fid, an, p_sd)
                _add("fam3", "c4_pert_body", fid, an, p_sd)
            _add("fam3", "c4_chi", fid, an)
            _add("fam3", "c5_t0", fid, an)
            _add("fam3", "c5_t2", fid, an)
            _add("fam3", "c5_steer_dirs", fid, an)
            _add("fam3", "c1_fold", fid, an)
    for stat_k in ("h3a_empty", "h3a_abelian", "h3a_random", "h3b_lc", "h3b_ghol", "h3c_zero", "h3c_empty", "h3c_abelian"):
        _add("fam3", "wilcoxon", stat_k)

    return out


def verify_seed_disjointness() -> Dict[str, Any]:
    """
    Machine-checked pre-flight & unit-test disjointness guard:
      1. Zero internal seed collisions within `dry_run_v21` (4 folds).
      2. Zero internal seed collisions within `confirmatory_v21` (20 folds).
      3. Empty intersection between `dry_run_v21` and `confirmatory_v21`.
      4. Every derived seed strictly `>= 100,000` (zero overlap with legacy `15000..29999` blocks).
    """
    dry_list = enumerate_all_mode_seeds(MODE_TAG_DRY_RUN, n_folds=4)
    conf_list = enumerate_all_mode_seeds(MODE_TAG_CONFIRMATORY, n_folds=20)
    dry_vals = [v for _, v in dry_list]
    conf_vals = [v for _, v in conf_list]
    dry_set = set(dry_vals)
    conf_set = set(conf_vals)
    overlap = dry_set & conf_set
    min_seed = min(min(dry_vals), min(conf_vals))
    passed = (
        len(dry_set) == len(dry_vals)
        and len(conf_set) == len(conf_vals)
        and len(overlap) == 0
        and min_seed >= LEGACY_SEED_FLOOR
    )
    return {
        "passed": bool(passed),
        "n_dry_run_seeds": len(dry_vals),
        "n_dry_run_unique": len(dry_set),
        "n_confirmatory_seeds": len(conf_vals),
        "n_confirmatory_unique": len(conf_set),
        "n_cross_mode_overlap": len(overlap),
        "min_derived_seed": int(min_seed),
        "legacy_seed_floor": LEGACY_SEED_FLOOR,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_rev_parse(repo_dir: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()


def git_is_dirty(repo_dir: Path) -> bool:
    return len(_git_status_text(repo_dir).strip()) > 0


def _unit_vec(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).ravel()
    n = float(np.linalg.norm(arr))
    return arr / n if n > eps else np.zeros_like(arr)


def _row_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, eps)


def verify_zero_argmax_in_c0_callchain_ast() -> Dict[str, Any]:
    """
    Full-file & cleanup AST audit inspecting:
      1. `physical_c0_internal_cleanup` (banning all selection/sorting/aliasing calls + `max`/`min`), AND
      2. The ENTIRE 1,612-line `d433_body.py` file (covering `present_and_learn`, `query_recall`,
         `_integrate_c0_ode`, `_physical_mouth_readout`, and every transitive helper method!).
    """
    forbidden_all = {
        "argmax", "argmin", "argsort", "argpartition",
        "amax", "amin", "nanargmax", "nanargmin",
        "sort", "sorted", "partition", "getattr",
    }
    forbidden_cleanup = forbidden_all | {"max", "min"}

    def _scan_tree(tree: ast.AST, ban: set[str]) -> List[str]:
        hits: List[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in ban:
                    hits.append(f"Call:{node.func.id}")
                elif isinstance(node.func, ast.Attribute) and node.func.attr in ban:
                    hits.append(f"CallAttr:{node.func.attr}")
            elif isinstance(node, ast.alias) and (node.name in ban or (node.asname in ban)):
                hits.append(f"Import:{node.name}")
        return hits

    cleanup_src = textwrap.dedent(inspect.getsource(physical_c0_internal_cleanup))
    cleanup_hits = _scan_tree(ast.parse(cleanup_src), forbidden_cleanup)
    # Also forbid bare Name/Attribute references inside physical_c0_internal_cleanup
    for node in ast.walk(ast.parse(cleanup_src)):
        if isinstance(node, ast.Name) and node.id in forbidden_cleanup:
            cleanup_hits.append(f"Name:{node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in forbidden_cleanup:
            cleanup_hits.append(f"Attr:{node.attr}")

    d433_src = D433_BODY_PY.read_text(encoding="utf-8")
    d433_tree = ast.parse(d433_src)
    d433_hits = _scan_tree(d433_tree, forbidden_all)
    # Confirm key physical methods are present in the scanned d433_body.py AST
    found_methods = {
        node.name
        for node in ast.walk(d433_tree)
        if isinstance(node, ast.FunctionDef)
    }
    req_methods = {"present_and_learn", "query_recall", "_integrate_c0_ode", "_physical_mouth_readout"}
    missing_methods = sorted(req_methods - found_methods)

    passed = (len(cleanup_hits) == 0) and (len(d433_hits) == 0) and (len(missing_methods) == 0)
    return {
        "passed": bool(passed),
        "physical_c0_internal_cleanup_hits": sorted(set(cleanup_hits)),
        "d433_body_full_file_lines": len(d433_src.splitlines()),
        "d433_body_full_file_hits": sorted(set(d433_hits)),
        "d433_required_methods_missing": missing_methods,
    }


def load_50k_atlas_and_tokenizer() -> Tuple[np.ndarray, Tokenizer, Dict[str, Any]]:
    atlas = np.load(CC_ATLAS_NPZ)
    Z_raw = np.asarray(atlas["Z_concat"], dtype=np.float64)
    Z_cc = Z_raw - np.mean(Z_raw, axis=0, keepdims=True)
    Z_cc = Z_cc / np.maximum(np.linalg.norm(Z_cc, axis=1, keepdims=True), 1e-12)
    tok = Tokenizer.from_file(str(GPT2_TOK_JSON))

    def _tid(w: str) -> int:
        ids = tok.encode(" " + w).ids
        if len(ids) != 1:
            raise ValueError(f"Expected single GPT-2 token for {w!r}, got {ids}")
        return int(ids[0])

    lut = {
        "s3_ord_ids": [_tid(w) for w in ("first", "second", "third")],
        "aff_ids": [_tid(str(i)) for i in range(13)],
        "d4_dir_ids": {d: _tid(d) for d in ("North", "East", "South", "West")},
        "d4_side_ids": {s: _tid(s) for s in ("up", "down")},
    }
    return Z_cc, tok, lut


def state_to_50k_slot_ids(dom: str, st: Any, lut: Dict[str, Any]) -> List[int]:
    if dom == "d1_s3_slots" or dom == "s3":
        return [lut["s3_ord_ids"][int(x)] for x in st]
    if dom == "d2_aff_mod13":
        return [lut["aff_ids"][int(st)]]
    return [lut["d4_dir_ids"][str(st[0])], lut["d4_side_ids"][str(st[1])]]


def _build_orthogonal_step_keys(n_keys: int, dim: int, seed: int) -> np.ndarray:
    """Deterministic mutually orthogonal unit-norm keys on S^(dim-1) (`n_keys <= dim`)."""
    rng = np.random.default_rng(int(seed))
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    return q[: int(n_keys)].astype(np.float64)


def run_preflight_calibration_rulers(ledger: SeedLedger) -> Dict[str, Any]:
    """
    Mandatory GoC synthetic calibration rulers BEFORE evaluating any Living Mind trajectory!
    Certifies BOTH the EXACT Family 3 `C1'` instrument (`dim=64, n_pool=360, n_sub=48, n_rep=3,
    n_null=10, min_pass=2, amp_scale=2.0`) AND the EXACT Family 3 `C5` arm configuration
    (`dim_own=64, dim_other=32, 6 eps x 60 steps = 360, lags=6, n_folds=3, n_perm=25`)!
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(ledger.get("preflight", "rng"))

    # Ruler 1: C1' exact VR H1 (EXACT same instrument parameters as Family 3!)
    c1_r = calibrate_c1_ruler(
        dim=GOC_C1_DIM,
        n_pool=GOC_C1_N_POOL,
        n_sub=GOC_C1_N_SUB,
        n_rep=GOC_C1_N_REP,
        n_null=GOC_C1_N_NULL,
        min_pass=GOC_C1_MIN_PASS,
        amp_scale=GOC_C1_AMP_SCALE,
        seed=ledger.get("preflight", "c1_ruler"),
    )

    # Ruler 2: C2 looping (limit cycle vs frozen constant + 1e-15 roundoff perturbation)
    t_grid = np.linspace(0.0, 8.0 * np.pi, 160, endpoint=False)
    lc = np.zeros((len(t_grid), 8), dtype=np.float64)
    lc[:, 0], lc[:, 1] = np.cos(t_grid), np.sin(t_grid)
    c2_pos = run_c2_looping_battery(center_renorm(lc), min_lag=GOC_C2_MIN_LAG, q=GOC_C2_Q)
    frozen_noisy = np.ones((80, 8), dtype=np.float64) + 1e-15 * rng.standard_normal((80, 8))
    c2_neg = run_c2_looping_battery(center_renorm(frozen_noisy), min_lag=GOC_C2_MIN_LAG, q=GOC_C2_Q)
    c2_r = {
        "pos_pass": c2_pos["pass"],
        "neg_pass": c2_neg["pass"],
        "neg_segments": c2_neg["n_returning_segments"],
        "ruler_passed": bool(c2_pos["pass"] and (not c2_neg["pass"]) and c2_neg["n_returning_segments"] == 0),
    }

    # Ruler 3: C3a Fisher-Rao sphere Levi-Civita holonomy (octant triangle vs great-circle)
    e0, e1, e2 = np.eye(4)[0], np.eye(4)[1], np.eye(4)[2]
    oct_r = loop_fisher_holonomy_angle(np.stack([e0, e1, e2]), n_probe=6, seed=ledger.get("preflight", "c3a_oct"))
    gc_r = loop_fisher_holonomy_angle(
        np.stack([e0, (e0 + e1) / np.sqrt(2.0), e1, (e0 + e1) / np.sqrt(2.0)]),
        n_probe=6, seed=ledger.get("preflight", "c3a_gc"),
    )
    c3a_r = {
        "octant_angle": oct_r["mean_angle"],
        "great_circle_angle": gc_r["mean_angle"],
        "ruler_passed": bool(oct_r["mean_angle"] > 0.5 and gc_r["mean_angle"] < 1e-7),
    }

    # Ruler 4: C3' discrete Levi-Civita triangle curvature under center_renorm (diagnostic calibration check)
    c3p_r = calibrate_c3_prime_curvature_ruler(seed=ledger.get("preflight", "c3p_ruler"))

    # Ruler 5: C5 pure-NumPy SVD GCV RidgeCV self-access at EXACT Family 3 arm dimensions!
    n_ep, T = GOC_EPS_PER_FOLD, GOC_STEPS_PER_EP
    own = rng.standard_normal((n_ep * T, AMBIENT_DIM))
    other = rng.standard_normal((n_ep * T, 32))
    ep = np.repeat(np.arange(n_ep), T)
    w_own = rng.standard_normal(AMBIENT_DIM)
    w_oth = rng.standard_normal(32)
    c5_pos = run_c5_self_access_battery(
        own, other, own @ w_own + 0.3 * rng.standard_normal(n_ep * T), ep,
        lags=GOC_C5_LAGS, n_folds=3, n_perm=GOC_C5_N_PERM, seed=ledger.get("preflight", "c5_pos"),
    )
    c5_neg = run_c5_self_access_battery(
        own, other, other @ w_oth + 0.3 * rng.standard_normal(n_ep * T), ep,
        lags=GOC_C5_LAGS, n_folds=3, n_perm=GOC_C5_N_PERM, seed=ledger.get("preflight", "c5_neg"),
    )
    c5_r = {
        "instrument_params": {
            "dim_own": AMBIENT_DIM,
            "dim_other": 32,
            "n_ep": n_ep,
            "steps_per_ep": T,
            "lags": GOC_C5_LAGS,
            "n_folds": 3,
            "n_perm": GOC_C5_N_PERM,
        },
        "pos_dR2": c5_pos["dR2"],
        "pos_pass": c5_pos["pass_a"],
        "neg_dR2": c5_neg["dR2"],
        "neg_R2_full": c5_neg["R2_full"],
        "neg_pass": c5_neg["pass_a"],
        "ruler_passed": bool(c5_pos["pass_a"] and not c5_neg["pass_a"] and c5_pos["dR2"] > 0.50 and c5_neg["dR2"] < 0.05),
    }

    passing_rulers_valid = bool(c1_r["ruler_passed"] and c2_r["ruler_passed"] and c3a_r["ruler_passed"] and c5_r["ruler_passed"])
    return {
        "wall_s": round(time.perf_counter() - t0, 2),
        "c1_exact_vr_h1_ruler": c1_r,
        "c2_looping_ruler": c2_r,
        "c3a_fisher_holonomy_ruler": c3a_r,
        "c3_prime_curvature_ruler": c3p_r,
        "c5_self_access_ruler": c5_r,
        "passing_rulers_valid": passing_rulers_valid,
        "c3_prime_withheld_per_goc_v31": bool(not c3p_r["ruler_passed"]),
    }


def _fit_arm_mouth_family1(
    train_probs: List[Dict[str, Any]],
    pid_to_sec: Dict[int, int],
    pid_to_moves: Dict[int, List[int]],
    sec_dom_train: Dict[int, str],
    bundle: Dict[str, Any],
    op_dict: Dict[int, np.ndarray],
    Z_cc: np.ndarray,
    lut: Dict[str, Any],
) -> Dict[int, List[np.ndarray]]:
    """
    Fit a strictly train-only `50,257`-word Organ 4 Mouth for a specific arm (`op_dict`)
    by rolling EVERY train-split problem through THAT arm's OWN gauge wire and regressing
    its transported final ambient state onto the train ground-truth English word embeddings.
    """
    projs: Dict[int, List[np.ndarray]] = {}
    for s in range(3):
        dom = sec_dom_train[s]
        fi = bundle["sector_fibers"][s]
        Z_f = fi["Z_fiber"]
        s2i = fi["state_to_idx"]
        X_list: List[np.ndarray] = []
        Y_slots: Optional[List[List[np.ndarray]]] = None
        for p in train_probs:
            pid = int(p["problem_id"])
            if pid_to_sec[pid] != s:
                continue
            s0 = exp15.canonical_state_key(p["gt_states"][0])
            if s0 not in s2i:
                continue
            z = embed_vec_to_ambient_sphere(Z_f[s2i[s0]], AMBIENT_DIM)
            for m_id in pid_to_moves[pid]:
                tok_id = int(s) * 100 + int(m_id)
                if tok_id in op_dict:
                    z = _unit_vec(op_dict[tok_id] @ z)
            tids = state_to_50k_slot_ids(dom, p["gt_final"], lut)
            if Y_slots is None:
                Y_slots = [[] for _ in range(len(tids))]
            X_list.append(z)
            for sl_i, tid in enumerate(tids):
                Y_slots[sl_i].append(Z_cc[tid])
        assert Y_slots is not None and len(X_list) >= 2
        projs[s] = fit_analytical_organ4_mouth(
            np.stack(X_list, axis=0),
            [np.stack(yl, axis=0) for yl in Y_slots],
            ridge_lambda=MOUTH_RIDGE_LAMBDA,
        )
    return projs


def run_family1_open_vocab_50k_mouth_on_harvested_organs(
    Z_cc: np.ndarray,
    tok: Tokenizer,
    lut: Dict[str, Any],
    embed_cc: Callable[[str], np.ndarray],
    exp16_tracked_locks: Dict[str, str],
    ledger: SeedLedger,
    *,
    n_folds_eval: int = 20,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """
    Family 1 (Non-Blind Re-Evaluation on frozen `EXP-NEXT-16` problem set, donor traces, and
    `seed = 16101` harvested organ, with fresh keyed living-mind bodies, distractors, and `20 deg`
    cue noise under the NEW `50,257`-word per-arm train-only Organ 4 Mouth).
    """
    t0 = time.perf_counter()
    c16_dir = EXP16_DIR / "cache"
    man16 = json.loads((c16_dir / "exp_next_16_traces_manifest.json").read_text(encoding="utf-8"))
    prob_path = c16_dir / man16["problems_file"]
    problems = json.loads(prob_path.read_text(encoding="utf-8"))
    train_probs = [p for p in problems if p["split"] == "train"]
    test_probs = [p for p in problems if p["split"] == "test"]

    exp16_locks = {"exp16_problems_json": sha256_file(prob_path)}
    if exp16_locks["exp16_problems_json"] != exp16_tracked_locks["problems_json"]:
        raise RuntimeError("EXP-NEXT-16 problems_json SHA-256 mismatch vs tracked EXP-16 JSON!")

    traces_by_donor: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for dn in DONOR_NAMES:
        tp = c16_dir / man16["donors"][dn]["trace_file"]
        tsha = sha256_file(tp)
        if tsha != exp16_tracked_locks[f"trace_{dn}"]:
            raise RuntimeError(f"EXP-NEXT-16 trace SHA-256 mismatch vs tracked EXP-16 JSON for {dn}!")
        exp16_locks[f"exp16_trace_{dn}"] = tsha
        mp: Dict[int, Dict[str, Any]] = {}
        with tp.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    mp[int(r["problem_id"])] = r
        traces_by_donor[dn] = mp

    routing = exp15.build_unsupervised_routing(train_probs, test_probs, embed_cc)
    pid_to_sec = routing["pid_to_sec"]
    pid_to_moves = routing["pid_to_moves"]

    sec_dom_train: Dict[int, str] = {}
    for s in range(3):
        dom_counts: Dict[str, int] = {}
        for p in train_probs:
            if pid_to_sec[int(p["problem_id"])] == s:
                d_name = str(p["domain"])
                dom_counts[d_name] = dom_counts.get(d_name, 0) + 1
        sec_dom_train[s] = max(dom_counts.items(), key=lambda kv: kv[1])[0]

    # Harvest exact EXP-NEXT-16 Soft-Gated 4-Model bundle (frozen seed=16101 organ!)
    obs_tr = {dn: exp15.extract_donor_observables(train_probs, traces_by_donor[dn], pid_to_sec, pid_to_moves) for dn in DONOR_NAMES}
    shared_init = {s: sorted(set().union(*(obs_tr[dn]["init_symbols"][s] for dn in DONOR_NAMES)), key=repr) for s in range(3)}
    soft4 = harvest_soft_gated_multimodel_bundle(
        {dn: obs_tr[dn]["transitions"] for dn in DONOR_NAMES},
        n_sectors=3, n_moves=4, expected_steps_by_sector=obs_tr[DONOR_NAMES[0]]["expected_steps"],
        donor_paths_2step={dn: obs_tr[dn]["paths_2step"] for dn in DONOR_NAMES},
        donor_closed_loops={dn: obs_tr[dn]["closed_loops"] for dn in DONOR_NAMES},
        sector_init_symbols=shared_init, centroids=routing["sector_centroids"],
        fiber_dim=FIBER_DIM, cc_steps=CC_STEPS, shrink_lambda=0.0, prior_strength=2.0,
        power=SOFT_POWER, abs_coherence_floor=ABS_COH_FLOOR, rel_coherence_floor=REL_COH_FLOOR,
        min_tau=MIN_TAU, seed=16101,
    )
    bundle = soft4["bundle"]
    R_sec = bundle["bank"]["R_sectors"]

    R_ab_sec = np.zeros_like(R_sec)
    max_ab_comm = 0.0
    for s in range(3):
        Z_f = bundle["sector_fibers"][s]["Z_fiber"]
        s2i = bundle["sector_fibers"][s]["state_to_idx"]
        recs_s = [
            (m, s2i[src], s2i[dst])
            for dn in soft4["gated_in_by_sector"][s]
            for sec, m, src, dst in obs_tr[dn]["transitions"]
            if sec == s and src in s2i and dst in s2i
        ]
        Zp = np.stack([Z_f[a] for _, a, _ in recs_s], axis=0)
        Zn = np.stack([Z_f[b] for _, _, b in recs_s], axis=0)
        ab_bank = fit_abelian_step_bank(Zp, Zn, np.asarray([m for m, _, _ in recs_s], dtype=np.int64), n_moves=4, n_sectors=1, seed=ledger.get("fam1", "abelian_fit", s))
        R_ab_sec[s] = ab_bank["R_sectors"][0]
        for a in range(4):
            for b in range(a + 1, 4):
                max_ab_comm = max(max_ab_comm, float(np.linalg.norm(R_ab_sec[s, a] @ R_ab_sec[s, b] - R_ab_sec[s, b] @ R_ab_sec[s, a], ord="fro")))

    ops_na = {s * 100 + m: embed_o_to_so_ambient(R_sec[s, m].T, AMBIENT_DIM) for s in range(3) for m in range(4)}
    ops_ab = {s * 100 + m: embed_o_to_so_ambient(R_ab_sec[s, m].T, AMBIENT_DIM) for s in range(3) for m in range(4)}
    rng_h = np.random.default_rng(ledger.get("fam1", "haar_rand"))
    ops_rand = {s * 100 + m: exp15._haar_so(AMBIENT_DIM, rng_h) for s in range(3) for m in range(4)}
    ops_empty: Dict[int, np.ndarray] = {}

    mouth_by_arm = {
        "na": _fit_arm_mouth_family1(train_probs, pid_to_sec, pid_to_moves, sec_dom_train, bundle, ops_na, Z_cc, lut),
        "empty": _fit_arm_mouth_family1(train_probs, pid_to_sec, pid_to_moves, sec_dom_train, bundle, ops_empty, Z_cc, lut),
        "abelian": _fit_arm_mouth_family1(train_probs, pid_to_sec, pid_to_moves, sec_dom_train, bundle, ops_ab, Z_cc, lut),
        "random": _fit_arm_mouth_family1(train_probs, pid_to_sec, pid_to_moves, sec_dom_train, bundle, ops_rand, Z_cc, lut),
    }

    sector_protos_amb: Dict[int, List[np.ndarray]] = {}
    for s in range(3):
        fi = bundle["sector_fibers"][s]
        Z_f = fi["Z_fiber"]
        s2i = fi["state_to_idx"]
        sector_protos_amb[s] = [embed_vec_to_ambient_sphere(Z_f[idx], AMBIENT_DIM) for _, idx in sorted(s2i.items(), key=lambda kv: kv[1])]

    fold_slot_counters: Dict[int, int] = {}
    test_slots: List[int] = []
    for p in test_probs:
        fid = int(p["fold_id"])
        sl = fold_slot_counters.get(fid, 0)
        fold_slot_counters[fid] = sl + 1
        test_slots.append(sl)
    _, K_te, _ = build_train_whitened_timecell_keys(routing["X_train"], routing["X_test"], test_slots, sem_dim=32, dim_out=AMBIENT_DIM)

    raw_llm_em_folds: Dict[str, List[float]] = {dn: [] for dn in DONOR_NAMES}
    raw_llm_em_overall: Dict[str, float] = {}
    for dn in DONOR_NAMES:
        for fid in range(n_folds_eval):
            hits = [
                1.0 if traces_by_donor[dn][int(p["problem_id"])]["parsed_final_state"] == p["gt_final"] else 0.0
                for p in test_probs if int(p["fold_id"]) == fid
            ]
            raw_llm_em_folds[dn].append(float(np.mean(hits)))
        raw_llm_em_overall[dn] = float(np.mean(raw_llm_em_folds[dn]))

    cfg = S2BodyConfig(dim=AMBIENT_DIM, n_fast_registers=24, n_outer_registers=16, n_steps=90, gap_steps=24)

    def _eval_mouth_arm(
        arm_name: str,
        op_dict: Dict[int, np.ndarray],
        mouth_projs_arm: Dict[int, List[np.ndarray]],
        *,
        use_cleanup: bool,
        is_ab: bool = False,
    ) -> Dict[str, Any]:
        wire_p = MetriplecticGaugeWire(AMBIENT_DIM, op_dict, is_abelian_control=is_ab)
        alg = wire_p.verify_algebraic_identities()
        fold_accs: List[float] = []
        dom_hits: Dict[str, List[float]] = {"d1_s3_slots": [], "d2_aff_mod13": [], "d3_dihedral_d4": []}
        dom_top5: Dict[str, List[float]] = {"d1_s3_slots": [], "d2_aff_mod13": [], "d3_dihedral_d4": []}
        total_ode, rec_races, rec_1lit, cu_races, cu_1lit, cu_abstain = 0, 0, 0, 0, 0, 0
        max_noether = 0.0
        sample_utterances: List[Dict[str, Any]] = []
        measured_vocab_sizes: set[int] = set()

        for fid in range(n_folds_eval):
            rng_f = np.random.default_rng(ledger.get("fam1", "fold_rng", arm_name, fid))
            wire = MetriplecticGaugeWire(AMBIENT_DIM, op_dict, is_abelian_control=is_ab)
            body = LivingMindS2Body(cfg, seed=ledger.get("fam1", "body", arm_name, fid), wire=wire)

            dks = _row_normalize(rng_f.standard_normal((9, AMBIENT_DIM)))
            dvs = _row_normalize(rng_f.standard_normal((9, AMBIENT_DIM)))
            for dk, dv in zip(dks, dvs):
                body.present_and_learn(dk, dv, commit_broadcast=0.0)

            items = [(i, p) for i, p in enumerate(test_probs) if int(p["fold_id"]) == fid]
            for i, p in items:
                pid = int(p["problem_id"])
                s = pid_to_sec[pid]
                fi = bundle["sector_fibers"][s]
                s0 = exp15.canonical_state_key(p["gt_states"][0])
                if s0 in fi["state_to_idx"]:
                    body.metriplectic_load_entity(embed_vec_to_ambient_sphere(fi["Z_fiber"][fi["state_to_idx"][s0]], AMBIENT_DIM))
                    for m_id in pid_to_moves[pid]:
                        body.metriplectic_transport_token(int(s) * 100 + int(m_id))
                    body.metriplectic_bind_clause(K_te[i], commit_broadcast=0.0)

            f_hits: List[float] = []
            for local_j, (i, p) in enumerate(items):
                pid = int(p["problem_id"])
                s = pid_to_sec[pid]
                k_noisy = apply_angular_cue_noise(K_te[i], RECALL_NOISE_DEG, rng_f)
                rec = body.query_recall(k_noisy)
                y_rec = _unit_vec(rec["y_out"])

                if use_cleanup:
                    cu = physical_c0_internal_cleanup(
                        y_rec, sector_protos_amb[s], LivingMindS2Body, S2BodyConfig,
                        seed=ledger.get("fam1", "cleanup", arm_name, fid, local_j),
                        win_thresh=CLEANUP_WIN_THRESH, n_steps=CLEANUP_N_STEPS,
                        g_recall=CLEANUP_G_RECALL, mu_recall=CLEANUP_MU_RECALL,
                        recall_drive_power=CLEANUP_DRIVE_POWER,
                    )
                    cu_races += 1
                    cu_1lit += int(cu["n_lit"] == 1)
                    cu_abstain += int(cu["abstained"])
                    z_speak = cu["z_clean"]
                else:
                    z_speak = y_rec

                sp = speak_organ4_50k_mouth(z_speak, mouth_projs_arm[s], Z_cc, beta=MOUTH_BETA, compute_full_entropy=False)
                measured_vocab_sizes.add(int(sp["scored_vocab_size"]))
                gt_tids = state_to_50k_slot_ids(p["domain"], p["gt_final"], lut)
                exact = 1.0 if sp["spoken_token_ids"] == gt_tids else 0.0
                in_top5 = 1.0 if all(gt_tids[k] in sp["top5_token_ids"][k] for k in range(len(gt_tids))) else 0.0
                f_hits.append(exact)
                dom_hits[p["domain"]].append(exact)
                dom_top5[p["domain"]].append(in_top5)
                if fid == 0 and len(sample_utterances) < 9:
                    sample_utterances.append({
                        "domain": p["domain"],
                        "gt_spoken_50k": tok.decode(gt_tids).strip(),
                        "pred_spoken_50k": tok.decode(sp["spoken_token_ids"]).strip(),
                        "exact_match": bool(exact == 1.0),
                    })

            fold_accs.append(float(np.mean(f_hits)))
            aud = body.audit_stats()
            total_ode += int(aud["total_ode_races"])
            rec_races += int(aud["recall_races"])
            rec_1lit += int(body.recall_single_lit)
            max_noether = max(max_noether, float(wire.max_noether_norm_err))

        return {
            "arm": arm_name,
            "use_c0_cleanup": bool(use_cleanup),
            "measured_scored_vocab_sizes": sorted(measured_vocab_sizes),
            "overall_50k_exact": float(np.mean(fold_accs)),
            "d1_50k_exact": float(np.mean(dom_hits["d1_s3_slots"])),
            "d2_50k_exact": float(np.mean(dom_hits["d2_aff_mod13"])),
            "d3_50k_exact": float(np.mean(dom_hits["d3_dihedral_d4"])),
            "overall_50k_top5": float(np.mean([x for v in dom_top5.values() for x in v])),
            "fold_accs": fold_accs,
            "wire_algebraic_identities": alg,
            "max_noether_norm_err": float(max_noether),
            "oscillator_audit": {
                "total_ode_races": int(total_ode),
                "recall_races": int(rec_races),
                "recall_single_lit_rate": float(rec_1lit / max(1, rec_races)),
                "cleanup_races": int(cu_races),
                "cleanup_single_lit_rate": float(cu_1lit / max(1, cu_races)) if cu_races else 0.0,
                "cleanup_abstain_count": int(cu_abstain),
            },
            "sample_fold0_utterances": sample_utterances,
        }

    arms = {
        "mouth_50k_soft_gated_raw_slots": _eval_mouth_arm("mouth_50k_soft_gated_raw_slots", ops_na, mouth_by_arm["na"], use_cleanup=False),
        "mouth_50k_before_empty_raw": _eval_mouth_arm("mouth_50k_before_empty_raw", ops_empty, mouth_by_arm["empty"], use_cleanup=False),
        "mouth_50k_abelian_raw": _eval_mouth_arm("mouth_50k_abelian_raw", ops_ab, mouth_by_arm["abelian"], use_cleanup=False, is_ab=True),
        "mouth_50k_random_haar_raw": _eval_mouth_arm("mouth_50k_random_haar_raw", ops_rand, mouth_by_arm["random"], use_cleanup=False),
        "mouth_50k_soft_gated_c0_cleanup": _eval_mouth_arm("mouth_50k_soft_gated_c0_cleanup", ops_na, mouth_by_arm["na"], use_cleanup=True),
    }

    raw_na = arms["mouth_50k_soft_gated_raw_slots"]
    cu_na = arms["mouth_50k_soft_gated_c0_cleanup"]
    h1a = exp15.combine_iut({
        "raw_vs_before_empty": exp15.exact_paired_wilcoxon(raw_na["fold_accs"], arms["mouth_50k_before_empty_raw"]["fold_accs"], seed=ledger.get("fam1", "wilcoxon", "h1a_empty")),
        "raw_vs_abelian": exp15.exact_paired_wilcoxon(raw_na["fold_accs"], arms["mouth_50k_abelian_raw"]["fold_accs"], seed=ledger.get("fam1", "wilcoxon", "h1a_abelian")),
        "raw_vs_random_haar": exp15.exact_paired_wilcoxon(raw_na["fold_accs"], arms["mouth_50k_random_haar_raw"]["fold_accs"], seed=ledger.get("fam1", "wilcoxon", "h1a_random")),
    })
    h1b = exp15.exact_paired_wilcoxon(cu_na["fold_accs"], raw_na["fold_accs"], seed=ledger.get("fam1", "wilcoxon", "h1b_cleanup"))
    h1c = exp15.combine_iut({
        f"vs_raw_llm_em_{dn}": exp15.exact_paired_wilcoxon(cu_na["fold_accs"], raw_llm_em_folds[dn], seed=ledger.get("fam1", "wilcoxon", f"h1c_{dn}"))
        for dn in DONOR_NAMES
    })
    holm3 = exp15.apply_holm_directional({
        "H1a_continuous_uncleaned_50k_mouth_beats_per_arm_controls_IUT": h1a,
        "H1b_c0_internal_cleanup_beats_uncleaned_50k_mouth": h1b,
        "H1c_zero_candidate_50k_mouth_beats_all4_raw_llms_em_IUT": h1c,
    })

    max_orth = max(a["wire_algebraic_identities"]["max_orth_err"] for a in arms.values())
    max_det = max(a["wire_algebraic_identities"]["max_det_err"] for a in arms.values())
    max_noether = max(a["max_noether_norm_err"] for a in arms.values())
    all_v = sorted(set().union(*(a["measured_scored_vocab_sizes"] for a in arms.values())))
    res = {
        "blindness_status": "non_blind_reanalysis_of_exp_next_16_problems_traces_and_seed16101_organ_with_fresh_keyed_bodies",
        "mouth_supervision_note": "Train-only analytical ridge readout mapping each arm's own train-split transported ambient states to GPT-2 50K word embeddings; zero test leakage.",
        "wall_s": round(time.perf_counter() - t0, 2),
        "measured_scored_vocab_sizes": all_v,
        "raw_4_llm_em_overall": raw_llm_em_overall,
        "arms": arms,
        "invariants": {
            "max_orth_err": float(max_orth),
            "max_det_err": float(max_det),
            "max_noether_norm_err": float(max_noether),
            "max_abelian_comm": float(max_ab_comm),
        },
        "holm3": holm3,
    }
    return res, exp16_locks


def _fit_arm_mouth_prose(
    dom: str,
    states: Sequence[Any],
    ops_train: Sequence[Tuple[str, Any]],
    apply_fn: Callable[[Any, Any], Any],
    Z_f: np.ndarray,
    s2i: Dict[Any, int],
    text_to_cid: Dict[str, int],
    disc_ops: set[int],
    op_dict: Dict[int, np.ndarray],
    Z_cc: np.ndarray,
    lut: Dict[str, Any],
    *,
    is_ungated: bool,
    rng_tr: np.random.Generator,
    n_train_eps: int = 16,
    ep_len: int = 12,
) -> List[np.ndarray]:
    X_rows: List[np.ndarray] = []
    n_slots = len(state_to_50k_slot_ids(dom, states[0], lut))
    Y_slots: List[List[np.ndarray]] = [[] for _ in range(n_slots)]
    for _ in range(n_train_eps):
        s_cur = states[int(rng_tr.integers(0, len(states)))]
        z = embed_vec_to_ambient_sphere(Z_f[s2i[s_cur]], AMBIENT_DIM)
        for _t in range(ep_len):
            txt, mv = ops_train[int(rng_tr.integers(0, len(ops_train)))]
            s_cur = apply_fn(s_cur, mv)
            cid = text_to_cid[txt]
            tok_op = cid if (is_ungated or cid in disc_ops) else -1
            if tok_op in op_dict:
                z = _unit_vec(op_dict[tok_op] @ z)
            X_rows.append(z)
            for sl_i, tid in enumerate(state_to_50k_slot_ids(dom, s_cur, lut)):
                Y_slots[sl_i].append(Z_cc[tid])
    return fit_analytical_organ4_mouth(
        np.stack(X_rows, axis=0),
        [np.stack(yl, axis=0) for yl in Y_slots],
        ridge_lambda=MOUTH_RIDGE_LAMBDA,
    )


def run_family2_closed_loop_ear_mind_50k_mouth(
    Z_cc: np.ndarray,
    lut: Dict[str, Any],
    embed_cc: Callable[[str], np.ndarray],
    ledger: SeedLedger,
    *,
    n_folds: int = 20,
) -> Dict[str, Any]:
    """
    Family 2 (100% STRICTLY BLIND SHA-256 keyed seed namespace):
    End-to-End Closed-Loop Noisy (`25%`-error) Raw-Prose Ear -> `LivingMindS2Body`
    (`R_bg = I` native filler transparency) -> `50,257`-Word Open-Vocabulary English Mouth
    with PER-ARM strictly train-only Mouths across `400` unseen paraphrased `512–1,024`-clause stories.
    """
    t0 = time.perf_counter()
    s3_states = list(itertools.permutations((0, 1, 2)))
    d4_states = [(d, side) for d in exp15.D3_DIRS for side in ("up", "down")]
    cfg = S2BodyConfig(dim=AMBIENT_DIM, n_fast_registers=FAM2_N_FAST_REGISTERS, n_outer_registers=16, n_steps=90, gap_steps=24)

    test_emb_cache = {
        txt: _unit_vec(embed_cc(txt))
        for txt in ([t for t, _ in exp15.PROSE_S3_TEST_PARA] + [t for t, _ in exp15.PROSE_D4_TEST_PARA] + list(exp15.PROSE_FILLERS_TEST))
    }

    arm_keys = ("gated_raw", "ungated_raw", "empty_raw", "gated_cu", "abelian_cu", "order_shuf_cu", "random_haar_cu")
    fold_metrics: Dict[str, List[float]] = {
        k: [] for k in (*arm_keys, "deep_gated_raw", "deep_empty_raw", "deep_random_raw", "s3_f1", "d4_f1", "f1_min")
    }
    all_filler_fp = 0
    total_native_filler_steps = 0
    total_active_gauge_steps = 0
    max_orth_err = 0.0
    max_det_err = 0.0
    max_noether_err = 0.0
    max_ab_comm = 0.0
    g_ode, g_rec_r, g_rec_1, g_cu_r, g_cu_1, g_cu_abs = 0, 0, 0, 0, 0, 0
    measured_vocab_sizes: set[int] = set()

    for fold_idx in range(n_folds):
        rng = np.random.default_rng(ledger.get("fam2", "fold_rng", fold_idx))
        af_stream = []
        st_af = s3_states[0]
        for _ in range(exp15.PROSE_STREAM_LEN):
            txt = exp15.PROSE_FILLERS_TRAIN[int(rng.integers(0, len(exp15.PROSE_FILLERS_TRAIN)))]
            nxt = s3_states[int(rng.integers(0, 6))] if rng.random() < exp15.PROSE_FILLER_JITTER else st_af
            af_stream.append((txt, st_af, nxt))
            st_af = nxt
        af_pm = discover_prose_gauge_operators(
            af_stream, s3_states, embed_cc, n_clusters=16, fiber_dim=exp15.PROSE_FIBER_DIM,
            cc_steps=60, shrink_lambda=0.0, min_disp_floor=exp15.PROSE_MIN_DISP_FLOOR,
            seed=ledger.get("fam2", "all_filler_disc", fold_idx),
        )
        all_filler_fp += len(af_pm["operator_cluster_ids"])

        counts = {k: 0 for k in arm_keys}
        deep_counts = {k: 0 for k in ("deep_gated_raw", "deep_empty_raw", "deep_random_raw")}
        f1s_fold: Dict[str, float] = {}
        n_tot, n_deep = 0, 0

        for dom_i, dom in enumerate(("s3", "d4")):
            states = s3_states if dom == "s3" else d4_states
            ops_train = exp15.PROSE_S3_OPS if dom == "s3" else exp15.PROSE_D4_OPS
            ops_test = exp15.PROSE_S3_TEST_PARA if dom == "s3" else exp15.PROSE_D4_TEST_PARA
            apply_fn = exp15._prose_s3_apply if dom == "s3" else exp15._prose_d4_apply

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
                seed=ledger.get("fam2", "prose_disc", fold_idx, dom_i),
            )
            disc = pm["stream_discovery"]
            Z_f = disc["fiber"]["Z_fiber"]
            s2i = disc["fiber"]["state_to_idx"]
            cents = pm["cluster_centroids"]
            op_cids = {pm["text_to_cluster"][t] for t, _ in ops_train}
            disc_ops = set(int(c) for c in pm["operator_cluster_ids"])
            tp = len(disc_ops & op_cids)
            f1s_fold[dom] = float(2 * tp / max(1, len(disc_ops) + len(op_cids)))

            ops_gated: Dict[int, np.ndarray] = {}
            ops_ungated: Dict[int, np.ndarray] = {}
            ops_abelian: Dict[int, np.ndarray] = {}
            ops_rand: Dict[int, np.ndarray] = {}
            for c_id in range(pm["n_clusters"]):
                ops_ungated[int(c_id)] = embed_o_to_so_ambient(disc["R_raw"][c_id], AMBIENT_DIM)
                if int(c_id) in disc_ops:
                    ops_gated[int(c_id)] = embed_o_to_so_ambient(disc["R_gated"][c_id], AMBIENT_DIM)
                    ops_rand[int(c_id)] = exp15._haar_so(AMBIENT_DIM, rng)

            active_cids = sorted(disc_ops)
            if active_cids:
                all_p, all_n, all_c = [], [], []
                for txt, src, dst in stream:
                    cid = pm["text_to_cluster"][txt]
                    if cid in disc_ops:
                        all_p.append(Z_f[s2i[src]])
                        all_n.append(Z_f[s2i[dst]])
                        all_c.append(cid)
                Zp_all, Zn_all = np.stack(all_p, axis=0), np.stack(all_n, axis=0)
                Q_schur = real_schur_torus_basis(exp15._polar_orth_canonical(Zp_all.T @ Zn_all))
                for cid in active_cids:
                    mask = [j for j, c in enumerate(all_c) if c == cid]
                    if mask:
                        R_row_ab = exp15.fit_abelian_torus_u1(Zp_all[mask].T @ Zn_all[mask], Q_schur)
                        ops_abelian[int(cid)] = embed_o_to_so_ambient(R_row_ab.T, AMBIENT_DIM)
                ab_keys = sorted(ops_abelian.keys())
                for i_a in range(len(ab_keys)):
                    for i_b in range(i_a + 1, len(ab_keys)):
                        Ra, Rb = ops_abelian[ab_keys[i_a]], ops_abelian[ab_keys[i_b]]
                        max_ab_comm = max(max_ab_comm, float(np.linalg.norm(Ra @ Rb - Rb @ Ra, ord="fro")))

            rng_m = np.random.default_rng(ledger.get("fam2", "mouth_fit_rng", fold_idx, dom_i))
            mouths_prose = {
                "gated": _fit_arm_mouth_prose(dom, states, ops_train, apply_fn, Z_f, s2i, pm["text_to_cluster"], disc_ops, ops_gated, Z_cc, lut, is_ungated=False, rng_tr=rng_m),
                "ungated": _fit_arm_mouth_prose(dom, states, ops_train, apply_fn, Z_f, s2i, pm["text_to_cluster"], disc_ops, ops_ungated, Z_cc, lut, is_ungated=True, rng_tr=rng_m),
                "empty": _fit_arm_mouth_prose(dom, states, ops_train, apply_fn, Z_f, s2i, pm["text_to_cluster"], disc_ops, {}, Z_cc, lut, is_ungated=False, rng_tr=rng_m),
                "abelian": _fit_arm_mouth_prose(dom, states, ops_train, apply_fn, Z_f, s2i, pm["text_to_cluster"], disc_ops, ops_abelian, Z_cc, lut, is_ungated=False, rng_tr=rng_m),
                "random_haar": _fit_arm_mouth_prose(dom, states, ops_train, apply_fn, Z_f, s2i, pm["text_to_cluster"], disc_ops, ops_rand, Z_cc, lut, is_ungated=False, rng_tr=rng_m),
            }
            mouths_prose["order_shuf"] = mouths_prose["gated"]
            protos_amb = [embed_vec_to_ambient_sphere(Z_f[s2i[s_st]], AMBIENT_DIM) for s_st in states]

            wire_g = MetriplecticGaugeWire(AMBIENT_DIM, ops_gated)
            wire_u = MetriplecticGaugeWire(AMBIENT_DIM, ops_ungated)
            wire_e = MetriplecticGaugeWire(AMBIENT_DIM, {})
            wire_a = MetriplecticGaugeWire(AMBIENT_DIM, ops_abelian, is_abelian_control=True)
            wire_s = MetriplecticGaugeWire(AMBIENT_DIM, ops_gated)
            wire_r = MetriplecticGaugeWire(AMBIENT_DIM, ops_rand)
            for w_chk in (wire_g, wire_u, wire_a, wire_r):
                wid = w_chk.verify_algebraic_identities()
                max_orth_err = max(max_orth_err, float(wid["max_orth_err"]))
                max_det_err = max(max_det_err, float(wid["max_det_err"]))

            bodies = {
                "gated": LivingMindS2Body(cfg, seed=ledger.get("fam2", "body", fold_idx, dom_i, "gated"), wire=wire_g),
                "ungated": LivingMindS2Body(cfg, seed=ledger.get("fam2", "body", fold_idx, dom_i, "ungated"), wire=wire_u),
                "empty": LivingMindS2Body(cfg, seed=ledger.get("fam2", "body", fold_idx, dom_i, "empty"), wire=wire_e),
                "abelian": LivingMindS2Body(cfg, seed=ledger.get("fam2", "body", fold_idx, dom_i, "abelian"), wire=wire_a),
                "order_shuf": LivingMindS2Body(cfg, seed=ledger.get("fam2", "body", fold_idx, dom_i, "order_shuf"), wire=wire_s),
                "random_haar": LivingMindS2Body(cfg, seed=ledger.get("fam2", "body", fold_idx, dom_i, "random_haar"), wire=wire_r),
            }

            test_cid_lut = {txt: int(np.argmax(cents @ emb)) for txt, emb in test_emb_cache.items()}
            story_keys = _row_normalize(rng.standard_normal((10, AMBIENT_DIM)))
            gt_finals: List[Tuple[List[int], bool]] = []

            for st_idx in range(10):
                is_deep = st_idx >= 5
                T_len = 1024 if is_deep else 512
                m_ops = int(rng.integers(10, 21)) if is_deep else int(rng.integers(5, 11))
                act_pos_set = set(rng.choice(T_len, size=m_ops, replace=False).tolist())
                act_draws = [ops_test[int(rng.integers(0, len(ops_test)))] for _ in range(m_ops)]
                act_shuf = list(act_draws)
                if len(act_shuf) >= 2:
                    rng.shuffle(act_shuf)
                    if act_shuf == act_draws and len({mv for _, mv in act_draws}) >= 2:
                        act_shuf = list(reversed(act_draws))

                s_cur = states[int(rng.integers(0, len(states)))]
                z0_64 = embed_vec_to_ambient_sphere(Z_f[s2i[s_cur]], AMBIENT_DIM)
                for b in bodies.values():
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
                        tok_g = cid_hat if cid_hat in disc_ops else -1
                        tok_s = cid_shuf if cid_shuf in disc_ops else -1
                        bodies["gated"].metriplectic_transport_token(tok_g)
                        bodies["ungated"].metriplectic_transport_token(cid_hat)
                        bodies["empty"].metriplectic_transport_token(-1)
                        bodies["abelian"].metriplectic_transport_token(tok_g)
                        bodies["order_shuf"].metriplectic_transport_token(tok_s)
                        bodies["random_haar"].metriplectic_transport_token(tok_g)
                    else:
                        txt = exp15.PROSE_FILLERS_TEST[int(rng.integers(0, len(exp15.PROSE_FILLERS_TEST)))]
                        cid_hat = test_cid_lut[txt]
                        tok_g = cid_hat if cid_hat in disc_ops else -1
                        bodies["gated"].metriplectic_transport_token(tok_g)
                        bodies["ungated"].metriplectic_transport_token(cid_hat)
                        bodies["empty"].metriplectic_transport_token(-1)
                        bodies["abelian"].metriplectic_transport_token(tok_g)
                        bodies["order_shuf"].metriplectic_transport_token(tok_g)
                        bodies["random_haar"].metriplectic_transport_token(tok_g)

                gt_finals.append((state_to_50k_slot_ids(dom, s_cur, lut), is_deep))
                sk = story_keys[st_idx]
                for b in bodies.values():
                    b.metriplectic_bind_clause(sk, commit_broadcast=0.0)

            for st_idx, (gt_tids, is_deep) in enumerate(gt_finals):
                sk = story_keys[st_idx]
                n_tot += 1
                if is_deep:
                    n_deep += 1
                recalled = {ak: _unit_vec(b_obj.query_recall(sk)["y_out"]) for ak, b_obj in bodies.items()}

                for raw_k in ("gated", "ungated", "empty", "random_haar"):
                    sp_r = speak_organ4_50k_mouth(recalled[raw_k], mouths_prose[raw_k], Z_cc, beta=MOUTH_BETA, compute_full_entropy=False)
                    measured_vocab_sizes.add(int(sp_r["scored_vocab_size"]))
                    ok_r = int(sp_r["spoken_token_ids"] == gt_tids)
                    if f"{raw_k}_raw" in counts:
                        counts[f"{raw_k}_raw"] += ok_r
                    if is_deep and raw_k in ("gated", "empty", "random_haar"):
                        dk = "deep_random_raw" if raw_k == "random_haar" else f"deep_{raw_k}_raw"
                        deep_counts[dk] += ok_r

                for cu_k in ("gated", "abelian", "order_shuf", "random_haar"):
                    cu = physical_c0_internal_cleanup(
                        recalled[cu_k], protos_amb, LivingMindS2Body, S2BodyConfig,
                        seed=ledger.get("fam2", "cleanup", fold_idx, dom_i, st_idx, cu_k),
                        win_thresh=CLEANUP_WIN_THRESH, n_steps=CLEANUP_N_STEPS,
                        g_recall=CLEANUP_G_RECALL, mu_recall=CLEANUP_MU_RECALL,
                        recall_drive_power=CLEANUP_DRIVE_POWER,
                    )
                    sp_c = speak_organ4_50k_mouth(cu["z_clean"], mouths_prose[cu_k], Z_cc, beta=MOUTH_BETA, compute_full_entropy=False)
                    measured_vocab_sizes.add(int(sp_c["scored_vocab_size"]))
                    counts[f"{cu_k}_cu"] += int(sp_c["spoken_token_ids"] == gt_tids)
                    if cu_k == "gated":
                        g_cu_r += 1
                        g_cu_1 += int(cu["n_lit"] == 1)
                        g_cu_abs += int(cu["abstained"])

            total_native_filler_steps += int(wire_g.n_filler_steps)
            total_active_gauge_steps += int(wire_g.n_gauge_steps)
            for b_chk in bodies.values():
                assert b_chk.wire is not None
                max_noether_err = max(max_noether_err, float(b_chk.wire.max_noether_norm_err))
            aud_g = bodies["gated"].audit_stats()
            g_ode += int(aud_g["total_ode_races"])
            g_rec_r += int(aud_g["recall_races"])
            g_rec_1 += int(bodies["gated"].recall_single_lit)

        for k, v in counts.items():
            fold_metrics[k].append(float(v / max(n_tot, 1)))
        for k, v in deep_counts.items():
            fold_metrics[k].append(float(v / max(n_deep, 1)))
        fold_metrics["s3_f1"].append(f1s_fold["s3"])
        fold_metrics["d4_f1"].append(f1s_fold["d4"])
        fold_metrics["f1_min"].append(min(f1s_fold["s3"], f1s_fold["d4"]))

    min_f1 = float(min(fold_metrics["f1_min"]))
    h2a = exp15.combine_iut({
        "raw_vs_ungated": exp15.exact_paired_wilcoxon(fold_metrics["gated_raw"], fold_metrics["ungated_raw"], seed=ledger.get("fam2", "wilcoxon", "h2a_ungated")),
        "raw_vs_empty": exp15.exact_paired_wilcoxon(fold_metrics["gated_raw"], fold_metrics["empty_raw"], seed=ledger.get("fam2", "wilcoxon", "h2a_empty")),
    })
    h2a["min_fold_op_f1"] = min_f1
    h2a["f1_gate_ge_095"] = bool(min_f1 >= 0.95)
    h2a["favorable_direction"] = bool(h2a["favorable_direction"] and h2a["f1_gate_ge_095"])
    h2b = exp15.combine_iut({
        "cu_vs_abelian": exp15.exact_paired_wilcoxon(fold_metrics["gated_cu"], fold_metrics["abelian_cu"], seed=ledger.get("fam2", "wilcoxon", "h2b_abelian")),
        "cu_vs_order_shuf": exp15.exact_paired_wilcoxon(fold_metrics["gated_cu"], fold_metrics["order_shuf_cu"], seed=ledger.get("fam2", "wilcoxon", "h2b_shuf")),
    })
    h2c = exp15.combine_iut({
        "deep_raw_vs_empty": exp15.exact_paired_wilcoxon(fold_metrics["deep_gated_raw"], fold_metrics["deep_empty_raw"], seed=ledger.get("fam2", "wilcoxon", "h2c_empty")),
        "deep_raw_vs_random_haar": exp15.exact_paired_wilcoxon(fold_metrics["deep_gated_raw"], fold_metrics["deep_random_raw"], seed=ledger.get("fam2", "wilcoxon", "h2c_random")),
    })
    holm3 = exp15.apply_holm_directional({
        "H2a_closed_loop_continuous_50k_beats_ungated_and_empty_IUT": h2a,
        "H2b_closed_loop_c0_cleanup_50k_beats_abelian_and_shuf_IUT": h2b,
        "H2c_closed_loop_deep_1024_continuous_50k_beats_empty_and_random_IUT": h2c,
    })

    return {
        "blindness_status": f"strictly_blind_keyed_namespace_{ledger.mode_tag}",
        "wall_s": round(time.perf_counter() - t0, 2),
        "n_folds": int(n_folds),
        "n_unseen_stories": int(n_folds * 20),
        "measured_scored_vocab_sizes": sorted(measured_vocab_sizes),
        "all_filler_fp": int(all_filler_fp),
        "min_fold_op_f1": min_f1,
        "mean_s3_f1": float(np.mean(fold_metrics["s3_f1"])),
        "mean_d4_f1": float(np.mean(fold_metrics["d4_f1"])),
        "means": {k: float(np.mean(v)) for k, v in fold_metrics.items()},
        "fold_metrics": fold_metrics,
        "total_native_r_bg_identity_filler_steps": int(total_native_filler_steps),
        "total_active_gauge_steps": int(total_active_gauge_steps),
        "invariants": {
            "max_orth_err": float(max_orth_err),
            "max_det_err": float(max_det_err),
            "max_noether_norm_err": float(max_noether_err),
            "max_abelian_comm": float(max_ab_comm),
        },
        "oscillator_audit": {
            "primary_gated_total_ode_races": int(g_ode),
            "primary_gated_recall_races": int(g_rec_r),
            "primary_gated_recall_single_lit_rate": float(g_rec_1 / max(1, g_rec_r)),
            "primary_gated_cleanup_races": int(g_cu_r),
            "primary_gated_cleanup_single_lit_rate": float(g_cu_1 / max(1, g_cu_r)),
            "primary_gated_cleanup_abstain_count": int(g_cu_abs),
        },
        "holm3": holm3,
    }


def _run_living_episode_goc(
    s_init: Any,
    steps_ep: Sequence[Tuple[str, Any, int]],
    Z_f: np.ndarray,
    s2i: Dict[Any, int],
    emb_lut: Dict[str, np.ndarray],
    step_keys: np.ndarray,
    burnin_keys: np.ndarray,
    op_dict: Dict[int, np.ndarray],
    is_ab: bool,
    cfg: S2BodyConfig,
    seed_body: int,
    *,
    init_pert_vec: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float, int, int]:
    """
    Execute ONE genuine living-mind episode through `LivingMindS2Body`:
      - Pre-loads `2` mutually orthogonal burn-in background registers (`burnin_keys`, exact 0.0
        dot product with all `60` step keys) so step `0` has `n_in_use = 3` and achieves `100%`
        single-lit recall with zero cold-start zero-vector dropout (`R2-P2-1`).
      - Every step `t = 0..59` transports `wire.z_work`, writes `(k_t, wire.z_work)` via Clock
        C0+C1 `present_and_learn`, and reads out `z_t = query_recall(k_t)["y_out"]` via physical C0!
    """
    wire = MetriplecticGaugeWire(AMBIENT_DIM, op_dict, is_abelian_control=is_ab)
    body = LivingMindS2Body(cfg, seed=int(seed_body), wire=wire)
    for bk in burnin_keys:
        body.present_and_learn(bk, bk, commit_broadcast=0.0)

    z0 = embed_vec_to_ambient_sphere(Z_f[s2i[s_init]], AMBIENT_DIM)
    if init_pert_vec is not None:
        z0 = _unit_vec(z0 + init_pert_vec)
    body.metriplectic_load_entity(z0)

    Zs: List[np.ndarray] = []
    Os: List[np.ndarray] = []
    for t, (txt, _s_gt, tok_op) in enumerate(steps_ep):
        emb = emb_lut[txt]
        body.metriplectic_transport_token(tok_op)
        k_t = _unit_vec(0.25 * _unit_vec(emb[:AMBIENT_DIM]) + 0.9682458365518543 * step_keys[t])
        body.present_and_learn(k_t, wire.z_work, commit_broadcast=0.0)
        rec = body.query_recall(k_t)
        z_t = _unit_vec(rec["y_out"])
        Zs.append(z_t)
        Os.append(emb[:32])
    return (
        np.stack(Zs, axis=0),
        np.stack(Os, axis=0),
        float(wire.max_noether_norm_err),
        int(body.recall_races),
        int(body.recall_single_lit),
    )


def run_family3_goc_living_mind_battery(
    Z_cc: np.ndarray,
    lut: Dict[str, Any],
    embed_cc: Callable[[str], np.ndarray],
    ledger: SeedLedger,
    *,
    n_folds: int = 20,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Family 3 (100% STRICTLY BLIND SHA-256 keyed seed namespace):
    Ruler-Calibrated `Geometry-of-Consciousness` (`C1'–C5`) Living Mind Organ-Transplant Battery:
      - REAL `LivingMindS2Body` continuous-time oscillator `present_and_learn` + `query_recall`
        on EVERY SINGLE living step (6 episodes × 60 steps = 360 living steps/fold/arm), with `2`
        orthogonal burn-in background registers so step `0` achieves clean single-lit recall.
      - FULL `50,257`-word Organ 4 Mouth fitted INDIVIDUALLY PER ARM on strictly train-only
        living episodes (`20` train eps × `6` steps = `120` living train steps/fold/arm).
      - Natural i.i.d. stochastic `75%` narrative filler stream (ZERO `t % 2` alternating artifact!).
      - Exact matched `C1'` (`dim=64, n_pool=360, n_sub=48, n_rep=3, n_null=10, min_pass=2`) AND
        exact matched `C5` (`dim_own=64, dim_other=32, lags=6, n_perm=25`) instruments!
    """
    t0 = time.perf_counter()
    d4_states = [(d, side) for d in exp15.D3_DIRS for side in ("up", "down")]
    cfg = S2BodyConfig(
        dim=AMBIENT_DIM,
        n_fast_registers=64,
        n_outer_registers=16,
        n_steps=GOC_BODY_N_STEPS,
        gap_steps=GOC_BODY_GAP_STEPS,
    )
    all_keys = _build_orthogonal_step_keys(GOC_STEPS_PER_EP + GOC_BURNIN_REGS, AMBIENT_DIM, seed=ledger.get("fam3", "step_keys"))
    step_keys = all_keys[:GOC_STEPS_PER_EP]
    burnin_keys = all_keys[GOC_STEPS_PER_EP:]

    emb_lut = {
        txt: _unit_vec(embed_cc(txt))
        for txt in (
            [t for t, _ in exp15.PROSE_D4_OPS]
            + list(exp15.PROSE_FILLERS_TRAIN)
            + [t for t, _ in exp15.PROSE_D4_TEST_PARA]
            + list(exp15.PROSE_FILLERS_TEST)
        )
    }

    arm_names = ("transplanted_nonabelian", "before_empty", "abelian_flat", "random_haar")
    metric_keys = (
        "c1_real_h1", "c1_ratio_to_p95", "c1_pass",
        "c2_nonzero_winding", "c2_n_segments", "c2_pass",
        "c3a_fisher_angle", "c3a_soi", "c3a_diam",
        "c3b_comm_holonomy", "c3b_identity_loop_closure", "c3b_goldilocks_index", "c3b_missing_op_steps",
        "c4_adj_alignment", "c4_pass_i", "c4_pas_mean", "c4_chi",
        "mouth_50k_mean_surprisal", "mouth_50k_neg_surprisal", "mouth_50k_mean_true_prob", "mouth_50k_mean_entropy",
        "c5_t0_dr2", "c5_t0_r2_full", "c5_t0_r2_base", "c5_t0_pass",
        "c5_t2_dr2", "c5_t2_pass",
        "c5_steer_abs_eff_w", "c5_steer_mean_abs_rand", "c5_steer_abs_z",
    )
    metrics_by_arm: Dict[str, Dict[str, List[float]]] = {an: {k: [] for k in metric_keys} for an in arm_names}

    max_orth_err = 0.0
    max_det_err = 0.0
    max_noether_err = 0.0
    max_ab_comm = 0.0
    tot_rec_races = {an: 0 for an in arm_names}
    tot_rec_1lit = {an: 0 for an in arm_names}
    measured_vocab_sizes: set[int] = set()

    d4_closed_mv_words = [[0, 0, 0, 0], [1, 1, 1, 1], [0, 1], [2, 2], [3, 3], [0, 2, 0, 2]]

    for fold_idx in range(n_folds):
        rng = np.random.default_rng(ledger.get("fam3", "fold_rng", fold_idx))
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
            stream, d4_states, embed_cc, n_clusters=exp15.PROSE_N_CLUSTERS, fiber_dim=exp15.PROSE_FIBER_DIM,
            cc_steps=exp15.PROSE_CC_STEPS, shrink_lambda=0.0, min_disp_floor=exp15.PROSE_MIN_DISP_FLOOR,
            seed=ledger.get("fam3", "prose_disc", fold_idx),
        )
        disc = pm["stream_discovery"]
        Z_f = disc["fiber"]["Z_fiber"]
        s2i = disc["fiber"]["state_to_idx"]
        cents = pm["cluster_centroids"]
        disc_ops = set(int(c) for c in pm["operator_cluster_ids"])
        mv_to_cid = {mv: pm["text_to_cluster"][txt] for txt, mv in exp15.PROSE_D4_OPS}
        closed_cid_words = [[mv_to_cid[m] for m in w] for w in d4_closed_mv_words]

        ops_na = {int(c): embed_o_to_so_ambient(disc["R_gated"][c], AMBIENT_DIM) for c in sorted(disc_ops)}
        ops_empty: Dict[int, np.ndarray] = {}
        ops_rand = {int(c): exp15._haar_so(AMBIENT_DIM, rng) for c in sorted(disc_ops)}

        all_p, all_n, all_c = [], [], []
        for txt, src, dst in stream:
            cid = pm["text_to_cluster"][txt]
            if cid in disc_ops:
                all_p.append(Z_f[s2i[src]])
                all_n.append(Z_f[s2i[dst]])
                all_c.append(cid)
        Zp_all, Zn_all = np.stack(all_p, axis=0), np.stack(all_n, axis=0)
        Q_schur = real_schur_torus_basis(exp15._polar_orth_canonical(Zp_all.T @ Zn_all))
        ops_ab: Dict[int, np.ndarray] = {}
        for cid in sorted(disc_ops):
            mask = [j for j, c in enumerate(all_c) if c == cid]
            if mask:
                ops_ab[int(cid)] = embed_o_to_so_ambient(
                    exp15.fit_abelian_torus_u1(Zp_all[mask].T @ Zn_all[mask], Q_schur).T, AMBIENT_DIM
                )
        ab_keys = sorted(ops_ab.keys())
        for i_a in range(len(ab_keys)):
            for i_b in range(i_a + 1, len(ab_keys)):
                Ra, Rb = ops_ab[ab_keys[i_a]], ops_ab[ab_keys[i_b]]
                max_ab_comm = max(max_ab_comm, float(np.linalg.norm(Ra @ Rb - Rb @ Ra, ord="fro")))

        X_m = np.stack([embed_vec_to_ambient_sphere(Z_f[s2i[s_st]], AMBIENT_DIM) for s_st in d4_states], axis=0)
        cid_lut = {txt: int(np.argmax(cents @ emb)) for txt, emb in emb_lut.items()}

        train_ep_scripts: List[Tuple[Any, List[Tuple[str, Any, int]]]] = []
        for tr_i in range(GOC_TRAIN_EPS_PER_FOLD):
            rng_tr = np.random.default_rng(ledger.get("fam3", "train_ep_script", fold_idx, tr_i))
            s_cur = d4_states[int(rng_tr.integers(0, len(d4_states)))]
            s_init = s_cur
            steps_tr: List[Tuple[str, Any, int]] = []
            for _t in range(GOC_TRAIN_STEPS_PER_EP):
                txt, mv = exp15.PROSE_D4_OPS[int(rng_tr.integers(0, len(exp15.PROSE_D4_OPS)))]
                s_cur = exp15._prose_d4_apply(s_cur, mv)
                cid_hat = cid_lut[txt]
                tok_op = cid_hat if cid_hat in disc_ops else -1
                steps_tr.append((txt, s_cur, tok_op))
            train_ep_scripts.append((s_init, steps_tr))

        ep_scripts: List[Tuple[Any, List[Tuple[str, Any, int]]]] = []
        for ep_i in range(GOC_EPS_PER_FOLD):
            rng_ep = np.random.default_rng(ledger.get("fam3", "test_ep_script", fold_idx, ep_i))
            s_cur = d4_states[int(rng_ep.integers(0, len(d4_states)))]
            s_init = s_cur
            steps_ep: List[Tuple[str, Any, int]] = []
            for _t in range(GOC_STEPS_PER_EP):
                if rng_ep.random() < GOC_FILLER_FRAC:
                    txt = exp15.PROSE_FILLERS_TEST[int(rng_ep.integers(0, len(exp15.PROSE_FILLERS_TEST)))]
                else:
                    txt, mv = exp15.PROSE_D4_TEST_PARA[int(rng_ep.integers(0, len(exp15.PROSE_D4_TEST_PARA)))]
                    s_cur = exp15._prose_d4_apply(s_cur, mv)
                cid_hat = cid_lut[txt]
                tok_op = cid_hat if cid_hat in disc_ops else -1
                steps_ep.append((txt, s_cur, tok_op))
            ep_scripts.append((s_init, steps_ep))

        arm_specs = (
            ("transplanted_nonabelian", ops_na, False),
            ("before_empty", ops_empty, False),
            ("abelian_flat", ops_ab, True),
            ("random_haar", ops_rand, False),
        )

        for an, od, is_ab in arm_specs:
            w_chk = MetriplecticGaugeWire(AMBIENT_DIM, od, is_abelian_control=is_ab)
            wid = w_chk.verify_algebraic_identities()
            max_orth_err = max(max_orth_err, float(wid["max_orth_err"]))
            max_det_err = max(max_det_err, float(wid["max_det_err"]))

            Z_tr_l, Y_tr_l = [], []
            for tr_i, (s_init_tr, steps_tr) in enumerate(train_ep_scripts):
                Z_tr_ep, _, mn_tr, _, _ = _run_living_episode_goc(
                    s_init_tr, steps_tr, Z_f, s2i, emb_lut, step_keys, burnin_keys, od, is_ab, cfg,
                    seed_body=ledger.get("fam3", "train_ep_body", fold_idx, an, tr_i),
                )
                max_noether_err = max(max_noether_err, mn_tr)
                Z_tr_l.append(Z_tr_ep)
                Y_tr_l.append(np.stack([Z_cc[lut["d4_dir_ids"][s_gt[0]]] for _, s_gt, _ in steps_tr], axis=0))
            P_dir_arm = fit_analytical_organ4_mouth(
                np.concatenate(Z_tr_l, axis=0),
                [np.concatenate(Y_tr_l, axis=0)],
                ridge_lambda=MOUTH_RIDGE_LAMBDA,
            )[0]

            c3b = run_c3b_gauge_holonomy_and_closure(od, closed_cid_words, X_m, dim=AMBIENT_DIM)

            own_l, other_l, surp_l, prob_true_l, ent_l, spd_l, ep_l = [], [], [], [], [], [], []
            c2_nz_list, c2_seg_list, c2_pass_list = [], [], []
            c3a_ang_list, c3a_soi_list, c3a_diam_list = [], [], []
            c4_adj_list, c4_pass_list, c4_pas_list = [], [], []
            z_ep0: Optional[np.ndarray] = None

            for ep_i, (s_init, steps_ep) in enumerate(ep_scripts):
                Z_arr, O_arr, mn_ep, rr_ep, r1_ep = _run_living_episode_goc(
                    s_init, steps_ep, Z_f, s2i, emb_lut, step_keys, burnin_keys, od, is_ab, cfg,
                    seed_body=ledger.get("fam3", "test_ep_body", fold_idx, an, ep_i),
                )
                max_noether_err = max(max_noether_err, mn_ep)
                tot_rec_races[an] += rr_ep
                tot_rec_1lit[an] += r1_ep

                P_arr, H_arr = mouth_full_vocab_distribution_batch(Z_arr, P_dir_arm, Z_cc, beta=MOUTH_BETA)
                measured_vocab_sizes.add(int(P_arr.shape[1]))
                gt_dir_tids = np.asarray([lut["d4_dir_ids"][s_gt[0]] for _, s_gt, _ in steps_ep], dtype=np.int64)
                tp_arr = P_arr[np.arange(len(steps_ep)), gt_dir_tids]
                surp_arr = -np.log(np.maximum(tp_arr, 1e-12))

                Zc = center_renorm(Z_arr)
                c2_ep = run_c2_looping_battery(Zc, min_lag=GOC_C2_MIN_LAG, q=GOC_C2_Q)
                c3a_ep = run_c3a_fisher_holonomy_battery(P_arr, c2_ep["segments"], seed=ledger.get("fam3", "c3a_ep", fold_idx, an, ep_i))
                c4_ep = run_c4_poise_battery(Zc, [], sigma=0.0, n_shuffle=GOC_C4_N_SHUFFLE, seed=ledger.get("fam3", "c4_ep", fold_idx, an, ep_i))

                c2_nz_list.append(float(c2_ep["n_nonzero_winding"]))
                c2_seg_list.append(float(c2_ep["n_returning_segments"]))
                c2_pass_list.append(1.0 if c2_ep["pass"] else 0.0)
                c3a_ang_list.append(float(c3a_ep["mean_angle"]))
                c3a_soi_list.append(float(c3a_ep["mean_soi"]))
                c3a_diam_list.append(float(c3a_ep["diam"]))
                c4_adj_list.append(float(c4_ep["adjacent_alignment"]))
                c4_pass_list.append(1.0 if c4_ep["pass_i"] else 0.0)
                c4_pas_list.append(float(c4_ep["mean_pas_centered"]))

                spds = np.r_[1.0 - np.sum(Z_arr[1:] * Z_arr[:-1], axis=1), np.nan]
                own_l.append(Z_arr)
                other_l.append(O_arr)
                surp_l.append(surp_arr)
                prob_true_l.append(tp_arr)
                ent_l.append(H_arr)
                spd_l.append(spds)
                ep_l.append(np.full(GOC_STEPS_PER_EP, ep_i, dtype=np.int64))
                if ep_i == 0:
                    z_ep0 = Z_arr

            pas_pert_runs: List[np.ndarray] = []
            s_init0, steps0 = ep_scripts[0]
            for p_sd in range(5):
                rng_p = np.random.default_rng(ledger.get("fam3", "c4_pert_vec", fold_idx, an, p_sd))
                pert_v = GOC_C4_SIGMA * rng_p.standard_normal(AMBIENT_DIM)
                Z_p, _, mn_p, _, _ = _run_living_episode_goc(
                    s_init0, steps0, Z_f, s2i, emb_lut, step_keys, burnin_keys, od, is_ab, cfg,
                    seed_body=ledger.get("fam3", "c4_pert_body", fold_idx, an, p_sd),
                    init_pert_vec=pert_v,
                )
                max_noether_err = max(max_noether_err, mn_p)
                pas_pert_runs.append(pas_sphere_prefix(center_renorm(Z_p)))
            assert z_ep0 is not None
            c4_chi_res = run_c4_poise_battery(
                center_renorm(z_ep0), pas_pert_runs, sigma=GOC_C4_SIGMA,
                n_shuffle=GOC_C4_N_SHUFFLE, seed=ledger.get("fam3", "c4_chi", fold_idx, an),
            )

            OWN = np.concatenate(own_l, axis=0)
            OTHER = np.concatenate(other_l, axis=0)
            SURP = np.concatenate(surp_l, axis=0)
            PROB_T = np.concatenate(prob_true_l, axis=0)
            ENT = np.concatenate(ent_l, axis=0)
            SPD = np.concatenate(spd_l, axis=0)
            EP = np.concatenate(ep_l, axis=0)

            n_perm_c5 = 9 if dry_run else GOC_C5_N_PERM
            c5_t0 = run_c5_self_access_battery(OWN, OTHER, SURP, EP, lags=GOC_C5_LAGS, n_folds=3, n_perm=n_perm_c5, seed=ledger.get("fam3", "c5_t0", fold_idx, an))
            c5_t2 = run_c5_self_access_battery(OWN, OTHER, SPD, EP, lags=GOC_C5_LAGS, n_folds=3, n_perm=n_perm_c5, seed=ledger.get("fam3", "c5_t2", fold_idx, an))

            # Always draw c5_steer_dirs seed for deterministic ledger parity even if sd_probe == 0
            sd_steer = ledger.get("fam3", "c5_steer_dirs", fold_idx, an)
            w_probe = c5_t0["probe_w"]
            sd_probe = c5_t0["probe_proj_sd"]
            if sd_probe < 1e-10 or float(np.linalg.norm(w_probe)) < 1e-10:
                abs_eff_w, mean_abs_rand, abs_z_steer = 0.0, 0.0, 0.0
            else:
                Z_sub = OWN[::GOC_C5_STEER_STRIDE]
                n_rdir = 6 if dry_run else GOC_C5_STEER_N_RAND
                all_dirs: List[Tuple[np.ndarray, float]] = [(w_probe, sd_probe)] + sample_cov_matched_directions(OWN, n_rdir, seed=sd_steer)
                blocks_pm = []
                for dv, dsd in all_dirs:
                    delta = GOC_C5_STEER_ALPHA * dsd * dv
                    blocks_pm.append(Z_sub + delta[None, :])
                    blocks_pm.append(Z_sub - delta[None, :])
                Z_stack = np.vstack(blocks_pm)
                P_stack, H_stack = mouth_full_vocab_distribution_batch(Z_stack, P_dir_arm, Z_cc, beta=MOUTH_BETA)
                measured_vocab_sizes.add(int(P_stack.shape[1]))
                m_sub = len(Z_sub)
                effs = []
                for d_i in range(len(all_dirs)):
                    hp = H_stack[(2 * d_i) * m_sub : (2 * d_i + 1) * m_sub]
                    hm = H_stack[(2 * d_i + 1) * m_sub : (2 * d_i + 2) * m_sub]
                    effs.append(float(np.mean(hp - hm)))
                eff_w = effs[0]
                rands = np.asarray(effs[1:], dtype=np.float64)
                abs_eff_w = float(abs(eff_w))
                mean_abs_rand = float(np.mean(np.abs(rands)))
                abs_z_steer = float(abs((eff_w - float(np.mean(rands))) / (float(np.std(rands)) + 1e-12)))

            c1_fold = run_c1_shape_battery(
                OWN, k=8, n_sub=GOC_C1_N_SUB, n_rep=GOC_C1_N_REP,
                n_null=GOC_C1_N_NULL, min_pass=GOC_C1_MIN_PASS, seed=ledger.get("fam3", "c1_fold", fold_idx, an),
            )

            ma = metrics_by_arm[an]
            ma["c1_real_h1"].append(float(c1_fold["mean_real_h1"]))
            ma["c1_ratio_to_p95"].append(float(c1_fold["mean_ratio_to_p95"]))
            ma["c1_pass"].append(1.0 if c1_fold["pass"] else 0.0)
            ma["c2_nonzero_winding"].append(float(np.mean(c2_nz_list)))
            ma["c2_n_segments"].append(float(np.mean(c2_seg_list)))
            ma["c2_pass"].append(1.0 if np.mean(c2_pass_list) >= 0.5 else float(np.mean(c2_pass_list)))  # fold mean pass rate
            ma["c2_pass"][-1] = float(np.mean(c2_pass_list))
            ma["c3a_fisher_angle"].append(float(np.mean(c3a_ang_list)))
            ma["c3a_soi"].append(float(np.mean(c3a_soi_list)))
            ma["c3a_diam"].append(float(np.mean(c3a_diam_list)))
            ma["c3b_comm_holonomy"].append(float(c3b["mean_comm_holonomy"]))
            ma["c3b_identity_loop_closure"].append(float(c3b["mean_identity_loop_closure"]))
            ma["c3b_goldilocks_index"].append(float(c3b["goldilocks_holonomy_closure_index"]))
            ma["c3b_missing_op_steps"].append(float(c3b["n_missing_op_steps"]))
            ma["c4_adj_alignment"].append(float(np.mean(c4_adj_list)))
            ma["c4_pass_i"].append(float(np.mean(c4_pass_list)))
            ma["c4_pas_mean"].append(float(np.mean(c4_pas_list)))
            ma["c4_chi"].append(float(c4_chi_res["susceptibility_chi"]))
            ma["mouth_50k_mean_surprisal"].append(float(np.mean(SURP)))
            ma["mouth_50k_neg_surprisal"].append(-float(np.mean(SURP)))
            ma["mouth_50k_mean_true_prob"].append(float(np.mean(PROB_T)))
            ma["mouth_50k_mean_entropy"].append(float(np.mean(ENT)))
            ma["c5_t0_dr2"].append(float(c5_t0["dR2"]))
            ma["c5_t0_r2_full"].append(float(c5_t0["R2_full"]))
            ma["c5_t0_r2_base"].append(float(c5_t0["R2_base"]))
            ma["c5_t0_pass"].append(1.0 if c5_t0["pass_a"] else 0.0)
            ma["c5_t2_dr2"].append(float(c5_t2["dR2"]))
            ma["c5_t2_pass"].append(1.0 if c5_t2["pass_a"] else 0.0)
            ma["c5_steer_abs_eff_w"].append(abs_eff_w)
            ma["c5_steer_mean_abs_rand"].append(mean_abs_rand)
            ma["c5_steer_abs_z"].append(abs_z_steer)

    na = metrics_by_arm["transplanted_nonabelian"]
    em = metrics_by_arm["before_empty"]
    ab = metrics_by_arm["abelian_flat"]
    rh = metrics_by_arm["random_haar"]
    zeros_n = [0.0] * n_folds

    h3a = exp15.combine_iut({
        "surprisal_50k_vs_empty": exp15.exact_paired_wilcoxon(na["mouth_50k_neg_surprisal"], em["mouth_50k_neg_surprisal"], seed=ledger.get("fam3", "wilcoxon", "h3a_empty")),
        "surprisal_50k_vs_abelian": exp15.exact_paired_wilcoxon(na["mouth_50k_neg_surprisal"], ab["mouth_50k_neg_surprisal"], seed=ledger.get("fam3", "wilcoxon", "h3a_abelian")),
        "surprisal_50k_vs_random_haar": exp15.exact_paired_wilcoxon(na["mouth_50k_neg_surprisal"], rh["mouth_50k_neg_surprisal"], seed=ledger.get("fam3", "wilcoxon", "h3a_random")),
    })
    h3b = exp15.combine_iut({
        "identity_loop_closure_vs_random_haar": exp15.exact_paired_wilcoxon(na["c3b_identity_loop_closure"], rh["c3b_identity_loop_closure"], seed=ledger.get("fam3", "wilcoxon", "h3b_lc")),
        "goldilocks_G_hol_vs_random_haar": exp15.exact_paired_wilcoxon(na["c3b_goldilocks_index"], rh["c3b_goldilocks_index"], seed=ledger.get("fam3", "wilcoxon", "h3b_ghol")),
    })
    h3c = exp15.combine_iut({
        "c5_t0_dr2_gt_zero": exp15.exact_paired_wilcoxon(na["c5_t0_dr2"], zeros_n, seed=ledger.get("fam3", "wilcoxon", "h3c_zero")),
        "c5_t0_dr2_vs_empty": exp15.exact_paired_wilcoxon(na["c5_t0_dr2"], em["c5_t0_dr2"], seed=ledger.get("fam3", "wilcoxon", "h3c_empty")),
        "c5_t0_dr2_vs_abelian": exp15.exact_paired_wilcoxon(na["c5_t0_dr2"], ab["c5_t0_dr2"], seed=ledger.get("fam3", "wilcoxon", "h3c_abelian")),
    })
    holm3_f3 = exp15.apply_holm_directional({
        "H3a_full_50k_mouth_surprisal_beats_per_arm_controls_IUT": h3a,
        "H3b_empirical_closure_and_goldilocks_beats_random_haar_IUT": h3b,
        "H3c_c5_authentic_dr2_self_access_positive_and_beats_controls_IUT": h3c,
    })

    summary_means = {an: {k: float(np.mean(v)) for k, v in md.items()} for an, md in metrics_by_arm.items()}
    rec_rates = {an: float(tot_rec_1lit[an] / max(1, tot_rec_races[an])) for an in arm_names}

    return {
        "blindness_status": f"strictly_blind_keyed_namespace_{ledger.mode_tag}",
        "wall_s": round(time.perf_counter() - t0, 2),
        "n_folds": int(n_folds),
        "steps_per_fold_per_arm": int(GOC_EPS_PER_FOLD * GOC_STEPS_PER_EP),
        "burnin_orthogonal_registers": GOC_BURNIN_REGS,
        "measured_scored_vocab_sizes": sorted(measured_vocab_sizes),
        "real_living_mind_query_recall_used": True,
        "per_arm_train_only_mouth_fitted": True,
        "stochastic_iid_filler_frac": GOC_FILLER_FRAC,
        "algebraic_identities_reference": {
            "note": "Exact algebraic zeros (NOT counted as empirical statistical hypotheses in H3b).",
            "before_empty_comm_holonomy": summary_means["before_empty"]["c3b_comm_holonomy"],
            "before_empty_goldilocks_index": summary_means["before_empty"]["c3b_goldilocks_index"],
            "abelian_flat_comm_holonomy": summary_means["abelian_flat"]["c3b_comm_holonomy"],
            "abelian_flat_goldilocks_index": summary_means["abelian_flat"]["c3b_goldilocks_index"],
        },
        "arm_means": summary_means,
        "fold_metrics_by_arm": metrics_by_arm,
        "oscillator_audit": {
            "recall_races_by_arm": tot_rec_races,
            "recall_single_lit_rate_by_arm": rec_rates,
            "primary_recall_single_lit_rate": rec_rates["transplanted_nonabelian"],
        },
        "invariants": {
            "max_orth_err": float(max_orth_err),
            "max_det_err": float(max_det_err),
            "max_noether_norm_err": float(max_noether_err),
            "max_abelian_comm": float(max_ab_comm),
        },
        "holm3": holm3_f3,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-NEXT-17 (v2.1.0) Organ 4 50K Mouth & GoC C1'-C5 Confirmatory Benchmark")
    parser.add_argument("--dry-run", action="store_true", help="Fast 4-fold dry run on disjoint keyed namespace dry_run_v21")
    args = parser.parse_args()

    t0 = time.perf_counter()
    n_folds = 4 if args.dry_run else 20
    mode_tag = MODE_TAG_DRY_RUN if args.dry_run else MODE_TAG_CONFIRMATORY
    mode = "dry_run_4fold_v21" if args.dry_run else "confirmatory_20fold_v21"
    out_path = OUT_JSON_DRY_V21 if args.dry_run else OUT_JSON_REAL

    # Pre-flight clean-git gate in confirmatory mode
    git_dirty_pre = git_is_dirty(PM_ROOT)
    if (not args.dry_run) and git_dirty_pre:
        raise RuntimeError(
            "PRE-FLIGHT ABORT: Confirmatory mode requires clean git status in platonic-manifolds/! "
            "Commit all tracked changes cleanly before executing confirmatory_20fold_v21."
        )

    # Pre-flight machine-checked seed disjointness gate!
    seed_disjoint = verify_seed_disjointness()
    if not seed_disjoint["passed"]:
        raise RuntimeError(f"PRE-FLIGHT ABORT: Seed disjointness check failed: {seed_disjoint}")
    ledger = SeedLedger(mode_tag)

    print("=" * 96, flush=True)
    print(f"EXP-NEXT-17 (CONV-023, v2.1.0) PURE CPU64 50K MOUTH & GoC BATTERY (mode={mode})", flush=True)
    print(
        f"  Seed Disjointness: PASS (dry={seed_disjoint['n_dry_run_unique']}, conf={seed_disjoint['n_confirmatory_unique']}, "
        f"overlap={seed_disjoint['n_cross_mode_overlap']}, min_seed={seed_disjoint['min_derived_seed']})",
        flush=True,
    )
    print("=" * 96, flush=True)

    ml_loaded_start = [m for m in FORBIDDEN_ML_MODULES if m in sys.modules]
    if ml_loaded_start:
        raise RuntimeError(f"Forbidden ML modules loaded: {ml_loaded_start}")

    exp16_res_data = json.loads(EXP16_RESULTS_JSON.read_text(encoding="utf-8"))
    exp16_tracked_locks = exp16_res_data["sha256_locks"]

    sha_locks: Dict[str, str] = {
        "preregistration_md": sha256_file(PREREG_MD),
        "bench_py": sha256_file(BENCH_PY),
        "goc_battery_and_mouth_py": sha256_file(GOC_MOD_PY),
        "exp16_results_json": sha256_file(EXP16_RESULTS_JSON),
        "living_mind_organ_transplant_py": sha256_file(TRANSPLANT_MOD_PY),
        "d433_body_py": sha256_file(D433_BODY_PY),
        "d433_data_py": sha256_file(D433_DATA_PY),
        "cc_atlas_npz": sha256_file(CC_ATLAS_NPZ),
        "gpt2_tokenizer_json": sha256_file(GPT2_TOK_JSON),
    }
    pin_checks: Dict[str, bool] = {}
    for pk, prefix in PINNED_SHA256_PREFIXES.items():
        ok_p = sha_locks[pk].startswith(prefix)
        pin_checks[pk] = ok_p
        if not ok_p:
            raise RuntimeError(f"Pinned SHA-256 mismatch for {pk}: got {sha_locks[pk]}, expected prefix {prefix}")
    if sha_locks["living_mind_organ_transplant_py"] != exp16_tracked_locks["living_mind_organ_transplant_py"]:
        raise RuntimeError("living_mind_organ_transplant.py SHA-256 diverged from tracked EXP-NEXT-16 JSON!")

    # 0. Pre-Flight GoC Synthetic Calibration Rulers (matched C1' & matched C5 arm config!)
    print("\n[Pre-Flight] Calibrating GoC synthetic rulers (matched C1' dim=64, C2, C3a, C3', matched C5 dim=64/32)...", flush=True)
    rulers = run_preflight_calibration_rulers(ledger)
    print(
        f"  Passing Rulers valid={rulers['passing_rulers_valid']} | C1'={rulers['c1_exact_vr_h1_ruler']['ruler_passed']} "
        f"| C2={rulers['c2_looping_ruler']['ruler_passed']} | C3a={rulers['c3a_fisher_holonomy_ruler']['ruler_passed']} "
        f"| C5={rulers['c5_self_access_ruler']['ruler_passed']} (pos_dR2={rulers['c5_self_access_ruler']['pos_dR2']:.3f}, neg_dR2={rulers['c5_self_access_ruler']['neg_dR2']:.3f}) "
        f"| C3'={rulers['c3_prime_curvature_ruler']['status']}",
        flush=True,
    )

    Z_cc, tok, lut = load_50k_atlas_and_tokenizer()
    embed_cc = exp15.load_cc_embedder()

    # 1. Family 1
    print("\n[Family 1] Stressed LivingMind -> Continuous 50K & C0-Cleaned 50K Mouth (Per-Arm Train Mouths)...", flush=True)
    fam1, exp16_cache_locks = run_family1_open_vocab_50k_mouth_on_harvested_organs(
        Z_cc, tok, lut, embed_cc, exp16_tracked_locks, ledger, n_folds_eval=n_folds,
    )
    sha_locks.update(exp16_cache_locks)
    for ck in exp16_cache_locks:
        pin_checks[ck] = True
    f1_raw = fam1["arms"]["mouth_50k_soft_gated_raw_slots"]
    f1_cu = fam1["arms"]["mouth_50k_soft_gated_c0_cleanup"]
    print(
        f"  Continuous Raw 50K={f1_raw['overall_50k_exact']*100:.2f}% vs Empty={fam1['arms']['mouth_50k_before_empty_raw']['overall_50k_exact']*100:.2f}% "
        f"| Abelian={fam1['arms']['mouth_50k_abelian_raw']['overall_50k_exact']*100:.2f}% | RandHaar={fam1['arms']['mouth_50k_random_haar_raw']['overall_50k_exact']*100:.2f}% "
        f"|| C0-Cleaned 50K={f1_cu['overall_50k_exact']*100:.2f}% (Top5={f1_cu['overall_50k_top5']*100:.1f}%)",
        flush=True,
    )

    # 2. Family 2
    print(f"\n[Family 2] Strictly Blind Closed-Loop Ear -> LivingMind -> 50K Mouth (ns={mode_tag})...", flush=True)
    fam2 = run_family2_closed_loop_ear_mind_50k_mouth(Z_cc, lut, embed_cc, ledger, n_folds=n_folds)
    print(
        f"  Continuous 50K={fam2['means']['gated_raw']*100:.2f}% (Ungated={fam2['means']['ungated_raw']*100:.2f}%, "
        f"Empty={fam2['means']['empty_raw']*100:.2f}%, Deep1024={fam2['means']['deep_gated_raw']*100:.2f}% vs Rand={fam2['means']['deep_random_raw']*100:.2f}%) "
        f"|| C0-Clean={fam2['means']['gated_cu']*100:.2f}% (Abelian={fam2['means']['abelian_cu']*100:.2f}%, Shuf={fam2['means']['order_shuf_cu']*100:.2f}%) "
        f"| min_F1={fam2['min_fold_op_f1']:.4f}, FP={fam2['all_filler_fp']}",
        flush=True,
    )

    # 3. Family 3
    print(f"\n[Family 3] Strictly Blind GoC Living-Mind Oscillator Battery (REAL query_recall + 2 burn-in, FULL 50K, ns={mode_tag})...", flush=True)
    fam3 = run_family3_goc_living_mind_battery(Z_cc, lut, embed_cc, ledger, n_folds=n_folds, dry_run=args.dry_run)
    m3_na, m3_em, m3_ab, m3_rh = (fam3["arm_means"][k] for k in ("transplanted_nonabelian", "before_empty", "abelian_flat", "random_haar"))
    print(
        f"  Full-50K Surp: NA={m3_na['mouth_50k_mean_surprisal']:.3f} vs Empty={m3_em['mouth_50k_mean_surprisal']:.3f}, "
        f"Ab={m3_ab['mouth_50k_mean_surprisal']:.3f}, Rand={m3_rh['mouth_50k_mean_surprisal']:.3f} | "
        f"Recall 1-lit={fam3['oscillator_audit']['primary_recall_single_lit_rate']*100:.2f}%",
        flush=True,
    )
    print(
        f"  C3b G_hol: NA={m3_na['c3b_goldilocks_index']:.3f} vs Rand={m3_rh['c3b_goldilocks_index']:.3f} "
        f"(Closure: {m3_na['c3b_identity_loop_closure']:.3f} vs {m3_rh['c3b_identity_loop_closure']:.3f}) | "
        f"C5 T0 dR2: NA={m3_na['c5_t0_dr2']:+.4f} vs Empty={m3_em['c5_t0_dr2']:+.4f}, Ab={m3_ab['c5_t0_dr2']:+.4f}, Rand={m3_rh['c5_t0_dr2']:+.4f}",
        flush=True,
    )
    print(
        f"  Secondary GoC: C1' pass_rate(NA/Em/Ab/Rh)={m3_na['c1_pass']:.2f}/{m3_em['c1_pass']:.2f}/{m3_ab['c1_pass']:.2f}/{m3_rh['c1_pass']:.2f} | "
        f"C2 wind={m3_na['c2_nonzero_winding']:.2f}/{m3_em['c2_nonzero_winding']:.2f}/{m3_ab['c2_nonzero_winding']:.2f}/{m3_rh['c2_nonzero_winding']:.2f} | "
        f"C4 pass_i={m3_na['c4_pass_i']:.2f}/{m3_em['c4_pass_i']:.2f}/{m3_ab['c4_pass_i']:.2f}/{m3_rh['c4_pass_i']:.2f} (Empty chi={m3_em['c4_chi']:.4f}) | "
        f"C5b |z|={m3_na['c5_steer_abs_z']:.2f}/{m3_em['c5_steer_abs_z']:.2f}/{m3_ab['c5_steer_abs_z']:.2f}/{m3_rh['c5_steer_abs_z']:.2f}",
        flush=True,
    )

    # Verify EVERY runtime-drawn seed was enumerated and disjoint from the opposite mode!
    used_vals = [v for _, v in ledger.used]
    expected_this = {v for _, v in enumerate_all_mode_seeds(mode_tag, n_folds=n_folds)}
    other_tag = MODE_TAG_CONFIRMATORY if args.dry_run else MODE_TAG_DRY_RUN
    other_n = 20 if args.dry_run else 4
    expected_other = {v for _, v in enumerate_all_mode_seeds(other_tag, n_folds=other_n)}
    runtime_seed_audit_ok = (
        len(used_vals) == len(set(used_vals))
        and set(used_vals) == expected_this
        and set(used_vals).isdisjoint(expected_other)
        and min(used_vals) >= LEGACY_SEED_FLOOR
    )

    ml_loaded_end = [m for m in FORBIDDEN_ML_MODULES if m in sys.modules]
    ast_audit = verify_zero_argmax_in_c0_callchain_ast()
    git_head_pm = git_rev_parse(PM_ROOT)
    git_head_found = git_rev_parse(FOUNDATION_ROOT)
    git_dirty_post = git_is_dirty(PM_ROOT)
    zero_writes_to_foundation = (
        _LM_CORE_SNAPSHOT_BEFORE == _snapshot_dir(LM_CORE_DIR)
        and _FOUNDATION_GIT_STATUS_BEFORE == _git_status_text(FOUNDATION_ROOT)
        and sha256_file(D433_BODY_PY).startswith(PINNED_SHA256_PREFIXES["d433_body_py"])
        and sha256_file(D433_DATA_PY).startswith(PINNED_SHA256_PREFIXES["d433_data_py"])
    )
    max_orth_all = max(fam1["invariants"]["max_orth_err"], fam2["invariants"]["max_orth_err"], fam3["invariants"]["max_orth_err"])
    max_det_all = max(fam1["invariants"]["max_det_err"], fam2["invariants"]["max_det_err"], fam3["invariants"]["max_det_err"])
    max_noether_all = max(fam1["invariants"]["max_noether_norm_err"], fam2["invariants"]["max_noether_norm_err"], fam3["invariants"]["max_noether_norm_err"])
    max_abelian_comm_all = max(fam1["invariants"]["max_abelian_comm"], fam2["invariants"]["max_abelian_comm"], fam3["invariants"]["max_abelian_comm"])

    mandatory_audits = {
        "zero_ml_imports": len(ml_loaded_end) == 0,
        "git_clean_platonic_manifolds": (not git_dirty_pre) and (not git_dirty_post),
        "seed_disjointness_and_runtime_ledger_verified": bool(seed_disjoint["passed"] and runtime_seed_audit_ok),
        "all_14_sha_locks_and_11_upstream_pins_verified": (len(sha_locks) == 14 and all(bool(v) for v in sha_locks.values()) and len(pin_checks) == 11 and all(pin_checks.values())),
        "zero_writes_to_foundation": bool(zero_writes_to_foundation),
        "zero_argmax_in_c0_cleanup_and_d433_full_file_ast": bool(ast_audit["passed"]),
        "passing_calibration_rulers_valid": bool(rulers["passing_rulers_valid"]),
        "so64_orth_err_lt_1e13": max_orth_all < 1e-13,
        "so64_det_err_lt_1e13": max_det_all < 1e-13,
        "noether_norm_err_lt_1e13": max_noether_all < 1e-13,
        "abelian_comm_lt_1e13": max_abelian_comm_all < 1e-13,
        "fam1_recall_single_lit_ge_095": f1_cu["oscillator_audit"]["recall_single_lit_rate"] >= 0.95,
        "fam1_cleanup_single_lit_ge_095": f1_cu["oscillator_audit"]["cleanup_single_lit_rate"] >= 0.95,
        "fam2_recall_single_lit_ge_095": fam2["oscillator_audit"]["primary_gated_recall_single_lit_rate"] >= 0.95,
        "fam2_cleanup_single_lit_ge_095": fam2["oscillator_audit"]["primary_gated_cleanup_single_lit_rate"] >= 0.95,
        "fam2_all_filler_fp_exact_zero": fam2["all_filler_fp"] == 0,
        "fam2_min_fold_op_f1_ge_095": fam2["min_fold_op_f1"] >= 0.95,
        "fam3_recall_single_lit_ge_095": fam3["oscillator_audit"]["primary_recall_single_lit_rate"] >= 0.95,
        "full_50257_vocab_measured_across_all_3_families": bool(
            fam1["measured_scored_vocab_sizes"] == [50257]
            and fam2["measured_scored_vocab_sizes"] == [50257]
            and fam3["measured_scored_vocab_sizes"] == [50257]
        ),
    }
    mandatory_audits["all_mandatory_audits_passed"] = all(mandatory_audits.values())

    scorecard: Dict[str, Any] = {}
    n_pass = 0
    for f_label, f_dict in (("fam1", fam1), ("fam2", fam2), ("fam3", fam3)):
        for hk, hv in f_dict["holm3"].items():
            scorecard[hk] = {"family": f_label, "p_raw": hv["p_raw"], "p_holm": hv["p_holm"], "passed": bool(hv["passed"])}
            n_pass += int(bool(hv["passed"]))

    wall_s = round(time.perf_counter() - t0, 2)
    payload = {
        "experiment": "exp_next_17_stage_s3_living_mind_mouth_and_goc",
        "protocol_version": "2.1.0",
        "mode": mode,
        "seed_namespace": mode_tag,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "zero_nn_version": zero_nn.__version__,
        "n_folds": n_folds,
        "total_cpu_wall_s": wall_s,
        "git_head_platonic_manifolds": git_head_pm,
        "git_head_foundation": git_head_found,
        "git_dirty_platonic_manifolds_pre": git_dirty_pre,
        "git_dirty_platonic_manifolds_post": git_dirty_post,
        "seed_disjointness_audit": {
            **seed_disjoint,
            "runtime_seeds_drawn": len(used_vals),
            "runtime_seeds_unique": len(set(used_vals)),
            "runtime_matches_exact_enumeration": bool(set(used_vals) == expected_this),
            "runtime_disjoint_from_other_mode": bool(set(used_vals).isdisjoint(expected_other)),
        },
        "sha256_locks": sha_locks,
        "pinned_upstream_sha_checks": pin_checks,
        "c0_callchain_ast_audit": ast_audit,
        "global_invariants": {
            "max_orth_err": float(max_orth_all),
            "max_det_err": float(max_det_all),
            "max_noether_norm_err": float(max_noether_all),
            "max_abelian_comm": float(max_abelian_comm_all),
        },
        "preflight_calibration_rulers": rulers,
        "family1_open_vocab_50k_mouth": fam1,
        "family2_closed_loop_ear_mind_50k_mouth": fam2,
        "family3_goc_living_mind_battery": fam3,
        "audits": mandatory_audits,
        "scorecard": {"n_passed": n_pass, "n_total": 9, "hypotheses": scorecard},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 96, flush=True)
    print(f"EXP-NEXT-17 ({mode}) DONE in {wall_s:.2f}s | Scorecard: {n_pass}/9 PASS | Mandatory Audits: {mandatory_audits['all_mandatory_audits_passed']}", flush=True)
    print(f"Saved -> {out_path.relative_to(PM_ROOT)}", flush=True)
    print("=" * 96, flush=True)


if __name__ == "__main__":
    main()
