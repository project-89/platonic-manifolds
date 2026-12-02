#!/usr/bin/env python3
"""
EXP-NEXT-20 (CONV-026, v1.0.2):
Scaling to `10,240` Coupled Oscillators: `K = 8` High-Dimensional Spontaneous
Organogenesis, Scale-Invariant Lit-Only Sparse Multi-Tier NPD Meta-Oscillators
(`> 1,000x` Memory Compression & `1-of-8 -> 7`-Organ Sympathetic Reawakening),
and Real Foundation `LivingMindS4Body` 10K Capacity, Adaptive-Settling Liquid
Crystal Cure & 8-Organ Combinatorial Chimeras.

Pure NumPy + SciPy (ZERO neural networks, ZERO PyTorch/MLX/sklearn/transformers/jax,
ZERO writes to `../foundation/`, ZERO `argmax`/`argmin`/`argsort`/`argpartition`/
`partition`/`sorted`/`.sort`/`max(key=)` inside all 2,169 lines of `d435_body.py`,
all 5 physical functions of `spontaneous_organogenesis.py`, and all 7 physical
functions of `hierarchical_npd_10k.py`).

Usage:
  PYTHONPATH=. .venv/bin/python experiments/exp_next_20_10k_oscillators_and_sparse_npd/bench_exp_next_20_10k_oscillators.py --dry-run --workers 2
  PYTHONPATH=. .venv/bin/python experiments/exp_next_20_10k_oscillators_and_sparse_npd/bench_exp_next_20_10k_oscillators.py --confirmatory --workers 6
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
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import linear_sum_assignment
import scipy.sparse as sp

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zero_nn import (
    PHYSICAL_10K_ZERO_ARGMAX_FUNCTIONS,
    PHYSICAL_ZERO_ARGMAX_FUNCTIONS,
    __version__ as ZERO_NN_VERSION,
    adjusted_rand_index,
    build_scrambled_multi_organ_world,
    c0_naive_global_all_osc_ode,
    c0_resonant_stuart_landau_ode,
    c0_scale_invariant_lit_only_ode,
    discover_spontaneous_organs,
    discover_stream_operators_procrustes,
    evolve_blank_10k_bank,
    evolve_blank_oscillator_bank,
    fit_static_pca_split,
    generate_scrambled_organ_stream,
    grow_cross_organ_coupling,
    grow_tier2_meta_coupling,
    hierarchical_npd_sympathetic_cascade,
    holm_adjust,
    kuramoto_meta_oscillator_sync,
    matched_organ_subspace_score,
    naive_axis_split,
    organ_specialization_metrics,
    permute_symmetric_coupling,
    random_orthogonal_split,
    recruit_sparse_tier2_npd_bridges,
    sparse_npd_memory_stats,
    sympathetic_reawakening_cascade,
    tier2_noncircular_meta_weights,
)
import zero_nn.hierarchical_npd_10k as npd10k_mod
import zero_nn.spontaneous_organogenesis as sp_org_mod

EXP15_DIR = REPO_ROOT / "experiments" / "exp_next_15_multimodel_harvesting"
EXP17_DIR = REPO_ROOT / "experiments" / "exp_next_17_stage_s3_living_mind_mouth_and_goc"
EXP18_DIR = REPO_ROOT / "experiments" / "exp_next_18_reflexive_c5_and_multitoken_mouth"
EXP19_DIR = REPO_ROOT / "experiments" / "exp_next_19_spontaneous_organogenesis_and_scaling"
FOUNDATION_ROOT = REPO_ROOT.parent / "foundation"
D435_DIR = (
    FOUNDATION_ROOT
    / "experiments"
    / "lm_core"
    / "organism"
    / "studies"
    / "d435_stage_s4_closed_loop_unified_living_mind"
)
PREREG_PATH = SCRIPT_DIR / "PREREGISTRATION_EXP_NEXT_20_EXEC.md"
RECEIPTS_DIR = SCRIPT_DIR / "receipts"
RESULTS_JSON = REPO_ROOT / "results" / "exp_next_20_10k_oscillators_results.json"

DRY_RUN_MODE_TAG = "dry_run_v20"
CONFIRMATORY_MODE_TAG = "confirmatory_20fold_v20"

# Pinned 16-hex SHA-256 prefixes for immutable upstream read-only files
PINNED_SHA256_PREFIXES = {
    "d435_body_py": "26f57a19118b8d6a",
}

# Pre-registered fixed hyperparameters (matching PREREGISTRATION_EXP_NEXT_20_EXEC.md v1.0.2)
ORGAN_DIMS_8: Tuple[int, ...] = (10, 10, 8, 8, 8, 8, 6, 6)
AMBIENT_DIM = sum(ORGAN_DIMS_8)  # 64
K_TRUE = len(ORGAN_DIMS_8)  # 8
N_OPS_PER_ORGAN = 4
N_FILLERS = 8
ANGLE_SCALE = 0.95
T_STREAM = 12000
FILLER_PROB = 0.25
STREAM_NOISE_STD = 0.02
RESET_EVERY = 25
K_MAX_DISCOVER = 12

# Family 1C: M = 10,240 Real LivingMindS4Body 3-organ 165-deg shock isolation
N_TRAJ_H1C = 48
SHOCK_START_STEP = 24
SHOCKED_ORGANS = (0, 1, 2)
UNSHOCKED_ORGANS = (3, 4, 5, 6, 7)
SHOCK_ANGLE_DEG = 165.0
CLEAN_JITTER_DEG = 10.0
M_TOTAL_10K = 10240
H1C_ARMS = ("spontaneous", "static_pca", "naive_axis", "random_orth", "flat", "oracle")

# Family 2: M = 10,240 Blank Oscillators -> K2 = 256 Sparse Tier-2 NPD -> 1-of-8 Reawakening
M_10K_POOL = 10240
N_EP_F2 = 16
N_MIXED_PROTOS_F2 = K_TRUE * N_EP_F2  # 128
N_DEV_10K = 3200
DEV_PROTO_PROB = 0.65
DEV_PROTO_NOISE = 0.025
K2_SLOTS = 256
N_LOCAL_RECRUIT_T2 = 960
F2_BIND_REPEATS = 6
F2_BIND_NOISE = 0.02
F2_CUE_NOISE = 0.03

# Family 3A: High-occupancy 10K real S4 capacity scaling (6,400 live memories across 8 organs!)
H3A_SCALES_TOTAL: Tuple[int, ...] = (1024, 2560, 5120, 10240)
H3A_N_ORGANS = 8
H3A_D_PER_ORGAN = 16
H3A_N_PER_ORGAN = 800  # 8 x 800 = 6,400 live memories (62.5% full 10K occupancy!)
H3A_CONE_CORR = 0.60
H3A_QUERY_NOISE_DEG = 14.0
# Strictly non-straddling windows inside (<128, [128,320), [320,640), [640,800))
H3A_WINDOWS: Dict[str, Tuple[int, int]] = {
    "w1_t000_009": (0, 10),
    "w2_t200_209": (200, 210),
    "w3_t450_459": (450, 460),
    "w4_t760_769": (760, 770),
}

# Family 3B: Monolithic M = 10,240 tight-crowding Liquid Crystal + adaptive_settle cure
H3B_M = 10240
H3B_D = 128
H3B_N = 180
H3B_CONE_CORR = 0.75
H3B_QUERY_NOISE_DEG = 16.0
H3B_QUERY_STRIDE = 5  # 36 paired probes

# Family 3C: Matched M = 10,240 Real S4 8-organ Combinatorial Chimera recall
N_CHIMERA_10K = 96
N_CHIMERA_QUERIES = 48
CHIMERA_SHIFTS_8: Tuple[int, ...] = (0, 11, 23, 37, 49, 61, 73, 85)
CHIMERA_JITTER_DEG = 10.0
H3C_ARMS = ("spontaneous", "flat", "static_pca", "naive_axis", "oracle")

# Exact Wilcoxon test seed keys (pre-registered)
WILCOXON_KEYS: Tuple[str, ...] = (
    "h1a_pca", "h1a_naive", "h1a_rand",
    "h1b_pca", "h1b_naive", "h1b_rand", "h1b_ari",
    "h1c_flat", "h1c_pca", "h1c_naive", "h1c_rand",
    "h2a_birth", "h2a_mixed", "h2a_naive_global",
    "h2b_perm", "h2b_unc",
    "h2c_unc", "h2c_perm", "h2c_lin",
    "h3a_10240_5120", "h3a_5120_2560", "h3a_2560_1024", "h3a_10240_1024",
    "h3b_fixed90", "h3b_melted", "h3b_frozen",
    "h3c_flat", "h3c_pca", "h3c_naive",
)

# Load exp15 statistical helpers strictly read-only
_spec15 = importlib.util.spec_from_file_location(
    "exp15_mod", EXP15_DIR / "bench_exp_next_15_multimodel_harvesting.py"
)
assert _spec15 is not None and _spec15.loader is not None
exp15 = importlib.util.module_from_spec(_spec15)
_spec15.loader.exec_module(exp15)

# Load read-only Foundation d435 LivingMindS4Body (ZERO writes to ../foundation/)
if str(D435_DIR) not in sys.path:
    sys.path.insert(0, str(D435_DIR))
from d435_body import LivingMindS4Body, S4BodyConfig  # type: ignore  # noqa: E402


# ---------------------------------------------------------------------------
# Cryptographic Keyed Seed Discipline & Self-Audit Helpers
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

    for fid in range(int(n_folds)):
        # Family 1
        for k in ("f1_world", "f1_stream", "f1_rand_orth", "f1_traj_data", "f1_traj_noise"):
            _add("fold", fid, k)
        for arm in H1C_ARMS:
            max_banks = K_MAX_DISCOVER if arm == "spontaneous" else (1 if arm == "flat" else K_TRUE)
            for b_idx in range(max_banks):
                _add("f1c_body", fid, arm, b_idx)

        # Family 2
        for k in (
            "f2_protos", "f2_dev_struct", "f2_mixed_protos", "f2_dev_mixed", "f2_k_init",
            "f2_evolve_lit", "f2_evolve_mixed", "f2_evolve_naive", "f2_wta_diag",
            "f2_local_recruit", "f2_recruit_b12", "f2_bind_j22", "f2_perm_j22",
            "f2_eval_cues", "f2_eval_coupled", "f2_eval_perm",
            "f2_w_meta", "f2_kura_coupled", "f2_kura_perm", "f2_kura_unc",
        ):
            _add("fold", fid, k)

        # Family 3A (high-occupancy 8-organ S4 scaling up to M_total=10,240)
        for c in range(H3A_N_ORGANS):
            _add("f3a_org_data", fid, c)
            _add("f3a_org_queries", fid, c)
            for m_tot in H3A_SCALES_TOTAL:
                _add("f3a_org_body", fid, m_tot, c)

        # Family 3B (monolithic M=10,240 Liquid Crystal + adaptive_settle cure)
        _add("fold", fid, "f3b_data")
        _add("fold", fid, "f3b_paired_queries")
        for lbl in ("auto", "melted_055", "frozen_098"):
            _add("f3b_body", fid, lbl)

        # Family 3C (matched M=10,240 8-organ Chimeras)
        _add("fold", fid, "f3c_data")
        _add("fold", fid, "f3c_noise")
        for arm in H3C_ARMS:
            max_banks = K_MAX_DISCOVER if arm == "spontaneous" else (1 if arm == "flat" else K_TRUE)
            for b_idx in range(max_banks):
                _add("f3c_body", fid, arm, b_idx)

    for wk in WILCOXON_KEYS:
        _add("w", wk)

    return out


def verify_seed_disjointness() -> Dict[str, Any]:
    """Verify 0 overlap across EXP-NEXT-20 dry/conf AND actual EXP-NEXT-17, 18, 19 seed sets."""
    s_conf = enumerate_mode_seeds(CONFIRMATORY_MODE_TAG, 20)
    s_dry = enumerate_mode_seeds(DRY_RUN_MODE_TAG, 2)

    spec17 = importlib.util.spec_from_file_location("exp17_sm", EXP17_DIR / "bench_exp_next_17_mouth_and_goc.py")
    assert spec17 is not None and spec17.loader is not None
    m17 = importlib.util.module_from_spec(spec17)
    spec17.loader.exec_module(m17)
    s_e17 = (
        {sd for _, sd in m17.enumerate_all_mode_seeds(m17.MODE_TAG_CONFIRMATORY, 20)}
        | {sd for _, sd in m17.enumerate_all_mode_seeds(m17.MODE_TAG_DRY_RUN, 4)}
    )

    spec18 = importlib.util.spec_from_file_location("exp18_sm", EXP18_DIR / "bench_exp_next_18_reflexive_c5_and_mouth.py")
    assert spec18 is not None and spec18.loader is not None
    m18 = importlib.util.module_from_spec(spec18)
    spec18.loader.exec_module(m18)
    s_e18 = (
        m18.enumerate_mode_seeds(m18.CONFIRMATORY_MODE_TAG, 20)
        | m18.enumerate_mode_seeds(m18.DRY_RUN_MODE_TAG, 2)
    )

    spec19 = importlib.util.spec_from_file_location("exp19_sm", EXP19_DIR / "bench_exp_next_19_spontaneous_organogenesis.py")
    assert spec19 is not None and spec19.loader is not None
    m19 = importlib.util.module_from_spec(spec19)
    spec19.loader.exec_module(m19)
    s_e19 = (
        m19.enumerate_mode_seeds(m19.CONFIRMATORY_MODE_TAG, 20)
        | m19.enumerate_mode_seeds(m19.DRY_RUN_MODE_TAG, 2)
    )

    ov_dry = len(s_conf & s_dry)
    ov_e17 = len(s_conf & s_e17) + len(s_dry & s_e17)
    ov_e18 = len(s_conf & s_e18) + len(s_dry & s_e18)
    ov_e19 = len(s_conf & s_e19) + len(s_dry & s_e19)
    ok = (ov_dry == 0) and (ov_e17 == 0) and (ov_e18 == 0) and (ov_e19 == 0)
    if not ok:
        raise RuntimeError(f"Seed overlap detected: dry={ov_dry}, e17={ov_e17}, e18={ov_e18}, e19={ov_e19}")
    return {
        "n_conf_enumerated": len(s_conf),
        "n_dry_enumerated": len(s_dry),
        "n_exp17_checked": len(s_e17),
        "n_exp18_checked": len(s_e18),
        "n_exp19_checked": len(s_e19),
        "overlap_dry_vs_conf": ov_dry,
        "overlap_vs_exp17": ov_e17,
        "overlap_vs_exp18": ov_e18,
        "overlap_vs_exp19": ov_e19,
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
    return {"head": head, "dirty": bool(st), "porcelain": st}


def _runtime_pii_needles() -> Tuple[str, ...]:
    """Build local-path / username needles dynamically without literal PII in tracked source."""
    home = Path.home()
    needles = {"/" + "Users/", "/" + "home/", str(home)}
    if home.name and len(home.name) >= 4:
        needles.add(home.name)
    for anc in REPO_ROOT.parents:
        if anc != home and anc.parent == home / "workspace" and len(anc.name) >= 4:
            needles.add(anc.name)
    return tuple(sorted(needles))


def audit_zero_argmax_ast() -> Dict[str, Any]:
    """Full-file AST zero-argmax/sort audit of d435_body.py + all 12 physical functions across v0.14 & v0.15."""
    forbidden = {"argmax", "argmin", "argsort", "argpartition", "partition", "sorted", "sort"}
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

    d435_src = (D435_DIR / "d435_body.py").read_text(encoding="utf-8")
    _scan_source(d435_src, "d435_body.py")

    audited_v14 = (
        c0_resonant_stuart_landau_ode,
        evolve_blank_oscillator_bank,
        grow_cross_organ_coupling,
        sympathetic_reawakening_cascade,
        kuramoto_meta_oscillator_sync,
    )
    assert tuple(fn.__name__ for fn in audited_v14) == PHYSICAL_ZERO_ARGMAX_FUNCTIONS

    audited_v15 = (
        c0_scale_invariant_lit_only_ode,
        c0_naive_global_all_osc_ode,
        evolve_blank_10k_bank,
        recruit_sparse_tier2_npd_bridges,
        grow_tier2_meta_coupling,
        tier2_noncircular_meta_weights,
        hierarchical_npd_sympathetic_cascade,
    )
    assert tuple(fn.__name__ for fn in audited_v15) == PHYSICAL_10K_ZERO_ARGMAX_FUNCTIONS

    all_fns = audited_v14 + audited_v15
    for fn in all_fns:
        _scan_source(inspect.getsource(fn), fn.__name__)

    return {
        "d435_lines_audited": len(d435_src.splitlines()),
        "functions_audited": [fn.__name__ for fn in all_fns],
        "violations": violations,
        "pass": len(violations) == 0,
    }


def audit_zero_ml_imports() -> Dict[str, Any]:
    """Verify ZERO ML frameworks imported in runtime sys.modules or AST of modules/benchmark."""
    banned = {"torch", "mlx", "transformers", "sklearn", "tensorflow", "jax", "keras"}
    loaded_banned = sorted(m for m in banned if m in sys.modules)
    ast_banned: List[str] = []
    for path in (
        Path(inspect.getsourcefile(npd10k_mod)),  # type: ignore[arg-type]
        Path(inspect.getsourcefile(sp_org_mod)),  # type: ignore[arg-type]
        Path(__file__).resolve(),
    ):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in banned:
                        ast_banned.append(f"{path.name}:{root}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in banned:
                    ast_banned.append(f"{path.name}:{root}")
    return {
        "loaded_banned_modules": loaded_banned,
        "ast_banned_imports": ast_banned,
        "pass": (len(loaded_banned) == 0) and (len(ast_banned) == 0),
    }


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v.copy()


def _perturb_angle(v: np.ndarray, angle_deg: float, rng: np.random.Generator) -> np.ndarray:
    u = _unit_vec(v)
    z = rng.standard_normal(u.shape[0])
    z = z - float(np.dot(z, u)) * u
    z_norm = float(np.linalg.norm(z))
    if z_norm < 1e-12:
        return u
    z /= z_norm
    rad = np.deg2rad(float(angle_deg))
    return np.cos(rad) * u + np.sin(rad) * z


def _cosine_safe(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ---------------------------------------------------------------------------
# Multi-Organ / Flat 10K Real LivingMindS4Body Evaluation Helpers
# ---------------------------------------------------------------------------


def _eval_partitioned_s4_shock_pair(
    bases: Sequence[np.ndarray],
    x_clean: np.ndarray,
    y_clean: np.ndarray,
    x_shocked: np.ndarray,
    true_bases: Sequence[np.ndarray],
    m_total: int,
    seed_fn: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Store 48 transitions ONCE in real M=10,240 S4 bank(s), then evaluate BOTH open & gated via from_bytes()."""
    k_banks = len(bases)
    m_per_bank = max(16, int(m_total) // k_banks)
    dim_amb = int(x_clean.shape[1])

    # Read-only 1-to-1 Hungarian audit mapping of partitioned banks to true organs (zero effect on recall!)
    bank_is_shocked: List[bool] = [False] * k_banks
    if k_banks > 1:
        k_true = len(true_bases)
        ov_mat = np.zeros((k_banks, k_true), dtype=np.float64)
        for bi, vb in enumerate(bases):
            for cj, tb in enumerate(true_bases):
                ov_mat[bi, cj] = float(np.sum((vb.T @ tb) ** 2) / max(vb.shape[1], tb.shape[1]))
        r_ind, c_ind = linear_sum_assignment(-ov_mat)
        for bi, cj in zip(r_ind, c_ind):
            bank_is_shocked[int(bi)] = int(cj) in SHOCKED_ORGANS

    bodies_open: List[LivingMindS4Body] = []
    for b_idx, vb in enumerate(bases):
        cfg = S4BodyConfig(dim=int(vb.shape[1]), n_fast_registers=m_per_bank, n_outer_registers=0)
        bodies_open.append(LivingMindS4Body(cfg, seed=int(seed_fn(b_idx))))

    for t in range(x_clean.shape[0]):
        for b_idx, vb in enumerate(bases):
            xc = _unit_vec(vb.T @ x_clean[t])
            yc = _unit_vec(vb.T @ y_clean[t])
            bodies_open[b_idx].present_and_learn(xc, yc)

    # Exact snapshot for identical paired gated evaluation (plasticity OFF during query_recall)
    bodies_gated = [LivingMindS4Body.from_bytes(b.to_bytes()) for b in bodies_open]

    def _run_queries(bodies: Sequence[LivingMindS4Body], gated: bool) -> Dict[str, Any]:
        cos_unshocked: List[float] = []
        n_calls = 0
        n_1lit = 0
        calls_shock = 0
        lit1_shock = 0
        calls_unshock = 0
        lit1_unshock = 0
        for t in range(SHOCK_START_STEP, x_clean.shape[0]):
            y_amb = np.zeros(dim_amb, dtype=np.float64)
            for b_idx, vb in enumerate(bases):
                d_b = int(vb.shape[1])
                xc_q = _unit_vec(vb.T @ x_shocked[t])
                out = bodies[b_idx].query_recall(xc_q, familiarity_gate=bool(gated))
                lit1 = int(int(out["n_lit"]) == 1)
                n_calls += 1
                n_1lit += lit1
                if k_banks > 1:
                    if bank_is_shocked[b_idx]:
                        calls_shock += 1
                        lit1_shock += lit1
                    else:
                        calls_unshock += 1
                        lit1_unshock += lit1
                y_amb += np.sqrt(float(d_b) / float(dim_amb)) * (vb @ out["y_out"])

            c_u = [
                _cosine_safe(true_bases[c].T @ y_amb, true_bases[c].T @ y_clean[t])
                for c in UNSHOCKED_ORGANS
            ]
            cos_unshocked.append(float(np.mean(c_u)))

        return {
            "cos_unshocked": float(np.mean(cos_unshocked)),
            "n_calls": int(n_calls),
            "n_1lit": int(n_1lit),
            "calls_shocked": int(calls_shock),
            "n_1lit_shocked": int(lit1_shock),
            "calls_unshocked": int(calls_unshock),
            "n_1lit_unshocked": int(lit1_unshock),
        }

    return _run_queries(bodies_open, False), _run_queries(bodies_gated, True)


def _eval_partitioned_s4_chimera_pair(
    bases: Sequence[np.ndarray],
    k_store: np.ndarray,
    v_store: np.ndarray,
    k_chimera: np.ndarray,
    v_chimera_parts: Sequence[np.ndarray],
    true_bases: Sequence[np.ndarray],
    m_total: int,
    seed_fn: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Store N_CHIMERA_10K memories ONCE in matched M=10,240 S4 bank(s), evaluate BOTH open & gated."""
    k_banks = len(bases)
    m_per_bank = max(16, int(m_total) // k_banks)
    dim_amb = int(k_store.shape[1])

    bodies_open: List[LivingMindS4Body] = []
    for b_idx, vb in enumerate(bases):
        cfg = S4BodyConfig(dim=int(vb.shape[1]), n_fast_registers=m_per_bank, n_outer_registers=0)
        bodies_open.append(LivingMindS4Body(cfg, seed=int(seed_fn(b_idx))))

    for i in range(k_store.shape[0]):
        for b_idx, vb in enumerate(bases):
            xc = _unit_vec(vb.T @ k_store[i])
            yc = _unit_vec(vb.T @ v_store[i])
            bodies_open[b_idx].present_and_learn(xc, yc)

    sum_in_use = int(sum(b.n_in_use() for b in bodies_open))
    bodies_gated = [LivingMindS4Body.from_bytes(b.to_bytes()) for b in bodies_open]

    def _run_queries(bodies: Sequence[LivingMindS4Body], gated: bool) -> Dict[str, Any]:
        cos_all: List[float] = []
        n_calls = 0
        n_1lit = 0
        for i in range(k_chimera.shape[0]):
            y_amb = np.zeros(dim_amb, dtype=np.float64)
            for b_idx, vb in enumerate(bases):
                d_b = int(vb.shape[1])
                xc_q = _unit_vec(vb.T @ k_chimera[i])
                out = bodies[b_idx].query_recall(xc_q, familiarity_gate=bool(gated))
                n_calls += 1
                if int(out["n_lit"]) == 1:
                    n_1lit += 1
                y_amb += np.sqrt(float(d_b) / float(dim_amb)) * (vb @ out["y_out"])

            c_org = [
                _cosine_safe(true_bases[c].T @ y_amb, v_chimera_parts[c][i])
                for c in range(len(true_bases))
            ]
            cos_all.append(float(np.mean(c_org)))
        return {
            "cos_chimera": float(np.mean(cos_all)),
            "sum_in_use": sum_in_use,
            "n_calls": int(n_calls),
            "n_1lit": int(n_1lit),
        }

    return _run_queries(bodies_open, False), _run_queries(bodies_gated, True)


# ---------------------------------------------------------------------------
# Single-Fold Execution (Isolated SeedLedger -> Bit-Exact Parallel Parity)
# ---------------------------------------------------------------------------


def _execute_single_fold(fold_idx: int, mode_tag: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ledger = SeedLedger(mode_tag)
    inv_sqrt_d = 1.0 / np.sqrt(float(AMBIENT_DIM))

    # =========================================================================
    # FAMILY 1: K = 8 HIGH-DIM SPONTANEOUS ORGANOGENESIS & 10K SHOCK ISOLATION
    # =========================================================================
    rng_world = np.random.default_rng(ledger.get("fold", fold_idx, "f1_world"))
    world = build_scrambled_multi_organ_world(
        ORGAN_DIMS_8,
        n_ops_per_organ=N_OPS_PER_ORGAN,
        n_fillers=N_FILLERS,
        rng=rng_world,
        angle_scale=ANGLE_SCALE,
    )
    rng_stream = np.random.default_rng(ledger.get("fold", fold_idx, "f1_stream"))
    stream = generate_scrambled_organ_stream(
        world,
        n_steps=T_STREAM,
        filler_prob=FILLER_PROB,
        noise_std=STREAM_NOISE_STD,
        reset_every=RESET_EVERY,
        rng=rng_stream,
    )
    ops_hat = discover_stream_operators_procrustes(
        stream["x_pre_by_tok"], stream["x_post_by_tok"], world.dim
    )
    spont = discover_spontaneous_organs(ops_hat, k_max=K_MAX_DISCOVER)

    cov_obs = np.cov(stream["states_obs"], rowvar=False)
    org_vars = [float(np.trace(vb.T @ cov_obs @ vb) / vb.shape[1]) for vb in world.true_bases]
    cov_balance_ratio = float(max(org_vars) / max(min(org_vars), 1e-12))

    bases_pca = fit_static_pca_split(stream["states_obs"], ORGAN_DIMS_8)
    bases_naive = naive_axis_split(world.dim, ORGAN_DIMS_8)
    rng_ro = np.random.default_rng(ledger.get("fold", fold_idx, "f1_rand_orth"))
    bases_rand = random_orthogonal_split(world.dim, ORGAN_DIMS_8, rng_ro)

    sc_spont = matched_organ_subspace_score(spont.discovered_bases, world.true_bases)
    sc_pca = matched_organ_subspace_score(bases_pca, world.true_bases)
    sc_naive = matched_organ_subspace_score(bases_naive, world.true_bases)
    sc_rand = matched_organ_subspace_score(bases_rand, world.true_bases)

    true_active_lbls = [world.true_token_organs[i] for i in spont.active_token_indices]
    if len(spont.active_token_indices) == world.n_active_ops and all(l >= 0 for l in true_active_lbls):
        op_ari = adjusted_rand_index(true_active_lbls, spont.active_cluster_labels)
    else:
        pred_full = [-1] * len(world.operators)
        for tok_i, cl in zip(spont.active_token_indices, spont.active_cluster_labels):
            pred_full[tok_i] = int(cl)
        op_ari = adjusted_rand_index(world.true_token_organs, pred_full)

    # Family 1C: M = 10,240 Real S4 3-organ 165-deg shock isolation (steps 24..47)
    rng_traj = np.random.default_rng(ledger.get("fold", fold_idx, "f1_traj_data"))
    rng_tn = np.random.default_rng(ledger.get("fold", fold_idx, "f1_traj_noise"))
    ops_by_organ = [
        [i for i, lbl in enumerate(world.true_token_organs) if lbl == c]
        for c in range(K_TRUE)
    ]
    cur_parts = [_unit_vec(rng_traj.standard_normal(dc)) for dc in ORGAN_DIMS_8]

    x_clean = np.zeros((N_TRAJ_H1C, AMBIENT_DIM), dtype=np.float64)
    y_clean = np.zeros((N_TRAJ_H1C, AMBIENT_DIM), dtype=np.float64)
    x_shocked = np.zeros((N_TRAJ_H1C, AMBIENT_DIM), dtype=np.float64)

    for t in range(N_TRAJ_H1C):
        z_x = np.concatenate([cur_parts[c] * np.sqrt(float(ORGAN_DIMS_8[c])) * inv_sqrt_d for c in range(K_TRUE)])
        x_t = world.u_mix @ z_x
        y_t = x_t.copy()
        for c in range(K_TRUE):
            tok_c = ops_by_organ[c][int(rng_traj.integers(len(ops_by_organ[c])))]
            y_t = world.operators[tok_c] @ y_t
        x_clean[t] = x_t
        y_clean[t] = y_t

        shock_parts = []
        for c, dc in enumerate(ORGAN_DIMS_8):
            ang = SHOCK_ANGLE_DEG if (c in SHOCKED_ORGANS and t >= SHOCK_START_STEP) else CLEAN_JITTER_DEG
            p_q = _perturb_angle(cur_parts[c], ang, rng_tn)
            shock_parts.append(p_q * np.sqrt(float(dc)) * inv_sqrt_d)
        x_shocked[t] = world.u_mix @ np.concatenate(shock_parts)

        next_z = world.u_mix.T @ y_t
        off = 0
        for c, dc in enumerate(ORGAN_DIMS_8):
            cur_parts[c] = _unit_vec(next_z[off : off + dc])
            off += dc

    arm_bases_h1c: Dict[str, Sequence[np.ndarray]] = {
        "spontaneous": spont.discovered_bases,
        "static_pca": bases_pca,
        "naive_axis": bases_naive,
        "random_orth": bases_rand,
        "flat": (np.eye(AMBIENT_DIM, dtype=np.float64),),
        "oracle": world.true_bases,
    }
    h1c_open: Dict[str, Dict[str, Any]] = {}
    h1c_gated: Dict[str, Dict[str, Any]] = {}
    for arm in H1C_ARMS:
        h1c_open[arm], h1c_gated[arm] = _eval_partitioned_s4_shock_pair(
            arm_bases_h1c[arm],
            x_clean,
            y_clean,
            x_shocked,
            world.true_bases,
            M_TOTAL_10K,
            lambda b_idx, _arm=arm: ledger.get("f1c_body", fold_idx, _arm, b_idx),
        )

    f1_fold = {
        "k_hat": int(spont.k_hat),
        "k_exact": float(spont.k_hat == K_TRUE),
        "dims_exact": float(sorted(spont.discovered_dims) == sorted(ORGAN_DIMS_8)),
        "discovered_dims": list(spont.discovered_dims),
        "n_active_discovered": int(len(spont.active_token_indices)),
        "n_fillers_discovered": int(len(spont.filler_token_indices)),
        "cov_balance_ratio": cov_balance_ratio,
        "op_ari": float(op_ari),
        "grassmann_spontaneous": float(sc_spont["mean_grassmann"]),
        "grassmann_static_pca": float(sc_pca["mean_grassmann"]),
        "grassmann_naive_axis": float(sc_naive["mean_grassmann"]),
        "grassmann_random_orth": float(sc_rand["mean_grassmann"]),
        "leak_spontaneous": float(sc_spont["mean_cross_leakage"]),
        "leak_static_pca": float(sc_pca["mean_cross_leakage"]),
        "leak_naive_axis": float(sc_naive["mean_cross_leakage"]),
        "leak_random_orth": float(sc_rand["mean_cross_leakage"]),
        "h1c_open_cos": {arm: float(h1c_open[arm]["cos_unshocked"]) for arm in H1C_ARMS},
        "h1c_gated_cos": {arm: float(h1c_gated[arm]["cos_unshocked"]) for arm in H1C_ARMS},
        "h1c_open_audit": {
            arm: {
                "calls": int(h1c_open[arm]["n_calls"]),
                "n_1lit": int(h1c_open[arm]["n_1lit"]),
                "calls_shocked": int(h1c_open[arm]["calls_shocked"]),
                "n_1lit_shocked": int(h1c_open[arm]["n_1lit_shocked"]),
                "calls_unshocked": int(h1c_open[arm]["calls_unshocked"]),
                "n_1lit_unshocked": int(h1c_open[arm]["n_1lit_unshocked"]),
            }
            for arm in H1C_ARMS
        },
        "h1c_gated_audit": {
            arm: {
                "calls": int(h1c_gated[arm]["n_calls"]),
                "n_1lit": int(h1c_gated[arm]["n_1lit"]),
                "calls_shocked": int(h1c_gated[arm]["calls_shocked"]),
                "n_1lit_shocked": int(h1c_gated[arm]["n_1lit_shocked"]),
                "calls_unshocked": int(h1c_gated[arm]["calls_unshocked"]),
                "n_1lit_unshocked": int(h1c_gated[arm]["n_1lit_unshocked"]),
            }
            for arm in H1C_ARMS
        },
    }

    # =========================================================================
    # FAMILY 2: M = 10,240 BLANK OSCILLATORS + SPARSE TIER-2 NPD (1-OF-8 -> 7)
    # =========================================================================
    rng_f2p = np.random.default_rng(ledger.get("fold", fold_idx, "f2_protos"))
    ep_protos: List[np.ndarray] = []
    for c, dc in enumerate(ORGAN_DIMS_8):
        p_raw = rng_f2p.standard_normal((N_EP_F2, dc))
        p_raw /= np.linalg.norm(p_raw, axis=1, keepdims=True)
        ep_protos.append((world.true_bases[c] @ p_raw.T).T)

    rng_dev_s = np.random.default_rng(ledger.get("fold", fold_idx, "f2_dev_struct"))
    events_struct = np.zeros((N_DEV_10K, AMBIENT_DIM), dtype=np.float64)
    for t in range(N_DEV_10K):
        c = t % K_TRUE
        if float(rng_dev_s.random()) < DEV_PROTO_PROB:
            v = ep_protos[c][int(rng_dev_s.integers(N_EP_F2))] + DEV_PROTO_NOISE * rng_dev_s.standard_normal(AMBIENT_DIM)
        else:
            u = _unit_vec(rng_dev_s.standard_normal(ORGAN_DIMS_8[c]))
            v = world.true_bases[c] @ u
        events_struct[t] = _unit_vec(v)

    # Matched 65% recurrence across 128 isotropic mixed prototypes on S^63!
    rng_mp = np.random.default_rng(ledger.get("fold", fold_idx, "f2_mixed_protos"))
    mixed_protos = rng_mp.standard_normal((N_MIXED_PROTOS_F2, AMBIENT_DIM))
    mixed_protos /= np.linalg.norm(mixed_protos, axis=1, keepdims=True)
    rng_dev_m = np.random.default_rng(ledger.get("fold", fold_idx, "f2_dev_mixed"))
    events_mixed = np.zeros((N_DEV_10K, AMBIENT_DIM), dtype=np.float64)
    for t in range(N_DEV_10K):
        if float(rng_dev_m.random()) < DEV_PROTO_PROB:
            vm = mixed_protos[int(rng_dev_m.integers(N_MIXED_PROTOS_F2))] + DEV_PROTO_NOISE * rng_dev_m.standard_normal(AMBIENT_DIM)
        else:
            vm = rng_dev_m.standard_normal(AMBIENT_DIM)
        events_mixed[t] = _unit_vec(vm)

    rng_k0 = np.random.default_rng(ledger.get("fold", fold_idx, "f2_k_init"))
    k_init = rng_k0.standard_normal((M_10K_POOL, AMBIENT_DIM))
    k_init /= np.linalg.norm(k_init, axis=1, keepdims=True)

    spec_birth = organ_specialization_metrics(k_init, world.true_bases)
    k_spec, _, mean_lit_litonly = evolve_blank_10k_bank(
        k_init,
        events_struct,
        lit_only=True,
        rng=np.random.default_rng(ledger.get("fold", fold_idx, "f2_evolve_lit")),
    )
    k_mixed, _, mean_lit_mixed = evolve_blank_10k_bank(
        k_init,
        events_mixed,
        lit_only=True,
        rng=np.random.default_rng(ledger.get("fold", fold_idx, "f2_evolve_mixed")),
    )
    k_naive_glob, _, mean_lit_naive = evolve_blank_10k_bank(
        k_init,
        events_struct,
        lit_only=False,
        rng=np.random.default_rng(ledger.get("fold", fold_idx, "f2_evolve_naive")),
    )
    spec_post = organ_specialization_metrics(k_spec, world.true_bases)
    spec_mixed = organ_specialization_metrics(k_mixed, world.true_bases)
    spec_naive = organ_specialization_metrics(k_naive_glob, world.true_bases)

    # Diagnostic: Paired 8-organ competitive WTA regime (gamma_inh=2.0) bath collapse at M = 10,240
    sd_wta = ledger.get("fold", fold_idx, "f2_wta_diag")
    rng_wta_lit = np.random.default_rng(sd_wta)
    rng_wta_naive = np.random.default_rng(sd_wta)
    wta_lit_counts: List[int] = []
    wta_naive_counts: List[int] = []
    for c_w in range(K_TRUE):
        h_diag = k_init @ ep_protos[c_w][0]
        wta_lit_counts.append(
            int(np.count_nonzero(c0_scale_invariant_lit_only_ode(h_diag, g_drive=16.0, gamma_inh=2.0, mu_base=-0.4, rng=rng_wta_lit)))
        )
        wta_naive_counts.append(
            int(np.count_nonzero(c0_naive_global_all_osc_ode(h_diag, g_drive=16.0, gamma_inh=2.0, mu_base=-0.4, rng=rng_wta_naive)))
        )
    wta_lit_only_mean = float(np.mean(wta_lit_counts))
    wta_naive_glob_mean = float(np.mean(wta_naive_counts))

    # Phase B1: Recruit truly sparse Tier-2 NPD bridges B_12 (10,240 x 256) -> live SciPy CSC!
    rng_loc = np.random.default_rng(ledger.get("fold", fold_idx, "f2_local_recruit"))
    local_evs = np.zeros((N_LOCAL_RECRUIT_T2, AMBIENT_DIM), dtype=np.float64)
    for t in range(N_LOCAL_RECRUIT_T2):
        c = t % K_TRUE
        v = ep_protos[c][int(rng_loc.integers(N_EP_F2))] + DEV_PROTO_NOISE * rng_loc.standard_normal(AMBIENT_DIM)
        local_evs[t] = _unit_vec(v)

    b_sp_dense, active_k2 = recruit_sparse_tier2_npd_bridges(
        k_spec,
        local_evs,
        k2_slots=K2_SLOTS,
        rng=np.random.default_rng(ledger.get("fold", fold_idx, "f2_recruit_b12")),
    )
    b_sp = sp.csc_matrix(b_sp_dense)
    b_sp.eliminate_zeros()
    del b_sp_dense
    assert sp.isspmatrix_csc(b_sp)

    # Phase B2: Raw unsplit 8-organ composite chords -> grow compact J_22 (256 x 256)
    comp_eps = np.zeros((N_EP_F2, AMBIENT_DIM), dtype=np.float64)
    for e in range(N_EP_F2):
        comp_eps[e] = _unit_vec(sum(ep_protos[c][e] for c in range(K_TRUE)))

    j_22, mean_t2_lit = grow_tier2_meta_coupling(
        k_spec,
        b_sp,
        comp_eps,
        n_repeats=F2_BIND_REPEATS,
        noise_std=F2_BIND_NOISE,
        rng=np.random.default_rng(ledger.get("fold", fold_idx, "f2_bind_j22")),
    )
    mem_stats = sparse_npd_memory_stats(b_sp, j_22)
    j_22_perm = permute_symmetric_coupling(
        j_22, np.random.default_rng(ledger.get("fold", fold_idx, "f2_perm_j22"))
    )
    j_22_zero = np.zeros_like(j_22)
    w_lin = comp_eps.T @ comp_eps

    # Phase C: Non-circular Tier-2 Kuramoto & 1-of-8 -> 7-Missing-Organ Sympathetic Reawakening
    rng_cues = np.random.default_rng(ledger.get("fold", fold_idx, "f2_eval_cues"))
    rng_ev_c = np.random.default_rng(ledger.get("fold", fold_idx, "f2_eval_coupled"))
    rng_ev_p = np.random.default_rng(ledger.get("fold", fold_idx, "f2_eval_perm"))
    rng_wm = np.random.default_rng(ledger.get("fold", fold_idx, "f2_w_meta"))
    rng_kc = np.random.default_rng(ledger.get("fold", fold_idx, "f2_kura_coupled"))
    rng_kp = np.random.default_rng(ledger.get("fold", fold_idx, "f2_kura_perm"))
    rng_ku = np.random.default_rng(ledger.get("fold", fold_idx, "f2_kura_unc"))

    cos_h_l, cos_u_l, cos_p_l, cos_lin_l = [], [], [], []
    rm_c_l, rm_p_l, rm_u_l = [], [], []
    for e in range(N_EP_F2):
        # Strictly zero Organs 1..7: noise confined inside Organ 0 subspace!
        z0 = rng_cues.standard_normal(ORGAN_DIMS_8[0])
        cue0 = _unit_vec(ep_protos[0][e] + F2_CUE_NOISE * (world.true_bases[0] @ z0))

        out_c = hierarchical_npd_sympathetic_cascade(k_spec, b_sp, j_22, cue0, rng=rng_ev_c)
        out_p = hierarchical_npd_sympathetic_cascade(k_spec, b_sp, j_22_perm, cue0, rng=rng_ev_p)
        y_lin = w_lin @ cue0

        def _eval_missing_7(y_vec: np.ndarray) -> float:
            vals = []
            for c in range(1, K_TRUE):
                yc = world.true_bases[c] @ (world.true_bases[c].T @ y_vec)
                vals.append(_cosine_safe(yc, ep_protos[c][e]))
            return float(np.mean(vals))

        cos_h_l.append(_eval_missing_7(out_c["y_symp"]))
        cos_u_l.append(_eval_missing_7(out_c["y_direct"]))
        cos_p_l.append(_eval_missing_7(out_p["y_symp"]))
        cos_lin_l.append(_eval_missing_7(y_lin))

        # Strictly J_22-independent w_meta from raw unsplit 8-organ chord!
        w_meta = tier2_noncircular_meta_weights(k_spec, b_sp, comp_eps[e], rng=rng_wm)
        rm_c_l.append(kuramoto_meta_oscillator_sync(j_22, w_meta, rng=rng_kc)[0])
        rm_p_l.append(kuramoto_meta_oscillator_sync(j_22_perm, w_meta, rng=rng_kp)[0])
        rm_u_l.append(kuramoto_meta_oscillator_sync(j_22_zero, w_meta, rng=rng_ku)[0])

    f2_fold = {
        "spec_birth_ent": float(spec_birth["mean_entropy_spec"]),
        "spec_post_ent": float(spec_post["mean_entropy_spec"]),
        "spec_mixed_ent": float(spec_mixed["mean_entropy_spec"]),
        "spec_naive_ent": float(spec_naive["mean_entropy_spec"]),
        "spec_birth_purity": float(spec_birth["mean_purity"]),
        "spec_post_purity": float(spec_post["mean_purity"]),
        "spec_frac_above_85": float(spec_post["frac_above_85"]),
        "territory_counts": list(spec_post["territory_counts"]),
        "specialized_territory_counts": list(spec_post["specialized_territory_counts"]),
        "mean_lit_litonly": float(mean_lit_litonly),
        "mean_lit_mixed": float(mean_lit_mixed),
        "mean_lit_naive": float(mean_lit_naive),
        "wta_diag_lit_only_n": float(wta_lit_only_mean),
        "wta_diag_naive_glob_n": float(wta_naive_glob_mean),
        "active_k2": int(active_k2),
        "mean_t2_composite_lit": float(mean_t2_lit),
        "memory_stats": mem_stats,
        "r_meta_coupled": float(np.mean(rm_c_l)),
        "r_meta_perm": float(np.mean(rm_p_l)),
        "r_meta_uncoupled": float(np.mean(rm_u_l)),
        "reawaken_coupled": float(np.mean(cos_h_l)),
        "reawaken_uncoupled": float(np.mean(cos_u_l)),
        "reawaken_perm": float(np.mean(cos_p_l)),
        "reawaken_linear_hebbian": float(np.mean(cos_lin_l)),
    }

    # =========================================================================
    # FAMILY 3A: REAL S4 HIGH-OCCUPANCY 10K CAPACITY SCALING (6,400 LIVE MEMORIES)
    # =========================================================================
    # Generate 8 independent correlated organ streams (N=800 each -> 6,400 live writes at 10K!)
    org_k_3a: List[np.ndarray] = []
    org_v_3a: List[np.ndarray] = []
    org_cues_3a: List[Dict[int, np.ndarray]] = []
    for c in range(H3A_N_ORGANS):
        r_d = np.random.default_rng(ledger.get("f3a_org_data", fold_idx, c))
        anc = _unit_vec(r_d.standard_normal(H3A_D_PER_ORGAN))
        kc = r_d.standard_normal((H3A_N_PER_ORGAN, H3A_D_PER_ORGAN))
        kc /= np.linalg.norm(kc, axis=1, keepdims=True)
        kc = H3A_CONE_CORR * anc[None, :] + np.sqrt(1.0 - H3A_CONE_CORR**2) * kc
        kc /= np.linalg.norm(kc, axis=1, keepdims=True)
        vc = r_d.standard_normal((H3A_N_PER_ORGAN, H3A_D_PER_ORGAN))
        vc /= np.linalg.norm(vc, axis=1, keepdims=True)
        org_k_3a.append(kc)
        org_v_3a.append(vc)

        r_q = np.random.default_rng(ledger.get("f3a_org_queries", fold_idx, c))
        cues_c: Dict[int, np.ndarray] = {}
        for _, (lo, hi) in H3A_WINDOWS.items():
            for idx in range(lo, hi):
                cues_c[idx] = _perturb_angle(kc[idx], H3A_QUERY_NOISE_DEG, r_q)
        org_cues_3a.append(cues_c)

    f3a_fold: Dict[str, Any] = {}
    for m_tot in H3A_SCALES_TOTAL:
        ts_m = time.perf_counter()
        m_c = int(m_tot // H3A_N_ORGANS)
        win_vals: Dict[str, List[float]] = {wn: [] for wn in H3A_WINDOWS}
        all_cos: List[float] = []
        tot_in_use = 0
        tot_calls = 0
        tot_1lit = 0
        for c in range(H3A_N_ORGANS):
            cfg_c = S4BodyConfig(dim=H3A_D_PER_ORGAN, n_fast_registers=m_c, n_outer_registers=0)
            body_c = LivingMindS4Body(cfg_c, seed=ledger.get("f3a_org_body", fold_idx, m_tot, c))
            kc = org_k_3a[c]
            vc = org_v_3a[c]
            for i in range(H3A_N_PER_ORGAN):
                body_c.present_and_learn(kc[i], vc[i])
            tot_in_use += int(body_c.n_in_use())
            cues_c = org_cues_3a[c]
            for wn, (lo, hi) in H3A_WINDOWS.items():
                for idx in range(lo, hi):
                    out = body_c.query_recall(cues_c[idx], familiarity_gate=True)
                    tot_calls += 1
                    if int(out["n_lit"]) == 1:
                        tot_1lit += 1
                    cv = _cosine_safe(out["y_out"], vc[idx])
                    win_vals[wn].append(cv)
                    all_cos.append(cv)
        f3a_fold[str(m_tot)] = {
            "m_per_organ": int(m_c),
            "mean_cos": float(np.mean(all_cos)),
            "windows": {wn: float(np.mean(vs)) for wn, vs in win_vals.items()},
            "sum_in_use": int(tot_in_use),
            "n_calls": int(tot_calls),
            "n_1lit": int(tot_1lit),
            "wall_s": float(time.perf_counter() - ts_m),
        }

    # =========================================================================
    # FAMILY 3B: MONOLITHIC M = 10,240 LIQUID CRYSTAL + adaptive_settle CURE
    # =========================================================================
    rng_3b = np.random.default_rng(ledger.get("fold", fold_idx, "f3b_data"))
    anc_3b = _unit_vec(rng_3b.standard_normal(H3B_D))
    k_3b = rng_3b.standard_normal((H3B_N, H3B_D))
    k_3b /= np.linalg.norm(k_3b, axis=1, keepdims=True)
    k_3b = H3B_CONE_CORR * anc_3b[None, :] + np.sqrt(1.0 - H3B_CONE_CORR**2) * k_3b
    k_3b /= np.linalg.norm(k_3b, axis=1, keepdims=True)
    v_3b = rng_3b.standard_normal((H3B_N, H3B_D))
    v_3b /= np.linalg.norm(v_3b, axis=1, keepdims=True)

    rng_q3b = np.random.default_rng(ledger.get("fold", fold_idx, "f3b_paired_queries"))
    lc_idxs = list(range(0, H3B_N, H3B_QUERY_STRIDE))
    paired_cues_3b = {idx: _perturb_angle(k_3b[idx], H3B_QUERY_NOISE_DEG, rng_q3b) for idx in lc_idxs}

    def _eval_3b(body: LivingMindS4Body, adaptive: bool) -> Dict[str, Any]:
        cs, n_1l, t_stops = [], 0, []
        for idx in lc_idxs:
            out = body.query_recall(paired_cues_3b[idx], familiarity_gate=True, adaptive_settle=bool(adaptive))
            if int(out["n_lit"]) == 1:
                n_1l += 1
            t_stops.append(int(out["t_stop"]))
            cs.append(_cosine_safe(out["y_out"], v_3b[idx]))
        eff_hbar = float(body.h_bar_state if body.cfg.h_bar_damped_safe else body.cfg.static_h_bar)
        return {
            "mean_cos": float(np.mean(cs)),
            "in_use": int(body.n_in_use()),
            "h_bar_state": float(body.h_bar_state),
            "effective_h_bar": eff_hbar,
            "n_calls": int(len(lc_idxs)),
            "n_1lit": int(n_1l),
            "mean_t_stop": float(np.mean(t_stops)),
        }

    # Build monolithic M=10,240 AUTO body ONCE, snapshot via to_bytes() for paired adaptive vs fixed90!
    b_auto = LivingMindS4Body(
        S4BodyConfig(dim=H3B_D, n_fast_registers=H3B_M, n_outer_registers=0),
        seed=ledger.get("f3b_body", fold_idx, "auto"),
    )
    for i in range(H3B_N):
        b_auto.present_and_learn(k_3b[i], v_3b[i])
    b_auto_fixed = LivingMindS4Body.from_bytes(b_auto.to_bytes())

    b_melted = LivingMindS4Body(
        S4BodyConfig(dim=H3B_D, n_fast_registers=H3B_M, n_outer_registers=0, h_bar_damped_safe=False, static_h_bar=0.55),
        seed=ledger.get("f3b_body", fold_idx, "melted_055"),
    )
    for i in range(H3B_N):
        b_melted.present_and_learn(k_3b[i], v_3b[i])

    b_frozen = LivingMindS4Body(
        S4BodyConfig(dim=H3B_D, n_fast_registers=H3B_M, n_outer_registers=0, h_bar_damped_safe=False, static_h_bar=0.98),
        seed=ledger.get("f3b_body", fold_idx, "frozen_098"),
    )
    for i in range(H3B_N):
        b_frozen.present_and_learn(k_3b[i], v_3b[i])

    f3b_fold = {
        "auto_adaptive": _eval_3b(b_auto, True),
        "auto_fixed90": _eval_3b(b_auto_fixed, False),
        "melted_055": _eval_3b(b_melted, True),
        "frozen_098": _eval_3b(b_frozen, True),
    }

    # =========================================================================
    # FAMILY 3C: MATCHED M = 10,240 REAL S4 8-ORGAN COMBINATORIAL CHIMERAS
    # =========================================================================
    rng_3c = np.random.default_rng(ledger.get("fold", fold_idx, "f3c_data"))
    rng_3cn = np.random.default_rng(ledger.get("fold", fold_idx, "f3c_noise"))

    k_parts_3c: List[np.ndarray] = []
    v_parts_3c: List[np.ndarray] = []
    for dc in ORGAN_DIMS_8:
        kp = rng_3c.standard_normal((N_CHIMERA_10K, dc))
        kp /= np.linalg.norm(kp, axis=1, keepdims=True)
        vp = rng_3c.standard_normal((N_CHIMERA_10K, dc))
        vp /= np.linalg.norm(vp, axis=1, keepdims=True)
        k_parts_3c.append(kp)
        v_parts_3c.append(vp)

    k_store_3c = np.zeros((N_CHIMERA_10K, AMBIENT_DIM), dtype=np.float64)
    v_store_3c = np.zeros((N_CHIMERA_10K, AMBIENT_DIM), dtype=np.float64)
    for i in range(N_CHIMERA_10K):
        z_k = np.concatenate([k_parts_3c[c][i] * np.sqrt(float(ORGAN_DIMS_8[c])) * inv_sqrt_d for c in range(K_TRUE)])
        z_v = np.concatenate([v_parts_3c[c][i] * np.sqrt(float(ORGAN_DIMS_8[c])) * inv_sqrt_d for c in range(K_TRUE)])
        k_store_3c[i] = world.u_mix @ z_k
        v_store_3c[i] = world.u_mix @ z_v

    k_chim_3c = np.zeros((N_CHIMERA_QUERIES, AMBIENT_DIM), dtype=np.float64)
    v_chim_parts: List[np.ndarray] = [
        np.zeros((N_CHIMERA_QUERIES, dc), dtype=np.float64) for dc in ORGAN_DIMS_8
    ]
    for i in range(N_CHIMERA_QUERIES):
        chim_k = []
        for c, dc in enumerate(ORGAN_DIMS_8):
            src_i = (i + CHIMERA_SHIFTS_8[c]) % N_CHIMERA_10K
            kq = _perturb_angle(k_parts_3c[c][src_i], CHIMERA_JITTER_DEG, rng_3cn)
            chim_k.append(kq * np.sqrt(float(dc)) * inv_sqrt_d)
            v_chim_parts[c][i] = v_parts_3c[c][src_i]
        k_chim_3c[i] = world.u_mix @ np.concatenate(chim_k)

    arm_bases_h3c: Dict[str, Sequence[np.ndarray]] = {
        "spontaneous": spont.discovered_bases,
        "flat": (np.eye(AMBIENT_DIM, dtype=np.float64),),
        "static_pca": bases_pca,
        "naive_axis": bases_naive,
        "oracle": world.true_bases,
    }
    f3c_open: Dict[str, Dict[str, Any]] = {}
    f3c_gated: Dict[str, Dict[str, Any]] = {}
    for arm in H3C_ARMS:
        f3c_open[arm], f3c_gated[arm] = _eval_partitioned_s4_chimera_pair(
            arm_bases_h3c[arm],
            k_store_3c,
            v_store_3c,
            k_chim_3c,
            v_chim_parts,
            world.true_bases,
            M_TOTAL_10K,
            lambda b_idx, _arm=arm: ledger.get("f3c_body", fold_idx, _arm, b_idx),
        )

    return {
        "fold_idx": int(fold_idx),
        "wall_s": float(time.perf_counter() - t0),
        "f1": f1_fold,
        "f2": f2_fold,
        "f3a": f3a_fold,
        "f3b": f3b_fold,
        "f3c_open": f3c_open,
        "f3c_gated": f3c_gated,
        "ledger_used": dict(ledger.used),
        "ledger_n_draws": int(ledger.n_draws),
    }


def _run_fold_worker(args: Tuple[int, str]) -> Dict[str, Any]:
    return _execute_single_fold(args[0], args[1])


# ---------------------------------------------------------------------------
# Hypothesis Evaluation (3 Families x 3 Holm-3 IUT = 9 Hypotheses)
# ---------------------------------------------------------------------------


def _apply_family_holm_and_margins(
    hyp_map: Dict[str, Dict[str, Any]],
    margin_floors: Dict[str, Dict[str, float]],
    alpha: float = 0.05,
) -> Dict[str, Dict[str, Any]]:
    keys = list(hyp_map.keys())
    p_raws = [float(hyp_map[k]["p_raw"]) for k in keys]
    p_holms = holm_adjust(p_raws)
    out: Dict[str, Dict[str, Any]] = {}
    for k, ph in zip(keys, p_holms):
        rec = dict(hyp_map[k])
        floors = margin_floors[k]
        margin_checks = {
            sub_k: bool(float(rec["subtests"][sub_k]["mean_diff"]) >= float(fl) - 1e-12)
            for sub_k, fl in floors.items()
        }
        margin_pass = all(margin_checks.values())
        rec["p_holm"] = float(ph)
        rec["margin_floors"] = dict(floors)
        rec["margin_checks"] = margin_checks
        rec["margin_pass"] = bool(margin_pass)
        rec["pass"] = bool(rec["favorable_direction"] and (float(ph) < alpha) and margin_pass)
        out[k] = rec
    return out


def run_battery(
    mode_tag: str,
    n_folds: int,
    n_workers: int,
    out_path: Path,
    *,
    require_clean_git: bool = False,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    git_pre = git_info(REPO_ROOT)
    found_pre = git_info(FOUNDATION_ROOT)

    if require_clean_git and git_pre["dirty"]:
        raise RuntimeError(
            "Confirmatory run requires a clean committed git tree (`git_dirty_pre == False`). "
            f"Dirty files:\n{git_pre['porcelain']}"
        )

    sha_locks = {
        "d435_body_py": sha256_file(D435_DIR / "d435_body.py"),
        "hierarchical_npd_10k_py": sha256_file(Path(inspect.getsourcefile(npd10k_mod))),  # type: ignore[arg-type]
        "spontaneous_organogenesis_py": sha256_file(Path(inspect.getsourcefile(sp_org_mod))),  # type: ignore[arg-type]
        "preregistration_md": sha256_file(PREREG_PATH),
    }
    sha_locks_ok = all(
        sha_locks[k].startswith(pref) for k, pref in PINNED_SHA256_PREFIXES.items()
    )
    if not sha_locks_ok:
        raise RuntimeError(f"Pinned SHA-256 mismatch: {sha_locks}")

    ast_audit = audit_zero_argmax_ast()
    if not ast_audit["pass"]:
        raise RuntimeError(f"Zero-argmax AST audit failed: {ast_audit['violations']}")

    ml_audit = audit_zero_ml_imports()
    if not ml_audit["pass"]:
        raise RuntimeError(f"Zero-ML import audit failed: {ml_audit}")

    seed_disj = verify_seed_disjointness()

    print(
        f"=== EXP-NEXT-20 v1.0.2 ({mode_tag}, M=10,240, K=8, n_folds={n_folds}, workers={n_workers}) ===\n"
        f"  zero_nn={ZERO_NN_VERSION} | d435_body.py={sha_locks['d435_body_py'][:16]} "
        f"({ast_audit['d435_lines_audited']} lines + {len(ast_audit['functions_audited'])} fns, 0 argmax) | "
        f"seeds_disjoint={seed_disj['all_disjoint']} | git_dirty_pre={git_pre['dirty']}",
        flush=True,
    )

    fold_results: Dict[int, Dict[str, Any]] = {}
    eff_workers = max(1, min(int(n_workers), int(n_folds)))

    def _log_fold(fr: Dict[str, Any]) -> None:
        fid = fr["fold_idx"]
        f1, f2, f3a, f3b, f3c = fr["f1"], fr["f2"], fr["f3a"], fr["f3b"], fr["f3c_open"]
        print(
            f"  [Fold {fid + 1:02d}/{n_folds:02d}] {fr['wall_s']:5.1f}s | "
            f"F1 K={f1['k_hat']} Grass={f1['grassmann_spontaneous']:.4f} Shock10K={f1['h1c_open_cos']['spontaneous']:.3f}(Flat={f1['h1c_open_cos']['flat']:.3f}) | "
            f"F2 Spec10K={f2['spec_post_ent']:.3f}(N={f2['spec_naive_ent']:.3f}) Reaw7={f2['reawaken_coupled']:.3f}(Lin={f2['reawaken_linear_hebbian']:.3f}) "
            f"Rmeta={f2['r_meta_coupled']:.3f} Comp={f2['memory_stats']['memory_compression_ratio']:.0f}x | "
            f"F3 10K={f3a['10240']['mean_cos']:.3f}(1K={f3a['1024']['mean_cos']:.3f},in_use={f3a['10240']['sum_in_use']}) "
            f"LC10K={f3b['auto_adaptive']['mean_cos']:.3f}(F90={f3b['auto_fixed90']['mean_cos']:.2f}) "
            f"Chim8={f3c['spontaneous']['cos_chimera']:.3f}(Flat={f3c['flat']['cos_chimera']:.3f})",
            flush=True,
        )

    if eff_workers <= 1:
        for fid in range(int(n_folds)):
            fr = _execute_single_fold(fid, mode_tag)
            fold_results[fid] = fr
            _log_fold(fr)
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=eff_workers, mp_context=ctx) as ex:
            futs = {ex.submit(_run_fold_worker, (fid, mode_tag)): fid for fid in range(int(n_folds))}
            for fut in as_completed(futs):
                fr = fut.result()
                fold_results[fr["fold_idx"]] = fr
                _log_fold(fr)

    ledger = SeedLedger(mode_tag)
    ordered_folds: List[Dict[str, Any]] = []
    for fid in range(int(n_folds)):
        fr = fold_results[fid]
        for sd_int, lbl in fr["ledger_used"].items():
            if sd_int in ledger.used and ledger.used[sd_int] != lbl:
                raise RuntimeError(f"Cross-fold seed collision: {ledger.used[sd_int]} vs {lbl}")
            ledger.used[sd_int] = lbl
        ledger.n_draws += int(fr["ledger_n_draws"])
        ordered_folds.append(fr)

    def _col_f1(key: str) -> List[float]:
        return [float(fr["f1"][key]) for fr in ordered_folds]

    def _col_f1c(mode_key: str, arm: str) -> List[float]:
        return [float(fr["f1"][mode_key][arm]) for fr in ordered_folds]

    def _col_f2(key: str) -> List[float]:
        return [float(fr["f2"][key]) for fr in ordered_folds]

    def _col_f3a(m_tot: int) -> List[float]:
        return [float(fr["f3a"][str(m_tot)]["mean_cos"]) for fr in ordered_folds]

    def _col_f3b(lbl: str) -> List[float]:
        return [float(fr["f3b"][lbl]["mean_cos"]) for fr in ordered_folds]

    def _col_f3c(mode: str, arm: str) -> List[float]:
        return [float(fr[mode][arm]["cos_chimera"]) for fr in ordered_folds]

    # --- Family 1 Holm-3 Hypotheses ---
    h1a_raw = exp15.combine_iut({
        "vs_static_pca": exp15.exact_paired_wilcoxon(_col_f1("grassmann_spontaneous"), _col_f1("grassmann_static_pca"), seed=ledger.get("w", "h1a_pca")),
        "vs_naive_axis": exp15.exact_paired_wilcoxon(_col_f1("grassmann_spontaneous"), _col_f1("grassmann_naive_axis"), seed=ledger.get("w", "h1a_naive")),
        "vs_random_orth": exp15.exact_paired_wilcoxon(_col_f1("grassmann_spontaneous"), _col_f1("grassmann_random_orth"), seed=ledger.get("w", "h1a_rand")),
    })
    neg_leak_sp = [-v for v in _col_f1("leak_spontaneous")]
    h1b_raw = exp15.combine_iut({
        "leak_vs_pca": exp15.exact_paired_wilcoxon(neg_leak_sp, [-v for v in _col_f1("leak_static_pca")], seed=ledger.get("w", "h1b_pca")),
        "leak_vs_naive": exp15.exact_paired_wilcoxon(neg_leak_sp, [-v for v in _col_f1("leak_naive_axis")], seed=ledger.get("w", "h1b_naive")),
        "leak_vs_rand": exp15.exact_paired_wilcoxon(neg_leak_sp, [-v for v in _col_f1("leak_random_orth")], seed=ledger.get("w", "h1b_rand")),
        "ari_gt_090": exp15.exact_paired_wilcoxon(_col_f1("op_ari"), [0.90] * n_folds, seed=ledger.get("w", "h1b_ari")),
    })
    h1c_raw = exp15.combine_iut({
        "vs_flat": exp15.exact_paired_wilcoxon(_col_f1c("h1c_open_cos", "spontaneous"), _col_f1c("h1c_open_cos", "flat"), seed=ledger.get("w", "h1c_flat")),
        "vs_static_pca": exp15.exact_paired_wilcoxon(_col_f1c("h1c_open_cos", "spontaneous"), _col_f1c("h1c_open_cos", "static_pca"), seed=ledger.get("w", "h1c_pca")),
        "vs_naive_axis": exp15.exact_paired_wilcoxon(_col_f1c("h1c_open_cos", "spontaneous"), _col_f1c("h1c_open_cos", "naive_axis"), seed=ledger.get("w", "h1c_naive")),
        "vs_random_orth": exp15.exact_paired_wilcoxon(_col_f1c("h1c_open_cos", "spontaneous"), _col_f1c("h1c_open_cos", "random_orth"), seed=ledger.get("w", "h1c_rand")),
    })
    fam1_hyp = _apply_family_holm_and_margins(
        {"H1a": h1a_raw, "H1b": h1b_raw, "H1c": h1c_raw},
        {
            "H1a": {"vs_static_pca": 0.50, "vs_naive_axis": 0.50, "vs_random_orth": 0.50},
            "H1b": {"leak_vs_pca": 0.08, "leak_vs_naive": 0.08, "leak_vs_rand": 0.08, "ari_gt_090": 0.05},
            "H1c": {"vs_flat": 0.35, "vs_static_pca": 0.35, "vs_naive_axis": 0.35, "vs_random_orth": 0.35},
        },
    )

    # --- Family 2 Holm-3 Hypotheses ---
    h2a_raw = exp15.combine_iut({
        "vs_birth": exp15.exact_paired_wilcoxon(_col_f2("spec_post_ent"), _col_f2("spec_birth_ent"), seed=ledger.get("w", "h2a_birth")),
        "vs_mixed_null": exp15.exact_paired_wilcoxon(_col_f2("spec_post_ent"), _col_f2("spec_mixed_ent"), seed=ledger.get("w", "h2a_mixed")),
        "vs_naive_global": exp15.exact_paired_wilcoxon(_col_f2("spec_post_ent"), _col_f2("spec_naive_ent"), seed=ledger.get("w", "h2a_naive_global")),
    })
    h2b_raw = exp15.combine_iut({
        "vs_perm": exp15.exact_paired_wilcoxon(_col_f2("r_meta_coupled"), _col_f2("r_meta_perm"), seed=ledger.get("w", "h2b_perm")),
        "vs_uncoupled": exp15.exact_paired_wilcoxon(_col_f2("r_meta_coupled"), _col_f2("r_meta_uncoupled"), seed=ledger.get("w", "h2b_unc")),
    })
    h2c_raw = exp15.combine_iut({
        "vs_uncoupled": exp15.exact_paired_wilcoxon(_col_f2("reawaken_coupled"), _col_f2("reawaken_uncoupled"), seed=ledger.get("w", "h2c_unc")),
        "vs_perm": exp15.exact_paired_wilcoxon(_col_f2("reawaken_coupled"), _col_f2("reawaken_perm"), seed=ledger.get("w", "h2c_perm")),
        "vs_linear_hebbian": exp15.exact_paired_wilcoxon(_col_f2("reawaken_coupled"), _col_f2("reawaken_linear_hebbian"), seed=ledger.get("w", "h2c_lin")),
    })
    fam2_hyp = _apply_family_holm_and_margins(
        {"H2a": h2a_raw, "H2b": h2b_raw, "H2c": h2c_raw},
        {
            "H2a": {"vs_birth": 0.20, "vs_mixed_null": 0.20, "vs_naive_global": 0.05},
            "H2b": {"vs_perm": 0.35, "vs_uncoupled": 0.35},
            "H2c": {"vs_uncoupled": 0.50, "vs_perm": 0.50, "vs_linear_hebbian": 0.12},
        },
    )

    # --- Family 3 Holm-3 Hypotheses ---
    h3a_raw = exp15.combine_iut({
        "m10240_gt_m5120": exp15.exact_paired_wilcoxon(_col_f3a(10240), _col_f3a(5120), seed=ledger.get("w", "h3a_10240_5120")),
        "m5120_gt_m2560": exp15.exact_paired_wilcoxon(_col_f3a(5120), _col_f3a(2560), seed=ledger.get("w", "h3a_5120_2560")),
        "m2560_gt_m1024": exp15.exact_paired_wilcoxon(_col_f3a(2560), _col_f3a(1024), seed=ledger.get("w", "h3a_2560_1024")),
        "m10240_gt_m1024": exp15.exact_paired_wilcoxon(_col_f3a(10240), _col_f3a(1024), seed=ledger.get("w", "h3a_10240_1024")),
    })
    h3b_raw = exp15.combine_iut({
        "vs_fixed90": exp15.exact_paired_wilcoxon(_col_f3b("auto_adaptive"), _col_f3b("auto_fixed90"), seed=ledger.get("w", "h3b_fixed90")),
        "vs_melted_055": exp15.exact_paired_wilcoxon(_col_f3b("auto_adaptive"), _col_f3b("melted_055"), seed=ledger.get("w", "h3b_melted")),
        "vs_frozen_098": exp15.exact_paired_wilcoxon(_col_f3b("auto_adaptive"), _col_f3b("frozen_098"), seed=ledger.get("w", "h3b_frozen")),
    })
    h3c_raw = exp15.combine_iut({
        "vs_flat": exp15.exact_paired_wilcoxon(_col_f3c("f3c_open", "spontaneous"), _col_f3c("f3c_open", "flat"), seed=ledger.get("w", "h3c_flat")),
        "vs_static_pca": exp15.exact_paired_wilcoxon(_col_f3c("f3c_open", "spontaneous"), _col_f3c("f3c_open", "static_pca"), seed=ledger.get("w", "h3c_pca")),
        "vs_naive_axis": exp15.exact_paired_wilcoxon(_col_f3c("f3c_open", "spontaneous"), _col_f3c("f3c_open", "naive_axis"), seed=ledger.get("w", "h3c_naive")),
    })
    fam3_hyp = _apply_family_holm_and_margins(
        {"H3a": h3a_raw, "H3b": h3b_raw, "H3c": h3c_raw},
        {
            "H3a": {"m10240_gt_m5120": 0.05, "m5120_gt_m2560": 0.05, "m2560_gt_m1024": 0.05, "m10240_gt_m1024": 0.50},
            "H3b": {"vs_fixed90": 0.50, "vs_melted_055": 0.50, "vs_frozen_098": 0.50},
            "H3c": {"vs_flat": 0.50, "vs_static_pca": 0.50, "vs_naive_axis": 0.50},
        },
    )

    enum_set = enumerate_mode_seeds(mode_tag, n_folds)
    used_set = set(ledger.used.keys())
    rogue_seeds = used_set - enum_set
    if rogue_seeds:
        raise RuntimeError(f"Found {len(rogue_seeds)} unenumerated runtime seeds!")

    s4_audit_breakdown = {
        "h1c_open_spontaneous_unshocked": {
            "calls": sum(fr["f1"]["h1c_open_audit"]["spontaneous"]["calls_unshocked"] for fr in ordered_folds),
            "n_1lit": sum(fr["f1"]["h1c_open_audit"]["spontaneous"]["n_1lit_unshocked"] for fr in ordered_folds),
        },
        "h1c_gated_spontaneous_unshocked": {
            "calls": sum(fr["f1"]["h1c_gated_audit"]["spontaneous"]["calls_unshocked"] for fr in ordered_folds),
            "n_1lit": sum(fr["f1"]["h1c_gated_audit"]["spontaneous"]["n_1lit_unshocked"] for fr in ordered_folds),
        },
        "h1c_gated_spontaneous_shocked": {
            "calls": sum(fr["f1"]["h1c_gated_audit"]["spontaneous"]["calls_shocked"] for fr in ordered_folds),
            "n_1lit": sum(fr["f1"]["h1c_gated_audit"]["spontaneous"]["n_1lit_shocked"] for fr in ordered_folds),
        },
        "h3a_m10240": {
            "calls": sum(fr["f3a"]["10240"]["n_calls"] for fr in ordered_folds),
            "n_1lit": sum(fr["f3a"]["10240"]["n_1lit"] for fr in ordered_folds),
        },
        "h3b_m10240_auto_adaptive": {
            "calls": sum(fr["f3b"]["auto_adaptive"]["n_calls"] for fr in ordered_folds),
            "n_1lit": sum(fr["f3b"]["auto_adaptive"]["n_1lit"] for fr in ordered_folds),
        },
        "h3b_m10240_auto_fixed90": {
            "calls": sum(fr["f3b"]["auto_fixed90"]["n_calls"] for fr in ordered_folds),
            "n_1lit": sum(fr["f3b"]["auto_fixed90"]["n_1lit"] for fr in ordered_folds),
        },
        "h3c_open_spontaneous_10k": {
            "calls": sum(fr["f3c_open"]["spontaneous"]["n_calls"] for fr in ordered_folds),
            "n_1lit": sum(fr["f3c_open"]["spontaneous"]["n_1lit"] for fr in ordered_folds),
        },
        "h3c_gated_spontaneous_10k": {
            "calls": sum(fr["f3c_gated"]["spontaneous"]["n_calls"] for fr in ordered_folds),
            "n_1lit": sum(fr["f3c_gated"]["spontaneous"]["n_1lit"] for fr in ordered_folds),
        },
    }
    total_s4_all_arms_calls = (
        sum(sum(fr["f1"]["h1c_open_audit"][a]["calls"] for a in H1C_ARMS) for fr in ordered_folds)
        + sum(sum(fr["f1"]["h1c_gated_audit"][a]["calls"] for a in H1C_ARMS) for fr in ordered_folds)
        + sum(sum(fr["f3a"][str(m)]["n_calls"] for m in H3A_SCALES_TOTAL) for fr in ordered_folds)
        + sum(sum(fr["f3b"][lbl]["n_calls"] for lbl in ("auto_adaptive", "auto_fixed90", "melted_055", "frozen_098")) for fr in ordered_folds)
        + sum(sum(fr["f3c_open"][a]["n_calls"] for a in H3C_ARMS) for fr in ordered_folds)
        + sum(sum(fr["f3c_gated"][a]["n_calls"] for a in H3C_ARMS) for fr in ordered_folds)
    )

    summary = {
        "family1": {
            "k_exact_rate": float(np.mean(_col_f1("k_exact"))),
            "dims_exact_rate": float(np.mean(_col_f1("dims_exact"))),
            "mean_cov_balance_ratio": float(np.mean(_col_f1("cov_balance_ratio"))),
            "mean_op_ari": float(np.mean(_col_f1("op_ari"))),
            "grassmann": {
                k: float(np.mean(_col_f1(f"grassmann_{k}")))
                for k in ("spontaneous", "static_pca", "naive_axis", "random_orth")
            },
            "cross_leakage": {
                k: float(np.mean(_col_f1(f"leak_{k}")))
                for k in ("spontaneous", "static_pca", "naive_axis", "random_orth")
            },
            "h1c_open_shock_unshocked_cos": {arm: float(np.mean(_col_f1c("h1c_open_cos", arm))) for arm in H1C_ARMS},
            "h1c_open_oracle_parity_gap": float(
                np.mean(_col_f1c("h1c_open_cos", "oracle")) - np.mean(_col_f1c("h1c_open_cos", "spontaneous"))
            ),
            "h1c_gated_shock_unshocked_cos": {arm: float(np.mean(_col_f1c("h1c_gated_cos", arm))) for arm in H1C_ARMS},
        },
        "family2": {
            "mean_entropy_spec": {
                "birth": float(np.mean(_col_f2("spec_birth_ent"))),
                "lit_only_10k": float(np.mean(_col_f2("spec_post_ent"))),
                "mixed_stream_null": float(np.mean(_col_f2("spec_mixed_ent"))),
                "naive_global_all_osc": float(np.mean(_col_f2("spec_naive_ent"))),
            },
            "mean_purity": {
                "birth": float(np.mean(_col_f2("spec_birth_purity"))),
                "lit_only_10k": float(np.mean(_col_f2("spec_post_purity"))),
            },
            "mean_frac_above_85": float(np.mean(_col_f2("spec_frac_above_85"))),
            "mean_specialized_territory_counts": [
                float(np.mean([fr["f2"]["specialized_territory_counts"][c] for fr in ordered_folds]))
                for c in range(K_TRUE)
            ],
            "min_organ_specialized_count": int(
                min(min(fr["f2"]["specialized_territory_counts"]) for fr in ordered_folds)
            ),
            "mean_n_lit_dev": {
                "lit_only": float(np.mean(_col_f2("mean_lit_litonly"))),
                "mixed_null": float(np.mean(_col_f2("mean_lit_mixed"))),
                "naive_global": float(np.mean(_col_f2("mean_lit_naive"))),
            },
            "wta_gamma2_diag": {
                "lit_only_mean_n_lit": float(np.mean(_col_f2("wta_diag_lit_only_n"))),
                "naive_global_mean_n_lit": float(np.mean(_col_f2("wta_diag_naive_glob_n"))),
            },
            "sparse_tier2": {
                "mean_active_k2": float(np.mean(_col_f2("active_k2"))),
                "mean_t2_composite_lit": float(np.mean(_col_f2("mean_t2_composite_lit"))),
                "mean_nnz_b12": float(np.mean([fr["f2"]["memory_stats"]["nnz_b12"] for fr in ordered_folds])),
                "mean_b12_density": float(np.mean([fr["f2"]["memory_stats"]["b12_density"] for fr in ordered_folds])),
                "dense_j_mb": float(ordered_folds[0]["f2"]["memory_stats"]["dense_j_bytes"] / 1e6),
                "mean_sparse_npd_mb": float(np.mean([fr["f2"]["memory_stats"]["sparse_npd_bytes"] / 1e6 for fr in ordered_folds])),
                "mean_compression_ratio": float(np.mean([fr["f2"]["memory_stats"]["memory_compression_ratio"] for fr in ordered_folds])),
            },
            "kuramoto_r_meta": {
                "coupled": float(np.mean(_col_f2("r_meta_coupled"))),
                "permuted_j22": float(np.mean(_col_f2("r_meta_perm"))),
                "uncoupled": float(np.mean(_col_f2("r_meta_uncoupled"))),
            },
            "sympathetic_reawakening_7org_cos": {
                "coupled_sparse_npd": float(np.mean(_col_f2("reawaken_coupled"))),
                "linear_hebbian": float(np.mean(_col_f2("reawaken_linear_hebbian"))),
                "uncoupled": float(np.mean(_col_f2("reawaken_uncoupled"))),
                "permuted_j22": float(np.mean(_col_f2("reawaken_perm"))),
            },
        },
        "family3": {
            "scaling_by_M_total": {
                str(m_tot): {
                    "m_per_organ": int(m_tot // H3A_N_ORGANS),
                    "mean_cos": float(np.mean(_col_f3a(m_tot))),
                    "mean_sum_in_use": float(np.mean([fr["f3a"][str(m_tot)]["sum_in_use"] for fr in ordered_folds])),
                    "one_lit_rate": float(
                        sum(fr["f3a"][str(m_tot)]["n_1lit"] for fr in ordered_folds)
                        / max(sum(fr["f3a"][str(m_tot)]["n_calls"] for fr in ordered_folds), 1)
                    ),
                    "mean_wall_s": float(np.mean([fr["f3a"][str(m_tot)]["wall_s"] for fr in ordered_folds])),
                    "windows": {
                        wn: float(np.mean([fr["f3a"][str(m_tot)]["windows"][wn] for fr in ordered_folds]))
                        for wn in H3A_WINDOWS
                    },
                }
                for m_tot in H3A_SCALES_TOTAL
            },
            "monolithic_10k_liquid_crystal": {
                lbl: {
                    "mean_cos": float(np.mean(_col_f3b(lbl))),
                    "mean_in_use": float(np.mean([fr["f3b"][lbl]["in_use"] for fr in ordered_folds])),
                    "mean_h_bar_state": float(np.mean([fr["f3b"][lbl]["h_bar_state"] for fr in ordered_folds])),
                    "mean_effective_h_bar": float(np.mean([fr["f3b"][lbl]["effective_h_bar"] for fr in ordered_folds])),
                    "one_lit_rate": float(
                        sum(fr["f3b"][lbl]["n_1lit"] for fr in ordered_folds)
                        / max(sum(fr["f3b"][lbl]["n_calls"] for fr in ordered_folds), 1)
                    ),
                    "mean_t_stop": float(np.mean([fr["f3b"][lbl]["mean_t_stop"] for fr in ordered_folds])),
                }
                for lbl in ("auto_adaptive", "auto_fixed90", "melted_055", "frozen_098")
            },
            "chimera_10k_open_recall_cos": {arm: float(np.mean(_col_f3c("f3c_open", arm))) for arm in H3C_ARMS},
            "chimera_10k_open_oracle_parity_gap": float(
                np.mean(_col_f3c("f3c_open", "oracle")) - np.mean(_col_f3c("f3c_open", "spontaneous"))
            ),
            "chimera_10k_gated_recall_cos": {arm: float(np.mean(_col_f3c("f3c_gated", arm))) for arm in H3C_ARMS},
        },
    }

    git_post = git_info(REPO_ROOT)
    found_post = git_info(FOUNDATION_ROOT)
    zero_writes_foundation = (
        found_pre["head"] == found_post["head"] and found_pre["porcelain"] == found_post["porcelain"]
    )

    all_hyps = {**fam1_hyp, **fam2_hyp, **fam3_hyp}
    n_pass = sum(1 for v in all_hyps.values() if v["pass"])
    n_fav = sum(1 for v in all_hyps.values() if v["favorable_direction"])

    payload: Dict[str, Any] = {
        "experiment": "EXP-NEXT-20",
        "conv_id": "CONV-026",
        "version": "1.0.2",
        "mode_tag": mode_tag,
        "n_folds": int(n_folds),
        "n_workers": int(eff_workers),
        "wall_s_total": float(time.perf_counter() - t_start),
        "zero_nn_version": ZERO_NN_VERSION,
        "git_state": {
            "head_pre": git_pre["head"],
            "head_post": git_post["head"],
            "git_dirty_pre": bool(git_pre["dirty"]),
            "git_dirty_post": bool(git_post["dirty"]),
            "foundation_head": found_pre["head"],
            "zero_writes_to_foundation": bool(zero_writes_foundation),
        },
        "audits": {
            "pinned_sha256_locks": sha_locks,
            "pinned_sha256_pass": bool(sha_locks_ok),
            "zero_argmax_ast": ast_audit,
            "zero_ml_imports": ml_audit,
            "seed_disjointness": seed_disj,
            "seed_ledger": {
                "n_draws": int(ledger.n_draws),
                "n_unique": len(used_set),
                "n_enumerated": len(enum_set),
                "n_rogue_seeds": len(rogue_seeds),
                "subset_coverage_pass": len(rogue_seeds) == 0,
            },
            "s4_body_live_calls_total": int(total_s4_all_arms_calls),
            "s4_body_key_arms_1lit": s4_audit_breakdown,
        },
        "hypotheses": {
            "family1_holm3": fam1_hyp,
            "family2_holm3": fam2_hyp,
            "family3_holm3": fam3_hyp,
            "n_pass": int(n_pass),
            "n_favorable": int(n_fav),
            "n_total": len(all_hyps),
        },
        "summary": summary,
        "per_fold": [
            {k: v for k, v in fr.items() if k not in ("ledger_used", "ledger_n_draws")}
            for fr in ordered_folds
        ],
    }

    raw_json = json.dumps(payload, indent=2)
    pii_hits = [tok for tok in _runtime_pii_needles() if tok in raw_json]
    if pii_hits:
        raise RuntimeError(f"PII/local-path token detected in output JSON (count={len(pii_hits)})")
    payload["audits"]["pii_scrub_pass"] = True

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    disp_out = out_path.relative_to(REPO_ROOT) if out_path.is_relative_to(REPO_ROOT) else out_path.name
    print(
        f"\n=== EXP-NEXT-20 v1.0.2 COMPLETE ({mode_tag}) in {payload['wall_s_total']:.1f}s ===\n"
        f"  Hypotheses: {n_pass}/{len(all_hyps)} PASS | {n_fav}/{len(all_hyps)} favorable direction\n"
        f"  Live Foundation S4 calls: {total_s4_all_arms_calls:,d} | zero_writes_foundation={zero_writes_foundation}\n"
        f"  Saved -> {disp_out}",
        flush=True,
    )
    for hid, hv in all_hyps.items():
        print(
            f"    {hid}: pass={hv['pass']} fav={hv['favorable_direction']} "
            f"margin_pass={hv['margin_pass']} p_raw={hv['p_raw']:.4g} p_holm={hv['p_holm']:.4g} "
            f"bind={hv['binding_subtest']} mean_diff={hv['mean_diff']:+.4f} "
            f"(wins={hv['wins']}/{n_folds})",
            flush=True,
        )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-NEXT-20 10K-Oscillator Scaling & Sparse NPD Benchmark")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true", help="Run 2-fold dry run into receipts/")
    group.add_argument("--confirmatory", action="store_true", help="Run blind 20-fold confirmatory battery")
    parser.add_argument("--workers", type=int, default=1, help="Number of deterministic spawn worker processes")
    parser.add_argument("--out", type=str, default="", help="Optional override output JSON path")
    args = parser.parse_args()

    if args.dry_run:
        out_p = Path(args.out) if args.out else (RECEIPTS_DIR / "exp_next_20_v102_dry_run.json")
        run_battery(DRY_RUN_MODE_TAG, n_folds=2, n_workers=args.workers, out_path=out_p, require_clean_git=False)
    else:
        out_p = Path(args.out) if args.out else RESULTS_JSON
        run_battery(CONFIRMATORY_MODE_TAG, n_folds=20, n_workers=args.workers, out_path=out_p, require_clean_git=True)


if __name__ == "__main__":
    main()
