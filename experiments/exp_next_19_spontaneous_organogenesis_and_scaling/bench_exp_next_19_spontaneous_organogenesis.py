#!/usr/bin/env python3
"""
EXP-NEXT-19 (CONV-025, v1.1.0):
Spontaneous Organogenesis Without Hand-Drawn Walls, Blank-Oscillator Specialization
into Tier-2 NPD Meta-Oscillators with Cross-Organ Sympathetic Reawakening, and
Real Foundation `LivingMindS4Body` Capacity Scaling (`M = 64 -> 1,024`) & Liquid
Crystal Phase Laws.

Pure NumPy + SciPy (ZERO neural networks, ZERO PyTorch/MLX/sklearn/transformers/jax,
ZERO writes to `../foundation/`, ZERO `argmax`/`argmin`/`argsort`/`argpartition`/
`partition`/`sorted`/`.sort`/`max(key=)` inside all 2,169 lines of `d435_body.py`
and all 5 physical dynamics functions of `zero_nn/spontaneous_organogenesis.py`).

Usage:
  PYTHONPATH=. .venv/bin/python experiments/exp_next_19_spontaneous_organogenesis_and_scaling/bench_exp_next_19_spontaneous_organogenesis.py --dry-run --workers 2
  PYTHONPATH=. .venv/bin/python experiments/exp_next_19_spontaneous_organogenesis_and_scaling/bench_exp_next_19_spontaneous_organogenesis.py --confirmatory --workers 6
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

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zero_nn import (
    PHYSICAL_ZERO_ARGMAX_FUNCTIONS,
    __version__ as ZERO_NN_VERSION,
    adjusted_rand_index,
    build_scrambled_multi_organ_world,
    c0_resonant_stuart_landau_ode,
    discover_spontaneous_organs,
    discover_stream_operators_procrustes,
    evolve_blank_oscillator_bank,
    fit_static_pca_split,
    generate_scrambled_organ_stream,
    grow_cross_organ_coupling,
    holm_adjust,
    kuramoto_meta_oscillator_sync,
    matched_organ_subspace_score,
    naive_axis_split,
    organ_specialization_metrics,
    permute_symmetric_coupling,
    random_orthogonal_split,
    sympathetic_reawakening_cascade,
)
import zero_nn.spontaneous_organogenesis as sp_org_mod

EXP15_DIR = REPO_ROOT / "experiments" / "exp_next_15_multimodel_harvesting"
EXP17_DIR = REPO_ROOT / "experiments" / "exp_next_17_stage_s3_living_mind_mouth_and_goc"
EXP18_DIR = REPO_ROOT / "experiments" / "exp_next_18_reflexive_c5_and_multitoken_mouth"
FOUNDATION_ROOT = REPO_ROOT.parent / "foundation"
D435_DIR = (
    FOUNDATION_ROOT
    / "experiments"
    / "lm_core"
    / "organism"
    / "studies"
    / "d435_stage_s4_closed_loop_unified_living_mind"
)
PREREG_PATH = SCRIPT_DIR / "PREREGISTRATION_EXP_NEXT_19_EXEC.md"
RECEIPTS_DIR = SCRIPT_DIR / "receipts"
RESULTS_JSON = REPO_ROOT / "results" / "exp_next_19_spontaneous_organogenesis_results.json"

DRY_RUN_MODE_TAG = "dry_run_v19"
CONFIRMATORY_MODE_TAG = "confirmatory_20fold_v19"

# Pinned 16-hex SHA-256 prefixes for immutable upstream read-only files
PINNED_SHA256_PREFIXES = {
    "d435_body_py": "26f57a19118b8d6a",
}

# Pre-registered fixed hyperparameters (matching PREREGISTRATION_EXP_NEXT_19_EXEC.md v1.1.0)
ORGAN_DIMS: Tuple[int, ...] = (10, 8, 6)
AMBIENT_DIM = sum(ORGAN_DIMS)  # 24
N_OPS_PER_ORGAN = 4
N_FILLERS = 4
ANGLE_SCALE = 0.95
T_STREAM = 2400
FILLER_PROB = 0.40
STREAM_NOISE_STD = 0.03
RESET_EVERY = 25
K_MAX_DISCOVER = 8

# Family 1C live S4 1-step associative transition recall under severe 165-deg Organ-A shock
N_TRAJ_MEM = 36
SHOCK_START_STEP = 12
SHOCK_ANGLE_DEG = 165.0
CLEAN_JITTER_DEG = 10.0
M_TOTAL_H1C = 192
H1C_ARMS = ("spontaneous", "static_pca", "naive_axis", "random_orth", "flat", "oracle")

# Family 2 blank oscillator specialization + NPD meta-oscillators + sympathetic reawakening
M_BLANK_POOL = 256
N_EPISODES_F2 = 12
N_MIXED_PROTOS = len(ORGAN_DIMS) * N_EPISODES_F2  # 36 (matched to 3 x 12 structured prototypes)
N_DEV_EVENTS = 2000
DEV_PROTO_PROB = 0.55
DEV_PROTO_NOISE = 0.03
F2_BIND_REPEATS = 6
F2_BIND_NOISE = 0.03
F2_CUE_NOISE = 0.04
F2_GAMMA_SYMP = 0.20

# Family 3A real S4 correlated episodic capacity & matched-75%-load resolution scaling
SCALES_M: Tuple[int, ...] = (64, 256, 512, 1024)
D_SCALE = 128
N_SCALE_STREAM = 640
SCALE_CONE_CORR = 0.60
SCALE_QUERY_NOISE_DEG = 14.0
# Strictly non-straddling probe windows cleanly inside (<64, [64,256), [256,512), [512,640))
SCALE_WINDOWS: Dict[str, Tuple[int, int]] = {
    "w1_t000_019": (0, 20),
    "w2_t160_179": (160, 180),
    "w3_t380_399": (380, 400),
    "w4_t600_619": (600, 620),
}
MATCHED_LOAD_FRAC = 0.75  # N = 48, 192, 384, 768 for M = 64, 256, 512, 1024
MATCHED_LOAD_N_PROBES = 40

# Family 3B 1-parameter Liquid Crystal phase diagram
M_LC = 256
D_LC = 128
N_LC = 160
LC_CONE_CORR = 0.72
LC_QUERY_NOISE_DEG = 16.0
LC_QUERY_STRIDE = 4  # 40 paired probes
LC_POINTS: Tuple[Tuple[str, float | None], ...] = (
    ("h045", 0.45),
    ("h055_melted", 0.55),
    ("h065", 0.65),
    ("auto_liquid_crystal", None),
    ("h085", 0.85),
    ("h096", 0.96),
    ("h098_frozen", 0.98),
)

# Family 3C combinatorial chimera recall at matched total (M=192, D=24)
N_CHIMERA = 48
M_TOTAL_H3C = 192
CHIMERA_SHIFT_B = 17
CHIMERA_SHIFT_S = 31
CHIMERA_JITTER_DEG = 10.0
H3C_ARMS = ("spontaneous", "flat", "static_pca", "naive_axis", "oracle")

# Exact Wilcoxon test seed keys (pre-registered)
WILCOXON_KEYS: Tuple[str, ...] = (
    "h1a_pca", "h1a_naive", "h1a_rand",
    "h1b_pca", "h1b_naive", "h1b_rand", "h1b_ari",
    "h1c_flat", "h1c_pca", "h1c_naive", "h1c_rand",
    "h2a_birth", "h2a_mixed",
    "h2b_perm", "h2b_unc",
    "h2c_unc", "h2c_perm", "h2c_lin",
    "h3a_1024_512", "h3a_512_256", "h3a_256_64", "h3a_1024_64",
    "h3b_melted", "h3b_frozen",
    "h3c_flat", "h3c_pca", "h3c_naive",
)

# Load exp15 statistical helpers (exact_paired_wilcoxon, combine_iut) strictly read-only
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
            max_banks = K_MAX_DISCOVER if arm == "spontaneous" else (1 if arm == "flat" else len(ORGAN_DIMS))
            for b_idx in range(max_banks):
                _add("f1c_body_open", fid, arm, b_idx)
                _add("f1c_body_gated", fid, arm, b_idx)

        # Family 2
        for k in (
            "f2_protos", "f2_dev_struct", "f2_mixed_protos", "f2_dev_mixed", "f2_k_init",
            "f2_evolve_struct", "f2_evolve_mixed", "f2_bind", "f2_perm",
            "f2_eval_cues", "f2_eval_coupled", "f2_eval_perm",
            "f2_w_meta", "f2_kura_coupled", "f2_kura_perm", "f2_kura_unc",
        ):
            _add("fold", fid, k)

        # Family 3A (fixed N=640 capacity scaling + matched 75% utilization resolution scaling)
        _add("fold", fid, "f3a_data")
        _add("fold", fid, "f3a_paired_queries")
        for m_val in SCALES_M:
            _add("f3a_body", fid, m_val)
            _add("f3a_load75_data", fid, m_val)
            _add("f3a_load75_body", fid, m_val)
            _add("f3a_load75_queries", fid, m_val)

        # Family 3B (1-parameter Liquid Crystal sweep with paired queries)
        _add("fold", fid, "f3b_data")
        _add("fold", fid, "f3b_paired_queries")
        for lbl, _ in LC_POINTS:
            _add("f3b_body", fid, lbl)

        # Family 3C (Combinatorial Chimera open & gated recall)
        _add("fold", fid, "f3c_data")
        _add("fold", fid, "f3c_noise")
        for arm in H3C_ARMS:
            max_banks = K_MAX_DISCOVER if arm == "spontaneous" else (1 if arm == "flat" else len(ORGAN_DIMS))
            for b_idx in range(max_banks):
                _add("f3c_body_open", fid, arm, b_idx)
                _add("f3c_body_gated", fid, arm, b_idx)

    for wk in WILCOXON_KEYS:
        _add("w", wk)

    return out


def verify_seed_disjointness() -> Dict[str, Any]:
    """Verify 0 overlap across EXP-NEXT-19 dry-run vs confirmatory AND actual EXP-NEXT-17 & EXP-NEXT-18 seed sets."""
    s_conf = enumerate_mode_seeds(CONFIRMATORY_MODE_TAG, 20)
    s_dry = enumerate_mode_seeds(DRY_RUN_MODE_TAG, 2)

    spec17 = importlib.util.spec_from_file_location("exp17_seed_mod", EXP17_DIR / "bench_exp_next_17_mouth_and_goc.py")
    assert spec17 is not None and spec17.loader is not None
    exp17_mod = importlib.util.module_from_spec(spec17)
    spec17.loader.exec_module(exp17_mod)
    s_e17 = (
        {sd for _, sd in exp17_mod.enumerate_all_mode_seeds(exp17_mod.MODE_TAG_CONFIRMATORY, 20)}
        | {sd for _, sd in exp17_mod.enumerate_all_mode_seeds(exp17_mod.MODE_TAG_DRY_RUN, 4)}
    )

    spec18 = importlib.util.spec_from_file_location(
        "exp18_seed_mod", EXP18_DIR / "bench_exp_next_18_reflexive_c5_and_mouth.py"
    )
    assert spec18 is not None and spec18.loader is not None
    exp18_mod = importlib.util.module_from_spec(spec18)
    spec18.loader.exec_module(exp18_mod)
    s_e18 = (
        exp18_mod.enumerate_mode_seeds(exp18_mod.CONFIRMATORY_MODE_TAG, 20)
        | exp18_mod.enumerate_mode_seeds(exp18_mod.DRY_RUN_MODE_TAG, 2)
    )

    ov_dry = len(s_conf & s_dry)
    ov_e17 = len(s_conf & s_e17) + len(s_dry & s_e17)
    ov_e18 = len(s_conf & s_e18) + len(s_dry & s_e18)
    ok = (ov_dry == 0) and (ov_e17 == 0) and (ov_e18 == 0)
    if not ok:
        raise RuntimeError(f"Seed overlap detected: dry={ov_dry}, e17={ov_e17}, e18={ov_e18}")
    return {
        "n_conf_enumerated": len(s_conf),
        "n_dry_enumerated": len(s_dry),
        "n_exp17_checked": len(s_e17),
        "n_exp18_checked": len(s_e18),
        "overlap_dry_vs_conf": ov_dry,
        "overlap_vs_exp17": ov_e17,
        "overlap_vs_exp18": ov_e18,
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
    # Also guard parent workspace ancestor name if outside home root
    for anc in REPO_ROOT.parents:
        if anc != home and anc.parent == home / "workspace" and len(anc.name) >= 4:
            needles.add(anc.name)
    return tuple(sorted(needles))


def audit_zero_argmax_ast() -> Dict[str, Any]:
    """Full-file AST zero-argmax audit of `d435_body.py` PLUS all 5 physical functions in `spontaneous_organogenesis.py`."""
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

    audited_fns = (
        c0_resonant_stuart_landau_ode,
        evolve_blank_oscillator_bank,
        grow_cross_organ_coupling,
        sympathetic_reawakening_cascade,
        kuramoto_meta_oscillator_sync,
    )
    assert tuple(fn.__name__ for fn in audited_fns) == PHYSICAL_ZERO_ARGMAX_FUNCTIONS
    for fn in audited_fns:
        _scan_source(inspect.getsource(fn), fn.__name__)

    return {
        "d435_lines_audited": len(d435_src.splitlines()),
        "functions_audited": [fn.__name__ for fn in audited_fns],
        "violations": violations,
        "pass": len(violations) == 0,
    }


def audit_zero_ml_imports() -> Dict[str, Any]:
    """Verify ZERO ML frameworks imported in runtime sys.modules or AST of module/benchmark."""
    banned = {"torch", "mlx", "transformers", "sklearn", "tensorflow", "jax", "keras"}
    loaded_banned = sorted(m for m in banned if m in sys.modules)
    ast_banned: List[str] = []
    for path in (Path(inspect.getsourcefile(sp_org_mod)), Path(__file__).resolve()):  # type: ignore[arg-type]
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
    """Rotate unit vector v by exact angle_deg in a random orthogonal direction."""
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
# Multi-Organ / Flat S4 Bank Evaluation Helpers (100% Real LivingMindS4Body)
# ---------------------------------------------------------------------------


def _eval_partitioned_s4_shock(
    bases: Sequence[np.ndarray],
    x_clean: np.ndarray,
    y_clean: np.ndarray,
    x_shocked: np.ndarray,
    true_bases: Sequence[np.ndarray],
    m_total: int,
    familiarity_gate: bool,
    seed_fn: Any,
) -> Dict[str, Any]:
    """Store 36 clean transitions in real LivingMindS4Body bank(s) and query shocked steps 12..35."""
    k_banks = len(bases)
    m_per_bank = max(8, int(m_total) // k_banks)
    dim_amb = int(x_clean.shape[1])

    # Identify which bank (if partitioned) aligns most strongly with true shocked Organ A (audit only!)
    shocked_bank_idx: int | None = None
    if k_banks > 1:
        a_ov = [float(np.sum((vb.T @ true_bases[0]) ** 2) / max(vb.shape[1], true_bases[0].shape[1])) for vb in bases]
        shocked_bank_idx = int(np.argmax(a_ov))

    bodies: List[LivingMindS4Body] = []
    for b_idx, vb in enumerate(bases):
        d_b = int(vb.shape[1])
        cfg = S4BodyConfig(dim=d_b, n_fast_registers=m_per_bank, n_outer_registers=0)
        bodies.append(LivingMindS4Body(cfg, seed=int(seed_fn(b_idx))))

    for t in range(x_clean.shape[0]):
        for b_idx, vb in enumerate(bases):
            xc = _unit_vec(vb.T @ x_clean[t])
            yc = _unit_vec(vb.T @ y_clean[t])
            bodies[b_idx].present_and_learn(xc, yc)

    cos_bs_list: List[float] = []
    n_calls = 0
    n_1lit = 0
    n_calls_shocked_a = 0
    n_1lit_shocked_a = 0
    n_calls_unshocked_bs = 0
    n_1lit_unshocked_bs = 0

    for t in range(SHOCK_START_STEP, x_clean.shape[0]):
        y_amb_hat = np.zeros(dim_amb, dtype=np.float64)
        for b_idx, vb in enumerate(bases):
            d_b = int(vb.shape[1])
            xc_q = _unit_vec(vb.T @ x_shocked[t])
            out = bodies[b_idx].query_recall(xc_q, familiarity_gate=bool(familiarity_gate))
            lit1 = int(int(out["n_lit"]) == 1)
            n_calls += 1
            n_1lit += lit1
            if shocked_bank_idx is not None:
                if b_idx == shocked_bank_idx:
                    n_calls_shocked_a += 1
                    n_1lit_shocked_a += lit1
                else:
                    n_calls_unshocked_bs += 1
                    n_1lit_unshocked_bs += lit1
            y_amb_hat += np.sqrt(float(d_b) / float(dim_amb)) * (vb @ out["y_out"])

        yb_hat = true_bases[1].T @ y_amb_hat
        yb_true = true_bases[1].T @ y_clean[t]
        ys_hat = true_bases[2].T @ y_amb_hat
        ys_true = true_bases[2].T @ y_clean[t]
        cos_bs_list.append(0.5 * (_cosine_safe(yb_hat, yb_true) + _cosine_safe(ys_hat, ys_true)))

    return {
        "cos_unshocked_bs": float(np.mean(cos_bs_list)),
        "n_calls": int(n_calls),
        "n_1lit": int(n_1lit),
        "n_calls_shocked_a": int(n_calls_shocked_a),
        "n_1lit_shocked_a": int(n_1lit_shocked_a),
        "n_calls_unshocked_bs": int(n_calls_unshocked_bs),
        "n_1lit_unshocked_bs": int(n_1lit_unshocked_bs),
    }


def _eval_partitioned_s4_chimera(
    bases: Sequence[np.ndarray],
    k_store: np.ndarray,
    v_store: np.ndarray,
    k_chimera: np.ndarray,
    v_chimera_parts: Sequence[np.ndarray],
    true_bases: Sequence[np.ndarray],
    m_total: int,
    familiarity_gate: bool,
    seed_fn: Any,
) -> Dict[str, Any]:
    """Store N composite memories and evaluate unseen Combinatorial Chimera recall on real LivingMindS4Body."""
    k_banks = len(bases)
    m_per_bank = max(8, int(m_total) // k_banks)
    dim_amb = int(k_store.shape[1])

    bodies: List[LivingMindS4Body] = []
    for b_idx, vb in enumerate(bases):
        d_b = int(vb.shape[1])
        cfg = S4BodyConfig(dim=d_b, n_fast_registers=m_per_bank, n_outer_registers=0)
        bodies.append(LivingMindS4Body(cfg, seed=int(seed_fn(b_idx))))

    for i in range(k_store.shape[0]):
        for b_idx, vb in enumerate(bases):
            xc = _unit_vec(vb.T @ k_store[i])
            yc = _unit_vec(vb.T @ v_store[i])
            bodies[b_idx].present_and_learn(xc, yc)

    cos_all: List[float] = []
    n_calls = 0
    n_1lit = 0
    for i in range(k_chimera.shape[0]):
        y_amb_hat = np.zeros(dim_amb, dtype=np.float64)
        for b_idx, vb in enumerate(bases):
            d_b = int(vb.shape[1])
            xc_q = _unit_vec(vb.T @ k_chimera[i])
            out = bodies[b_idx].query_recall(xc_q, familiarity_gate=bool(familiarity_gate))
            n_calls += 1
            if int(out["n_lit"]) == 1:
                n_1lit += 1
            y_amb_hat += np.sqrt(float(d_b) / float(dim_amb)) * (vb @ out["y_out"])

        c_org = [
            _cosine_safe(true_bases[c].T @ y_amb_hat, v_chimera_parts[c][i])
            for c in range(len(true_bases))
        ]
        cos_all.append(float(np.mean(c_org)))

    return {
        "cos_chimera": float(np.mean(cos_all)),
        "n_calls": int(n_calls),
        "n_1lit": int(n_1lit),
    }


# ---------------------------------------------------------------------------
# Single-Fold Execution (Isolated SeedLedger -> Bit-Exact Parallel Parity)
# ---------------------------------------------------------------------------


def _execute_single_fold(fold_idx: int, mode_tag: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ledger = SeedLedger(mode_tag)

    # =========================================================================
    # FAMILY 1: SPONTANEOUS ORGANOGENESIS WITHOUT HAND-DRAWN WALLS
    # =========================================================================
    rng_world = np.random.default_rng(ledger.get("fold", fold_idx, "f1_world"))
    world = build_scrambled_multi_organ_world(
        ORGAN_DIMS,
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

    bases_pca = fit_static_pca_split(stream["states_obs"], ORGAN_DIMS)
    bases_naive = naive_axis_split(world.dim, ORGAN_DIMS)
    rng_rand_orth = np.random.default_rng(ledger.get("fold", fold_idx, "f1_rand_orth"))
    bases_rand = random_orthogonal_split(world.dim, ORGAN_DIMS, rng_rand_orth)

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

    # Family 1C: Held-out 1-step associative transition recall under severe 165-deg Organ-A shock
    rng_traj = np.random.default_rng(ledger.get("fold", fold_idx, "f1_traj_data"))
    rng_traj_noise = np.random.default_rng(ledger.get("fold", fold_idx, "f1_traj_noise"))
    ops_by_organ = [
        [i for i, lbl in enumerate(world.true_token_organs) if lbl == c]
        for c in range(len(ORGAN_DIMS))
    ]
    cur_parts = [_unit_vec(rng_traj.standard_normal(dc)) for dc in ORGAN_DIMS]

    x_clean = np.zeros((N_TRAJ_MEM, AMBIENT_DIM), dtype=np.float64)
    y_clean = np.zeros((N_TRAJ_MEM, AMBIENT_DIM), dtype=np.float64)
    x_shocked = np.zeros((N_TRAJ_MEM, AMBIENT_DIM), dtype=np.float64)
    inv_sqrt_d = 1.0 / np.sqrt(float(AMBIENT_DIM))

    for t in range(N_TRAJ_MEM):
        z_x = np.concatenate([cur_parts[c] * np.sqrt(float(ORGAN_DIMS[c])) * inv_sqrt_d for c in range(3)])
        x_t = world.u_mix @ z_x
        y_t = x_t.copy()
        for c in range(3):
            tok_c = ops_by_organ[c][int(rng_traj.integers(len(ops_by_organ[c])))]
            y_t = world.operators[tok_c] @ y_t
        x_clean[t] = x_t
        y_clean[t] = y_t

        shock_parts = []
        for c, dc in enumerate(ORGAN_DIMS):
            ang = SHOCK_ANGLE_DEG if (c == 0 and t >= SHOCK_START_STEP) else CLEAN_JITTER_DEG
            p_q = _perturb_angle(cur_parts[c], ang, rng_traj_noise)
            shock_parts.append(p_q * np.sqrt(float(dc)) * inv_sqrt_d)
        x_shocked[t] = world.u_mix @ np.concatenate(shock_parts)

        next_z = world.u_mix.T @ y_t
        off = 0
        for c, dc in enumerate(ORGAN_DIMS):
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
        h1c_open[arm] = _eval_partitioned_s4_shock(
            arm_bases_h1c[arm],
            x_clean,
            y_clean,
            x_shocked,
            world.true_bases,
            M_TOTAL_H1C,
            False,
            lambda b_idx, _arm=arm: ledger.get("f1c_body_open", fold_idx, _arm, b_idx),
        )
        h1c_gated[arm] = _eval_partitioned_s4_shock(
            arm_bases_h1c[arm],
            x_clean,
            y_clean,
            x_shocked,
            world.true_bases,
            M_TOTAL_H1C,
            True,
            lambda b_idx, _arm=arm: ledger.get("f1c_body_gated", fold_idx, _arm, b_idx),
        )

    f1_fold = {
        "k_hat": int(spont.k_hat),
        "k_exact": float(spont.k_hat == len(ORGAN_DIMS)),
        "dims_exact": float(sorted(spont.discovered_dims) == sorted(ORGAN_DIMS)),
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
        "h1c_open_cos": {arm: float(h1c_open[arm]["cos_unshocked_bs"]) for arm in H1C_ARMS},
        "h1c_gated_cos": {arm: float(h1c_gated[arm]["cos_unshocked_bs"]) for arm in H1C_ARMS},
        "h1c_open_audit": {
            arm: {
                "calls": int(h1c_open[arm]["n_calls"]),
                "n_1lit": int(h1c_open[arm]["n_1lit"]),
                "calls_unshocked_bs": int(h1c_open[arm]["n_calls_unshocked_bs"]),
                "n_1lit_unshocked_bs": int(h1c_open[arm]["n_1lit_unshocked_bs"]),
            }
            for arm in H1C_ARMS
        },
        "h1c_gated_audit": {
            arm: {
                "calls": int(h1c_gated[arm]["n_calls"]),
                "n_1lit": int(h1c_gated[arm]["n_1lit"]),
                "calls_shocked_a": int(h1c_gated[arm]["n_calls_shocked_a"]),
                "n_1lit_shocked_a": int(h1c_gated[arm]["n_1lit_shocked_a"]),
                "calls_unshocked_bs": int(h1c_gated[arm]["n_calls_unshocked_bs"]),
                "n_1lit_unshocked_bs": int(h1c_gated[arm]["n_1lit_unshocked_bs"]),
            }
            for arm in H1C_ARMS
        },
    }

    # =========================================================================
    # FAMILY 2: BLANK OSCILLATOR SPECIALIZATION -> TIER-2 NPD -> REAWAKENING
    # =========================================================================
    rng_f2p = np.random.default_rng(ledger.get("fold", fold_idx, "f2_protos"))
    ep_protos: List[np.ndarray] = []
    for c, dc in enumerate(ORGAN_DIMS):
        p_raw = rng_f2p.standard_normal((N_EPISODES_F2, dc))
        p_raw /= np.linalg.norm(p_raw, axis=1, keepdims=True)
        ep_protos.append((world.true_bases[c] @ p_raw.T).T)

    rng_dev_s = np.random.default_rng(ledger.get("fold", fold_idx, "f2_dev_struct"))
    events_struct = np.zeros((N_DEV_EVENTS, AMBIENT_DIM), dtype=np.float64)
    for t in range(N_DEV_EVENTS):
        c = t % len(ORGAN_DIMS)
        if float(rng_dev_s.random()) < DEV_PROTO_PROB:
            v = ep_protos[c][int(rng_dev_s.integers(N_EPISODES_F2))] + DEV_PROTO_NOISE * rng_dev_s.standard_normal(AMBIENT_DIM)
        else:
            u = _unit_vec(rng_dev_s.standard_normal(ORGAN_DIMS[c]))
            v = world.true_bases[c] @ u
        events_struct[t] = _unit_vec(v)

    # Matched 55% recurrence across 36 isotropic mixed prototypes on S^23!
    rng_mp = np.random.default_rng(ledger.get("fold", fold_idx, "f2_mixed_protos"))
    mixed_protos = rng_mp.standard_normal((N_MIXED_PROTOS, AMBIENT_DIM))
    mixed_protos /= np.linalg.norm(mixed_protos, axis=1, keepdims=True)
    rng_dev_m = np.random.default_rng(ledger.get("fold", fold_idx, "f2_dev_mixed"))
    events_mixed = np.zeros((N_DEV_EVENTS, AMBIENT_DIM), dtype=np.float64)
    for t in range(N_DEV_EVENTS):
        if float(rng_dev_m.random()) < DEV_PROTO_PROB:
            vm = mixed_protos[int(rng_dev_m.integers(N_MIXED_PROTOS))] + DEV_PROTO_NOISE * rng_dev_m.standard_normal(AMBIENT_DIM)
        else:
            vm = rng_dev_m.standard_normal(AMBIENT_DIM)
        events_mixed[t] = _unit_vec(vm)

    rng_kinit = np.random.default_rng(ledger.get("fold", fold_idx, "f2_k_init"))
    k_init = rng_kinit.standard_normal((M_BLANK_POOL, AMBIENT_DIM))
    k_init /= np.linalg.norm(k_init, axis=1, keepdims=True)

    spec_birth = organ_specialization_metrics(k_init, world.true_bases)
    k_spec, _ = evolve_blank_oscillator_bank(
        k_init,
        events_struct,
        rng=np.random.default_rng(ledger.get("fold", fold_idx, "f2_evolve_struct")),
    )
    k_mixed, _ = evolve_blank_oscillator_bank(
        k_init,
        events_mixed,
        rng=np.random.default_rng(ledger.get("fold", fold_idx, "f2_evolve_mixed")),
    )
    spec_post = organ_specialization_metrics(k_spec, world.true_bases)
    spec_mixed = organ_specialization_metrics(k_mixed, world.true_bases)

    # Phase B: Raw UNSPLIT composite episodes -> grow resonant coupling J_ij (ZERO organ split, ZERO argmax!)
    comp_eps = np.zeros((N_EPISODES_F2, AMBIENT_DIM), dtype=np.float64)
    for e in range(N_EPISODES_F2):
        comp_eps[e] = _unit_vec(ep_protos[0][e] + ep_protos[1][e] + ep_protos[2][e])

    j_coup = grow_cross_organ_coupling(
        k_spec,
        comp_eps,
        n_repeats=F2_BIND_REPEATS,
        noise_std=F2_BIND_NOISE,
        rng=np.random.default_rng(ledger.get("fold", fold_idx, "f2_bind")),
    )
    j_perm = permute_symmetric_coupling(
        j_coup, np.random.default_rng(ledger.get("fold", fold_idx, "f2_perm"))
    )
    j_zero = np.zeros_like(j_coup)
    # Non-resonant linear Hebbian associative memory baseline W_lin = C^T C
    w_lin = comp_eps.T @ comp_eps

    # Phase C: Non-circular Tier-2 Kuramoto coherence & cross-organ sympathetic reawakening
    rng_cues = np.random.default_rng(ledger.get("fold", fold_idx, "f2_eval_cues"))
    rng_ev_c = np.random.default_rng(ledger.get("fold", fold_idx, "f2_eval_coupled"))
    rng_ev_p = np.random.default_rng(ledger.get("fold", fold_idx, "f2_eval_perm"))
    rng_wmeta = np.random.default_rng(ledger.get("fold", fold_idx, "f2_w_meta"))
    rng_k_c = np.random.default_rng(ledger.get("fold", fold_idx, "f2_kura_coupled"))
    rng_k_p = np.random.default_rng(ledger.get("fold", fold_idx, "f2_kura_perm"))
    rng_k_u = np.random.default_rng(ledger.get("fold", fold_idx, "f2_kura_unc"))

    cos_c_l, cos_u_l, cos_p_l, cos_lin_l = [], [], [], []
    rm_c_l, rm_p_l, rm_u_l = [], [], []
    for e in range(N_EPISODES_F2):
        # Strictly zero Organ B & Self: noise confined inside Organ A subspace
        z_a = rng_cues.standard_normal(ORGAN_DIMS[0])
        cue_a = _unit_vec(ep_protos[0][e] + F2_CUE_NOISE * (world.true_bases[0] @ z_a))

        out_c = sympathetic_reawakening_cascade(
            k_spec, j_coup, cue_a, gamma_symp=F2_GAMMA_SYMP, rng=rng_ev_c
        )
        out_p = sympathetic_reawakening_cascade(
            k_spec, j_perm, cue_a, gamma_symp=F2_GAMMA_SYMP, rng=rng_ev_p
        )
        y_lin = w_lin @ cue_a

        def _eval_missing_bs(y_vec: np.ndarray) -> float:
            yb = world.true_bases[1] @ (world.true_bases[1].T @ y_vec)
            ys = world.true_bases[2] @ (world.true_bases[2].T @ y_vec)
            return 0.5 * (_cosine_safe(yb, ep_protos[1][e]) + _cosine_safe(ys, ep_protos[2][e]))

        cos_c_l.append(_eval_missing_bs(out_c["y_symp"]))
        cos_u_l.append(_eval_missing_bs(out_c["y_direct"]))
        cos_p_l.append(_eval_missing_bs(out_p["y_symp"]))
        cos_lin_l.append(_eval_missing_bs(y_lin))

        # Strictly j_coup-independent w_meta from raw unsplit composite episode (zero circularity!)
        w_meta = c0_resonant_stuart_landau_ode(
            k_spec @ comp_eps[e],
            None,
            n_steps=45,
            dt=0.06,
            g_drive=16.0,
            gamma_inh=0.15,
            mu_base=0.10,
            rng=rng_wmeta,
        )
        rm_c_l.append(kuramoto_meta_oscillator_sync(j_coup, w_meta, rng=rng_k_c)[0])
        rm_p_l.append(kuramoto_meta_oscillator_sync(j_perm, w_meta, rng=rng_k_p)[0])
        rm_u_l.append(kuramoto_meta_oscillator_sync(j_zero, w_meta, rng=rng_k_u)[0])

    f2_fold = {
        "spec_birth_ent": float(spec_birth["mean_entropy_spec"]),
        "spec_post_ent": float(spec_post["mean_entropy_spec"]),
        "spec_mixed_ent": float(spec_mixed["mean_entropy_spec"]),
        "spec_birth_purity": float(spec_birth["mean_purity"]),
        "spec_post_purity": float(spec_post["mean_purity"]),
        "spec_mixed_purity": float(spec_mixed["mean_purity"]),
        "spec_frac_above_85": float(spec_post["frac_above_85"]),
        "territory_counts": list(spec_post["territory_counts"]),
        "specialized_territory_counts": list(spec_post["specialized_territory_counts"]),
        "r_meta_coupled": float(np.mean(rm_c_l)),
        "r_meta_perm": float(np.mean(rm_p_l)),
        "r_meta_uncoupled": float(np.mean(rm_u_l)),
        "reawaken_coupled": float(np.mean(cos_c_l)),
        "reawaken_uncoupled": float(np.mean(cos_u_l)),
        "reawaken_perm": float(np.mean(cos_p_l)),
        "reawaken_linear_hebbian": float(np.mean(cos_lin_l)),
    }

    # =========================================================================
    # FAMILY 3A: REAL S4 CAPACITY & MATCHED-75%-LOAD RESOLUTION SCALING
    # =========================================================================
    rng_3a = np.random.default_rng(ledger.get("fold", fold_idx, "f3a_data"))
    anchor_3a = _unit_vec(rng_3a.standard_normal(D_SCALE))
    k_3a = rng_3a.standard_normal((N_SCALE_STREAM, D_SCALE))
    k_3a /= np.linalg.norm(k_3a, axis=1, keepdims=True)
    k_3a = SCALE_CONE_CORR * anchor_3a[None, :] + np.sqrt(1.0 - SCALE_CONE_CORR**2) * k_3a
    k_3a /= np.linalg.norm(k_3a, axis=1, keepdims=True)
    v_3a = rng_3a.standard_normal((N_SCALE_STREAM, D_SCALE))
    v_3a /= np.linalg.norm(v_3a, axis=1, keepdims=True)

    # Pre-generate IDENTICAL paired noisy query vectors across all 4 scales M!
    rng_q3a = np.random.default_rng(ledger.get("fold", fold_idx, "f3a_paired_queries"))
    paired_cues_3a: Dict[int, np.ndarray] = {}
    for _, (lo, hi) in SCALE_WINDOWS.items():
        for idx in range(lo, hi):
            paired_cues_3a[idx] = _perturb_angle(k_3a[idx], SCALE_QUERY_NOISE_DEG, rng_q3a)

    f3a_fold: Dict[str, Any] = {}
    f3a_load75_fold: Dict[str, Any] = {}
    for m_val in SCALES_M:
        ts_m = time.perf_counter()
        cfg_m = S4BodyConfig(dim=D_SCALE, n_fast_registers=m_val, n_outer_registers=0)
        body_m = LivingMindS4Body(cfg_m, seed=ledger.get("f3a_body", fold_idx, m_val))
        for i in range(N_SCALE_STREAM):
            body_m.present_and_learn(k_3a[i], v_3a[i])

        win_cos: Dict[str, float] = {}
        all_cos: List[float] = []
        n_q_tot = 0
        n_q_1lit = 0
        for w_name, (lo, hi) in SCALE_WINDOWS.items():
            wc: List[float] = []
            for idx in range(lo, hi):
                out = body_m.query_recall(paired_cues_3a[idx], familiarity_gate=True)
                n_q_tot += 1
                if int(out["n_lit"]) == 1:
                    n_q_1lit += 1
                c_val = _cosine_safe(out["y_out"], v_3a[idx])
                wc.append(c_val)
                all_cos.append(c_val)
            win_cos[w_name] = float(np.mean(wc))

        f3a_fold[str(m_val)] = {
            "mean_cos": float(np.mean(all_cos)),
            "windows": win_cos,
            "in_use": int(body_m.n_in_use()),
            "n_calls": int(n_q_tot),
            "n_1lit": int(n_q_1lit),
            "wall_s": float(time.perf_counter() - ts_m),
        }

        # Matched 75%-utilization load diagnostic (N = 0.75 * M: 48, 192, 384, 768)
        n_load = int(round(MATCHED_LOAD_FRAC * m_val))
        rng_l75 = np.random.default_rng(ledger.get("f3a_load75_data", fold_idx, m_val))
        anc_l = _unit_vec(rng_l75.standard_normal(D_SCALE))
        k_l = rng_l75.standard_normal((n_load, D_SCALE))
        k_l /= np.linalg.norm(k_l, axis=1, keepdims=True)
        k_l = SCALE_CONE_CORR * anc_l[None, :] + np.sqrt(1.0 - SCALE_CONE_CORR**2) * k_l
        k_l /= np.linalg.norm(k_l, axis=1, keepdims=True)
        v_l = rng_l75.standard_normal((n_load, D_SCALE))
        v_l /= np.linalg.norm(v_l, axis=1, keepdims=True)

        body_l = LivingMindS4Body(cfg_m, seed=ledger.get("f3a_load75_body", fold_idx, m_val))
        for i in range(n_load):
            body_l.present_and_learn(k_l[i], v_l[i])

        rng_ql = np.random.default_rng(ledger.get("f3a_load75_queries", fold_idx, m_val))
        probe_idxs = np.linspace(0, n_load - 1, MATCHED_LOAD_N_PROBES, dtype=int)
        lc_cos: List[float] = []
        n_l1 = 0
        for idx in probe_idxs:
            cue_l = _perturb_angle(k_l[int(idx)], SCALE_QUERY_NOISE_DEG, rng_ql)
            out_l = body_l.query_recall(cue_l, familiarity_gate=True)
            if int(out_l["n_lit"]) == 1:
                n_l1 += 1
            lc_cos.append(_cosine_safe(out_l["y_out"], v_l[int(idx)]))
        f3a_load75_fold[str(m_val)] = {
            "n_stored": int(n_load),
            "in_use": int(body_l.n_in_use()),
            "mean_cos": float(np.mean(lc_cos)),
            "n_calls": int(len(probe_idxs)),
            "n_1lit": int(n_l1),
        }

    # =========================================================================
    # FAMILY 3B: 1-PARAMETER LIQUID CRYSTAL PHASE LAW ON REAL S4 BODY
    # =========================================================================
    rng_3b = np.random.default_rng(ledger.get("fold", fold_idx, "f3b_data"))
    anchor_3b = _unit_vec(rng_3b.standard_normal(D_LC))
    k_3b = rng_3b.standard_normal((N_LC, D_LC))
    k_3b /= np.linalg.norm(k_3b, axis=1, keepdims=True)
    k_3b = LC_CONE_CORR * anchor_3b[None, :] + np.sqrt(1.0 - LC_CONE_CORR**2) * k_3b
    k_3b /= np.linalg.norm(k_3b, axis=1, keepdims=True)
    v_3b = rng_3b.standard_normal((N_LC, D_LC))
    v_3b /= np.linalg.norm(v_3b, axis=1, keepdims=True)

    # Identical paired noisy query vectors across all 7 h_bar regimes!
    rng_q3b = np.random.default_rng(ledger.get("fold", fold_idx, "f3b_paired_queries"))
    lc_probe_idxs = list(range(0, N_LC, LC_QUERY_STRIDE))
    paired_cues_3b = {
        idx: _perturb_angle(k_3b[idx], LC_QUERY_NOISE_DEG, rng_q3b) for idx in lc_probe_idxs
    }

    f3b_fold: Dict[str, Any] = {}
    for lbl, h_val in LC_POINTS:
        if h_val is None:
            cfg_lc = S4BodyConfig(dim=D_LC, n_fast_registers=M_LC, n_outer_registers=0)
        else:
            cfg_lc = S4BodyConfig(
                dim=D_LC,
                n_fast_registers=M_LC,
                n_outer_registers=0,
                h_bar_damped_safe=False,
                static_h_bar=float(h_val),
            )
        body_lc = LivingMindS4Body(cfg_lc, seed=ledger.get("f3b_body", fold_idx, lbl))
        for i in range(N_LC):
            body_lc.present_and_learn(k_3b[i], v_3b[i])

        c_list: List[float] = []
        n_q = 0
        n_1l = 0
        for idx in lc_probe_idxs:
            out = body_lc.query_recall(paired_cues_3b[idx], familiarity_gate=True)
            n_q += 1
            if int(out["n_lit"]) == 1:
                n_1l += 1
            c_list.append(_cosine_safe(out["y_out"], v_3b[idx]))

        f3b_fold[lbl] = {
            "h_bar_param": h_val,
            "mean_cos": float(np.mean(c_list)),
            "in_use": int(body_lc.n_in_use()),
            "n_calls": int(n_q),
            "n_1lit": int(n_1l),
        }

    # =========================================================================
    # FAMILY 3C: COMBINATORIAL CHIMERA RECALL (MATCHED M=192, D=24, REAL S4)
    # =========================================================================
    rng_3c = np.random.default_rng(ledger.get("fold", fold_idx, "f3c_data"))
    rng_3cn = np.random.default_rng(ledger.get("fold", fold_idx, "f3c_noise"))

    k_parts_3c: List[np.ndarray] = []
    v_parts_3c: List[np.ndarray] = []
    for dc in ORGAN_DIMS:
        kp = rng_3c.standard_normal((N_CHIMERA, dc))
        kp /= np.linalg.norm(kp, axis=1, keepdims=True)
        vp = rng_3c.standard_normal((N_CHIMERA, dc))
        vp /= np.linalg.norm(vp, axis=1, keepdims=True)
        k_parts_3c.append(kp)
        v_parts_3c.append(vp)

    k_store_3c = np.zeros((N_CHIMERA, AMBIENT_DIM), dtype=np.float64)
    v_store_3c = np.zeros((N_CHIMERA, AMBIENT_DIM), dtype=np.float64)
    k_chimera_3c = np.zeros((N_CHIMERA, AMBIENT_DIM), dtype=np.float64)
    v_chimera_parts: List[np.ndarray] = [
        np.zeros((N_CHIMERA, dc), dtype=np.float64) for dc in ORGAN_DIMS
    ]
    shifts = (0, CHIMERA_SHIFT_B, CHIMERA_SHIFT_S)

    for i in range(N_CHIMERA):
        z_k = np.concatenate([k_parts_3c[c][i] * np.sqrt(float(ORGAN_DIMS[c])) * inv_sqrt_d for c in range(3)])
        z_v = np.concatenate([v_parts_3c[c][i] * np.sqrt(float(ORGAN_DIMS[c])) * inv_sqrt_d for c in range(3)])
        k_store_3c[i] = world.u_mix @ z_k
        v_store_3c[i] = world.u_mix @ z_v

        chim_k_parts = []
        for c, dc in enumerate(ORGAN_DIMS):
            src_i = (i + shifts[c]) % N_CHIMERA
            k_q = _perturb_angle(k_parts_3c[c][src_i], CHIMERA_JITTER_DEG, rng_3cn)
            chim_k_parts.append(k_q * np.sqrt(float(dc)) * inv_sqrt_d)
            v_chimera_parts[c][i] = v_parts_3c[c][src_i]
        k_chimera_3c[i] = world.u_mix @ np.concatenate(chim_k_parts)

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
        f3c_open[arm] = _eval_partitioned_s4_chimera(
            arm_bases_h3c[arm],
            k_store_3c,
            v_store_3c,
            k_chimera_3c,
            v_chimera_parts,
            world.true_bases,
            M_TOTAL_H3C,
            False,
            lambda b_idx, _arm=arm: ledger.get("f3c_body_open", fold_idx, _arm, b_idx),
        )
        f3c_gated[arm] = _eval_partitioned_s4_chimera(
            arm_bases_h3c[arm],
            k_store_3c,
            v_store_3c,
            k_chimera_3c,
            v_chimera_parts,
            world.true_bases,
            M_TOTAL_H3C,
            True,
            lambda b_idx, _arm=arm: ledger.get("f3c_body_gated", fold_idx, _arm, b_idx),
        )

    return {
        "fold_idx": int(fold_idx),
        "wall_s": float(time.perf_counter() - t0),
        "f1": f1_fold,
        "f2": f2_fold,
        "f3a": f3a_fold,
        "f3a_load75": f3a_load75_fold,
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
        # ULP-safe boundary comparison (consistent with exact_paired_wilcoxon 1e-12 tol)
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
        f"=== EXP-NEXT-19 v1.1.0 ({mode_tag}, n_folds={n_folds}, workers={n_workers}) ===\n"
        f"  zero_nn={ZERO_NN_VERSION} | d435_body.py={sha_locks['d435_body_py'][:16]} "
        f"({ast_audit['d435_lines_audited']} lines, 0 argmax) | "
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
            f"F1 K={f1['k_hat']} dims={f1['discovered_dims']} Grass={f1['grassmann_spontaneous']:.4f} "
            f"ShockOpen={f1['h1c_open_cos']['spontaneous']:.3f}(Flat={f1['h1c_open_cos']['flat']:.3f}) | "
            f"F2 Spec={f2['spec_post_ent']:.3f}(Mix={f2['spec_mixed_ent']:.3f}) "
            f"Reaw={f2['reawaken_coupled']:.3f}(Lin={f2['reawaken_linear_hebbian']:.3f}) "
            f"Rmeta={f2['r_meta_coupled']:.3f}(P={f2['r_meta_perm']:.3f}) | "
            f"F3 1024={f3a['1024']['mean_cos']:.3f}(64={f3a['64']['mean_cos']:.3f}) "
            f"LC={f3b['auto_liquid_crystal']['mean_cos']:.3f}(M={f3b['h055_melted']['mean_cos']:.2f},F={f3b['h098_frozen']['mean_cos']:.2f}) "
            f"Chim={f3c['spontaneous']['cos_chimera']:.3f}(Flat={f3c['flat']['cos_chimera']:.3f})",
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

    # Deterministic merge in exact fold_idx = 0 .. n_folds - 1 order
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

    def _col_f3a(m_val: int) -> List[float]:
        return [float(fr["f3a"][str(m_val)]["mean_cos"]) for fr in ordered_folds]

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
    # H1c primary confirmatory: Open Recall (familiarity_gate=False) under severe 165-deg Organ-A shock!
    h1c_raw = exp15.combine_iut({
        "vs_flat": exp15.exact_paired_wilcoxon(_col_f1c("h1c_open_cos", "spontaneous"), _col_f1c("h1c_open_cos", "flat"), seed=ledger.get("w", "h1c_flat")),
        "vs_static_pca": exp15.exact_paired_wilcoxon(_col_f1c("h1c_open_cos", "spontaneous"), _col_f1c("h1c_open_cos", "static_pca"), seed=ledger.get("w", "h1c_pca")),
        "vs_naive_axis": exp15.exact_paired_wilcoxon(_col_f1c("h1c_open_cos", "spontaneous"), _col_f1c("h1c_open_cos", "naive_axis"), seed=ledger.get("w", "h1c_naive")),
        "vs_random_orth": exp15.exact_paired_wilcoxon(_col_f1c("h1c_open_cos", "spontaneous"), _col_f1c("h1c_open_cos", "random_orth"), seed=ledger.get("w", "h1c_rand")),
    })
    fam1_hyp = _apply_family_holm_and_margins(
        {"H1a": h1a_raw, "H1b": h1b_raw, "H1c": h1c_raw},
        {
            "H1a": {"vs_static_pca": 0.40, "vs_naive_axis": 0.40, "vs_random_orth": 0.40},
            "H1b": {"leak_vs_pca": 0.20, "leak_vs_naive": 0.20, "leak_vs_rand": 0.20, "ari_gt_090": 0.05},
            "H1c": {"vs_flat": 0.25, "vs_static_pca": 0.25, "vs_naive_axis": 0.25, "vs_random_orth": 0.25},
        },
    )

    # --- Family 2 Holm-3 Hypotheses ---
    h2a_raw = exp15.combine_iut({
        "vs_birth": exp15.exact_paired_wilcoxon(_col_f2("spec_post_ent"), _col_f2("spec_birth_ent"), seed=ledger.get("w", "h2a_birth")),
        "vs_mixed_null": exp15.exact_paired_wilcoxon(_col_f2("spec_post_ent"), _col_f2("spec_mixed_ent"), seed=ledger.get("w", "h2a_mixed")),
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
            "H2a": {"vs_birth": 0.25, "vs_mixed_null": 0.25},
            "H2b": {"vs_perm": 0.20, "vs_uncoupled": 0.35},
            "H2c": {"vs_uncoupled": 0.50, "vs_perm": 0.50, "vs_linear_hebbian": 0.12},
        },
    )

    # --- Family 3 Holm-3 Hypotheses ---
    h3a_raw = exp15.combine_iut({
        "m1024_gt_m512": exp15.exact_paired_wilcoxon(_col_f3a(1024), _col_f3a(512), seed=ledger.get("w", "h3a_1024_512")),
        "m512_gt_m256": exp15.exact_paired_wilcoxon(_col_f3a(512), _col_f3a(256), seed=ledger.get("w", "h3a_512_256")),
        "m256_gt_m64": exp15.exact_paired_wilcoxon(_col_f3a(256), _col_f3a(64), seed=ledger.get("w", "h3a_256_64")),
        "m1024_gt_m64": exp15.exact_paired_wilcoxon(_col_f3a(1024), _col_f3a(64), seed=ledger.get("w", "h3a_1024_64")),
    })
    h3b_raw = exp15.combine_iut({
        "vs_melted_055": exp15.exact_paired_wilcoxon(_col_f3b("auto_liquid_crystal"), _col_f3b("h055_melted"), seed=ledger.get("w", "h3b_melted")),
        "vs_frozen_098": exp15.exact_paired_wilcoxon(_col_f3b("auto_liquid_crystal"), _col_f3b("h098_frozen"), seed=ledger.get("w", "h3b_frozen")),
    })
    h3c_raw = exp15.combine_iut({
        "vs_flat": exp15.exact_paired_wilcoxon(_col_f3c("f3c_open", "spontaneous"), _col_f3c("f3c_open", "flat"), seed=ledger.get("w", "h3c_flat")),
        "vs_static_pca": exp15.exact_paired_wilcoxon(_col_f3c("f3c_open", "spontaneous"), _col_f3c("f3c_open", "static_pca"), seed=ledger.get("w", "h3c_pca")),
        "vs_naive_axis": exp15.exact_paired_wilcoxon(_col_f3c("f3c_open", "spontaneous"), _col_f3c("f3c_open", "naive_axis"), seed=ledger.get("w", "h3c_naive")),
    })
    fam3_hyp = _apply_family_holm_and_margins(
        {"H3a": h3a_raw, "H3b": h3b_raw, "H3c": h3c_raw},
        {
            "H3a": {"m1024_gt_m512": 0.05, "m512_gt_m256": 0.05, "m256_gt_m64": 0.05, "m1024_gt_m64": 0.50},
            "H3b": {"vs_melted_055": 0.40, "vs_frozen_098": 0.40},
            "H3c": {"vs_flat": 0.35, "vs_static_pca": 0.35, "vs_naive_axis": 0.35},
        },
    )

    # Verify 100% runtime seed ledger subset coverage
    enum_set = enumerate_mode_seeds(mode_tag, n_folds)
    used_set = set(ledger.used.keys())
    rogue_seeds = used_set - enum_set
    if rogue_seeds:
        raise RuntimeError(f"Found {len(rogue_seeds)} unenumerated runtime seeds!")

    # Aggregate 1-lit S4 body call audit with separated shocked Organ-A vs unshocked B+S breakdown
    s4_audit_breakdown = {
        "h1c_open_spontaneous_unshocked_bs": {
            "calls": sum(fr["f1"]["h1c_open_audit"]["spontaneous"]["calls_unshocked_bs"] for fr in ordered_folds),
            "n_1lit": sum(fr["f1"]["h1c_open_audit"]["spontaneous"]["n_1lit_unshocked_bs"] for fr in ordered_folds),
        },
        "h1c_gated_spontaneous_unshocked_bs": {
            "calls": sum(fr["f1"]["h1c_gated_audit"]["spontaneous"]["calls_unshocked_bs"] for fr in ordered_folds),
            "n_1lit": sum(fr["f1"]["h1c_gated_audit"]["spontaneous"]["n_1lit_unshocked_bs"] for fr in ordered_folds),
        },
        "h1c_gated_spontaneous_shocked_a": {
            "calls": sum(fr["f1"]["h1c_gated_audit"]["spontaneous"]["calls_shocked_a"] for fr in ordered_folds),
            "n_1lit": sum(fr["f1"]["h1c_gated_audit"]["spontaneous"]["n_1lit_shocked_a"] for fr in ordered_folds),
        },
        "h1c_gated_oracle_unshocked_bs": {
            "calls": sum(fr["f1"]["h1c_gated_audit"]["oracle"]["calls_unshocked_bs"] for fr in ordered_folds),
            "n_1lit": sum(fr["f1"]["h1c_gated_audit"]["oracle"]["n_1lit_unshocked_bs"] for fr in ordered_folds),
        },
        "h1c_gated_oracle_shocked_a": {
            "calls": sum(fr["f1"]["h1c_gated_audit"]["oracle"]["calls_shocked_a"] for fr in ordered_folds),
            "n_1lit": sum(fr["f1"]["h1c_gated_audit"]["oracle"]["n_1lit_shocked_a"] for fr in ordered_folds),
        },
        "h3a_m1024": {
            "calls": sum(fr["f3a"]["1024"]["n_calls"] for fr in ordered_folds),
            "n_1lit": sum(fr["f3a"]["1024"]["n_1lit"] for fr in ordered_folds),
        },
        "h3a_load75_m1024": {
            "calls": sum(fr["f3a_load75"]["1024"]["n_calls"] for fr in ordered_folds),
            "n_1lit": sum(fr["f3a_load75"]["1024"]["n_1lit"] for fr in ordered_folds),
        },
        "h3b_auto_liquid_crystal": {
            "calls": sum(fr["f3b"]["auto_liquid_crystal"]["n_calls"] for fr in ordered_folds),
            "n_1lit": sum(fr["f3b"]["auto_liquid_crystal"]["n_1lit"] for fr in ordered_folds),
        },
        "h3c_open_spontaneous": {
            "calls": sum(fr["f3c_open"]["spontaneous"]["n_calls"] for fr in ordered_folds),
            "n_1lit": sum(fr["f3c_open"]["spontaneous"]["n_1lit"] for fr in ordered_folds),
        },
        "h3c_gated_spontaneous": {
            "calls": sum(fr["f3c_gated"]["spontaneous"]["n_calls"] for fr in ordered_folds),
            "n_1lit": sum(fr["f3c_gated"]["spontaneous"]["n_1lit"] for fr in ordered_folds),
        },
    }
    total_s4_all_arms_calls = (
        sum(sum(fr["f1"]["h1c_open_audit"][a]["calls"] for a in H1C_ARMS) for fr in ordered_folds)
        + sum(sum(fr["f1"]["h1c_gated_audit"][a]["calls"] for a in H1C_ARMS) for fr in ordered_folds)
        + sum(sum(fr["f3a"][str(m)]["n_calls"] for m in SCALES_M) for fr in ordered_folds)
        + sum(sum(fr["f3a_load75"][str(m)]["n_calls"] for m in SCALES_M) for fr in ordered_folds)
        + sum(sum(fr["f3b"][lbl]["n_calls"] for lbl, _ in LC_POINTS) for fr in ordered_folds)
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
            "h1c_open_shock_unshocked_bs_cos": {arm: float(np.mean(_col_f1c("h1c_open_cos", arm))) for arm in H1C_ARMS},
            "h1c_open_oracle_parity_gap": float(
                np.mean(_col_f1c("h1c_open_cos", "oracle")) - np.mean(_col_f1c("h1c_open_cos", "spontaneous"))
            ),
            "h1c_gated_shock_unshocked_bs_cos": {arm: float(np.mean(_col_f1c("h1c_gated_cos", arm))) for arm in H1C_ARMS},
            "h1c_gated_oracle_parity_gap": float(
                np.mean(_col_f1c("h1c_gated_cos", "oracle")) - np.mean(_col_f1c("h1c_gated_cos", "spontaneous"))
            ),
        },
        "family2": {
            "mean_entropy_spec": {
                "birth": float(np.mean(_col_f2("spec_birth_ent"))),
                "post_plasticity": float(np.mean(_col_f2("spec_post_ent"))),
                "mixed_stream_null": float(np.mean(_col_f2("spec_mixed_ent"))),
            },
            "mean_purity": {
                "birth": float(np.mean(_col_f2("spec_birth_purity"))),
                "post_plasticity": float(np.mean(_col_f2("spec_post_purity"))),
                "mixed_stream_null": float(np.mean(_col_f2("spec_mixed_purity"))),
            },
            "mean_frac_above_85": float(np.mean(_col_f2("spec_frac_above_85"))),
            "mean_territory_counts": [
                float(np.mean([fr["f2"]["territory_counts"][c] for fr in ordered_folds]))
                for c in range(len(ORGAN_DIMS))
            ],
            "mean_specialized_territory_counts": [
                float(np.mean([fr["f2"]["specialized_territory_counts"][c] for fr in ordered_folds]))
                for c in range(len(ORGAN_DIMS))
            ],
            "kuramoto_r_meta": {
                "coupled": float(np.mean(_col_f2("r_meta_coupled"))),
                "permuted_j": float(np.mean(_col_f2("r_meta_perm"))),
                "uncoupled": float(np.mean(_col_f2("r_meta_uncoupled"))),
            },
            "sympathetic_reawakening_cos": {
                "coupled": float(np.mean(_col_f2("reawaken_coupled"))),
                "linear_hebbian": float(np.mean(_col_f2("reawaken_linear_hebbian"))),
                "uncoupled": float(np.mean(_col_f2("reawaken_uncoupled"))),
                "permuted_j": float(np.mean(_col_f2("reawaken_perm"))),
            },
        },
        "family3": {
            "scaling_by_M": {
                str(m_val): {
                    "mean_cos": float(np.mean(_col_f3a(m_val))),
                    "mean_in_use": float(np.mean([fr["f3a"][str(m_val)]["in_use"] for fr in ordered_folds])),
                    "one_lit_rate": float(
                        sum(fr["f3a"][str(m_val)]["n_1lit"] for fr in ordered_folds)
                        / max(sum(fr["f3a"][str(m_val)]["n_calls"] for fr in ordered_folds), 1)
                    ),
                    "mean_wall_s": float(np.mean([fr["f3a"][str(m_val)]["wall_s"] for fr in ordered_folds])),
                    "windows": {
                        wn: float(np.mean([fr["f3a"][str(m_val)]["windows"][wn] for fr in ordered_folds]))
                        for wn in SCALE_WINDOWS
                    },
                }
                for m_val in SCALES_M
            },
            "matched_load_75pct_by_M": {
                str(m_val): {
                    "n_stored": int(round(MATCHED_LOAD_FRAC * m_val)),
                    "mean_in_use": float(np.mean([fr["f3a_load75"][str(m_val)]["in_use"] for fr in ordered_folds])),
                    "mean_cos": float(np.mean([fr["f3a_load75"][str(m_val)]["mean_cos"] for fr in ordered_folds])),
                    "one_lit_rate": float(
                        sum(fr["f3a_load75"][str(m_val)]["n_1lit"] for fr in ordered_folds)
                        / max(sum(fr["f3a_load75"][str(m_val)]["n_calls"] for fr in ordered_folds), 1)
                    ),
                }
                for m_val in SCALES_M
            },
            "liquid_crystal_curve": {
                lbl: {
                    "h_bar_param": h_val,
                    "mean_cos": float(np.mean(_col_f3b(lbl))),
                    "mean_in_use": float(np.mean([fr["f3b"][lbl]["in_use"] for fr in ordered_folds])),
                    "one_lit_rate": float(
                        sum(fr["f3b"][lbl]["n_1lit"] for fr in ordered_folds)
                        / max(sum(fr["f3b"][lbl]["n_calls"] for fr in ordered_folds), 1)
                    ),
                }
                for lbl, h_val in LC_POINTS
            },
            "chimera_open_recall_cos": {arm: float(np.mean(_col_f3c("f3c_open", arm))) for arm in H3C_ARMS},
            "chimera_open_oracle_parity_gap": float(
                np.mean(_col_f3c("f3c_open", "oracle")) - np.mean(_col_f3c("f3c_open", "spontaneous"))
            ),
            "chimera_gated_recall_cos": {arm: float(np.mean(_col_f3c("f3c_gated", arm))) for arm in H3C_ARMS},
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
        "experiment": "EXP-NEXT-19",
        "conv_id": "CONV-025",
        "version": "1.1.0",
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

    # Dynamic PII / local-path scrub gate (zero literal PII tokens in tracked source!)
    raw_json = json.dumps(payload, indent=2)
    pii_hits = [tok for tok in _runtime_pii_needles() if tok in raw_json]
    if pii_hits:
        raise RuntimeError(f"PII/local-path token detected in output JSON (count={len(pii_hits)})")
    payload["audits"]["pii_scrub_pass"] = True

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    disp_out = out_path.relative_to(REPO_ROOT) if out_path.is_relative_to(REPO_ROOT) else out_path.name
    print(
        f"\n=== EXP-NEXT-19 v1.1.0 COMPLETE ({mode_tag}) in {payload['wall_s_total']:.1f}s ===\n"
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
    parser = argparse.ArgumentParser(description="EXP-NEXT-19 Spontaneous Organogenesis & Scaling Benchmark")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true", help="Run 2-fold dry run into receipts/")
    group.add_argument("--confirmatory", action="store_true", help="Run blind 20-fold confirmatory battery")
    parser.add_argument("--workers", type=int, default=1, help="Number of deterministic spawn worker processes")
    parser.add_argument("--out", type=str, default="", help="Optional override output JSON path")
    args = parser.parse_args()

    if args.dry_run:
        out_p = Path(args.out) if args.out else (RECEIPTS_DIR / "exp_next_19_v11_dry_run.json")
        run_battery(DRY_RUN_MODE_TAG, n_folds=2, n_workers=args.workers, out_path=out_p, require_clean_git=False)
    else:
        out_p = Path(args.out) if args.out else RESULTS_JSON
        run_battery(CONFIRMATORY_MODE_TAG, n_folds=20, n_workers=args.workers, out_path=out_p, require_clean_git=True)


if __name__ == "__main__":
    main()
