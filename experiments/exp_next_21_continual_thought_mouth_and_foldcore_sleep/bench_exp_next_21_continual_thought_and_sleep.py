#!/usr/bin/env python3
"""
EXP-NEXT-21 (CONV-027, v1.0.1):
Continual Free-Running Inner Monologue, Zero-`argmax` Physical Voluntary Mouth
Gate, and Direct `FoldCoreArchive` (Protocol 5 / Organ 12) Sleep Consolidation
with Pure-NumPy Sparse Tier-2 NPD Zero-Oracle Cross-Day Reawakening.

Core runtime (`zero_nn/continual_thought_and_sleep.py`, `d437_body.py`,
`foldcore_vault.py`, `portable_o_d_codec.py`) is 100% pure Python stdlib + NumPy
ONLY (ZERO neural networks, ZERO PyTorch/MLX/sklearn/transformers/jax, ZERO
`scipy` inside core modules, ZERO writes to `../foundation/` or
`../coherence-compression/`, ZERO `argmax`/`argmin`/`argsort`/`argpartition`/
`partition`/`sorted`/`.sort`/`max/min(key=)` across all 5,009 upstream lines,
`PureNumPyCSC`, and all 12 physical functions in
`PHYSICAL_THOUGHT_SLEEP_ZERO_ARGMAX_FUNCTIONS`).

Usage:
  PYTHONPATH=. .venv/bin/python experiments/exp_next_21_continual_thought_mouth_and_foldcore_sleep/bench_exp_next_21_continual_thought_and_sleep.py --dry-run --workers 2
  PYTHONPATH=. .venv/bin/python experiments/exp_next_21_continual_thought_mouth_and_foldcore_sleep/bench_exp_next_21_continual_thought_and_sleep.py --confirmatory --workers 6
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

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zero_nn import (
    PHYSICAL_THOUGHT_SLEEP_ZERO_ARGMAX_FUNCTIONS,
    PureNumPyCSC,
    __version__ as ZERO_NN_VERSION,
    c0_lit_only_pure_np,
    compute_physical_speech_certainty_drive,
    evolve_pure_np_tier1_bank,
    exact_binary_auroc,
    fit_analytical_organ4_mouth,
    holm_adjust,
    kuramoto_meta_sync_pure_np,
    pure_np_sparse_memory_stats,
    recruit_pure_np_csc_tier2_bridges,
    run_continual_inner_monologue,
    run_sleep_consolidation_cycle,
    sleep_npd_cross_day_reawakening,
    sleep_replay_bind_tier2_j22,
    sleep_tier2_noncircular_meta_weights,
    speak_organ4_50k_mouth,
    step_free_running_inner_monologue,
    voluntary_mouth_gate_ode,
)
import zero_nn.continual_thought_and_sleep as cts_mod

EXP15_DIR = REPO_ROOT / "experiments" / "exp_next_15_multimodel_harvesting"
EXP17_DIR = REPO_ROOT / "experiments" / "exp_next_17_stage_s3_living_mind_mouth_and_goc"
EXP18_DIR = REPO_ROOT / "experiments" / "exp_next_18_reflexive_c5_and_multitoken_mouth"
EXP19_DIR = REPO_ROOT / "experiments" / "exp_next_19_spontaneous_organogenesis_and_scaling"
EXP20_DIR = REPO_ROOT / "experiments" / "exp_next_20_10k_oscillators_and_sparse_npd"

FOUNDATION_ROOT = REPO_ROOT.parent / "foundation"
CC_ROOT = REPO_ROOT.parent / "coherence-compression"
D437_DIR = (
    FOUNDATION_ROOT
    / "experiments"
    / "lm_core"
    / "organism"
    / "studies"
    / "d437_stage_s6_wave20_true_online_living_mind"
)
FOLDCORE_DIR = CC_ROOT / "clr_runtime" / "foldcore_archive"
ATLAS_PATH = EXP15_DIR / "cache" / "cc_dirjw_p05_80st_s911.npz"

PREREG_PATH = SCRIPT_DIR / "PREREGISTRATION_EXP_NEXT_21_EXEC.md"
RECEIPTS_DIR = SCRIPT_DIR / "receipts"
RESULTS_JSON = REPO_ROOT / "results" / "exp_next_21_continual_thought_and_sleep_results.json"

DRY_RUN_MODE_TAG = "dry_run_v21"
CONFIRMATORY_MODE_TAG = "confirmatory_20fold_v21"

# Pinned 16-hex SHA-256 prefixes for immutable upstream read-only files
PINNED_SHA256_PREFIXES = {
    "d437_body_py": "785498adcdfb66cd",
    "foldcore_vault_py": "3831009c7b402a38",
    "portable_o_d_codec_py": "8025bfbf46f9cc54",
    "cc_atlas_npz": "6af4d4fe8284c5ab",
}

# Pre-registered fixed hyperparameters (matching PREREGISTRATION_EXP_NEXT_21_EXEC.md v1.0.1)
DIM = 64
M_FAST = 192
M_OUTER = 32
N_OUTER_PRECOMMIT = 4
MOUTH_RIDGE_LAMBDA = 1e-3
MOUTH_BETA = 18.0

# Family 1: Continual Free-Running Inner Monologue & 50,257-Word Readout
N_CHAINS_F1 = 6
CHAIN_LEN_F1 = 16  # 15 free transitions/chain = 90 transitions/fold
F1_TOPIC_CORR = 0.35
F1_SEED_NOISE_DEG = 14.0
F1_INTERNAL_JITTER_DEG = 8.0
F1_RW_STEP_DEG = 35.0
F1_SELF_DIM = 12
F1_N_OOD = 24
F1_OOD_STEPS = 3

# Family 2: Zero-Argmax Physical Voluntary Mouth Gate
N_MEM_F2 = 64
F2_CONE_CORR = 0.45
F2_N_GROUNDED = 30
F2_N_CONFLICT = 25
F2_N_OOD = 25
F2_N_TICKS = F2_N_GROUNDED + F2_N_CONFLICT + F2_N_OOD  # 80
F2_GROUNDED_NOISE_DEG = 14.0
F2_CONFLICT_NOISE_STD = 0.35
F2_FATIGUE_DECAY = 0.85
F2_FATIGUE_INC = 0.20
F2_FATIGUE_WEIGHT = 0.05
F2_N_RAND_DRAWS = 100
F2_N_SHUF_AUROC = 50

# Family 3: 4-Day / 3-Night FoldCoreArchive v0.2.2 Sleep + Pure-NumPy Sparse Tier-2 NPD
F3_N_DAYS = 4
F3_N_PER_DAY = 96  # 4 x 96 = 384 = 2.0x M_FAST
F3_CONE_CORR = 0.45
F3_PAGING_SLOTS = 64
F3_PAGE_SIZE = 16
F3_TOP_K_PAGES = 4
F3_QUERY_STRIDE = 6  # 16 paired queries per day = 64/fold
F3_QUERY_NOISE_DEG = 14.0
F3_N_THEMES = 32
F3_M1_SLEEP = 2048
F3_K2_SLEEP = 128
F3_N_DEV_SLEEP = 1600
F3_N_LOCAL_SLEEP = 640
F3_DEV_NOISE_STD = 0.025
F3_BIND_REPEATS = 6
F3_BIND_NOISE_STD = 0.02
F3_REAWAKEN_NOISE_DEG = 10.0
F3_VAULT_N_ANCHORS = 96
F3_VAULT_N_PROBES = 16

WILCOXON_KEYS: Tuple[str, ...] = (
    # F1
    "h1a_lin", "h1a_hold", "h1a_rw",
    "h1b_lin", "h1b_hold", "h1b_rw",
    "h1c_open", "h1c_lin",
    # F2
    "h2a_lin", "h2a_shuf",
    "h2b_prec_always", "h2b_prec_rand", "h2b_prec_lin_on_s6", "h2b_prec_lin",
    "h2b_util_always", "h2b_util_rand", "h2b_util_lin_on_s6", "h2b_util_lin", "h2b_util_never",
    "h2c_silent", "h2c_always", "h2c_rand", "h2c_lin_on_s6", "h2c_lin",
    # F3
    "h3a_nosleep", "h3a_wipe", "h3a_corrupt",
    "h3b_rmeta_perm", "h3b_rmeta_unc",
    "h3b_cue_lin_raw", "h3b_cue_lin_orth", "h3b_cue_perm", "h3b_cue_dir",
    "h3c_val_lin_orth", "h3c_val_lin_raw", "h3c_val_perm", "h3c_val_dir",
)

# Load read-only upstream substrates (ZERO writes to ../foundation or ../coherence-compression)
for _p in (str(D437_DIR), str(CC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from d437_body import LivingMindS6Body, S6BodyConfig  # type: ignore  # noqa: E402
from clr_runtime.foldcore_archive import (  # type: ignore  # noqa: E402
    FoldCoreArchive,
    FoldCoreArchiveConfig,
    LivingMindArchiveAdapter,
)

# Load exp15 exact Wilcoxon helper strictly read-only
_spec15 = importlib.util.spec_from_file_location(
    "exp15_mod", EXP15_DIR / "bench_exp_next_15_multimodel_harvesting.py"
)
if _spec15 is None or _spec15.loader is None:
    raise RuntimeError(f"Could not load exp15 helper from {EXP15_DIR}")
exp15 = importlib.util.module_from_spec(_spec15)
_spec15.loader.exec_module(exp15)

# Per-process lazy atlas cache (avoids pickling 100 MB atlas across spawn workers)
_ATLAS_CACHE: np.ndarray | None = None


def _get_z_cc() -> np.ndarray:
    global _ATLAS_CACHE
    if _ATLAS_CACHE is None:
        with np.load(ATLAS_PATH) as zf:
            z_raw = np.asarray(zf["Z_concat"], dtype=np.float64)
        z_cc = z_raw - np.mean(z_raw, axis=0, keepdims=True)
        z_cc /= np.maximum(np.linalg.norm(z_cc, axis=1, keepdims=True), 1e-12)
        _ATLAS_CACHE = np.ascontiguousarray(z_cc, dtype=np.float64)
    return _ATLAS_CACHE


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
        for k in (
            "f1_data",
            "f1_outer_init",
            "f1_body",
            "f1_learn_rng",
            "f1_seed_noise",
            "f1_rw_noise",
            "f1_ood_cues",
        ):
            _add("fold", fid, k)
        for c in range(N_CHAINS_F1):
            _add("f1_chain_jitter", fid, c)

        # Family 2
        for k in (
            "f2_data",
            "f2_body",
            "f2_learn_rng",
            "f2_stream",
            "f2_gate_ode",
            "f2_rand_matched",
            "f2_shuf_auroc",
        ):
            _add("fold", fid, k)

        # Family 3
        for k in (
            "f3_data",
            "f3_outer_init",
            "f3_body_sleep",
            "f3_arch_sleep",
            "f3_sleep_rng",
            "f3_body_nosleep",
            "f3_nosleep_rng",
            "f3_body_wipe",
            "f3_wipe_rng",
            "f3_body_corrupt",
            "f3_arch_corrupt",
            "f3_corrupt_perm",
            "f3_corrupt_rng",
            "f3_queries",
            "f3_eval_sleep_rng",
            "f3_eval_corrupt_rng",
            "f3_npd_k_init",
            "f3_npd_dev_stream",
            "f3_npd_evolve",
            "f3_npd_local_stream",
            "f3_npd_recruit",
            "f3_npd_bind",
            "f3_npd_perm",
            "f3_npd_eval_cues",
            "f3_npd_eval_coupled",
            "f3_npd_eval_perm",
            "f3_npd_cold_rng",
            "f3_npd_w_meta",
            "f3_npd_kura_coupled",
            "f3_npd_kura_perm",
            "f3_npd_kura_unc",
            "f3_vault_frame",
            "f3_vault_body_b",
            "f3_vault_arch_b",
            "f3_vault_eval_rng",
        ):
            _add("fold", fid, k)
        for night in range(F3_N_DAYS - 1):
            _add("f3_sleep_reset", fid, night)
            _add("f3_wipe_reset", fid, night)
            _add("f3_corrupt_reset", fid, night)

    for wk in WILCOXON_KEYS:
        _add("w", wk)

    return out


def verify_seed_disjointness() -> Dict[str, Any]:
    """Verify 0 overlap across EXP-NEXT-21 dry/conf AND actual EXP-NEXT-17, 18, 19, 20 seed sets."""
    s_conf = enumerate_mode_seeds(CONFIRMATORY_MODE_TAG, 20)
    s_dry = enumerate_mode_seeds(DRY_RUN_MODE_TAG, 2)

    spec17 = importlib.util.spec_from_file_location("exp17_sm", EXP17_DIR / "bench_exp_next_17_mouth_and_goc.py")
    if spec17 is None or spec17.loader is None:
        raise RuntimeError("Missing EXP-NEXT-17 script")
    m17 = importlib.util.module_from_spec(spec17)
    spec17.loader.exec_module(m17)
    s_e17 = (
        {sd for _, sd in m17.enumerate_all_mode_seeds(m17.MODE_TAG_CONFIRMATORY, 20)}
        | {sd for _, sd in m17.enumerate_all_mode_seeds(m17.MODE_TAG_DRY_RUN, 4)}
    )

    spec18 = importlib.util.spec_from_file_location("exp18_sm", EXP18_DIR / "bench_exp_next_18_reflexive_c5_and_mouth.py")
    if spec18 is None or spec18.loader is None:
        raise RuntimeError("Missing EXP-NEXT-18 script")
    m18 = importlib.util.module_from_spec(spec18)
    spec18.loader.exec_module(m18)
    s_e18 = (
        m18.enumerate_mode_seeds(m18.CONFIRMATORY_MODE_TAG, 20)
        | m18.enumerate_mode_seeds(m18.DRY_RUN_MODE_TAG, 2)
    )

    spec19 = importlib.util.spec_from_file_location("exp19_sm", EXP19_DIR / "bench_exp_next_19_spontaneous_organogenesis.py")
    if spec19 is None or spec19.loader is None:
        raise RuntimeError("Missing EXP-NEXT-19 script")
    m19 = importlib.util.module_from_spec(spec19)
    spec19.loader.exec_module(m19)
    s_e19 = (
        m19.enumerate_mode_seeds(m19.CONFIRMATORY_MODE_TAG, 20)
        | m19.enumerate_mode_seeds(m19.DRY_RUN_MODE_TAG, 2)
    )

    spec20 = importlib.util.spec_from_file_location("exp20_sm", EXP20_DIR / "bench_exp_next_20_10k_oscillators.py")
    if spec20 is None or spec20.loader is None:
        raise RuntimeError("Missing EXP-NEXT-20 script")
    m20 = importlib.util.module_from_spec(spec20)
    spec20.loader.exec_module(m20)
    s_e20 = (
        m20.enumerate_mode_seeds(m20.CONFIRMATORY_MODE_TAG, 20)
        | m20.enumerate_mode_seeds(m20.DRY_RUN_MODE_TAG, 2)
    )

    ov_dry = len(s_conf & s_dry)
    ov_e17 = len(s_conf & s_e17) + len(s_dry & s_e17)
    ov_e18 = len(s_conf & s_e18) + len(s_dry & s_e18)
    ov_e19 = len(s_conf & s_e19) + len(s_dry & s_e19)
    ov_e20 = len(s_conf & s_e20) + len(s_dry & s_e20)
    ok = (ov_dry == 0) and (ov_e17 == 0) and (ov_e18 == 0) and (ov_e19 == 0) and (ov_e20 == 0)
    if not ok:
        raise RuntimeError(
            f"Seed overlap detected: dry={ov_dry}, e17={ov_e17}, e18={ov_e18}, e19={ov_e19}, e20={ov_e20}"
        )
    return {
        "n_conf_enumerated": len(s_conf),
        "n_dry_enumerated": len(s_dry),
        "n_exp17_checked": len(s_e17),
        "n_exp18_checked": len(s_e18),
        "n_exp19_checked": len(s_e19),
        "n_exp20_checked": len(s_e20),
        "overlap_dry_vs_conf": ov_dry,
        "overlap_vs_exp17": ov_e17,
        "overlap_vs_exp18": ov_e18,
        "overlap_vs_exp19": ov_e19,
        "overlap_vs_exp20": ov_e20,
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


def audit_zero_argmax_and_purity_ast() -> Dict[str, Any]:
    """Full-file AST zero-argmax/sort audit on 5,009 upstream lines + PureNumPyCSC + 12 physical fns."""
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

    d437_src = (D437_DIR / "d437_body.py").read_text(encoding="utf-8")
    fc_src = (FOLDCORE_DIR / "foldcore_vault.py").read_text(encoding="utf-8")
    codec_src = (FOLDCORE_DIR / "portable_o_d_codec.py").read_text(encoding="utf-8")
    _scan_source(d437_src, "d437_body.py")
    _scan_source(fc_src, "foldcore_vault.py")
    _scan_source(codec_src, "portable_o_d_codec.py")
    _scan_source(inspect.getsource(PureNumPyCSC), "PureNumPyCSC")

    audited_v16 = (
        c0_lit_only_pure_np,
        step_free_running_inner_monologue,
        run_continual_inner_monologue,
        compute_physical_speech_certainty_drive,
        voluntary_mouth_gate_ode,
        evolve_pure_np_tier1_bank,
        recruit_pure_np_csc_tier2_bridges,
        sleep_replay_bind_tier2_j22,
        sleep_tier2_noncircular_meta_weights,
        sleep_npd_cross_day_reawakening,
        kuramoto_meta_sync_pure_np,
        run_sleep_consolidation_cycle,
    )
    if tuple(fn.__name__ for fn in audited_v16) != PHYSICAL_THOUGHT_SLEEP_ZERO_ARGMAX_FUNCTIONS:
        raise RuntimeError("PHYSICAL_THOUGHT_SLEEP_ZERO_ARGMAX_FUNCTIONS mismatch")
    for fn in audited_v16:
        _scan_source(inspect.getsource(fn), fn.__name__)

    # Strict pure-NumPy check (0 scipy, 0 ML, 0 pickle, 0 bare assert) on continual_thought_and_sleep.py
    cts_path = Path(inspect.getsourcefile(cts_mod))  # type: ignore[arg-type]
    cts_tree = ast.parse(cts_path.read_text(encoding="utf-8"))
    banned_core_imports = {
        "scipy", "torch", "mlx", "transformers", "sklearn", "tensorflow", "jax", "keras",
        "pickle", "dill", "shelve", "marshal",
    }
    core_purity_violations: List[str] = []
    for node in ast.walk(cts_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in banned_core_imports:
                    core_purity_violations.append(f"{cts_path.name}:import:{root}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in banned_core_imports:
                core_purity_violations.append(f"{cts_path.name}:from:{root}")
        elif isinstance(node, ast.Assert):
            core_purity_violations.append(f"{cts_path.name}:assert:L{node.lineno}")

    return {
        "d437_lines_audited": len(d437_src.splitlines()),
        "foldcore_vault_lines_audited": len(fc_src.splitlines()),
        "portable_o_d_codec_lines_audited": len(codec_src.splitlines()),
        "total_upstream_lines_audited": (
            len(d437_src.splitlines()) + len(fc_src.splitlines()) + len(codec_src.splitlines())
        ),
        "classes_audited": ["PureNumPyCSC"],
        "functions_audited": [fn.__name__ for fn in audited_v16],
        "violations": violations,
        "core_purity_violations": core_purity_violations,
        "pass": (len(violations) == 0) and (len(core_purity_violations) == 0),
    }


def audit_zero_ml_imports() -> Dict[str, Any]:
    """Verify ZERO ML frameworks imported in runtime sys.modules or AST of v0.16 module/benchmark."""
    banned = {"torch", "mlx", "transformers", "sklearn", "tensorflow", "jax", "keras"}
    loaded_banned = sorted(m for m in banned if m in sys.modules)
    ast_banned: List[str] = []
    for path in (
        Path(inspect.getsourcefile(cts_mod)),  # type: ignore[arg-type]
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
    arr = np.asarray(v, dtype=np.float64).ravel()
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-12 else np.zeros_like(arr)


def _perturb_angle(v: np.ndarray, angle_deg: float, rng: np.random.Generator) -> np.ndarray:
    u = _unit_vec(v)
    if float(angle_deg) <= 0.0 or float(np.linalg.norm(u)) < 1e-12:
        return u
    z = rng.standard_normal(u.shape[0])
    z = z - float(np.dot(z, u)) * u
    zn = float(np.linalg.norm(z))
    if zn < 1e-12:
        return u
    z /= zn
    rad = np.deg2rad(float(angle_deg))
    return np.cos(rad) * u + np.sin(rad) * z


def _cosine_safe(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _mouth_50k_surprisal(
    vec: np.ndarray,
    p_mouth: np.ndarray,
    z_cc: np.ndarray,
    gt_word_id: int,
    beta: float = MOUTH_BETA,
) -> float:
    """Exact full-50,257-word Gibbs surprisal (-log p(gt)) or uniform entropy log(V) for OOD / zero vec."""
    log_v = float(np.log(z_cc.shape[0]))
    if int(gt_word_id) < 0 or float(np.linalg.norm(vec)) < 1e-12:
        return log_v
    u = _unit_vec(vec)
    logits = float(beta) * (z_cc @ (u @ p_mouth))
    mx = float(np.max(logits))
    lse = float(mx + np.log(np.sum(np.exp(logits - mx))))
    return float(lse - logits[int(gt_word_id)])


def _reset_fast_slice_only(body: Any, reset_seed: int) -> None:
    """Reset strictly `[0:M_fast]` fast working registers (0.0 `I_outer` mutation)."""
    m_fast = int(body.M_fast)
    sl_fast = slice(0, m_fast)
    sleep_rng = np.random.default_rng(int(reset_seed))
    birth_dirs = sleep_rng.standard_normal((m_fast, int(body.dim)))
    birth_dirs /= np.maximum(np.linalg.norm(birth_dirs, axis=1, keepdims=True), 1e-12)
    b_norm = float(body.cfg.birth_trace_norm)
    body.T_key[sl_fast] = birth_dirs * b_norm
    body.K[sl_fast] = birth_dirs
    body.T_val[sl_fast] = 0.0
    body.V[sl_fast] = 0.0
    s0 = float(body.cfg.init_amp) / np.sqrt(2.0)
    body.w[sl_fast] = s0 * (sleep_rng.standard_normal(m_fast) + 1j * sleep_rng.standard_normal(m_fast))
    body.h_bar_state = float(body.cfg.h_bar_init)
    body.h_match_ema = float(body.cfg.h_bar_max) + float(body.cfg.h_match_delta_safe)


# ---------------------------------------------------------------------------
# Per-Fold Evaluators (Families 1, 2, 3)
# ---------------------------------------------------------------------------


def _run_family1_fold(fid: int, ledger: SeedLedger, z_cc: np.ndarray) -> Dict[str, Any]:
    rng_data = np.random.default_rng(ledger.get("fold", fid, "f1_data"))
    rng_outer = np.random.default_rng(ledger.get("fold", fid, "f1_outer_init"))
    rng_learn = np.random.default_rng(ledger.get("fold", fid, "f1_learn_rng"))
    rng_seed_n = np.random.default_rng(ledger.get("fold", fid, "f1_seed_noise"))
    rng_rw = np.random.default_rng(ledger.get("fold", fid, "f1_rw_noise"))
    rng_ood = np.random.default_rng(ledger.get("fold", fid, "f1_ood_cues"))

    n_states = N_CHAINS_F1 * CHAIN_LEN_F1
    word_ids = rng_data.choice(z_cc.shape[0], size=n_states, replace=False)

    chain_vecs: List[np.ndarray] = []
    chain_wids: List[np.ndarray] = []
    for c in range(N_CHAINS_F1):
        topic = _unit_vec(rng_data.standard_normal(DIM))
        vs_c = []
        wids_c = word_ids[c * CHAIN_LEN_F1 : (c + 1) * CHAIN_LEN_F1]
        for _ in range(CHAIN_LEN_F1):
            v = F1_TOPIC_CORR * topic + np.sqrt(1.0 - F1_TOPIC_CORR**2) * _unit_vec(rng_data.standard_normal(DIM))
            vs_c.append(_unit_vec(v))
        chain_vecs.append(np.stack(vs_c, axis=0))
        chain_wids.append(wids_c)

    x_concepts = np.concatenate(chain_vecs, axis=0)
    y_50k = z_cc[np.concatenate(chain_wids, axis=0)]
    p_mouth = fit_analytical_organ4_mouth(x_concepts, [y_50k], ridge_lambda=MOUTH_RIDGE_LAMBDA)[0]

    body = LivingMindS6Body(
        S6BodyConfig(dim=DIM, n_fast_registers=M_FAST, n_outer_registers=M_OUTER),
        seed_tag=ledger.get("fold", fid, "f1_body"),
    )
    # Pre-commit real populated I_outer slow traces so 0.0 I_outer drift is non-trivially verified!
    for _ in range(N_OUTER_PRECOMMIT):
        ok = _unit_vec(rng_outer.standard_normal(DIM))
        ov = _unit_vec(rng_outer.standard_normal(DIM))
        body.present_and_learn(ok, ov, commit_broadcast=1.0, rng_use=rng_outer)
    n_outer_in_use = int(body.n_in_use_outer())

    k_tr, v_tr = [], []
    for c in range(N_CHAINS_F1):
        for s in range(CHAIN_LEN_F1 - 1):
            body.present_and_learn(chain_vecs[c][s], chain_vecs[c][s + 1], commit_broadcast=0.0, rng_use=rng_learn)
            k_tr.append(chain_vecs[c][s])
            v_tr.append(chain_vecs[c][s + 1])
    k_tr_arr = np.stack(k_tr, axis=0)
    v_tr_arr = np.stack(v_tr, axis=0)
    w_lin = v_tr_arr.T @ k_tr_arr

    n_free = CHAIN_LEN_F1 - 1
    cos_s6, cos_lin, cos_hold, cos_rw = [], [], [], []
    acc_s6, acc_lin, acc_hold, acc_rw = [], [], [], []
    n_1lit_total = 0
    max_outer_drift = 0.0
    max_self_norm_err = 0.0

    for c in range(N_CHAINS_F1):
        seed_cue = _perturb_angle(chain_vecs[c][0], F1_SEED_NOISE_DEG, rng_seed_n)
        # Paired keyed SeedLedger jitter seed so S6 and linear_hebbian_chain share identical jitter streams!
        j_seed = ledger.get("f1_chain_jitter", fid, c)
        mono = run_continual_inner_monologue(
            body,
            seed_cue,
            n_free_steps=n_free,
            internal_jitter_deg=F1_INTERNAL_JITTER_DEG,
            self_dim=F1_SELF_DIM,
            familiarity_gate=True,
            adaptive_settle=False,
            rng=np.random.default_rng(j_seed),
        )
        max_outer_drift = max(max_outer_drift, float(mono["max_outer_drift"]))
        max_self_norm_err = max(max_self_norm_err, float(mono["max_self_norm_err"]))
        n_1lit_total += int(mono["n_1lit_steps"])

        rng_lin_j = np.random.default_rng(j_seed)
        z_lin = seed_cue.copy()
        z_hold = seed_cue.copy()
        z_rw = seed_cue.copy()
        for step in range(n_free):
            z_s6 = mono["trajectory"][step]
            z_lin_in = _perturb_angle(z_lin, F1_INTERNAL_JITTER_DEG, rng_lin_j) if step > 0 else z_lin
            z_lin = _unit_vec(w_lin @ z_lin_in)
            z_rw = _perturb_angle(z_rw, F1_RW_STEP_DEG, rng_rw)

            gt = chain_vecs[c][step + 1]
            gt_w = int(chain_wids[c][step + 1])

            cos_s6.append(_cosine_safe(z_s6, gt))
            cos_lin.append(_cosine_safe(z_lin, gt))
            cos_hold.append(_cosine_safe(z_hold, gt))
            cos_rw.append(_cosine_safe(z_rw, gt))

            acc_s6.append(
                1.0
                if (
                    float(np.linalg.norm(z_s6)) > 1e-12
                    and int(speak_organ4_50k_mouth(z_s6, [p_mouth], z_cc, beta=MOUTH_BETA)["spoken_token_ids"][0]) == gt_w
                )
                else 0.0
            )
            acc_lin.append(
                1.0
                if (
                    float(np.linalg.norm(z_lin)) > 1e-12
                    and int(speak_organ4_50k_mouth(z_lin, [p_mouth], z_cc, beta=MOUTH_BETA)["spoken_token_ids"][0]) == gt_w
                )
                else 0.0
            )
            acc_hold.append(
                1.0
                if int(speak_organ4_50k_mouth(z_hold, [p_mouth], z_cc, beta=MOUTH_BETA)["spoken_token_ids"][0]) == gt_w
                else 0.0
            )
            acc_rw.append(
                1.0
                if int(speak_organ4_50k_mouth(z_rw, [p_mouth], z_cc, beta=MOUTH_BETA)["spoken_token_ids"][0]) == gt_w
                else 0.0
            )

    # H1c: OOD 0-lit silence abstention across all 3 steps vs open_ungated vs linear_hebbian_chain
    ood_silent_s6 = 0
    ood_silent_open = 0
    ood_silent_lin = 0
    for _ in range(F1_N_OOD):
        q_ood = _unit_vec(rng_ood.standard_normal(DIM))
        m_g = run_continual_inner_monologue(
            body,
            q_ood,
            n_free_steps=F1_OOD_STEPS,
            internal_jitter_deg=0.0,
            self_dim=F1_SELF_DIM,
            familiarity_gate=True,
            rng=None,
        )
        m_o = run_continual_inner_monologue(
            body,
            q_ood,
            n_free_steps=F1_OOD_STEPS,
            internal_jitter_deg=0.0,
            self_dim=F1_SELF_DIM,
            familiarity_gate=False,
            rng=None,
        )
        max_outer_drift = max(max_outer_drift, float(m_g["max_outer_drift"]), float(m_o["max_outer_drift"]))
        if all(int(sm["n_lit"]) == 0 for sm in m_g["step_metrics"]):
            ood_silent_s6 += 1
        if all(int(sm["n_lit"]) == 0 for sm in m_o["step_metrics"]):
            ood_silent_open += 1
        if float(np.linalg.norm(w_lin @ q_ood)) < 1e-12:
            ood_silent_lin += 1

    return {
        "n_outer_in_use": n_outer_in_use,
        "max_outer_drift": float(max_outer_drift),
        "max_self_norm_err": float(max_self_norm_err),
        "traj_cos_s6": float(np.mean(cos_s6)),
        "traj_cos_lin": float(np.mean(cos_lin)),
        "traj_cos_hold": float(np.mean(cos_hold)),
        "traj_cos_rw": float(np.mean(cos_rw)),
        "acc50k_s6": float(np.mean(acc_s6)),
        "acc50k_lin": float(np.mean(acc_lin)),
        "acc50k_hold": float(np.mean(acc_hold)),
        "acc50k_rw": float(np.mean(acc_rw)),
        "fam_1lit_frac": float(n_1lit_total / (N_CHAINS_F1 * n_free)),
        "ood_0lit_s6": float(ood_silent_s6 / F1_N_OOD),
        "ood_0lit_open": float(ood_silent_open / F1_N_OOD),
        "ood_0lit_lin": float(ood_silent_lin / F1_N_OOD),
    }


def _run_family2_fold(fid: int, ledger: SeedLedger, z_cc: np.ndarray) -> Dict[str, Any]:
    rng_data = np.random.default_rng(ledger.get("fold", fid, "f2_data"))
    rng_learn = np.random.default_rng(ledger.get("fold", fid, "f2_learn_rng"))
    rng_stream = np.random.default_rng(ledger.get("fold", fid, "f2_stream"))
    rng_gate = np.random.default_rng(ledger.get("fold", fid, "f2_gate_ode"))
    rng_rand = np.random.default_rng(ledger.get("fold", fid, "f2_rand_matched"))
    rng_shuf = np.random.default_rng(ledger.get("fold", fid, "f2_shuf_auroc"))

    word_ids = rng_data.choice(z_cc.shape[0], size=N_MEM_F2, replace=False)
    anc = _unit_vec(rng_data.standard_normal(DIM))
    k_m = rng_data.standard_normal((N_MEM_F2, DIM))
    k_m /= np.linalg.norm(k_m, axis=1, keepdims=True)
    k_m = F2_CONE_CORR * anc[None, :] + np.sqrt(1.0 - F2_CONE_CORR**2) * k_m
    k_m /= np.linalg.norm(k_m, axis=1, keepdims=True)
    v_m = rng_data.standard_normal((N_MEM_F2, DIM))
    v_m /= np.linalg.norm(v_m, axis=1, keepdims=True)

    p_mouth = fit_analytical_organ4_mouth(v_m, [z_cc[word_ids]], ridge_lambda=MOUTH_RIDGE_LAMBDA)[0]
    body = LivingMindS6Body(
        S6BodyConfig(dim=DIM, n_fast_registers=M_FAST, n_outer_registers=M_OUTER),
        seed_tag=ledger.get("fold", fid, "f2_body"),
    )
    for i in range(N_MEM_F2):
        body.present_and_learn(k_m[i], v_m[i], commit_broadcast=0.0, rng_use=rng_learn)
    w_lin = v_m.T @ k_m

    # Build interleaved 80-tick stream (30 grounded, 25 3-way conflicts, 25 OOD) shuffled per fold
    tick_specs: List[Tuple[str, np.ndarray, int, int]] = []
    for t in range(F2_N_GROUNDED):
        idx = t % N_MEM_F2
        q = _perturb_angle(k_m[idx], F2_GROUNDED_NOISE_DEG, rng_stream)
        tick_specs.append(("grounded", q, int(word_ids[idx]), 1))
    for t in range(F2_N_CONFLICT):
        i1 = (t + 7) % N_MEM_F2
        i2 = (i1 + 19) % N_MEM_F2
        i3 = (i1 + 37) % N_MEM_F2
        q = _unit_vec(k_m[i1] + k_m[i2] + k_m[i3] + F2_CONFLICT_NOISE_STD * rng_stream.standard_normal(DIM))
        tick_specs.append(("conflict", q, int(word_ids[i1]), 0))
    for _ in range(F2_N_OOD):
        q = _unit_vec(rng_stream.standard_normal(DIM))
        tick_specs.append(("ood", q, -1, 0))

    order = rng_stream.permutation(F2_N_TICKS)
    tick_specs = [tick_specs[int(i)] for i in order]

    dr_s6, sp_s6, corr_s6, surp_s6 = [], [], [], []
    corr_ao, surp_ao = [], []
    dr_lin, corr_lin, surp_lin = [], [], []
    is_grounded_arr, gt_known_arr = [], []
    fat_m = 0.0

    for _, q, gt_w, is_gnd in tick_specs:
        is_grounded_arr.append(is_gnd)
        gt_known_arr.append(1 if gt_w >= 0 else 0)

        out_g = body.query_recall(q, familiarity_gate=True, adaptive_settle=True)
        drive = compute_physical_speech_certainty_drive(
            int(out_g["n_lit"]),
            float(out_g["lit_power_sum"]),
            int(out_g["t_stop"]),
        )
        will_speak, _ = voluntary_mouth_gate_ode(
            drive,
            fatigue=fat_m,
            fatigue_weight=F2_FATIGUE_WEIGHT,
            rng=rng_gate,
        )
        fat_m = F2_FATIGUE_DECAY * fat_m + (F2_FATIGUE_INC if will_speak else 0.0)

        # Open-recall non-invasive internal thought tap (always active!)
        out_o = body.query_recall(q, familiarity_gate=False)
        y_o = _unit_vec(out_o["y_out"])
        sp_o = speak_organ4_50k_mouth(y_o, [p_mouth], z_cc, beta=MOUTH_BETA)
        c_ao = int(gt_w >= 0 and int(sp_o["spoken_token_ids"][0]) == gt_w)
        s_ao = _mouth_50k_surprisal(y_o, p_mouth, z_cc, gt_w)
        corr_ao.append(c_ao)
        surp_ao.append(s_ao)

        # Gated physical thought state
        y_g = np.asarray(out_g["y_out"], dtype=np.float64).ravel()
        if float(np.linalg.norm(y_g)) > 1e-12:
            y_gu = _unit_vec(y_g)
            sp_g = speak_organ4_50k_mouth(y_gu, [p_mouth], z_cc, beta=MOUTH_BETA)
            c_g = int(gt_w >= 0 and int(sp_g["spoken_token_ids"][0]) == gt_w)
            s_g = _mouth_50k_surprisal(y_gu, p_mouth, z_cc, gt_w)
        else:
            c_g = 0
            s_g = float(np.log(z_cc.shape[0]))

        # Linear associative baseline + linear norm confidence score
        y_l = w_lin @ q
        n_l = float(np.linalg.norm(y_l))
        y_lu = _unit_vec(y_l)
        sp_l = speak_organ4_50k_mouth(y_lu, [p_mouth], z_cc, beta=MOUTH_BETA)
        c_l = int(gt_w >= 0 and int(sp_l["spoken_token_ids"][0]) == gt_w)
        s_l = _mouth_50k_surprisal(y_lu, p_mouth, z_cc, gt_w)

        dr_s6.append(drive)
        sp_s6.append(int(will_speak))
        corr_s6.append(c_g)
        surp_s6.append(s_g)
        dr_lin.append(n_l)
        corr_lin.append(c_l)
        surp_lin.append(s_l)

    dr_s6_a = np.asarray(dr_s6, dtype=np.float64)
    sp_m = np.asarray(sp_s6, dtype=bool)
    corr_s6_a = np.asarray(corr_s6, dtype=np.int64)
    surp_s6_a = np.asarray(surp_s6, dtype=np.float64)
    corr_ao_a = np.asarray(corr_ao, dtype=np.int64)
    surp_ao_a = np.asarray(surp_ao, dtype=np.float64)
    dr_lin_a = np.asarray(dr_lin, dtype=np.float64)
    corr_lin_a = np.asarray(corr_lin, dtype=np.int64)
    surp_lin_a = np.asarray(surp_lin, dtype=np.float64)
    gnd_a = np.asarray(is_grounded_arr, dtype=np.int64)
    known_m = np.asarray(gt_known_arr, dtype=bool)

    n_sp = int(np.sum(sp_m))
    # H2a: Same-label AUROC on identical binary ground-truth `is_grounded` (plus `corr_open` diagnostic)
    auroc_s6_gnd = exact_binary_auroc(dr_s6_a, gnd_a)
    auroc_lin_gnd = exact_binary_auroc(dr_lin_a, gnd_a)
    shuf_aurocs = [exact_binary_auroc(dr_s6_a[rng_shuf.permutation(F2_N_TICKS)], gnd_a) for _ in range(F2_N_SHUF_AUROC)]
    auroc_shuf_gnd = float(np.mean(shuf_aurocs))
    auroc_s6_open = exact_binary_auroc(dr_s6_a, corr_ao_a)
    auroc_lin_open = exact_binary_auroc(dr_lin_a, corr_ao_a)

    # Exact speech-rate-matched linear confidence gate (evaluation baseline only)
    lin_top_m = np.zeros(F2_N_TICKS, dtype=bool)
    if n_sp > 0:
        lin_top_m[np.argsort(-dr_lin_a)[:n_sp]] = True

    # Exact speech-rate-matched random gate on open-recall stream
    r_precs, r_utils, r_surps = [], [], []
    for _ in range(F2_N_RAND_DRAWS):
        rm = np.zeros(F2_N_TICKS, dtype=bool)
        if n_sp > 0:
            rm[rng_rand.choice(F2_N_TICKS, size=n_sp, replace=False)] = True
            r_precs.append(float(np.mean(corr_ao_a[rm])))
            r_surps.append(float(np.mean(surp_ao_a[rm])))
        else:
            r_precs.append(0.0)
            r_surps.append(float(np.log(z_cc.shape[0])))
        r_utils.append(float(np.sum(np.where(rm, np.where(corr_ao_a == 1, 1.0, -1.0), 0.0)) / F2_N_TICKS))

    prec_gate = float(np.mean(corr_s6_a[sp_m])) if n_sp > 0 else 0.0
    prec_always = float(np.mean(corr_ao_a))
    prec_rand = float(np.mean(r_precs))
    prec_lin_on_s6 = float(np.mean(corr_ao_a[lin_top_m])) if n_sp > 0 else 0.0
    prec_lin = float(np.mean(corr_lin_a[lin_top_m])) if n_sp > 0 else 0.0

    util_gate = float(np.sum(np.where(sp_m, np.where(corr_s6_a == 1, 1.0, -1.0), 0.0)) / F2_N_TICKS)
    util_always = float(np.sum(np.where(corr_ao_a == 1, 1.0, -1.0)) / F2_N_TICKS)
    util_rand = float(np.mean(r_utils))
    util_lin_on_s6 = float(np.sum(np.where(lin_top_m, np.where(corr_ao_a == 1, 1.0, -1.0), 0.0)) / F2_N_TICKS)
    util_lin = float(np.sum(np.where(lin_top_m, np.where(corr_lin_a == 1, 1.0, -1.0), 0.0)) / F2_N_TICKS)
    util_never = 0.0

    surp_gate_spoken = float(np.mean(surp_s6_a[sp_m])) if n_sp > 0 else float(np.log(z_cc.shape[0]))
    surp_held_silent = float(np.mean(surp_ao_a[~sp_m])) if n_sp < F2_N_TICKS else float(np.log(z_cc.shape[0]))
    surp_always = float(np.mean(surp_ao_a))
    surp_rand = float(np.mean(r_surps))
    surp_lin_on_s6 = float(np.mean(surp_ao_a[lin_top_m])) if n_sp > 0 else float(np.log(z_cc.shape[0]))
    surp_lin = float(np.mean(surp_lin_a[lin_top_m])) if n_sp > 0 else float(np.log(z_cc.shape[0]))

    # Accompanying diagnostic: known-target-only (gt_w >= 0) surprisal
    sp_known = sp_m & known_m
    sil_known = (~sp_m) & known_m
    surp_spoken_known = float(np.mean(surp_s6_a[sp_known])) if np.any(sp_known) else float(np.log(z_cc.shape[0]))
    surp_silent_known = float(np.mean(surp_ao_a[sil_known])) if np.any(sil_known) else float(np.log(z_cc.shape[0]))

    return {
        "n_spoken": n_sp,
        "speak_rate": float(n_sp / F2_N_TICKS),
        "auroc_s6_gnd": auroc_s6_gnd,
        "auroc_lin_gnd": auroc_lin_gnd,
        "auroc_shuf_gnd": auroc_shuf_gnd,
        "auroc_s6_open_diag": auroc_s6_open,
        "auroc_lin_open_diag": auroc_lin_open,
        "prec_gate": prec_gate,
        "prec_always": prec_always,
        "prec_rand": prec_rand,
        "prec_lin_on_s6": prec_lin_on_s6,
        "prec_lin": prec_lin,
        "util_gate": util_gate,
        "util_always": util_always,
        "util_rand": util_rand,
        "util_lin_on_s6": util_lin_on_s6,
        "util_lin": util_lin,
        "util_never": util_never,
        "surp_gate_spoken": surp_gate_spoken,
        "surp_held_silent": surp_held_silent,
        "surp_always": surp_always,
        "surp_rand": surp_rand,
        "surp_lin_on_s6": surp_lin_on_s6,
        "surp_lin": surp_lin,
        "surp_spoken_known_diag": surp_spoken_known,
        "surp_silent_known_diag": surp_silent_known,
    }


def _run_family3_fold(fid: int, ledger: SeedLedger) -> Dict[str, Any]:
    rng_data = np.random.default_rng(ledger.get("fold", fid, "f3_data"))
    rng_outer = np.random.default_rng(ledger.get("fold", fid, "f3_outer_init"))
    rng_sl = np.random.default_rng(ledger.get("fold", fid, "f3_sleep_rng"))
    rng_ns = np.random.default_rng(ledger.get("fold", fid, "f3_nosleep_rng"))
    rng_wp = np.random.default_rng(ledger.get("fold", fid, "f3_wipe_rng"))
    rng_cp_perm = np.random.default_rng(ledger.get("fold", fid, "f3_corrupt_perm"))
    rng_cp = np.random.default_rng(ledger.get("fold", fid, "f3_corrupt_rng"))
    rng_q = np.random.default_rng(ledger.get("fold", fid, "f3_queries"))
    rng_ev_sl = np.random.default_rng(ledger.get("fold", fid, "f3_eval_sleep_rng"))
    rng_ev_cp = np.random.default_rng(ledger.get("fold", fid, "f3_eval_corrupt_rng"))

    # 4-Day dataset (384 total memories = 2.0x M_fast = 192; daily correlated cones corr=0.45)
    k_days: List[np.ndarray] = []
    v_days: List[np.ndarray] = []
    for _ in range(F3_N_DAYS):
        anc = _unit_vec(rng_data.standard_normal(DIM))
        kd = rng_data.standard_normal((F3_N_PER_DAY, DIM))
        kd /= np.linalg.norm(kd, axis=1, keepdims=True)
        kd = F3_CONE_CORR * anc[None, :] + np.sqrt(1.0 - F3_CONE_CORR**2) * kd
        kd /= np.linalg.norm(kd, axis=1, keepdims=True)
        vd = rng_data.standard_normal((F3_N_PER_DAY, DIM))
        vd /= np.linalg.norm(vd, axis=1, keepdims=True)
        k_days.append(kd)
        v_days.append(vd)

    # Pre-committed slow I_outer facts (shared init for sleep_foldcore)
    outer_ks = [_unit_vec(rng_outer.standard_normal(DIM)) for _ in range(N_OUTER_PRECOMMIT)]
    outer_vs = [_unit_vec(rng_outer.standard_normal(DIM)) for _ in range(N_OUTER_PRECOMMIT)]

    # Arm 1: Sleep Consolidation directly into REAL FoldCoreArchive v0.2.2 (centered_only default!)
    b_sleep = LivingMindS6Body(
        S6BodyConfig(dim=DIM, n_fast_registers=M_FAST, n_outer_registers=M_OUTER),
        seed_tag=ledger.get("fold", fid, "f3_body_sleep"),
    )
    for ok, ov in zip(outer_ks, outer_vs):
        b_sleep.present_and_learn(ok, ov, commit_broadcast=1.0, rng_use=rng_outer)
    n_outer_in_use_f3 = int(b_sleep.n_in_use_outer())

    arch_sl = FoldCoreArchive(
        FoldCoreArchiveConfig(dim=DIM, radar_mode="centered_only", seed=ledger.get("fold", fid, "f3_arch_sleep"))
    )
    ad_sl = LivingMindArchiveAdapter(b_sleep, arch_sl, paging_slots=F3_PAGING_SLOTS, page_size=F3_PAGE_SIZE)

    max_cycle_outer_drift = 0.0
    for day in range(F3_N_DAYS - 1):
        cyc = run_sleep_consolidation_cycle(
            b_sleep,
            ad_sl,
            k_days[day],
            v_days[day],
            reset_episode_seed=ledger.get("f3_sleep_reset", fid, day),
            rng_use=rng_sl,
        )
        max_cycle_outer_drift = max(max_cycle_outer_drift, float(cyc["cycle_outer_drift"]))
    # Day 4 wakes on fresh fast bank (hot working tier!)
    for i in range(F3_N_PER_DAY):
        b_sleep.present_and_learn(k_days[F3_N_DAYS - 1][i], v_days[F3_N_DAYS - 1][i], commit_broadcast=0.0, rng_use=rng_sl)

    # Arm 2: No Sleep ("Stay Awake" — EXACT SAME M_fast=192, ALL 192 hot working slots!)
    b_nosleep = LivingMindS6Body(
        S6BodyConfig(dim=DIM, n_fast_registers=M_FAST, n_outer_registers=M_OUTER),
        seed_tag=ledger.get("fold", fid, "f3_body_nosleep"),
    )
    for day in range(F3_N_DAYS):
        for i in range(F3_N_PER_DAY):
            b_nosleep.present_and_learn(k_days[day][i], v_days[day][i], commit_broadcast=0.0, rng_use=rng_ns)

    # Arm 3: Sleep Wipe (EXACT SAME M_fast=192, resets fast working registers Nights 1..3 WITHOUT archive!)
    b_wipe = LivingMindS6Body(
        S6BodyConfig(dim=DIM, n_fast_registers=M_FAST, n_outer_registers=M_OUTER),
        seed_tag=ledger.get("fold", fid, "f3_body_wipe"),
    )
    for day in range(F3_N_DAYS):
        for i in range(F3_N_PER_DAY):
            b_wipe.present_and_learn(k_days[day][i], v_days[day][i], commit_broadcast=0.0, rng_use=rng_wp)
        if day < F3_N_DAYS - 1:
            _reset_fast_slice_only(b_wipe, ledger.get("f3_wipe_reset", fid, day))

    # Arm 4: Sleep Corrupted Archive (EXACT SAME M_fast=192 + intact Day 4 hot, deranged cold-page values!)
    b_corrupt = LivingMindS6Body(
        S6BodyConfig(dim=DIM, n_fast_registers=M_FAST, n_outer_registers=M_OUTER),
        seed_tag=ledger.get("fold", fid, "f3_body_corrupt"),
    )
    arch_cp = FoldCoreArchive(
        FoldCoreArchiveConfig(dim=DIM, radar_mode="centered_only", seed=ledger.get("fold", fid, "f3_arch_corrupt"))
    )
    ad_cp = LivingMindArchiveAdapter(b_corrupt, arch_cp, paging_slots=F3_PAGING_SLOTS, page_size=F3_PAGE_SIZE)
    for day in range(F3_N_DAYS - 1):
        # Derangement permutation of values so zero cold facts retain their true value!
        perm_v = rng_cp_perm.permutation(F3_N_PER_DAY)
        while np.any(perm_v == np.arange(F3_N_PER_DAY)):
            perm_v = rng_cp_perm.permutation(F3_N_PER_DAY)
        run_sleep_consolidation_cycle(
            b_corrupt,
            ad_cp,
            k_days[day],
            v_days[day][perm_v],
            reset_episode_seed=ledger.get("f3_corrupt_reset", fid, day),
            rng_use=rng_cp,
        )
    for i in range(F3_N_PER_DAY):
        b_corrupt.present_and_learn(
            k_days[F3_N_DAYS - 1][i], v_days[F3_N_DAYS - 1][i], commit_broadcast=0.0, rng_use=rng_cp
        )

    # Evaluate 16 paired 14-deg noisy queries per day across all 4 days (64 paired queries total)
    q_idxs = list(range(0, F3_N_PER_DAY, F3_QUERY_STRIDE))
    day_sl, day_ns, day_wp, day_cp = [], [], [], []
    cold_hits_d13 = 0
    d1_queries_for_vault: List[Tuple[int, np.ndarray]] = []
    for day in range(F3_N_DAYS):
        sl_v, ns_v, wp_v, cp_v = [], [], [], []
        for idx in q_idxs:
            q = _perturb_angle(k_days[day][idx], F3_QUERY_NOISE_DEG, rng_q)
            if day == 0:
                d1_queries_for_vault.append((idx, q))
            r_sl = ad_sl.query_two_tier_recall(q, top_k_pages=F3_TOP_K_PAGES, check_hot_first=True, rng_use=rng_ev_sl)
            if day < F3_N_DAYS - 1 and r_sl["source"] == "cold_unfold":
                cold_hits_d13 += 1
            r_cp = ad_cp.query_two_tier_recall(q, top_k_pages=F3_TOP_K_PAGES, check_hot_first=True, rng_use=rng_ev_cp)
            r_ns = b_nosleep.query_recall(q, familiarity_gate=True)
            r_wp = b_wipe.query_recall(q, familiarity_gate=True)

            gt_v = v_days[day][idx]
            sl_v.append(_cosine_safe(r_sl["y_out"], gt_v))
            ns_v.append(_cosine_safe(r_ns["y_out"], gt_v))
            wp_v.append(_cosine_safe(r_wp["y_out"], gt_v))
            cp_v.append(_cosine_safe(r_cp["y_out"], gt_v))

        day_sl.append(float(np.mean(sl_v)))
        day_ns.append(float(np.mean(ns_v)))
        day_wp.append(float(np.mean(wp_v)))
        day_cp.append(float(np.mean(cp_v)))

    # -----------------------------------------------------------------------
    # H3b & H3c: Pure-NumPy Sparse CSC Tier-2 NPD Sleep Replay + 100% Zero-Oracle
    # Raw Unsplit Day-4 -> SleepNPD -> Real Cold FoldCoreArchive v0.2.2 Day-1 Recall!
    # -----------------------------------------------------------------------
    rng_kinit = np.random.default_rng(ledger.get("fold", fid, "f3_npd_k_init"))
    rng_dev_s = np.random.default_rng(ledger.get("fold", fid, "f3_npd_dev_stream"))
    rng_ev = np.random.default_rng(ledger.get("fold", fid, "f3_npd_evolve"))
    rng_loc_s = np.random.default_rng(ledger.get("fold", fid, "f3_npd_local_stream"))
    rng_rec = np.random.default_rng(ledger.get("fold", fid, "f3_npd_recruit"))
    rng_bind = np.random.default_rng(ledger.get("fold", fid, "f3_npd_bind"))
    rng_perm = np.random.default_rng(ledger.get("fold", fid, "f3_npd_perm"))
    rng_cues = np.random.default_rng(ledger.get("fold", fid, "f3_npd_eval_cues"))
    rng_ev_c = np.random.default_rng(ledger.get("fold", fid, "f3_npd_eval_coupled"))
    rng_ev_p = np.random.default_rng(ledger.get("fold", fid, "f3_npd_eval_perm"))
    rng_cold = np.random.default_rng(ledger.get("fold", fid, "f3_npd_cold_rng"))
    rng_wm = np.random.default_rng(ledger.get("fold", fid, "f3_npd_w_meta"))
    rng_kc = np.random.default_rng(ledger.get("fold", fid, "f3_npd_kura_coupled"))
    rng_kp = np.random.default_rng(ledger.get("fold", fid, "f3_npd_kura_perm"))
    rng_ku = np.random.default_rng(ledger.get("fold", fid, "f3_npd_kura_unc"))

    k_t1_init = rng_kinit.standard_normal((F3_M1_SLEEP, DIM))
    k_t1_init /= np.linalg.norm(k_t1_init, axis=1, keepdims=True)

    dev_evs = np.zeros((F3_N_DEV_SLEEP, DIM), dtype=np.float64)
    for t in range(F3_N_DEV_SLEEP):
        e = t % F3_N_THEMES
        base_v = k_days[0][e] if ((t // F3_N_THEMES) % 2 == 0) else k_days[3][e]
        dev_evs[t] = _unit_vec(base_v + F3_DEV_NOISE_STD * rng_dev_s.standard_normal(DIM))

    k_t1, _, _ = evolve_pure_np_tier1_bank(k_t1_init, dev_evs, rng=rng_ev)

    loc_evs = np.zeros((F3_N_LOCAL_SLEEP, DIM), dtype=np.float64)
    for t in range(F3_N_LOCAL_SLEEP):
        e = t % F3_N_THEMES
        base_v = k_days[0][e] if ((t // F3_N_THEMES) % 2 == 0) else k_days[3][e]
        loc_evs[t] = _unit_vec(base_v + F3_DEV_NOISE_STD * rng_loc_s.standard_normal(DIM))

    b_csc, active_k2 = recruit_pure_np_csc_tier2_bridges(k_t1, loc_evs, k2_slots=F3_K2_SLEEP, rng=rng_rec)

    comps = np.stack([_unit_vec(k_days[0][e] + k_days[3][e]) for e in range(F3_N_THEMES)], axis=0)
    j_22, mean_t2_lit = sleep_replay_bind_tier2_j22(
        k_t1, b_csc, comps, n_repeats=F3_BIND_REPEATS, noise_std=F3_BIND_NOISE_STD, rng=rng_bind
    )
    mem_stats = pure_np_sparse_memory_stats(b_csc, j_22)

    perm_idx = rng_perm.permutation(F3_K2_SLEEP)
    j_22_perm = np.ascontiguousarray(j_22[np.ix_(perm_idx, perm_idx)], dtype=np.float64)
    w_lin_sl = comps.T @ comps

    rm_c, rm_p, rm_u = [], [], []
    cue_sl, cue_lr, cue_lo, cue_pm, cue_dir = [], [], [], [], []
    val_sl, val_lr, val_lo, val_pm, val_dir = [], [], [], [], []
    reaw_cold_1lit = 0

    for e in range(F3_N_THEMES):
        q4 = _perturb_angle(k_days[3][e], F3_REAWAKEN_NOISE_DEG, rng_cues)
        out_c = sleep_npd_cross_day_reawakening(k_t1, b_csc, j_22, q4, rng=rng_ev_c)
        out_p = sleep_npd_cross_day_reawakening(k_t1, b_csc, j_22_perm, q4, rng=rng_ev_p)

        q1_sl = out_c["q_cold_reawakened"]
        q1_pm = out_p["q_cold_reawakened"]
        yl = w_lin_sl @ q4
        q1_lr = _unit_vec(yl)
        q1_lo = _unit_vec(yl - float(np.dot(yl, q4)) * q4)

        gt_k1 = k_days[0][e]
        gt_v1 = v_days[0][e]
        cue_sl.append(_cosine_safe(q1_sl, gt_k1))
        cue_pm.append(_cosine_safe(q1_pm, gt_k1))
        cue_lr.append(_cosine_safe(q1_lr, gt_k1))
        cue_lo.append(_cosine_safe(q1_lo, gt_k1))
        cue_dir.append(_cosine_safe(q4, gt_k1))

        # 100% Zero-Oracle raw unsplit query directly into REAL Cold FoldCoreArchive v0.2.2!
        r_sl = ad_sl.query_two_tier_recall(q1_sl, top_k_pages=F3_TOP_K_PAGES, check_hot_first=False, rng_use=rng_cold)
        if r_sl["source"] == "cold_unfold" and int(r_sl["n_lit"]) == 1:
            reaw_cold_1lit += 1
        r_pm = ad_sl.query_two_tier_recall(q1_pm, top_k_pages=F3_TOP_K_PAGES, check_hot_first=False, rng_use=rng_cold)
        r_lr = ad_sl.query_two_tier_recall(q1_lr, top_k_pages=F3_TOP_K_PAGES, check_hot_first=False, rng_use=rng_cold)
        r_lo = ad_sl.query_two_tier_recall(q1_lo, top_k_pages=F3_TOP_K_PAGES, check_hot_first=False, rng_use=rng_cold)
        r_dr = ad_sl.query_two_tier_recall(q4, top_k_pages=F3_TOP_K_PAGES, check_hot_first=False, rng_use=rng_cold)

        val_sl.append(_cosine_safe(r_sl["y_out"], gt_v1))
        val_pm.append(_cosine_safe(r_pm["y_out"], gt_v1))
        val_lr.append(_cosine_safe(r_lr["y_out"], gt_v1))
        val_lo.append(_cosine_safe(r_lo["y_out"], gt_v1))
        val_dir.append(_cosine_safe(r_dr["y_out"], gt_v1))

        # Non-circular Tier-2 Kuramoto R_meta
        w_m = sleep_tier2_noncircular_meta_weights(k_t1, b_csc, comps[e], rng=rng_wm)
        rm_c.append(kuramoto_meta_sync_pure_np(j_22, w_m, rng=rng_kc)[0])
        rm_p.append(kuramoto_meta_sync_pure_np(j_22_perm, w_m, rng=rng_kp)[0])
        rm_u.append(kuramoto_meta_sync_pure_np(np.zeros_like(j_22), w_m, rng=rng_ku)[0])

    # Diagnostic: Live Pi-A -> Pi-B 18-Page Portable O(64) Vault Transfer (`platonic-vault-v1`, Mezzadri Haar O(64))
    rng_vf = np.random.default_rng(ledger.get("fold", fid, "f3_vault_frame"))
    rng_ve = np.random.default_rng(ledger.get("fold", fid, "f3_vault_eval_rng"))
    anc_a = rng_vf.standard_normal((F3_VAULT_N_ANCHORS, DIM))
    anc_a /= np.linalg.norm(anc_a, axis=1, keepdims=True)
    q_raw, r_rot = np.linalg.qr(rng_vf.standard_normal((DIM, DIM)))
    d_sign = np.sign(np.diag(r_rot))
    d_sign = np.where(d_sign == 0.0, 1.0, d_sign)
    q_rot = np.ascontiguousarray(q_raw * d_sign[None, :], dtype=np.float64)
    anc_b = anc_a @ q_rot.T
    _, vault_bytes = arch_sl.export_portable_vault(anc_a)
    b_pi_b = LivingMindS6Body(
        S6BodyConfig(dim=DIM, n_fast_registers=M_FAST, n_outer_registers=M_OUTER),
        seed_tag=ledger.get("fold", fid, "f3_vault_body_b"),
    )
    arch_b = FoldCoreArchive(
        FoldCoreArchiveConfig(dim=DIM, radar_mode="centered_only", seed=ledger.get("fold", fid, "f3_vault_arch_b"))
    )
    arch_b.import_portable_vault(vault_bytes, anc_b)
    ad_b = LivingMindArchiveAdapter(b_pi_b, arch_b, paging_slots=F3_PAGING_SLOTS, page_size=F3_PAGE_SIZE)
    pi_b_vals = []
    pi_b_cold = 0
    for idx, q_d1 in d1_queries_for_vault[:F3_VAULT_N_PROBES]:
        rb = ad_b.query_two_tier_recall(q_rot @ q_d1, top_k_pages=F3_TOP_K_PAGES, check_hot_first=False, rng_use=rng_ve)
        if rb["source"] == "cold_unfold":
            pi_b_cold += 1
        pi_b_vals.append(_cosine_safe(rb["y_out"], q_rot @ v_days[0][idx]))

    return {
        "n_outer_in_use": n_outer_in_use_f3,
        "cold_pages_retained": int(arch_sl.n_retained_pages),
        "cold_hits_days1_to_3": int(cold_hits_d13),
        "cold_queries_days1_to_3": int((F3_N_DAYS - 1) * len(q_idxs)),
        "max_cycle_outer_drift": float(max_cycle_outer_drift),
        "max_outer_drift_during_paging": float(ad_sl.max_outer_drift_during_paging),
        "max_wire_drift_during_paging": float(ad_sl.max_wire_live_om_drift_during_paging),
        "per_day_sleep_foldcore": day_sl,
        "per_day_nosleep": day_ns,
        "per_day_wipe": day_wp,
        "per_day_corrupt": day_cp,
        "mean4d_sleep_foldcore": float(np.mean(day_sl)),
        "mean4d_nosleep": float(np.mean(day_ns)),
        "mean4d_wipe": float(np.mean(day_wp)),
        "mean4d_corrupt": float(np.mean(day_cp)),
        "active_k2": int(active_k2),
        "mean_t2_lit": float(mean_t2_lit),
        "sparse_mem_stats": mem_stats,
        "r_meta_coupled": float(np.mean(rm_c)),
        "r_meta_perm": float(np.mean(rm_p)),
        "r_meta_unc": float(np.mean(rm_u)),
        "cue_recon_sleep_npd": float(np.mean(cue_sl)),
        "cue_recon_lin_raw": float(np.mean(cue_lr)),
        "cue_recon_lin_orth": float(np.mean(cue_lo)),
        "cue_recon_perm": float(np.mean(cue_pm)),
        "cue_recon_direct_q4": float(np.mean(cue_dir)),
        "cold_val_sleep_npd": float(np.mean(val_sl)),
        "cold_val_lin_raw": float(np.mean(val_lr)),
        "cold_val_lin_orth": float(np.mean(val_lo)),
        "cold_val_perm": float(np.mean(val_pm)),
        "cold_val_direct_q4": float(np.mean(val_dir)),
        "reaw_cold_1lit_frac": float(reaw_cold_1lit / F3_N_THEMES),
        "pi_b_vault_bytes": int(len(vault_bytes)),
        "pi_b_vault_recall_cos": float(np.mean(pi_b_vals)),
        "pi_b_cold_unfold_frac": float(pi_b_cold / max(len(pi_b_vals), 1)),
    }


def run_single_fold(fid: int, mode_tag: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ledger = SeedLedger(mode_tag)
    z_cc = _get_z_cc()
    f1 = _run_family1_fold(fid, ledger, z_cc)
    f2 = _run_family2_fold(fid, ledger, z_cc)
    f3 = _run_family3_fold(fid, ledger)
    return {
        "fold_id": int(fid),
        "elapsed_s": float(time.perf_counter() - t0),
        "f1": f1,
        "f2": f2,
        "f3": f3,
        "used_seeds": sorted(ledger.used.keys()),
        "n_seed_draws": int(ledger.n_draws),
    }


# ---------------------------------------------------------------------------
# Holm-3 IUT Statistical Battery (Exact 2^n Two-Sided Paired Wilcoxon)
# ---------------------------------------------------------------------------


def _run_subtest(
    name: str,
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    floor: float,
    seed: int,
) -> Dict[str, Any]:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diffs = a - b
    res = exp15.exact_paired_wilcoxon(a, b, seed=int(seed))
    mean_d = float(res["mean_diff"])
    favorable = bool(res["favorable_direction"])
    p_raw = float(res["p_raw"]) if favorable else 1.0
    return {
        "name": name,
        "mean_a": float(res["mean_x"]),
        "mean_b": float(res["mean_y"]),
        "mean_diff": mean_d,
        "std_diff": float(res["std_diff"]),
        "ci95_lo": float(res["ci95_lo"]),
        "ci95_hi": float(res["ci95_hi"]),
        "min_diff": float(np.min(diffs)),
        "max_diff": float(np.max(diffs)),
        "wins": int(res["wins"]),
        "ties": int(res["ties"]),
        "losses": int(res["losses"]),
        "n_folds": int(res["n_folds"]),
        "favorable": favorable,
        "p_raw": p_raw,
        "margin_floor": float(floor),
        "margin_ok": bool(mean_d >= float(floor) - 1e-12),
    }


def evaluate_holm3_iut(folds: List[Dict[str, Any]], ledger: SeedLedger) -> Dict[str, Any]:
    def _col(sec: str, key: str) -> List[float]:
        return [float(f[sec][key]) for f in folds]

    def _neg(sec: str, key: str) -> List[float]:
        return [-float(f[sec][key]) for f in folds]

    specs: Dict[str, List[Tuple[str, List[Dict[str, Any]]]]] = {
        "F1": [
            (
                "H1a",
                [
                    _run_subtest("s6_vs_lin", _col("f1", "traj_cos_s6"), _col("f1", "traj_cos_lin"), 0.50, ledger.get("w", "h1a_lin")),
                    _run_subtest("s6_vs_hold", _col("f1", "traj_cos_s6"), _col("f1", "traj_cos_hold"), 0.50, ledger.get("w", "h1a_hold")),
                    _run_subtest("s6_vs_rw", _col("f1", "traj_cos_s6"), _col("f1", "traj_cos_rw"), 0.50, ledger.get("w", "h1a_rw")),
                ],
            ),
            (
                "H1b",
                [
                    _run_subtest("s6_50k_vs_lin", _col("f1", "acc50k_s6"), _col("f1", "acc50k_lin"), 0.70, ledger.get("w", "h1b_lin")),
                    _run_subtest("s6_50k_vs_hold", _col("f1", "acc50k_s6"), _col("f1", "acc50k_hold"), 0.70, ledger.get("w", "h1b_hold")),
                    _run_subtest("s6_50k_vs_rw", _col("f1", "acc50k_s6"), _col("f1", "acc50k_rw"), 0.70, ledger.get("w", "h1b_rw")),
                ],
            ),
            (
                "H1c",
                [
                    _run_subtest("ood_0lit_vs_open", _col("f1", "ood_0lit_s6"), _col("f1", "ood_0lit_open"), 0.85, ledger.get("w", "h1c_open")),
                    _run_subtest("ood_0lit_vs_lin", _col("f1", "ood_0lit_s6"), _col("f1", "ood_0lit_lin"), 0.85, ledger.get("w", "h1c_lin")),
                ],
            ),
        ],
        "F2": [
            (
                "H2a",
                [
                    _run_subtest("auroc_s6_vs_lin", _col("f2", "auroc_s6_gnd"), _col("f2", "auroc_lin_gnd"), 0.08, ledger.get("w", "h2a_lin")),
                    _run_subtest("auroc_s6_vs_shuf", _col("f2", "auroc_s6_gnd"), _col("f2", "auroc_shuf_gnd"), 0.35, ledger.get("w", "h2a_shuf")),
                ],
            ),
            (
                "H2b",
                [
                    _run_subtest("prec_vs_always", _col("f2", "prec_gate"), _col("f2", "prec_always"), 0.35, ledger.get("w", "h2b_prec_always")),
                    _run_subtest("prec_vs_rand", _col("f2", "prec_gate"), _col("f2", "prec_rand"), 0.35, ledger.get("w", "h2b_prec_rand")),
                    _run_subtest("prec_vs_lin_on_s6", _col("f2", "prec_gate"), _col("f2", "prec_lin_on_s6"), 0.15, ledger.get("w", "h2b_prec_lin_on_s6")),
                    _run_subtest("prec_vs_lin", _col("f2", "prec_gate"), _col("f2", "prec_lin"), 0.15, ledger.get("w", "h2b_prec_lin")),
                    _run_subtest("util_vs_always", _col("f2", "util_gate"), _col("f2", "util_always"), 0.25, ledger.get("w", "h2b_util_always")),
                    _run_subtest("util_vs_rand", _col("f2", "util_gate"), _col("f2", "util_rand"), 0.25, ledger.get("w", "h2b_util_rand")),
                    _run_subtest("util_vs_lin_on_s6", _col("f2", "util_gate"), _col("f2", "util_lin_on_s6"), 0.10, ledger.get("w", "h2b_util_lin_on_s6")),
                    _run_subtest("util_vs_lin", _col("f2", "util_gate"), _col("f2", "util_lin"), 0.10, ledger.get("w", "h2b_util_lin")),
                    _run_subtest("util_vs_never", _col("f2", "util_gate"), _col("f2", "util_never"), 0.25, ledger.get("w", "h2b_util_never")),
                ],
            ),
            (
                "H2c",
                [
                    _run_subtest("surp_vs_silent", _neg("f2", "surp_gate_spoken"), _neg("f2", "surp_held_silent"), 4.0, ledger.get("w", "h2c_silent")),
                    _run_subtest("surp_vs_always", _neg("f2", "surp_gate_spoken"), _neg("f2", "surp_always"), 4.0, ledger.get("w", "h2c_always")),
                    _run_subtest("surp_vs_rand", _neg("f2", "surp_gate_spoken"), _neg("f2", "surp_rand"), 4.0, ledger.get("w", "h2c_rand")),
                    _run_subtest("surp_vs_lin_on_s6", _neg("f2", "surp_gate_spoken"), _neg("f2", "surp_lin_on_s6"), 1.5, ledger.get("w", "h2c_lin_on_s6")),
                    _run_subtest("surp_vs_lin", _neg("f2", "surp_gate_spoken"), _neg("f2", "surp_lin"), 1.5, ledger.get("w", "h2c_lin")),
                ],
            ),
        ],
        "F3": [
            (
                "H3a",
                [
                    _run_subtest("sleep_vs_nosleep", _col("f3", "mean4d_sleep_foldcore"), _col("f3", "mean4d_nosleep"), 0.40, ledger.get("w", "h3a_nosleep")),
                    _run_subtest("sleep_vs_wipe", _col("f3", "mean4d_sleep_foldcore"), _col("f3", "mean4d_wipe"), 0.55, ledger.get("w", "h3a_wipe")),
                    _run_subtest("sleep_vs_corrupt", _col("f3", "mean4d_sleep_foldcore"), _col("f3", "mean4d_corrupt"), 0.55, ledger.get("w", "h3a_corrupt")),
                ],
            ),
            (
                "H3b",
                [
                    _run_subtest("rmeta_vs_perm", _col("f3", "r_meta_coupled"), _col("f3", "r_meta_perm"), 0.25, ledger.get("w", "h3b_rmeta_perm")),
                    _run_subtest("rmeta_vs_unc", _col("f3", "r_meta_coupled"), _col("f3", "r_meta_unc"), 0.25, ledger.get("w", "h3b_rmeta_unc")),
                    _run_subtest("cue_vs_lin_raw", _col("f3", "cue_recon_sleep_npd"), _col("f3", "cue_recon_lin_raw"), 0.30, ledger.get("w", "h3b_cue_lin_raw")),
                    _run_subtest("cue_vs_lin_orth", _col("f3", "cue_recon_sleep_npd"), _col("f3", "cue_recon_lin_orth"), 0.20, ledger.get("w", "h3b_cue_lin_orth")),
                    _run_subtest("cue_vs_perm", _col("f3", "cue_recon_sleep_npd"), _col("f3", "cue_recon_perm"), 0.50, ledger.get("w", "h3b_cue_perm")),
                    _run_subtest("cue_vs_direct_q4", _col("f3", "cue_recon_sleep_npd"), _col("f3", "cue_recon_direct_q4"), 0.50, ledger.get("w", "h3b_cue_dir")),
                ],
            ),
            (
                "H3c",
                [
                    _run_subtest("cold_val_vs_lin_orth", _col("f3", "cold_val_sleep_npd"), _col("f3", "cold_val_lin_orth"), 0.20, ledger.get("w", "h3c_val_lin_orth")),
                    _run_subtest("cold_val_vs_lin_raw", _col("f3", "cold_val_sleep_npd"), _col("f3", "cold_val_lin_raw"), 0.50, ledger.get("w", "h3c_val_lin_raw")),
                    _run_subtest("cold_val_vs_perm", _col("f3", "cold_val_sleep_npd"), _col("f3", "cold_val_perm"), 0.50, ledger.get("w", "h3c_val_perm")),
                    _run_subtest("cold_val_vs_direct_q4", _col("f3", "cold_val_sleep_npd"), _col("f3", "cold_val_direct_q4"), 0.50, ledger.get("w", "h3c_val_dir")),
                ],
            ),
        ],
    }

    max_f1_outer_drift = max(float(f["f1"]["max_outer_drift"]) for f in folds)
    out_hyps: Dict[str, Any] = {}
    n_pass = 0
    for fam, hyps in specs.items():
        p_iut_raw = [max(s["p_raw"] for s in subs) for _, subs in hyps]
        p_iut_holm = holm_adjust(p_iut_raw)
        for (hid, subs), p_r, p_h in zip(hyps, p_iut_raw, p_iut_holm):
            all_fav = all(s["favorable"] for s in subs)
            all_margin = all(s["margin_ok"] for s in subs)
            inv_ok = (max_f1_outer_drift == 0.0) if hid == "H1c" else True
            passed = bool(all_fav and all_margin and inv_ok and (float(p_h) < 0.05))
            if passed:
                n_pass += 1
            out_hyps[hid] = {
                "family": fam,
                "p_iut_raw": float(p_r),
                "p_iut_holm": float(p_h),
                "all_favorable": all_fav,
                "all_margin_ok": all_margin,
                "invariant_ok": inv_ok,
                "pass": passed,
                "subtests": subs,
            }
    return {
        "n_hypotheses": len(out_hyps),
        "n_pass": n_pass,
        "all_pass": bool(n_pass == len(out_hyps)),
        "hypotheses": out_hyps,
    }


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-NEXT-21 Continual Inner Monologue, Voluntary Mouth & FoldCore Sleep")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--dry-run", action="store_true", help="Run 2-fold dry-run into receipts/")
    grp.add_argument("--confirmatory", action="store_true", help="Run 20-fold blind confirmatory battery")
    ap.add_argument("--workers", type=int, default=2, help="Number of parallel spawn worker processes")
    ap.add_argument("--out", type=str, default="", help="Optional custom output JSON path")
    args = ap.parse_args()

    mode_tag = DRY_RUN_MODE_TAG if args.dry_run else CONFIRMATORY_MODE_TAG
    n_folds = 2 if args.dry_run else 20
    n_workers = max(1, min(int(args.workers), n_folds))

    # Pre-run provenance & immutability snapshots
    pm_pre = git_info(REPO_ROOT)
    fd_pre = git_info(FOUNDATION_ROOT)
    cc_pre = git_info(CC_ROOT)
    if args.confirmatory and pm_pre["dirty"]:
        raise RuntimeError("Confirmatory run requires a clean committed git tree in platonic-manifolds!")

    # Pinned SHA-256 verification on all 4 upstream read-only files
    sha_map = {
        "d437_body_py": sha256_file(D437_DIR / "d437_body.py"),
        "foldcore_vault_py": sha256_file(FOLDCORE_DIR / "foldcore_vault.py"),
        "portable_o_d_codec_py": sha256_file(FOLDCORE_DIR / "portable_o_d_codec.py"),
        "cc_atlas_npz": sha256_file(ATLAS_PATH),
        "continual_thought_and_sleep_py": sha256_file(Path(inspect.getsourcefile(cts_mod))),  # type: ignore[arg-type]
        "preregistration_md": sha256_file(PREREG_PATH),
        "benchmark_py": sha256_file(Path(__file__).resolve()),
    }
    for k, expected in PINNED_SHA256_PREFIXES.items():
        if not sha_map[k].startswith(expected):
            raise RuntimeError(f"Pinned SHA-256 mismatch on {k}: got {sha_map[k][:16]}, expected {expected}")

    ast_audit = audit_zero_argmax_and_purity_ast()
    ml_audit = audit_zero_ml_imports()
    if not ast_audit["pass"]:
        raise RuntimeError(f"AST purity audit failed: {ast_audit}")
    if not ml_audit["pass"]:
        raise RuntimeError(f"Zero-ML audit failed: {ml_audit}")
    seed_audit = verify_seed_disjointness()

    t_start = time.perf_counter()
    folds: List[Dict[str, Any]] = []
    if n_workers == 1:
        for fid in range(n_folds):
            res = run_single_fold(fid, mode_tag)
            folds.append(res)
            print(
                f"[fold {fid:02d}/{n_folds}] {res['elapsed_s']:.2f}s | "
                f"F1 cos={res['f1']['traj_cos_s6']:.3f} 50K={res['f1']['acc50k_s6']:.3f} | "
                f"F2 AUROC={res['f2']['auroc_s6_gnd']:.3f} prec={res['f2']['prec_gate']:.3f} util={res['f2']['util_gate']:+.3f} | "
                f"F3 4D={res['f3']['mean4d_sleep_foldcore']:.3f} coldD1={res['f3']['cold_val_sleep_npd']:.3f} PiB={res['f3']['pi_b_vault_recall_cos']:.3f}",
                flush=True,
            )
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futs = {ex.submit(run_single_fold, fid, mode_tag): fid for fid in range(n_folds)}
            for fut in as_completed(futs):
                res = fut.result()
                folds.append(res)
                fid = res["fold_id"]
                print(
                    f"[fold {fid:02d}/{n_folds}] {res['elapsed_s']:.2f}s | "
                    f"F1 cos={res['f1']['traj_cos_s6']:.3f} 50K={res['f1']['acc50k_s6']:.3f} | "
                    f"F2 AUROC={res['f2']['auroc_s6_gnd']:.3f} prec={res['f2']['prec_gate']:.3f} util={res['f2']['util_gate']:+.3f} | "
                    f"F3 4D={res['f3']['mean4d_sleep_foldcore']:.3f} coldD1={res['f3']['cold_val_sleep_npd']:.3f} PiB={res['f3']['pi_b_vault_recall_cos']:.3f}",
                    flush=True,
                )
        folds.sort(key=lambda r: int(r["fold_id"]))

    w_ledger = SeedLedger(mode_tag)
    stats = evaluate_holm3_iut(folds, w_ledger)

    # Machine-check 100% runtime seed coverage (0 rogue seeds)
    expected_seeds = enumerate_mode_seeds(mode_tag, n_folds)
    actual_seeds = set(w_ledger.used.keys())
    for f in folds:
        actual_seeds.update(int(s) for s in f["used_seeds"])
    rogue_seeds = sorted(actual_seeds - expected_seeds)
    if rogue_seeds:
        raise RuntimeError(f"Found {len(rogue_seeds)} rogue seeds outside enumerated ledger!")

    # Hard physical invariants across all folds (fail-closed!)
    max_f1_outer_drift = max(float(f["f1"]["max_outer_drift"]) for f in folds)
    max_f1_self_err = max(float(f["f1"]["max_self_norm_err"]) for f in folds)
    max_f3_cycle_outer_drift = max(float(f["f3"]["max_cycle_outer_drift"]) for f in folds)
    max_f3_page_outer_drift = max(float(f["f3"]["max_outer_drift_during_paging"]) for f in folds)
    max_f3_wire_drift = max(float(f["f3"]["max_wire_drift_during_paging"]) for f in folds)
    min_outer_used_f1 = min(int(f["f1"]["n_outer_in_use"]) for f in folds)
    min_outer_used_f3 = min(int(f["f3"]["n_outer_in_use"]) for f in folds)
    all_outer_drifts_zero = (
        max_f1_outer_drift == 0.0
        and max_f3_cycle_outer_drift == 0.0
        and max_f3_page_outer_drift == 0.0
        and max_f3_wire_drift == 0.0
        and min_outer_used_f1 >= 1
        and min_outer_used_f3 >= 1
    )
    if not all_outer_drifts_zero:
        raise RuntimeError(
            f"Physical I_outer invariance violated! "
            f"f1_outer={max_f1_outer_drift}, f3_cycle={max_f3_cycle_outer_drift}, "
            f"f3_paging={max_f3_page_outer_drift}, f3_wire={max_f3_wire_drift}, "
            f"min_used=({min_outer_used_f1}, {min_outer_used_f3})"
        )
    if not (max_f1_self_err < 1e-12):
        raise RuntimeError(f"Isometric SO(12) self-loop norm error exceeded 1e-12: {max_f1_self_err}")

    pm_post = git_info(REPO_ROOT)
    fd_post = git_info(FOUNDATION_ROOT)
    cc_post = git_info(CC_ROOT)
    zero_writes_fd = (fd_pre["head"] == fd_post["head"]) and (fd_pre["porcelain"] == fd_post["porcelain"])
    zero_writes_cc = (cc_pre["head"] == cc_post["head"]) and (cc_pre["porcelain"] == cc_post["porcelain"])
    if not zero_writes_fd:
        raise RuntimeError("Detected unexpected write/mutation inside ../foundation!")
    if not zero_writes_cc:
        raise RuntimeError("Detected unexpected write/mutation inside ../coherence-compression!")

    total_elapsed = float(time.perf_counter() - t_start)

    # Strip per-fold seed lists from stored fold dicts? Keep summary counts cleanly so JSON is crisp & compact
    clean_folds = []
    for f in folds:
        cf = {k: v for k, v in f.items() if k != "used_seeds"}
        clean_folds.append(cf)

    payload: Dict[str, Any] = {
        "experiment": "EXP-NEXT-21",
        "conv_id": "CONV-027",
        "version": "1.0.1",
        "zero_nn_version": ZERO_NN_VERSION,
        "mode": "dry_run" if args.dry_run else "confirmatory",
        "mode_tag": mode_tag,
        "n_folds": n_folds,
        "workers": n_workers,
        "total_elapsed_s": total_elapsed,
        "provenance": {
            "platonic_manifolds_head_pre": pm_pre["head"],
            "platonic_manifolds_head_post": pm_post["head"],
            "git_dirty_pre": pm_pre["dirty"],
            "git_dirty_post": pm_post["dirty"],
            "foundation_head": fd_pre["head"],
            "coherence_compression_head": cc_pre["head"],
            "zero_writes_to_foundation": zero_writes_fd,
            "zero_writes_to_coherence_compression": zero_writes_cc,
            "sha256": sha_map,
        },
        "audit": {
            "ast_zero_argmax_and_purity": ast_audit,
            "zero_ml_imports": ml_audit,
            "seed_disjointness": seed_audit,
            "runtime_seed_coverage": {
                "n_expected_seeds": len(expected_seeds),
                "n_actual_seeds": len(actual_seeds),
                "n_rogue_seeds": len(rogue_seeds),
                "subset_ok": len(rogue_seeds) == 0,
            },
            "physical_invariants": {
                "min_f1_outer_in_use": min_outer_used_f1,
                "min_f3_outer_in_use": min_outer_used_f3,
                "max_f1_outer_drift": max_f1_outer_drift,
                "max_f1_self_norm_err": max_f1_self_err,
                "max_f3_cycle_outer_drift": max_f3_cycle_outer_drift,
                "max_f3_paging_outer_drift": max_f3_page_outer_drift,
                "max_f3_wire_drift": max_f3_wire_drift,
                "all_outer_drifts_zero": (
                    max_f1_outer_drift == 0.0
                    and max_f3_cycle_outer_drift == 0.0
                    and max_f3_page_outer_drift == 0.0
                    and max_f3_wire_drift == 0.0
                    and min_outer_used_f1 >= 1
                    and min_outer_used_f3 >= 1
                ),
            },
        },
        "holm3_iut": stats,
        "folds": clean_folds,
    }

    # Dynamic PII scrub before writing JSON
    raw_json = json.dumps(payload, indent=2, sort_keys=False)
    for needle in _runtime_pii_needles():
        if needle in raw_json:
            raise RuntimeError("PII / local path detected in output JSON payload!")

    if args.out:
        out_path = Path(args.out)
    elif args.dry_run:
        RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RECEIPTS_DIR / "exp_next_21_v101_dry_run.json"
    else:
        RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
        out_path = RESULTS_JSON

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(raw_json + "\n", encoding="utf-8")
    rel_label = str(out_path.relative_to(REPO_ROOT)) if out_path.is_relative_to(REPO_ROOT) else out_path.name
    print(
        f"[DONE] {mode_tag} ({n_folds} folds, {total_elapsed:.2f}s) -> {rel_label} | "
        f"Holm-3 IUT: {stats['n_pass']}/{stats['n_hypotheses']} | "
        f"Outer drifts zero: {payload['audit']['physical_invariants']['all_outer_drifts_zero']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
