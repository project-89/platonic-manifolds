#!/usr/bin/env python3
"""
EXP-NEXT-15 Process 2: Pure CPU Float64 Zero-NN Multi-Model Geometric Harvesting Benchmark
==========================================================================================
STRICT ZERO-ML-IMPORT, ZERO-NEURAL-NETWORK, ZERO-BACKPROP, ZERO-VERIFIER EVALUATION:
  - Runs strictly in float64 NumPy/SciPy + `zero_nn v0.10.0` + `tokenizers` + frozen
    `cc_dirjw_p05_80st_s911.npz` inside `platonic-manifolds/`.
  - Programmatically asserts ZERO ML framework imports (`torch`, `mlx`, `mlx_lm`,
    `transformers`, `sklearn`, `jax`, `tensorflow`).
  - Verifies cryptographic SHA-256 lock chain & exact cross-process parser parity with
    Process 1 (`0` discrepancies across all 1,350 raw LLM trace records).
  - Executes all 4 pre-registered Holm-3 families (12 directional hypotheses, exact 2^20
    paired Wilcoxon signed-rank tests + 10,000-resample bootstrap 95% CIs) and writes
    `../../results/exp_next_15_multimodel_harvesting_results.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
PLATONIC_ROOT = ROOT.parents[1]
if str(PLATONIC_ROOT) not in sys.path:
    sys.path.insert(0, str(PLATONIC_ROOT))

from zero_nn import (  # noqa: E402
    __version__ as ZERO_NN_VERSION,
    apply_subspace_factored_gauge_fold,
    discover_prose_gauge_operators,
    fit_abelian_step_bank,
    fit_abelian_torus_u1,
    harvest_multimodel_geometric_bundle,
    rollout_associative_step_chain,
    rollout_prose_subspace_fold,
    row_l2_normalize,
    score_donor_sector_coherence,
    select_multimodel_precision_fisher_schedule,
)
from zero_nn.multimodel_geometric_harvesting import _multistart_sphere_kmeans  # noqa: E402
from zero_nn.trace_manifold_transfer import _polar_orth_canonical  # noqa: E402

FORBIDDEN_ML_MODULES = (
    "torch",
    "torchvision",
    "mlx",
    "mlx_lm",
    "transformers",
    "sklearn",
    "jax",
    "tensorflow",
)

CACHE_DIR = ROOT / "cache"
PREREG_MD = ROOT / "PREREGISTRATION_EXP_NEXT_15_EXEC.md"
COLLECTOR_PY = ROOT / "collect_exp_next_15_traces.py"
HARV_MODULE_PY = PLATONIC_ROOT / "zero_nn" / "multimodel_geometric_harvesting.py"
CC_ATLAS_PATH = CACHE_DIR / "cc_dirjw_p05_80st_s911.npz"
GPT2_TOK_PATH = CACHE_DIR / "gpt2_tokenizer.json"
OUT_JSON_REAL = PLATONIC_ROOT / "results" / "exp_next_15_multimodel_harvesting_results.json"

# Pre-fixed hyperparameters (ZERO tuning on seed=15000)
FIBER_DIM = 24
CC_STEPS = 80
SHRINK_LAMBDA = 0.0
PRIOR_STRENGTH = 2.0
COH_POWER = 4.0
MIN_TAU = 0.01
FISHER_EPS_REG = 1.0
TOTAL_BUDGET_FAM4 = 270
WARM_PER_SECTOR_FAM4 = 15
SUPPORT_PRIOR_N = 40.0
H2C_PURITY_THRESH = 0.75
MIN_VALID_FOLDS_AUDIT = 15
PROSE_N_FOLDS = 20
PROSE_N_CLUSTERS = 20
PROSE_STREAM_LEN = 2400
PROSE_FILLER_FRAC = 0.90
PROSE_FILLER_JITTER = 0.03
PROSE_FIBER_DIM = 16
PROSE_CC_STEPS = 60
PROSE_MIN_DISP_FLOOR = 0.12

DONOR_NAMES = ["qwen3_4b", "phi4_mini", "gemma3_4b"]
D3_DIRS = ["North", "East", "South", "West"]

STEP_LINE_RE = re.compile(r"^\s*(?:[-*•#]+\s*)?(?:\*\*)?\s*step\s*(\d+)\b", flags=re.IGNORECASE)
FINAL_LINE_RE = re.compile(r"^\s*(?:[-*•#]+\s*)?(?:\*\*)?\s*final\b", flags=re.IGNORECASE)
D2_MOD13_RE = re.compile(r"\(?\s*(?:mod(?:ulo)?|%)\s*13\s*\)?", flags=re.IGNORECASE)
D2_INSTR_ECHO_RE = re.compile(
    r"\b(?:multiply\s+by|times\s+\d|add\s+\d|plus\s+\d|subtract\s+\d|minus\s+\d|"
    r"take\s+remainder|flip\s+sign|negate\s+then|so\s+-x)\b",
    flags=re.IGNORECASE,
)
D3_ECHO_PAREN_RE = re.compile(
    r"\([^)]*(?:up\s*/\s*down|down\s*/\s*up|north\s*/\s*south|east\s*/\s*west|"
    r"east\s+and\s+west|north\s+and\s+south|clockwise|counterclockwise)[^)]*\)",
    flags=re.IGNORECASE,
)
D3_SLASH_SIDE_RE = re.compile(r"\b(?:up|down)\s*/\s*(?:up|down)\b", flags=re.IGNORECASE)
D3_SLASH_DIR_RE = re.compile(r"\b(?:north|east|south|west)\s*/\s*(?:north|east|south|west)\b", flags=re.IGNORECASE)


def assert_zero_ml_imports() -> List[str]:
    found = [m for m in FORBIDDEN_ML_MODULES if m in sys.modules and sys.modules[m] is not None]
    assert not found, f"FORBIDDEN ML modules detected in Process 2: {found}"
    return found


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_rev_parse(repo_dir: Path, ref: str = "HEAD") -> str:
    return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", ref], text=True).strip()


def git_is_dirty(repo_dir: Path) -> bool:
    out = subprocess.check_output(["git", "-C", str(repo_dir), "status", "--porcelain"], text=True)
    return bool(out.strip())


def canonical_state_key(st: Any) -> Hashable:
    if isinstance(st, list):
        return tuple(st)
    return st


# ---------------------------------------------------------------------------
# Byte-Identical Pure-Regex Parser for Cross-Process Parity Verification
# ---------------------------------------------------------------------------
def parse_d1_state_from_line(line: str, cards: Sequence[str]) -> Optional[List[int]]:
    low = re.sub(r"[*`]+", "", line).lower()
    card_pat = "|".join(re.escape(c.lower()) for c in cards)
    card_lut = {c.lower(): ci for ci, c in enumerate(cards)}
    mL = list(re.finditer(rf"\bleft\s*(?:=|:|is|->|→|-)?\s*\b({card_pat})\b", low))
    mM = list(re.finditer(rf"\bmiddle\s*(?:=|:|is|->|→|-)?\s*\b({card_pat})\b", low))
    mR = list(re.finditer(rf"\bright\s*(?:=|:|is|->|→|-)?\s*\b({card_pat})\b", low))
    if mL and mM and mR:
        vals = [card_lut[mL[-1].group(1)], card_lut[mM[-1].group(1)], card_lut[mR[-1].group(1)]]
        if len(set(vals)) == 3:
            return vals
    return None


def parse_d2_int_from_line(line: str) -> Optional[int]:
    clean = re.sub(r"[*`]+", "", line)
    clean = clean.replace("−", "-").replace("–", "-")
    clean = re.sub(r"^\s*(?:[-*•#]+\s*)?(?:step\s*\d+|final(?:\s*value)?)\s*[:\-]\s*", "", clean, flags=re.IGNORECASE)
    clean = D2_MOD13_RE.sub(" ", clean)
    clean = re.sub(r"(^|[=≡→>:(,\s])-\s+(\d+)", r"\1-\2", clean)
    best_pos, best_sep_len = -1, 0
    for sep in ("=", "≡", "→", "->"):
        pos = clean.rfind(sep)
        if pos > best_pos:
            best_pos, best_sep_len = pos, len(sep)
    if best_pos >= 0:
        rhs = clean[best_pos + best_sep_len :]
        nums = [int(x) for x in re.findall(r"(?<![a-zA-Z0-9_])-?\d+", rhs)]
        valid = [v for v in nums if 0 <= v <= 12]
        if valid:
            return valid[-1]
        return None
    # Guard pure instruction-echo lines with no result separator (e.g. "Step 1: multiply by 2 then take remainder.")
    if D2_INSTR_ECHO_RE.search(clean):
        return None
    nums = [int(x) for x in re.findall(r"(?<![a-zA-Z0-9_])-?\d+", clean)]
    if nums:
        v = nums[-1]
        return v if 0 <= v <= 12 else None
    return None


def _extract_d3_from_segment(seg: str) -> Optional[List[str]]:
    clean = D3_SLASH_SIDE_RE.sub(" ", D3_SLASH_DIR_RE.sub(" ", seg))
    m_dir = list(re.finditer(r"\b(?:facing|direction)\s*(?:=|:|is|->|→|-)?\s*(north|east|south|west)\b", clean))
    m_side = list(re.finditer(r"\b(?:side|face)\s*(?:=|:|is|->|→|-)?\s*(?:face[\-\s]*)?(up|down)\b", clean))
    d_val = m_dir[-1].group(1) if m_dir else None
    s_val = m_side[-1].group(1) if m_side else None
    if d_val is None:
        all_d = list(re.finditer(r"\b(north|east|south|west)\b", clean))
        if all_d:
            d_val = all_d[-1].group(1)
    if s_val is None:
        all_s = list(re.finditer(r"\b(?:face[\-\s]*)?(up|down)\b", clean))
        if all_s:
            s_val = all_s[-1].group(1)
    if d_val is not None and s_val is not None:
        return [d_val.capitalize(), s_val]
    return None


def parse_d3_state_from_line(line: str) -> Optional[List[str]]:
    low = re.sub(r"[*`]+", "", line).lower()
    low = D3_ECHO_PAREN_RE.sub(" ", low)
    best_pos, best_len = -1, 0
    for sep in ("->", "→"):
        pos = low.rfind(sep)
        if pos > best_pos:
            best_pos, best_len = pos, len(sep)
    if best_pos >= 0:
        rhs_res = _extract_d3_from_segment(low[best_pos + best_len :])
        if rhs_res is not None:
            return rhs_res
    return _extract_d3_from_segment(low)


def reparse_raw_trace(prob: Dict[str, Any], raw_text: str) -> Tuple[List[Optional[Any]], Optional[Any]]:
    L = len(prob["ops"])
    dom = prob["domain"]

    def _parse_ln(ln: str) -> Optional[Any]:
        if dom == "d1_s3_slots":
            return parse_d1_state_from_line(ln, prob["cards"])
        if dom == "d2_aff_mod13":
            return parse_d2_int_from_line(ln)
        return parse_d3_state_from_line(ln)

    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    blocks: Dict[int, List[str]] = {k: [] for k in range(1, L + 1)}
    final_lines: List[str] = []
    cur_k: Optional[int] = None
    in_final = False
    for ln in lines:
        m_step = STEP_LINE_RE.match(ln)
        if m_step:
            k = int(m_step.group(1))
            if 1 <= k <= L:
                cur_k = k
                in_final = False
                blocks[k].append(ln)
                continue
        if FINAL_LINE_RE.match(ln) or re.search(r"\bfinal\s*[:=\-]", ln, flags=re.IGNORECASE):
            cur_k = None
            in_final = True
            final_lines.append(ln)
            continue
        if cur_k is not None:
            blocks[cur_k].append(ln)
        elif in_final:
            final_lines.append(ln)

    step_states: List[Optional[Any]] = [None] * L
    for k in range(1, L + 1):
        bl = blocks[k]
        if not bl:
            continue
        st = None
        for ln in reversed(bl):
            st = _parse_ln(ln)
            if st is not None:
                break
        if st is None and len(bl) > 1:
            st = _parse_ln(" ".join(bl))
        step_states[k - 1] = st

    explicit_final: Optional[Any] = None
    for ln in reversed(final_lines):
        st = _parse_ln(ln)
        if st is not None:
            explicit_final = st
            break
    if explicit_final is None and len(final_lines) > 1:
        explicit_final = _parse_ln(" ".join(final_lines))
    if step_states[-1] is None and explicit_final is not None:
        step_states[-1] = explicit_final
    parsed_final = explicit_final
    if parsed_final is None:
        for st in reversed(step_states):
            if st is not None:
                parsed_final = st
                break
    return step_states, parsed_final


# ---------------------------------------------------------------------------
# Exact 2^N Paired Wilcoxon Signed-Rank + Holm-Bonferroni & IUT Engine
# ---------------------------------------------------------------------------
def exact_paired_wilcoxon(x: Sequence[float], y: Sequence[float], seed: int = 15901) -> Dict[str, Any]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    diffs = xa - ya
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    wins = int(np.sum(diffs > 1e-12))
    losses = int(np.sum(diffs < -1e-12))
    ties = int(len(diffs) - wins - losses)

    nz = diffs[np.abs(diffs) > 1e-12]
    m = len(nz)
    if m == 0:
        p_two = 1.0
        w_plus = 0.0
        mean_w = 0.0
    else:
        assert m <= 24, f"Exact 2^m enumeration too large for m={m}"
        ranks = rankdata(np.round(np.abs(nz), 12), method="average").astype(np.float64)
        sum_ranks = float(np.sum(ranks))
        w_plus = float(np.sum(ranks[nz > 0]))
        mean_w = 0.5 * sum_ranks
        dev_obs = abs(w_plus - mean_w)
        total = 1 << m
        chunk = min(total, 1 << 16)
        ge_cnt = 0
        bit_shifts = np.arange(m, dtype=np.uint32)
        for start in range(0, total, chunk):
            end = min(total, start + chunk)
            idx = np.arange(start, end, dtype=np.uint32)[:, None]
            bits = ((idx >> bit_shifts[None, :]) & 1).astype(np.float64)
            w_vals = bits @ ranks
            ge_cnt += int(np.sum(np.abs(w_vals - mean_w) >= dev_obs - 1e-12))
        p_two = float(ge_cnt / float(total))

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, len(diffs), size=(10000, len(diffs)))
    boot_means = np.mean(diffs[boot_idx], axis=1)
    ci_lo, ci_hi = float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))
    return {
        "n_folds": int(len(diffs)),
        "mean_x": float(np.mean(xa)),
        "mean_y": float(np.mean(ya)),
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "p_raw": p_two,
        "favorable_direction": bool(m > 0 and mean_diff > 0.0 and w_plus > mean_w),
    }


def combine_iut(subtests: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    def _eff_p(rec: Dict[str, Any]) -> float:
        return float(rec["p_raw"]) if rec["favorable_direction"] else 1.0

    binding_name = max(subtests.keys(), key=lambda k: (_eff_p(subtests[k]), -float(subtests[k]["mean_diff"])))
    bind = subtests[binding_name]
    all_fav = all(bool(v["favorable_direction"]) for v in subtests.values())
    return {
        "binding_subtest": binding_name,
        "p_raw": float(bind["p_raw"]) if all_fav else 1.0,
        "favorable_direction": bool(all_fav),
        "mean_x": float(bind["mean_x"]),
        "mean_y": float(bind["mean_y"]),
        "mean_diff": float(bind["mean_diff"]),
        "ci95_lo": float(bind["ci95_lo"]),
        "ci95_hi": float(bind["ci95_hi"]),
        "wins": int(bind["wins"]),
        "ties": int(bind["ties"]),
        "losses": int(bind["losses"]),
        "subtests": subtests,
    }


def apply_holm_directional(family_dict: Dict[str, Dict[str, Any]], alpha: float = 0.05) -> Dict[str, Dict[str, Any]]:
    keys = list(family_dict.keys())
    m = len(keys)
    # Strict directional Holm: unfavorable direction receives effective p = 1.0 before Holm step-down
    eff_p = {k: (float(family_dict[k]["p_raw"]) if family_dict[k]["favorable_direction"] else 1.0) for k in keys}
    order = sorted(keys, key=lambda k: eff_p[k])
    running_max = 0.0
    p_holm_map: Dict[str, float] = {}
    for rank_idx, k in enumerate(order):
        adj = min(1.0, (m - rank_idx) * eff_p[k])
        running_max = max(running_max, adj)
        p_holm_map[k] = running_max
    out: Dict[str, Dict[str, Any]] = {}
    for k in keys:
        rec = dict(family_dict[k])
        rec["p_holm"] = float(p_holm_map[k])
        rec["passed"] = bool(rec["favorable_direction"] and rec["p_holm"] < alpha)
        out[k] = rec
    return out


# ---------------------------------------------------------------------------
# Frozen Pure-Physics CC_dirJW_p0.5 Text Embedder (Zero Neural Nets!)
# ---------------------------------------------------------------------------
def load_cc_embedder() -> Callable[[str], np.ndarray]:
    assert CC_ATLAS_PATH.exists(), f"Missing frozen CC atlas: {CC_ATLAS_PATH.name}"
    assert GPT2_TOK_PATH.exists(), f"Missing local GPT-2 tokenizer.json: {GPT2_TOK_PATH.name}"
    atlas = np.load(CC_ATLAS_PATH)
    Z64 = np.asarray(atlas["Z_concat"], dtype=np.float64)
    # Mean-center the frozen CC_dirJW_p0.5 atlas before unit-sphere projection (matches EXP-NEXT-13/14 BaseTextEncoder)
    Z_cc = row_l2_normalize(Z64 - np.mean(Z64, axis=0, keepdims=True))
    tok = Tokenizer.from_file(str(GPT2_TOK_PATH))
    cache: Dict[str, np.ndarray] = {}

    def embed_cc(txt: str) -> np.ndarray:
        if txt not in cache:
            ids = tok.encode(" " + txt).ids
            v = np.mean(Z_cc[ids], axis=0) if ids else Z_cc[0].copy()
            nrm = float(np.linalg.norm(v))
            cache[txt] = (v / max(nrm, 1e-12)).astype(np.float64)
        return cache[txt]

    return embed_cc


# ---------------------------------------------------------------------------
# Family 1: Zero-Backprop Raw-Prose Filler vs. Non-Abelian Operator Discovery
# ---------------------------------------------------------------------------
PROSE_S3_OPS = [
    ("the left and middle guests swiftly trade their tokens", 0),
    ("the middle and right guests quickly exchange their badges", 1),
    ("the first and last guests boldly swap across the table", 2),
    ("every guest passes one parcel clockwise around the circle", 3),
]
PROSE_S3_TEST_PARA = [
    ("left and middle companions trade tokens cleanly", 0),
    ("middle and right companions exchange badges promptly", 1),
    ("first and last companions swap across the long table", 2),
    ("each companion passes a parcel clockwise around the ring", 3),
]
PROSE_D4_OPS = [
    ("the brass dial turns ninety degrees clockwise to the right", 0),
    ("the wooden pointer rotates ninety degrees counterclockwise left", 1),
    ("the painted mirror flips horizontally between east and west", 2),
    ("the compass card inverts vertically between north and south", 3),
]
PROSE_D4_TEST_PARA = [
    ("golden gauge pivots a quarter turn clockwise rightward", 0),
    ("carved needle spins a quarter turn counterclockwise leftward", 1),
    ("silvered glass reverses laterally from east toward west", 2),
    ("magnetic card flips vertically across north and south", 3),
]
PROSE_FILLERS_TRAIN = [
    "autumn wind rustles dry maple leaves along the cobbled path",
    "an old cathedral bell tolls twice through the morning fog",
    "silver rain patters gently against the arched stained glass",
    "warm beeswax candles flicker quietly beside the oak bookshelf",
    "distant ocean waves roll slowly beneath a pale crescent moon",
    "a red fox pauses silently near the mossy stone bridge",
    "fresh roasted coffee aroma drifts across the sunny kitchen",
    "mountain streams sparkle brightly over smooth river pebbles",
    "soft jazz trumpet melodies float down the narrow alley",
    "violet dusk settles peacefully over the quiet botanical garden",
    "snowflakes gather softly along the wrought iron balcony rail",
    "golden lanterns sway lightly above the harbor wooden pier",
    "a lone swallow glides gracefully past the brick chimney",
    "crisp winter frost coats the pine needles before sunrise",
    "amber sunlight streams warmly across the woven wool rug",
    "distant thunder rumbles faintly behind the summer hills",
]
PROSE_FILLERS_TEST = [
    "copper kettles whistle merrily inside the bustling bakery",
    "painted sailboats bob lazily near the limestone cliff",
    "crickets chirp steadily beneath the wide willow canopy",
    "velvet curtains rustle slightly beside the marble staircase",
    "wildflowers bloom brightly along the dusty canyon trail",
    "steam trains chug rhythmically past the quiet orchard",
    "honeybees hum busily around the blooming lavender bush",
    "pewter mugs clink warmly across the crowded tavern",
    "paper kites climb steadily into the clear coastal breeze",
    "wooden shutters rattle faintly during the passing shower",
    "blue herons wade patiently through the shallow marsh",
    "fresh baked bread cools slowly on the cedar counter",
    "church spires gleam softly under the afternoon clouds",
    "small minnows dart quickly beneath the shadowed dock",
    "wool blankets fold neatly beside the crackling hearth",
    "brass pendulums swing evenly inside the tall cabinet",
]


def _prose_s3_apply(s: Tuple[int, int, int], m: int) -> Tuple[int, int, int]:
    a, b, c = s
    return [(b, a, c), (a, c, b), (c, b, a), (c, a, b)][m]


def _prose_d4_apply(s: Tuple[str, str], m: int) -> Tuple[str, str]:
    d, sd = s
    idx = D3_DIRS.index(d)
    osd = "down" if sd == "up" else "up"
    if m == 0:
        return (D3_DIRS[(idx + 1) % 4], sd)
    if m == 1:
        return (D3_DIRS[(idx - 1) % 4], sd)
    if m == 2:
        return ({"North": "North", "South": "South", "East": "West", "West": "East"}[d], osd)
    return ({"North": "South", "South": "North", "East": "East", "West": "West"}[d], osd)


def _haar_so(d: int, rng: np.random.Generator) -> np.ndarray:
    Q, R = np.linalg.qr(rng.standard_normal((d, d)))
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    return Q


def run_family1_raw_prose_discovery(embed_cc: Callable[[str], np.ndarray]) -> Dict[str, Any]:
    t0 = time.time()
    s3_states = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    d4_states = [(d, sd) for d in D3_DIRS for sd in ("up", "down")]

    # All-filler zero-FP safety guard
    rng_af = np.random.default_rng(15199)
    af_stream = []
    cur = s3_states[0]
    for _ in range(800):
        txt = PROSE_FILLERS_TRAIN[int(rng_af.integers(0, len(PROSE_FILLERS_TRAIN)))]
        nxt = s3_states[int(rng_af.integers(0, 6))] if rng_af.random() < PROSE_FILLER_JITTER else cur
        af_stream.append((txt, cur, nxt))
        cur = nxt
    af_pm = discover_prose_gauge_operators(
        af_stream, s3_states, embed_cc, n_clusters=16, fiber_dim=PROSE_FIBER_DIM,
        cc_steps=PROSE_CC_STEPS, min_disp_floor=PROSE_MIN_DISP_FLOOR, seed=15199
    )
    all_filler_fp = int(len(af_pm["operator_cluster_ids"]))

    fold_metrics: Dict[str, List[float]] = {
        k: [] for k in (
            "gated", "ungated", "abelian", "coupled", "order_shuf", "identity",
            "deep_gated", "deep_order_shuf", "deep_identity", "joint_o24_diag",
            "f1_min", "s3_f1", "d4_f1",
        )
    }
    max_orth_err = 0.0
    max_assoc_err = 0.0
    max_base_drift_gated = 0.0
    max_abelian_comm = 0.0
    joint_o24_drifts: List[float] = []
    s3_disp_ratios: List[float] = []
    d4_disp_ratios: List[float] = []

    specs = [
        ("s3", s3_states, PROSE_S3_OPS, PROSE_S3_TEST_PARA, _prose_s3_apply),
        ("d4", d4_states, PROSE_D4_OPS, PROSE_D4_TEST_PARA, _prose_d4_apply),
    ]

    for fold in range(PROSE_N_FOLDS):
        rng = np.random.default_rng(15100 + fold)
        counts = {k: 0 for k in ("gated", "ungated", "abelian", "coupled", "order_shuf", "identity", "joint_o24_diag")}
        deep_counts = {k: 0 for k in ("deep_gated", "deep_order_shuf", "deep_identity")}
        n_tot, n_deep = 0, 0
        f1s_fold: Dict[str, float] = {}

        for dom_tag, states, ops_tr, ops_para, apply_fn in specs:
            # 1. Build 90%-filler noisy raw-English prose stream (ZERO clause-type labels!)
            stream = []
            cur = states[0]
            for _ in range(PROSE_STREAM_LEN):
                if rng.random() < PROSE_FILLER_FRAC:
                    txt = PROSE_FILLERS_TRAIN[int(rng.integers(0, len(PROSE_FILLERS_TRAIN)))]
                    nxt = states[int(rng.integers(0, len(states)))] if rng.random() < PROSE_FILLER_JITTER else cur
                else:
                    txt, m = ops_tr[int(rng.integers(0, 4))]
                    nxt = apply_fn(cur, m)
                stream.append((txt, cur, nxt))
                cur = nxt

            pm = discover_prose_gauge_operators(
                stream, states, embed_cc, n_clusters=PROSE_N_CLUSTERS, fiber_dim=PROSE_FIBER_DIM,
                cc_steps=PROSE_CC_STEPS, min_disp_floor=PROSE_MIN_DISP_FLOOR, seed=15100 + fold * 13 + (0 if dom_tag == "s3" else 7)
            )
            disc = pm["stream_discovery"]
            max_orth_err = max(max_orth_err, float(pm["max_orth_err"]))

            op_cids = {pm["text_to_cluster"][t] for t, _ in ops_tr}
            disc_ops = pm["operator_cluster_ids"]
            tp = len(disc_ops & op_cids)
            fp = len(disc_ops - op_cids)
            fn = len(op_cids - disc_ops)
            f1s_fold[dom_tag] = float(2 * tp / max(2 * tp + fp + fn, 1))
            fil_cids = [c for c in range(pm["n_clusters"]) if c not in op_cids]
            disps = disc["disp_scores"]
            max_fil_d = max((disps[c] for c in fil_cids), default=1e-9)
            min_op_d = min((disps[c] for c in op_cids), default=0.0)
            ratio = float(min_op_d / max(max_fil_d, 1e-9))
            if dom_tag == "s3":
                s3_disp_ratios.append(ratio)
            else:
                d4_disp_ratios.append(ratio)

            Z_f = disc["fiber"]["Z_fiber"]
            s2i = disc["fiber"]["state_to_idx"]
            K_cl = pm["n_clusters"]
            D_f = Z_f.shape[1]
            I_f = np.eye(D_f, dtype=np.float64)

            # Build Abelian SO(2)^8 control on exact discovered action clusters (forward-transposed for column-vec fold)
            R_ab = np.broadcast_to(I_f, (K_cl, D_f, D_f)).copy()
            # Collect active transitions per discovered operator cluster
            active_cids = sorted(disc_ops)
            if active_cids:
                all_pairs_p, all_pairs_n, all_mids = [], [], []
                cid_to_loc = {c: i for i, c in enumerate(active_cids)}
                for txt, src, dst in stream:
                    cid = pm["text_to_cluster"][txt]
                    if cid in cid_to_loc:
                        all_pairs_p.append(Z_f[s2i[src]])
                        all_pairs_n.append(Z_f[s2i[dst]])
                        all_mids.append(cid_to_loc[cid])
                if all_pairs_p:
                    Zp_all = np.stack(all_pairs_p, axis=0)
                    Zn_all = np.stack(all_pairs_n, axis=0)
                    # Fit shared real-Schur Abelian basis on mean active moment (row-vec convention -> transpose for col-vec!)
                    M_mean = Zp_all.T @ Zn_all
                    R_ref = _polar_orth_canonical(M_mean)
                    # Extract shared orthogonal eigenbasis from R_ref + R_ref^T / real Schur via fit_abelian_torus_u1
                    from zero_nn.procrustes_gauge import real_schur_torus_basis
                    Q_schur = real_schur_torus_basis(R_ref)
                    for c_id, loc_i in cid_to_loc.items():
                        mask = [j for j, lm in enumerate(all_mids) if lm == loc_i]
                        if mask:
                            R_row_ab = fit_abelian_torus_u1(Zp_all[mask].T @ Zn_all[mask], Q_schur)
                            R_ab[c_id] = R_row_ab.T  # transpose to column-vector convention z_n = R @ z_p
                    for a in range(len(active_cids)):
                        for b in range(a + 1, len(active_cids)):
                            ca, cb = active_cids[a], active_cids[b]
                            max_abelian_comm = max(
                                max_abelian_comm,
                                float(np.linalg.norm(R_ab[ca] @ R_ab[cb] - R_ab[cb] @ R_ab[ca], ord="fro")),
                            )

            # Build isolated Exp 24A Thm 4b Coupled Base-Fiber Haar-mixing ablation (preserves group iso & R_bg = I)
            D_base = 8
            D_tot = D_base + D_f
            U_mix = _haar_so(D_tot, rng)
            I_tot = np.eye(D_tot, dtype=np.float64)
            R_coupled_tot = np.broadcast_to(I_tot, (K_cl, D_tot, D_tot)).copy()
            for c_id in active_cids:
                B_blk = np.eye(D_tot, dtype=np.float64)
                B_blk[D_base:, D_base:] = disc["R_gated"][c_id]
                R_coupled_tot[c_id] = U_mix @ B_blk @ U_mix.T

            # Build transparent data-fitted Joint O(24) Procrustes diagnostic (measures nonzero base drift!)
            # Fit joint O(24) on fixed radar + fiber pairs across stream
            b_train_pool = rng.standard_normal((24, D_base))
            b_train_pool /= np.linalg.norm(b_train_pool, axis=1, keepdims=True)
            R_joint_diag = np.broadcast_to(I_tot, (K_cl, D_tot, D_tot)).copy()
            cid_pairs_joint: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {c: [] for c in active_cids}
            for idx_t, (txt, src, dst) in enumerate(stream):
                cid = pm["text_to_cluster"][txt]
                if cid in cid_pairs_joint:
                    bv = b_train_pool[idx_t % 24]
                    jp = np.concatenate([bv, Z_f[s2i[src]]])
                    jn = np.concatenate([bv, Z_f[s2i[dst]]])
                    cid_pairs_joint[cid].append((jp, jn))
            for cid, plist in cid_pairs_joint.items():
                if plist:
                    Jp = np.stack([a for a, _ in plist], axis=0)
                    Jn = np.stack([b for _, b in plist], axis=0)
                    R_joint_diag[cid] = _polar_orth_canonical(Jn.T @ Jp)

            R_id = np.broadcast_to(I_f, (K_cl, D_f, D_f)).copy()

            # 2. Evaluate 10 strictly unseen paraphrased long-context stories (5 at T=512 m=5..10; 5 deep at T=1024 m=10..20)
            for s_idx in range(10):
                is_deep = s_idx >= 5
                T_len = 1024 if is_deep else 512
                m_ops = int(rng.integers(10, 21)) if is_deep else int(rng.integers(5, 11))
                st0 = states[int(rng.integers(0, len(states)))]
                b_radar = rng.standard_normal(D_base)
                b_radar /= np.linalg.norm(b_radar)
                act_positions = sorted(int(x) for x in rng.choice(T_len, size=m_ops, replace=False))
                act_pos_set = set(act_positions)
                act_seq = [ops_para[int(rng.integers(0, 4))] for _ in range(m_ops)]
                gt = st0
                for _, m_id in act_seq:
                    gt = apply_fn(gt, m_id)
                # Ensure shuffled active sequence differs in order (reversing or deranging)
                shuf_act = list(act_seq)
                rng.shuffle(shuf_act)
                if shuf_act == act_seq and len(set(m for _, m in act_seq)) >= 2:
                    shuf_act = list(reversed(act_seq))

                story, story_shuf = [], []
                ptr = 0
                for t in range(T_len):
                    if t in act_pos_set:
                        story.append(act_seq[ptr][0])
                        story_shuf.append(shuf_act[ptr][0])
                        ptr += 1
                    else:
                        ftxt = PROSE_FILLERS_TEST[int(rng.integers(0, len(PROSE_FILLERS_TEST)))]
                        story.append(ftxt)
                        story_shuf.append(ftxt)

                rg = rollout_prose_subspace_fold(b_radar, st0, story, pm, embed_cc)
                ru = rollout_prose_subspace_fold(b_radar, st0, story, pm, embed_cc, R_override=disc["R_raw"])
                ra = rollout_prose_subspace_fold(b_radar, st0, story, pm, embed_cc, R_override=R_ab)
                rs = rollout_prose_subspace_fold(b_radar, st0, story_shuf, pm, embed_cc)
                ri = rollout_prose_subspace_fold(b_radar, st0, story, pm, embed_cc, R_override=R_id)

                max_base_drift_gated = max(max_base_drift_gated, float(rg["base_drift"]))
                max_assoc_err = max(max_assoc_err, float(rg["associativity_err"]))

                # Coupled & Joint O(24) diagnostic rollouts on identical cluster sequence
                cids_seq = rg["cluster_sequence"]
                x0_tot = np.concatenate([b_radar, Z_f[s2i[st0]]])
                xc = x0_tot.copy()
                xj = x0_tot.copy()
                for cid in cids_seq:
                    xc = R_coupled_tot[cid] @ xc
                    xj = R_joint_diag[cid] @ xj
                coupled_base_ok = float(np.dot(xc[:D_base], b_radar)) > 0.90
                coupled_fib_ok = int(np.argmax(Z_f @ xc[D_base:])) == s2i[gt]
                joint_drift = float(np.linalg.norm(xj[:D_base] - b_radar))
                joint_o24_drifts.append(joint_drift)
                joint_ok = (float(np.dot(xj[:D_base], b_radar)) > 0.90) and (int(np.argmax(Z_f @ xj[D_base:])) == s2i[gt])

                g_ok = (rg["base_drift"] < 1e-12) and (int(np.argmax(Z_f @ rg["fiber_final"])) == s2i[gt])
                u_ok = int(np.argmax(Z_f @ ru["fiber_final"])) == s2i[gt]
                a_ok = int(np.argmax(Z_f @ ra["fiber_final"])) == s2i[gt]
                s_ok = int(np.argmax(Z_f @ rs["fiber_final"])) == s2i[gt]
                i_ok = int(np.argmax(Z_f @ ri["fiber_final"])) == s2i[gt]

                n_tot += 1
                counts["gated"] += int(g_ok)
                counts["ungated"] += int(u_ok)
                counts["abelian"] += int(a_ok)
                counts["coupled"] += int(coupled_base_ok and coupled_fib_ok)
                counts["order_shuf"] += int(s_ok)
                counts["identity"] += int(i_ok)
                counts["joint_o24_diag"] += int(joint_ok)
                if is_deep:
                    n_deep += 1
                    deep_counts["deep_gated"] += int(g_ok)
                    deep_counts["deep_order_shuf"] += int(s_ok)
                    deep_counts["deep_identity"] += int(i_ok)

        for k, v in counts.items():
            fold_metrics[k].append(float(v / max(n_tot, 1)))
        for k, v in deep_counts.items():
            fold_metrics[k].append(float(v / max(n_deep, 1)))
        fold_metrics["s3_f1"].append(f1s_fold["s3"])
        fold_metrics["d4_f1"].append(f1s_fold["d4"])
        fold_metrics["f1_min"].append(min(f1s_fold["s3"], f1s_fold["d4"]))

    min_fold_f1 = float(min(fold_metrics["f1_min"]))
    h1a_w = exact_paired_wilcoxon(fold_metrics["gated"], fold_metrics["ungated"], seed=15101)
    h1a_w["min_fold_op_f1"] = min_fold_f1
    h1a_w["f1_gate_ge_095"] = bool(min_fold_f1 >= 0.95)
    h1a_w["favorable_direction"] = bool(h1a_w["favorable_direction"] and h1a_w["f1_gate_ge_095"])

    h1b = combine_iut({
        "vs_abelian": exact_paired_wilcoxon(fold_metrics["gated"], fold_metrics["abelian"], seed=15102),
        "vs_coupled_thm4b": exact_paired_wilcoxon(fold_metrics["gated"], fold_metrics["coupled"], seed=15103),
    })
    h1c = combine_iut({
        "deep_vs_order_shuffled": exact_paired_wilcoxon(fold_metrics["deep_gated"], fold_metrics["deep_order_shuf"], seed=15104),
        "deep_vs_identity": exact_paired_wilcoxon(fold_metrics["deep_gated"], fold_metrics["deep_identity"], seed=15105),
    })
    holm3 = apply_holm_directional({
        "H1a_prose_gated_vs_ungated_and_f1": h1a_w,
        "H1b_prose_gated_vs_abelian_and_coupled_IUT": h1b,
        "H1c_prose_deep_vs_order_shuffled_and_identity_IUT": h1c,
    })

    return {
        "wall_s": round(time.time() - t0, 2),
        "n_folds": PROSE_N_FOLDS,
        "n_unseen_stories_total": PROSE_N_FOLDS * 20,
        "all_filler_fp": all_filler_fp,
        "min_fold_op_f1": min_fold_f1,
        "mean_s3_f1": float(np.mean(fold_metrics["s3_f1"])),
        "mean_d4_f1": float(np.mean(fold_metrics["d4_f1"])),
        "mean_s3_disp_gap_ratio": float(np.mean(s3_disp_ratios)),
        "mean_d4_disp_gap_ratio": float(np.mean(d4_disp_ratios)),
        "means": {k: float(np.mean(v)) for k, v in fold_metrics.items()},
        "invariants": {
            "max_orth_err": float(max_orth_err),
            "max_assoc_err": float(max_assoc_err),
            "max_base_drift_gated": float(max_base_drift_gated),
            "max_abelian_comm": float(max_abelian_comm),
            "joint_o24_diag_mean_base_drift": float(np.mean(joint_o24_drifts)),
            "joint_o24_diag_max_base_drift": float(np.max(joint_o24_drifts)),
        },
        "holm3": holm3,
    }


# ---------------------------------------------------------------------------
# Helpers for Unsupervised Routing & Bundle Evaluation on Real Traces
# ---------------------------------------------------------------------------
def build_unsupervised_routing(
    train_probs: Sequence[Dict[str, Any]],
    test_probs: Sequence[Dict[str, Any]],
    embed_cc: Callable[[str], np.ndarray],
) -> Dict[str, Any]:
    """
    100% UNSUPERVISED prompt-sector (K=3) and per-sector move (M=4) clustering fitted
    STRICTLY on `train` texts via frozen `CC_dirJW_p0.5` atlas (ZERO domain or op labels!).
    """
    E_tr = np.stack([embed_cc(p["prompt"]) for p in train_probs], axis=0)
    E_te = np.stack([embed_cc(p["prompt"]) for p in test_probs], axis=0)
    # Train-only 32D PCA projection on frozen CC_dirJW_p0.5 embeddings (zero test leakage, matches EXP-NEXT-13/14)
    pca_mean = np.mean(E_tr, axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(E_tr - pca_mean, full_matrices=False)
    pca_proj = Vt[:32].T
    X_tr = row_l2_normalize((E_tr - pca_mean) @ pca_proj)
    X_te = row_l2_normalize((E_te - pca_mean) @ pca_proj)
    sec_cents, tr_sec = _multistart_sphere_kmeans(X_tr, n_clusters=3, n_restarts=24, n_iter=40, base_seed=15201)
    te_sec = np.argmax(X_te @ sec_cents.T, axis=1).astype(np.int64)

    pid_to_sec: Dict[int, int] = {}
    for p, s in zip(train_probs, tr_sec.tolist()):
        pid_to_sec[p["problem_id"]] = int(s)
    for p, s in zip(test_probs, te_sec.tolist()):
        pid_to_sec[p["problem_id"]] = int(s)

    # Unsupervised move clustering (M=4) per sector on unique train step_norm_texts
    move_cents: Dict[int, np.ndarray] = {}
    for s in range(3):
        uniq_txts = list(dict.fromkeys(
            t for p in train_probs if pid_to_sec[p["problem_id"]] == s for t in p["step_norm_texts"]
        ))
        Xm = np.stack([embed_cc(t) for t in uniq_txts], axis=0)
        mc, _ = _multistart_sphere_kmeans(Xm, n_clusters=4, n_restarts=24, n_iter=40, base_seed=15250 + 19 * s)
        move_cents[s] = mc

    pid_to_moves: Dict[int, List[int]] = {}
    for p in list(train_probs) + list(test_probs):
        s = pid_to_sec[p["problem_id"]]
        mc = move_cents[s]
        mids = [int(np.argmax(embed_cc(t) @ mc.T)) for t in p["step_norm_texts"]]
        pid_to_moves[p["problem_id"]] = mids

    # Post-hoc audit diagnostics ONLY (never fed to student!)
    def _purity(probs: Sequence[Dict[str, Any]]) -> Tuple[float, Dict[int, str]]:
        sec_dom: Dict[int, str] = {}
        ok = 0
        for s in range(3):
            cnt = Counter(p["domain"] for p in probs if pid_to_sec[p["problem_id"]] == s)
            if cnt:
                top_d, top_c = cnt.most_common(1)[0]
                sec_dom[s] = top_d
                ok += top_c
        return float(ok / max(len(probs), 1)), sec_dom

    tr_sec_pur, sec_to_dom = _purity(train_probs)
    te_sec_pur, _ = _purity(test_probs)

    # Check move cluster consistency between train and unseen test paraphrases
    tr_move_pur, te_move_pur = [], []
    for s in range(3):
        m_to_op: Dict[int, str] = {}
        tr_ok, tr_tot = 0, 0
        for mid in range(4):
            cnt = Counter(
                op for p in train_probs if pid_to_sec[p["problem_id"]] == s
                for op, m_i in zip(p["ops"], pid_to_moves[p["problem_id"]]) if m_i == mid
            )
            if cnt:
                top_op, top_c = cnt.most_common(1)[0]
                m_to_op[mid] = top_op
                tr_ok += top_c
                tr_tot += sum(cnt.values())
        tr_move_pur.append(float(tr_ok / max(tr_tot, 1)))
        te_ok, te_tot = 0, 0
        for p in test_probs:
            if pid_to_sec[p["problem_id"]] == s:
                for op, m_i in zip(p["ops"], pid_to_moves[p["problem_id"]]):
                    te_tot += 1
                    if m_to_op.get(m_i) == op:
                        te_ok += 1
        te_move_pur.append(float(te_ok / max(te_tot, 1)))

    return {
        "X_train": X_tr,
        "X_test": X_te,
        "sector_centroids": sec_cents,
        "train_sector_ids": tr_sec,
        "test_sector_ids": te_sec,
        "pid_to_sec": pid_to_sec,
        "pid_to_moves": pid_to_moves,
        "audit_diagnostics": {
            "train_sector_purity": tr_sec_pur,
            "test_sector_purity": te_sec_pur,
            "sector_to_majority_domain": {str(k): v for k, v in sec_to_dom.items()},
            "train_move_purity_by_sector": tr_move_pur,
            "test_paraphrase_move_purity_by_sector": te_move_pur,
        },
    }


def extract_donor_observables(
    probs_sub: Sequence[Dict[str, Any]],
    traces_by_pid: Dict[int, Dict[str, Any]],
    pid_to_sec: Dict[int, int],
    pid_to_moves: Dict[int, List[int]],
) -> Dict[str, Any]:
    """Extract zero-label 1-step transitions, 2-step paths, empirical closed loops, and expected steps."""
    transitions: List[Tuple[int, int, Hashable, Hashable]] = []
    trans_truth: List[bool] = []
    paths2: List[Tuple[int, int, int, Hashable, Hashable]] = []
    loops: List[Tuple[int, List[int], Hashable]] = []
    exp_steps = [0, 0, 0]
    init_syms: Dict[int, set] = {0: set(), 1: set(), 2: set()}

    for p in probs_sub:
        pid = p["problem_id"]
        s = pid_to_sec[pid]
        mids = pid_to_moves[pid]
        rec = traces_by_pid[pid]
        s0 = canonical_state_key(p["gt_states"][0])
        init_syms[s].add(s0)
        exp_steps[s] += len(mids)
        seq = [s0] + [canonical_state_key(x) if x is not None else None for x in rec["parsed_step_states"]]
        st_corr = rec["step_transition_correct"]
        for k, mid in enumerate(mids):
            sp, sn = seq[k], seq[k + 1]
            if sp is not None and sn is not None:
                transitions.append((s, mid, sp, sn))
                trans_truth.append(bool(st_corr[k]))
        for k in range(len(mids) - 1):
            if seq[k] is not None and seq[k + 2] is not None:
                paths2.append((s, mids[k], mids[k + 1], seq[k], seq[k + 2]))
        seen: Dict[Hashable, int] = {}
        for k, st in enumerate(seq):
            if st is None:
                continue
            if st in seen and k - seen[st] >= 2:
                loops.append((s, [mids[j] for j in range(seen[st], k)], st))
            seen[st] = k

    return {
        "transitions": transitions,
        "trans_truth": trans_truth,
        "paths_2step": paths2,
        "closed_loops": loops,
        "expected_steps": exp_steps,
        "init_symbols": {s: list(v) for s, v in init_syms.items()},
    }


def evaluate_bundle_on_test(
    bundle: Dict[str, Any],
    test_probs: Sequence[Dict[str, Any]],
    X_test: np.ndarray,
    pid_to_sec: Dict[int, int],
    pid_to_moves: Dict[int, List[int]],
    shuffle_steps_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate a pure-physics Zero-NN Fiber Bundle on all 180 test prompts (20 disjoint folds)."""
    bank = bundle["bank"]
    fibers = bundle["sector_fibers"]
    rng = np.random.default_rng(shuffle_steps_seed) if shuffle_steps_seed is not None else None

    fold_hits: Dict[int, List[float]] = {f: [] for f in range(20)}
    dom_hits: Dict[str, List[float]] = {"d1_s3_slots": [], "d2_aff_mod13": [], "d3_dihedral_d4": []}
    max_assoc_err = 0.0
    n_cand_oov = 0

    for idx_p, p in enumerate(test_probs):
        pid = p["problem_id"]
        s = pid_to_sec[pid]
        b_vec = X_test[idx_p]
        mids = list(pid_to_moves[pid])
        if rng is not None and len(mids) >= 2:
            orig = list(mids)
            rng.shuffle(mids)
            if mids == orig and len(set(orig)) >= 2:
                mids = list(reversed(orig))
        f_info = fibers[s]
        Z_f = f_info["Z_fiber"]
        s2i = f_info["state_to_idx"]
        s0 = canonical_state_key(p["gt_states"][0])

        if s0 in s2i:
            ro = rollout_associative_step_chain(Z_f[s2i[s0]], mids, bank, base_vec=b_vec)
            assert ro["chosen_sectors"][0] == s
            z_fin = ro["z_final"]
            max_assoc_err = max(max_assoc_err, float(ro["associativity_err"]))
            scores = []
            for cand in p["candidates"]:
                ck = canonical_state_key(cand)
                if ck in s2i:
                    scores.append(float(Z_f[s2i[ck]] @ z_fin))
                else:
                    n_cand_oov += 1
                    scores.append(-1e9)
            arr = np.asarray(scores, dtype=np.float64)
            mx = float(np.max(arr))
            tied = np.where(arr >= mx - 1e-12)[0]
            hit = (1.0 / float(len(tied))) if int(p["gt_cand_idx"]) in tied else 0.0
        else:
            n_cand_oov += 1
            hit = 1.0 / 6.0

        fold_hits[p["fold_id"]].append(hit)
        dom_hits[p["domain"]].append(hit)

    fold_accs = [float(np.mean(fold_hits[f])) for f in range(20)]
    return {
        "overall_acc": float(np.mean(fold_accs)),
        "fold_accs": fold_accs,
        "d1_acc": float(np.mean(dom_hits["d1_s3_slots"])),
        "d2_acc": float(np.mean(dom_hits["d2_aff_mod13"])),
        "d3_acc": float(np.mean(dom_hits["d3_dihedral_d4"])),
        "max_assoc_err": float(max_assoc_err),
        "test_cand_oov": int(n_cand_oov),
    }


def evaluate_teacher_mc6_and_em(
    test_probs: Sequence[Dict[str, Any]],
    traces_by_pid: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    mc6_folds: Dict[int, List[float]] = {f: [] for f in range(20)}
    em_folds: Dict[int, List[float]] = {f: [] for f in range(20)}
    dom_mc6: Dict[str, List[float]] = {"d1_s3_slots": [], "d2_aff_mod13": [], "d3_dihedral_d4": []}
    dom_em: Dict[str, List[float]] = {"d1_s3_slots": [], "d2_aff_mod13": [], "d3_dihedral_d4": []}
    n_ooc = 0
    for p in test_probs:
        rec = traces_by_pid[p["problem_id"]]
        pf = rec["parsed_final_state"]
        em_hit = 1.0 if (pf == p["gt_final"]) else 0.0
        if pf is not None and pf in p["candidates"]:
            mc6_hit = em_hit
        else:
            n_ooc += 1
            mc6_hit = 1.0 / 6.0
        mc6_folds[p["fold_id"]].append(mc6_hit)
        em_folds[p["fold_id"]].append(em_hit)
        dom_mc6[p["domain"]].append(mc6_hit)
        dom_em[p["domain"]].append(em_hit)
    return {
        "mc6_acc": float(np.mean([np.mean(mc6_folds[f]) for f in range(20)])),
        "mc6_fold_accs": [float(np.mean(mc6_folds[f])) for f in range(20)],
        "mc6_d1": float(np.mean(dom_mc6["d1_s3_slots"])),
        "mc6_d2": float(np.mean(dom_mc6["d2_aff_mod13"])),
        "mc6_d3": float(np.mean(dom_mc6["d3_dihedral_d4"])),
        "em_acc": float(np.mean([np.mean(em_folds[f]) for f in range(20)])),
        "em_d1": float(np.mean(dom_em["d1_s3_slots"])),
        "em_d2": float(np.mean(dom_em["d2_aff_mod13"])),
        "em_d3": float(np.mean(dom_em["d3_dihedral_d4"])),
        "n_ooc_or_unparsed": int(n_ooc),
    }


def compute_bundle_footprint_kb(bundle: Dict[str, Any]) -> float:
    n_bytes = int(bundle["bank"]["R_sectors"].nbytes + bundle["bank"]["centroids"].nbytes)
    for f_info in bundle["sector_fibers"].values():
        n_bytes += int(f_info["Z_fiber"].nbytes)
    return float(n_bytes / 1024.0)


# ---------------------------------------------------------------------------
# Family 2: Single-Pass Zero-Label Multi-Model Tomography & Loop Holonomy
# ---------------------------------------------------------------------------
def run_family2_multimodel_tomography(
    train_probs: Sequence[Dict[str, Any]],
    traces_by_donor: Dict[str, Dict[int, Dict[str, Any]]],
    pid_to_sec: Dict[int, int],
    pid_to_moves: Dict[int, List[int]],
) -> Dict[str, Any]:
    t0 = time.time()

    # Constant-collapse control verification (must be gated to 0.0!)
    const_tr = [(s, m, "CONST", "CONST") for s in range(3) for m in range(4) for _ in range(30)]
    const_sc = score_donor_sector_coherence(const_tr, n_sectors=3, n_moves=4, expected_steps_by_sector=[120, 120, 120], seed=15299)
    const_max_score = float(np.max(const_sc["sector_coherence_scores"]))

    # Strictly OOF across 20 disjoint train folds (ZERO empty-fold imputation!)
    h2a_win_acc, h2a_worst_acc, h2a_mean_acc = [], [], []
    h2b_p2_top: List[Optional[float]] = []
    h2b_p2_bot: List[Optional[float]] = []
    h2b_lcos_top: List[Optional[float]] = []
    h2b_lcos_bot: List[Optional[float]] = []
    h2b_hol_top: List[Optional[float]] = []
    h2b_hol_bot: List[Optional[float]] = []
    h2b_loops_counts = []
    h2c_err_incons: Dict[str, List[Optional[float]]] = {dn: [] for dn in DONOR_NAMES}
    h2c_err_cons: Dict[str, List[Optional[float]]] = {dn: [] for dn in DONOR_NAMES}
    h2c_counts: Dict[str, Dict[str, int]] = {dn: {"incons": 0, "cons": 0, "sing": 0} for dn in DONOR_NAMES}

    for f in range(20):
        tr_oof = [p for p in train_probs if p["train_fold_id"] != f]
        tr_held = [p for p in train_probs if p["train_fold_id"] == f]

        # Fit scores & O(24) operators strictly on train \ f (ZERO labels!)
        oof_scores: Dict[str, Dict[str, Any]] = {}
        oof_bundles: Dict[str, Dict[str, Any]] = {}
        held_obs: Dict[str, Dict[str, Any]] = {}
        for d_i, dn in enumerate(DONOR_NAMES):
            obs_in = extract_donor_observables(tr_oof, traces_by_donor[dn], pid_to_sec, pid_to_moves)
            obs_out = extract_donor_observables(tr_held, traces_by_donor[dn], pid_to_sec, pid_to_moves)
            held_obs[dn] = obs_out
            harv_d = harvest_multimodel_geometric_bundle(
                {dn: obs_in["transitions"]},
                n_sectors=3,
                n_moves=4,
                expected_steps_by_sector=obs_in["expected_steps"],
                donor_paths_2step={dn: obs_in["paths_2step"]},
                donor_closed_loops={dn: obs_in["closed_loops"]},
                sector_init_symbols=obs_in["init_symbols"],
                fiber_dim=FIBER_DIM,
                cc_steps=60,
                prior_strength=PRIOR_STRENGTH,
                power=COH_POWER,
                min_tau=MIN_TAU,
                seed=15200 + 31 * f + 7 * d_i,
            )
            oof_scores[dn] = harv_d["donor_scores"][dn]
            oof_bundles[dn] = harv_d["winner_bundle"]

            # H2c: strictly out-of-fold step error enrichment per company (0 extra draws, ZERO empty-fold imputation!)
            # Uses OOF high-purity bidirectional modal agreement (>= H2C_PURITY_THRESH = 0.75 with support >= 2 in
            # at least one direction, and no present direction contradicting < 0.75).
            ref_tr = obs_in["transitions"]
            ms_cnt: Dict[Tuple[int, int, Hashable], Counter] = {}
            md_cnt: Dict[Tuple[int, int, Hashable], Counter] = {}
            for s_i, m_i, src, dst in ref_tr:
                ms_cnt.setdefault((s_i, m_i, src), Counter())[dst] += 1
                md_cnt.setdefault((s_i, m_i, dst), Counter())[src] += 1
            in_errs, co_errs = [], []
            for (s_i, m_i, src, dst), is_ok in zip(obs_out["transitions"], obs_out["trans_truth"]):
                c_fwd = ms_cnt.get((s_i, m_i, src))
                c_bwd = md_cnt.get((s_i, m_i, dst))
                n_fwd = sum(c_fwd.values()) if c_fwd is not None else 0
                n_bwd = sum(c_bwd.values()) if c_bwd is not None else 0
                if n_fwd < 2 and n_bwd < 2:
                    h2c_counts[dn]["sing"] += 1
                    continue
                fwd_ok = (n_fwd == 0) or (
                    (float(c_fwd[dst]) / float(n_fwd) >= H2C_PURITY_THRESH) if n_fwd >= 2 else (c_fwd[dst] == 1)
                )
                bwd_ok = (n_bwd == 0) or (
                    (float(c_bwd[src]) / float(n_bwd) >= H2C_PURITY_THRESH) if n_bwd >= 2 else (c_bwd[src] == 1)
                )
                if fwd_ok and bwd_ok:
                    co_errs.append(0.0 if is_ok else 1.0)
                    h2c_counts[dn]["cons"] += 1
                else:
                    in_errs.append(0.0 if is_ok else 1.0)
                    h2c_counts[dn]["incons"] += 1
            h2c_err_incons[dn].append(float(np.mean(in_errs)) if in_errs else None)
            h2c_err_cons[dn].append(float(np.mean(co_errs)) if co_errs else None)

        # H2a: On disjoint held-out fold f, true 1-step accuracy of unsupervised winner vs worst & mean
        # Uses exact same 3-tuple tie-break (coherence_score, raw_equiv, n_transitions) as harvest_multimodel_geometric_bundle
        w_accs_s, l_accs_s, m_accs_s = [], [], []
        for s in range(3):
            ranked = sorted(
                DONOR_NAMES,
                key=lambda dn: (
                    float(oof_scores[dn]["sector_coherence_scores"][s]),
                    float(oof_scores[dn]["sector_raw_equiv"][s]),
                    int(oof_scores[dn]["sector_details"][s]["n_transitions"]),
                ),
                reverse=True,
            )
            w_dn, l_dn = ranked[0], ranked[-1]
            acc_d = {}
            for dn in DONOR_NAMES:
                vals = [1.0 if ok else 0.0 for (sec, _, _, _), ok in zip(held_obs[dn]["transitions"], held_obs[dn]["trans_truth"]) if sec == s]
                acc_d[dn] = float(np.mean(vals)) if vals else 0.0
            w_accs_s.append(acc_d[w_dn])
            l_accs_s.append(acc_d[l_dn])
            m_accs_s.append(float(np.mean(list(acc_d.values()))))
        h2a_win_acc.append(float(np.mean(w_accs_s)))
        h2a_worst_acc.append(float(np.mean(l_accs_s)))
        h2a_mean_acc.append(float(np.mean(m_accs_s)))

        # H2b: Rank all 9 (donor, sector) cells strictly on train \ f -> evaluate 2-step & loop closure on fold f
        cells = [
            (
                dn,
                s,
                float(oof_scores[dn]["sector_coherence_scores"][s]),
                float(oof_scores[dn]["sector_raw_equiv"][s]),
            )
            for dn in DONOR_NAMES
            for s in range(3)
        ]
        cells.sort(key=lambda x: (x[2], x[3]), reverse=True)
        top3, bot3 = cells[:3], cells[-3:]

        def _eval_cells_oof(
            cell_list: Sequence[Tuple[str, int, float, float]]
        ) -> Tuple[Optional[float], Optional[float], Optional[float], int]:
            p2_hits, lcos_vals, lerr_vals = [], [], []
            for dn, s, _, _ in cell_list:
                f_info = oof_bundles[dn]["sector_fibers"][s]
                Z_f = f_info["Z_fiber"]
                s2i = f_info["state_to_idx"]
                R_s = oof_bundles[dn]["bank"]["R_sectors"][s]
                for sec, m1, m2, st0, st2 in held_obs[dn]["paths_2step"]:
                    if sec == s and st0 in s2i and st2 in s2i:
                        z_pred = (Z_f[s2i[st0]] @ R_s[m1]) @ R_s[m2]
                        sc_arr = Z_f @ z_pred
                        mx = float(np.max(sc_arr))
                        tied = np.where(sc_arr >= mx - 1e-12)[0]
                        p2_hits.append((1.0 / float(len(tied))) if s2i[st2] in tied else 0.0)
                for sec, mseq, st_anc in held_obs[dn]["closed_loops"]:
                    if sec == s and st_anc in s2i:
                        z0 = Z_f[s2i[st_anc]]
                        z_cur = z0.copy()
                        for m in mseq:
                            z_cur = z_cur @ R_s[m]
                        lerr_vals.append(float(np.linalg.norm(z_cur - z0)))
                        lcos_vals.append(float(max(0.0, np.dot(z_cur, z0))))
            return (
                float(np.mean(p2_hits)) if p2_hits else None,
                float(np.mean(lcos_vals)) if lcos_vals else None,
                float(np.mean(lerr_vals)) if lerr_vals else None,
                len(lcos_vals),
            )

        p2_t, lc_t, le_t, nl_t = _eval_cells_oof(top3)
        p2_b, lc_b, le_b, nl_b = _eval_cells_oof(bot3)
        h2b_p2_top.append(p2_t)
        h2b_p2_bot.append(p2_b)
        h2b_lcos_top.append(lc_t)
        h2b_lcos_bot.append(lc_b)
        h2b_hol_top.append(le_t)
        h2b_hol_bot.append(le_b)
        h2b_loops_counts.append({"fold": f, "n_top_loops": nl_t, "n_bot_loops": nl_b})

    def _paired_valid(xs: Sequence[Optional[float]], ys: Sequence[Optional[float]], seed_w: int) -> Dict[str, Any]:
        pairs = [(float(a), float(b)) for a, b in zip(xs, ys) if a is not None and b is not None]
        if not pairs:
            return {
                "n_folds": 0, "mean_x": 0.0, "mean_y": 0.0, "mean_diff": 0.0, "std_diff": 0.0,
                "ci95_lo": 0.0, "ci95_hi": 0.0, "wins": 0, "ties": 0, "losses": 0,
                "p_raw": 1.0, "favorable_direction": False,
            }
        return exact_paired_wilcoxon([p[0] for p in pairs], [p[1] for p in pairs], seed=seed_w)

    h2a = combine_iut({
        "winner_vs_worst": exact_paired_wilcoxon(h2a_win_acc, h2a_worst_acc, seed=15201),
        "winner_vs_3donor_mean": exact_paired_wilcoxon(h2a_win_acc, h2a_mean_acc, seed=15202),
    })
    h2b_p2_w = _paired_valid(h2b_p2_top, h2b_p2_bot, seed_w=15203)
    h2b_lc_w = _paired_valid(h2b_lcos_top, h2b_lcos_bot, seed_w=15204)
    h2b = combine_iut({
        "oof_2step_top3_vs_bot3": h2b_p2_w,
        "oof_loop_closure_cos_top3_vs_bot3": h2b_lc_w,
    })
    h2c_sub = {
        f"err_enrichment_{dn}": _paired_valid(h2c_err_incons[dn], h2c_err_cons[dn], seed_w=15210 + i)
        for i, dn in enumerate(DONOR_NAMES)
    }
    h2c = combine_iut(h2c_sub)
    holm3 = apply_holm_directional({
        "H2a_oof_winner_beats_worst_and_mean_true_step_acc_IUT": h2a,
        "H2b_oof_loop_holonomy_and_2step_separate_top_vs_bottom_cells_IUT": h2b,
        "H2c_oof_multimodel_step_error_enrichment_all3_companies_IUT": h2c,
    })

    hol_top_valid = [x for x in h2b_hol_top if x is not None]
    hol_bot_valid = [x for x in h2b_hol_bot if x is not None]
    valid_folds_audit = {
        "h2b_p2_valid_folds": int(h2b_p2_w["n_folds"]),
        "h2b_loops_valid_folds": int(h2b_lc_w["n_folds"]),
        **{f"h2c_{dn}_valid_folds": int(h2c_sub[f"err_enrichment_{dn}"]["n_folds"]) for dn in DONOR_NAMES},
    }

    return {
        "wall_s": round(time.time() - t0, 2),
        "constant_collapse_max_coherence": const_max_score,
        "h2c_purity_threshold": H2C_PURITY_THRESH,
        "h2b_mean_loop_holonomy_err_top3": float(np.mean(hol_top_valid)) if hol_top_valid else 2.0,
        "h2b_mean_loop_holonomy_err_bot3": float(np.mean(hol_bot_valid)) if hol_bot_valid else 2.0,
        "h2b_min_loops_top3": int(min(x["n_top_loops"] for x in h2b_loops_counts)),
        "h2b_min_loops_bot3": int(min(x["n_bot_loops"] for x in h2b_loops_counts)),
        "valid_folds_coverage": valid_folds_audit,
        "min_valid_folds_across_fam2": int(min(valid_folds_audit.values())),
        "h2c_partition_counts": h2c_counts,
        "holm3": holm3,
    }


# ---------------------------------------------------------------------------
# Family 3: Unsupervised Cross-Company Multi-Model Geometric Harvesting
# ---------------------------------------------------------------------------
def run_family3_multimodel_harvesting(
    train_probs: Sequence[Dict[str, Any]],
    test_probs: Sequence[Dict[str, Any]],
    traces_by_donor: Dict[str, Dict[int, Dict[str, Any]]],
    routing: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.time()
    pid_to_sec = routing["pid_to_sec"]
    pid_to_moves = routing["pid_to_moves"]
    sec_cents = routing["sector_centroids"]

    obs_tr = {
        dn: extract_donor_observables(train_probs, traces_by_donor[dn], pid_to_sec, pid_to_moves)
        for dn in DONOR_NAMES
    }
    shared_init = {s: list(set().union(*(obs_tr[dn]["init_symbols"][s] for dn in DONOR_NAMES))) for s in range(3)}
    exp_steps = obs_tr[DONOR_NAMES[0]]["expected_steps"]

    # 1. Full Multi-Model Geometric Harvesting (winner_bundle & precision-weighted fused_bundle)
    harv = harvest_multimodel_geometric_bundle(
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
        power=COH_POWER,
        min_tau=MIN_TAU,
        seed=15301,
    )
    winner_bundle = harv["winner_bundle"]
    fused_bundle = harv["fused_bundle"]

    # 2. Unweighted Multi-Donor Pooled Procrustes comparator (tau === 1, power = 0.0!)
    harv_unw = harvest_multimodel_geometric_bundle(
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
        seed=15301,
    )
    unw_pool_bundle = harv_unw["fused_bundle"]

    # 3. Single-Donor Zero-NN students (270 calls spent on 1 company alone)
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
            power=COH_POWER,
            min_tau=MIN_TAU,
            seed=15320 + d_i,
        )
        single_bundles[dn] = hd["winner_bundle"]
        single_evals[dn] = evaluate_bundle_on_test(single_bundles[dn], test_probs, routing["X_test"], pid_to_sec, pid_to_moves)

    # 4. Harvested Abelian SO(2)^12 control on the EXACT winning-donor transitions
    win_per_sec = harv["winner_per_sector"]
    R_ab_sec = np.zeros_like(winner_bundle["bank"]["R_sectors"])
    max_ab_comm = 0.0
    for s in range(3):
        wdn = win_per_sec[s]
        Z_f = winner_bundle["sector_fibers"][s]["Z_fiber"]
        s2i = winner_bundle["sector_fibers"][s]["state_to_idx"]
        recs_s = [(m, s2i[src], s2i[dst]) for sec, m, src, dst in obs_tr[wdn]["transitions"] if sec == s and src in s2i and dst in s2i]
        if recs_s:
            Zp = np.stack([Z_f[a] for _, a, _ in recs_s], axis=0)
            Zn = np.stack([Z_f[b] for _, _, b in recs_s], axis=0)
            mids_arr = np.asarray([m for m, _, _ in recs_s], dtype=np.int64)
            ab_bank = fit_abelian_step_bank(
                Zp, Zn, mids_arr, n_moves=4, n_sectors=1, seed=15360 + s
            )
            R_ab_sec[s] = ab_bank["R_sectors"][0]
        else:
            R_ab_sec[s] = np.broadcast_to(np.eye(FIBER_DIM, dtype=np.float64), (4, FIBER_DIM, FIBER_DIM)).copy()
        for a in range(4):
            for b in range(a + 1, 4):
                max_ab_comm = max(max_ab_comm, float(np.linalg.norm(R_ab_sec[s, a] @ R_ab_sec[s, b] - R_ab_sec[s, b] @ R_ab_sec[s, a], ord="fro")))
    ab_bundle = {
        "sector_fibers": winner_bundle["sector_fibers"],
        "bank": {**winner_bundle["bank"], "R_sectors": R_ab_sec},
    }

    # 5. Evaluate all bundles & black-box teachers on held-out test (20 disjoint folds)
    X_te = routing["X_test"]
    ev_win = evaluate_bundle_on_test(winner_bundle, test_probs, X_te, pid_to_sec, pid_to_moves)
    ev_fus = evaluate_bundle_on_test(fused_bundle, test_probs, X_te, pid_to_sec, pid_to_moves)
    ev_unw = evaluate_bundle_on_test(unw_pool_bundle, test_probs, X_te, pid_to_sec, pid_to_moves)
    ev_ab = evaluate_bundle_on_test(ab_bundle, test_probs, X_te, pid_to_sec, pid_to_moves)
    ev_shuf = evaluate_bundle_on_test(winner_bundle, test_probs, X_te, pid_to_sec, pid_to_moves, shuffle_steps_seed=15399)
    teacher_evals = {dn: evaluate_teacher_mc6_and_em(test_probs, traces_by_donor[dn]) for dn in DONOR_NAMES}

    # 6. Pre-registered Holm-3 statistical tests
    h3a = combine_iut({
        f"mosaic_vs_single_zeronn_{dn}": exact_paired_wilcoxon(ev_win["fold_accs"], single_evals[dn]["fold_accs"], seed=15330 + i)
        for i, dn in enumerate(DONOR_NAMES)
    })
    h3b = combine_iut({
        f"mosaic_vs_teacher_mc6_{dn}": exact_paired_wilcoxon(ev_win["fold_accs"], teacher_evals[dn]["mc6_fold_accs"], seed=15340 + i)
        for i, dn in enumerate(DONOR_NAMES)
    })
    h3c = combine_iut({
        "fused_vs_unweighted_pool": exact_paired_wilcoxon(ev_fus["fold_accs"], ev_unw["fold_accs"], seed=15350),
        "mosaic_vs_abelian_SO2x12": exact_paired_wilcoxon(ev_win["fold_accs"], ev_ab["fold_accs"], seed=15351),
        "mosaic_vs_step_shuffled": exact_paired_wilcoxon(ev_win["fold_accs"], ev_shuf["fold_accs"], seed=15352),
    })
    holm3 = apply_holm_directional({
        "H3a_harvested_mosaic_beats_every_single_donor_zeronn_IUT": h3a,
        "H3b_harvested_mosaic_beats_every_blackbox_llm_teacher_IUT": h3b,
        "H3c_precision_fused_vs_unweighted_pool_and_nonabelian_controls_IUT": h3c,
    })

    # Clean serializable donor coherence score table (3 donors x 3 sectors)
    coh_matrix = {
        dn: {
            str(s): harv["donor_scores"][dn]["sector_details"][s]
            for s in range(3)
        }
        for dn in DONOR_NAMES
    }

    return {
        "wall_s": round(time.time() - t0, 2),
        "winner_per_sector": {str(k): v for k, v in win_per_sec.items()},
        "winner_is_unique": {str(k): bool(v) for k, v in harv["winner_is_unique"].items()},
        "winner_bundle_footprint_kb": round(compute_bundle_footprint_kb(winner_bundle), 2),
        "donor_coherence_matrix": coh_matrix,
        "models": {
            "harvested_winner_mosaic": ev_win,
            "harvested_precision_fused": ev_fus,
            "unweighted_pooled_multidonor": ev_unw,
            "harvested_abelian_SO2x12": ev_ab,
            "harvested_step_shuffled": ev_shuf,
            **{f"single_donor_Z_CC_{dn}": single_evals[dn] for dn in DONOR_NAMES},
        },
        "blackbox_teachers_test": teacher_evals,
        "invariants": {
            "max_orth_err": float(max(harv["max_orth_err"], harv_unw["max_orth_err"])),
            "max_assoc_err": float(max(ev_win["max_assoc_err"], ev_fus["max_assoc_err"])),
            "max_abelian_comm": float(max_ab_comm),
            "all_monotone_legal": bool(harv["all_monotone_legal"] and harv_unw["all_monotone_legal"]),
            "winner_mean_commutator_frob": float(winner_bundle["bank"]["mean_commutator_frob"]),
        },
        "holm3": holm3,
        "_single_evals": single_evals,  # stripped before JSON dump; passed to Family 4
    }


# ---------------------------------------------------------------------------
# Family 4: Strict Equal-Budget (270-Call) Multi-Model Coherence-Routed Fisher
# ---------------------------------------------------------------------------
def run_family4_equal_budget_routing(
    train_probs: Sequence[Dict[str, Any]],
    test_probs: Sequence[Dict[str, Any]],
    traces_by_donor: Dict[str, Dict[int, Dict[str, Any]]],
    routing: Dict[str, Any],
    single_evals_270: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    t0 = time.time()
    X_tr = routing["X_train"]
    tr_sec = routing["train_sector_ids"]
    pid_to_sec = routing["pid_to_sec"]
    pid_to_moves = routing["pid_to_moves"]
    sec_cents = routing["sector_centroids"]

    # Deterministic balanced warm-start: first WARM_PER_SECTOR_FAM4 (15) train prompts/sector x 3 sectors x 3 donors = 135 calls
    warm_prompt_idxs: List[int] = []
    for s in range(3):
        idxs_s = [i for i in range(len(train_probs)) if int(tr_sec[i]) == s][:WARM_PER_SECTOR_FAM4]
        assert len(idxs_s) == WARM_PER_SECTOR_FAM4
        warm_prompt_idxs.extend(idxs_s)
    warm_pairs = [(di, pi) for pi in warm_prompt_idxs for di in range(len(DONOR_NAMES))]
    assert len(warm_pairs) == WARM_PER_SECTOR_FAM4 * 3 * len(DONOR_NAMES)

    # Score (donor, sector) strictly on ONLY the 135 warm calls (ZERO labels, ZERO extra draws!)
    warm_probs = [train_probs[pi] for pi in warm_prompt_idxs]
    tau_warm = np.full((len(DONOR_NAMES), 3), MIN_TAU, dtype=np.float64)
    warm_coh_mat = np.zeros((len(DONOR_NAMES), 3), dtype=np.float64)
    for di, dn in enumerate(DONOR_NAMES):
        obs_w = extract_donor_observables(warm_probs, traces_by_donor[dn], pid_to_sec, pid_to_moves)
        sc_w = score_donor_sector_coherence(
            obs_w["transitions"],
            n_sectors=3,
            n_moves=4,
            expected_steps_by_sector=obs_w["expected_steps"],
            paths_2step=obs_w["paths_2step"],
            closed_loops=obs_w["closed_loops"],
            fiber_dim=FIBER_DIM,
            cc_steps=60,
            prior_strength=PRIOR_STRENGTH,
            power=COH_POWER,
            min_tau=MIN_TAU,
            seed=15400 + di,
        )
        warm_coh_mat[di] = sc_w["sector_coherence_scores"]
        tau_warm[di] = sc_w["sector_taus"]

    # Helper: harvest strictly from a given list of (donor_idx, prompt_idx) selected calls
    def _harvest_and_eval_schedule(sel_pairs: Sequence[Tuple[int, int]], seed_h: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        by_donor_probs: Dict[str, List[Dict[str, Any]]] = {dn: [] for dn in DONOR_NAMES}
        for di, pi in sel_pairs:
            by_donor_probs[DONOR_NAMES[di]].append(train_probs[pi])
        obs_sub = {
            dn: extract_donor_observables(by_donor_probs[dn], traces_by_donor[dn], pid_to_sec, pid_to_moves)
            for dn in DONOR_NAMES
        }
        # Expected steps per sector must be computed per-donor or normalized cleanly — pass donor's OWN queried steps!
        # Wait: `harvest_multimodel_geometric_bundle` takes one `expected_steps_by_sector`; to score each donor fairly
        # on its OWN queried subset without penalizing donors queried fewer times in broken sectors, we score each donor
        # with its own queried expected steps, then pass exact queried transitions to `harvest_multimodel_geometric_bundle`
        # using `expected_steps_by_sector=None` (parse_cov=1.0 on queried transitions; or better: score per-donor explicitly!).
        # Cleanest & 100% faithful: compute per-donor scores using each donor's own queried expected steps,
        # pick `winner_s = argmax_d Q_{d,s}` directly, and build the winning-donor bundle from ONLY its queried traces!
        per_d_scores: Dict[str, Dict[str, Any]] = {}
        for di, dn in enumerate(DONOR_NAMES):
            per_d_scores[dn] = score_donor_sector_coherence(
                obs_sub[dn]["transitions"],
                n_sectors=3,
                n_moves=4,
                expected_steps_by_sector=obs_sub[dn]["expected_steps"],
                paths_2step=obs_sub[dn]["paths_2step"],
                closed_loops=obs_sub[dn]["closed_loops"],
                fiber_dim=FIBER_DIM,
                cc_steps=60,
                prior_strength=PRIOR_STRENGTH,
                power=COH_POWER,
                min_tau=MIN_TAU,
                seed=seed_h + di,
            )
        # Evidence-weighted sector donor selection: combines verifier-free coherence `Q_{d,s}` with
        # Bayesian sample-support factor `n_tr / (n_tr + SUPPORT_PRIOR_N)` so under-queried broken donors cannot
        # hijack a sector via small-sample overfitting (reduces identically to pure `Q_{d,s}` at equal N!).
        win_s = {
            s: max(
                DONOR_NAMES,
                key=lambda dn: (
                    float(per_d_scores[dn]["sector_coherence_scores"][s])
                    * (
                        float(per_d_scores[dn]["sector_details"][s]["n_transitions"])
                        / (float(per_d_scores[dn]["sector_details"][s]["n_transitions"]) + SUPPORT_PRIOR_N)
                    ),
                    float(per_d_scores[dn]["sector_coherence_scores"][s]),
                ),
            )
            for s in range(3)
        }
        # Filter transitions to the winning donor per sector and call harvest_multimodel_geometric_bundle cleanly
        win_tr = [t for s in range(3) for t in obs_sub[win_s[s]]["transitions"] if t[0] == s]
        win_init = {s: obs_sub[win_s[s]]["init_symbols"][s] for s in range(3)}
        hb = harvest_multimodel_geometric_bundle(
            {"routed_winner": win_tr},
            n_sectors=3,
            n_moves=4,
            sector_init_symbols=win_init,
            centroids=sec_cents,
            fiber_dim=FIBER_DIM,
            cc_steps=CC_STEPS,
            shrink_lambda=SHRINK_LAMBDA,
            seed=seed_h + 50,
        )
        ev = evaluate_bundle_on_test(hb["winner_bundle"], test_probs, routing["X_test"], pid_to_sec, pid_to_moves)
        return ev, {"winner_per_sector": {str(k): v for k, v in win_s.items()}, "max_orth_err": float(hb["max_orth_err"])}

    # 1. Coherence-Routed Multi-Model Fisher (270 total calls = 135 warm + 135 active)
    sched_routed = select_multimodel_precision_fisher_schedule(
        X_tr, tr_sec, DONOR_NAMES, tau_warm, total_budget=TOTAL_BUDGET_FAM4, warm_pairs=warm_pairs, eps_reg=FISHER_EPS_REG
    )
    assert sched_routed["total_calls"] == TOTAL_BUDGET_FAM4
    assert sched_routed["sm_telescoping_err"] < 1e-12
    ev_routed, meta_routed = _harvest_and_eval_schedule(sched_routed["selected_pairs"], seed_h=15410)

    # 2. Prefix-Matched Unweighted Multi-Model D-Opt (270 total calls = same 135 warm + 135 unweighted balanced tau===1)
    sched_unw = select_multimodel_precision_fisher_schedule(
        X_tr, tr_sec, DONOR_NAMES, np.ones_like(tau_warm), total_budget=TOTAL_BUDGET_FAM4, warm_pairs=warm_pairs, eps_reg=FISHER_EPS_REG
    )
    assert sched_unw["total_calls"] == TOTAL_BUDGET_FAM4
    assert sched_unw["sm_telescoping_err"] < 1e-12
    ev_pref_unw, meta_pref_unw = _harvest_and_eval_schedule(sched_unw["selected_pairs"], seed_h=15420)

    # Evaluate true precision-weighted Fisher logdet of BOTH schedules under tau_warm
    def _eval_weighted_logdet(sel_pairs: Sequence[Tuple[int, int]]) -> float:
        inv_eps = 1.0 / float(FISHER_EPS_REG)
        d = X_tr.shape[1]
        tot_ld = 0.0
        for s in range(3):
            M = np.eye(d, dtype=np.float64)
            for di, pi in sel_pairs:
                if int(tr_sec[pi]) == s:
                    M += (inv_eps * float(tau_warm[di, s])) * np.outer(X_tr[pi], X_tr[pi])
            _, ld = np.linalg.slogdet(M)
            tot_ld += float(ld)
        return tot_ld

    ld_routed = _eval_weighted_logdet(sched_routed["selected_pairs"])
    ld_pref_unw = _eval_weighted_logdet(sched_unw["selected_pairs"])

    # 3. 20-Draw Uniform Multi-Model Allocation (270 calls = 90 uniform random prompts per donor)
    rand_fold_mat = []
    rand_ov_accs = []
    rand_lds = []
    for r_i in range(20):
        rng_r = np.random.default_rng(15450 + r_i)
        sel_r: List[Tuple[int, int]] = []
        for di in range(len(DONOR_NAMES)):
            picks = rng_r.choice(len(train_probs), size=TOTAL_BUDGET_FAM4 // len(DONOR_NAMES), replace=False)
            sel_r.extend((di, int(pi)) for pi in picks.tolist())
        assert len(sel_r) == TOTAL_BUDGET_FAM4
        ev_r, _ = _harvest_and_eval_schedule(sel_r, seed_h=15500 + 3 * r_i)
        rand_fold_mat.append(ev_r["fold_accs"])
        rand_ov_accs.append(ev_r["overall_acc"])
        rand_lds.append(_eval_weighted_logdet(sel_r))
    rand20_fold_mean = np.mean(np.asarray(rand_fold_mat, dtype=np.float64), axis=0).tolist()

    # 4. Pre-registered Holm-3 tests
    h4a = exact_paired_wilcoxon(ev_routed["fold_accs"], rand20_fold_mean, seed=15460)
    h4b = exact_paired_wilcoxon(ev_routed["fold_accs"], ev_pref_unw["fold_accs"], seed=15461)
    h4c = combine_iut({
        f"routed270_vs_single270_{dn}": exact_paired_wilcoxon(ev_routed["fold_accs"], single_evals_270[dn]["fold_accs"], seed=15470 + i)
        for i, dn in enumerate(DONOR_NAMES)
    })
    holm3 = apply_holm_directional({
        "H4a_routed_270_beats_uniform_multimodel_270": h4a,
        "H4b_routed_270_beats_prefix_unweighted_multimodel_270": h4b,
        "H4c_routed_270_beats_every_single_donor_270_IUT": h4c,
    })

    return {
        "wall_s": round(time.time() - t0, 2),
        "total_budget_calls": TOTAL_BUDGET_FAM4,
        "warm_start_calls": len(warm_pairs),
        "active_calls": TOTAL_BUDGET_FAM4 - len(warm_pairs),
        "warm_coherence_matrix": {DONOR_NAMES[di]: warm_coh_mat[di].tolist() for di in range(len(DONOR_NAMES))},
        "warm_tau_matrix": {DONOR_NAMES[di]: tau_warm[di].tolist() for di in range(len(DONOR_NAMES))},
        "allocation_counts_routed": {DONOR_NAMES[di]: sched_routed["counts_matrix"][di].tolist() for di in range(len(DONOR_NAMES))},
        "allocation_counts_prefix_unw": {DONOR_NAMES[di]: sched_unw["counts_matrix"][di].tolist() for di in range(len(DONOR_NAMES))},
        "fisher_logdet_weighted": {
            "routed_270": float(ld_routed),
            "prefix_unw_270": float(ld_pref_unw),
            "rand20_mean_270": float(np.mean(rand_lds)),
        },
        "sm_telescoping_err_routed": float(sched_routed["sm_telescoping_err"]),
        "sm_telescoping_err_prefix_unw": float(sched_unw["sm_telescoping_err"]),
        "models": {
            "routed_multimodel_fisher_270": {**ev_routed, **meta_routed},
            "prefix_unweighted_multimodel_270": {**ev_pref_unw, **meta_pref_unw},
            "uniform_multimodel_270_rand20": {
                "mean_overall_acc": float(np.mean(rand_ov_accs)),
                "std_overall_acc": float(np.std(rand_ov_accs, ddof=1)),
                "fold_accs": rand20_fold_mean,
            },
        },
        "holm3": holm3,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-NEXT-15 Process 2 Pure CPU Zero-NN Benchmark")
    ap.add_argument("--dry-run", action="store_true", help="Run against cache/dry_run/ synthetic traces")
    args = ap.parse_args()

    t_start = time.time()
    assert_zero_ml_imports()

    trace_dir = (CACHE_DIR / "dry_run") if args.dry_run else CACHE_DIR
    man_path = trace_dir / "exp_next_15_traces_manifest.json"
    probs_path = trace_dir / "exp_next_15_problems.json"
    assert man_path.exists() and probs_path.exists(), f"Run Process 1 first; missing {man_path.name}"

    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    expected_mode = "dry_run" if args.dry_run else "real_mlx_single_draw"
    assert manifest.get("mode") == expected_mode, f"Manifest mode mismatch: {manifest.get('mode')} != {expected_mode}"
    problems = json.loads(probs_path.read_text(encoding="utf-8"))
    probs_by_id = {p["problem_id"]: p for p in problems}
    train_probs = [p for p in problems if p["split"] == "train"]
    test_probs = [p for p in problems if p["split"] == "test"]

    # Mandatory non-null SHA-256 lock chain + upfront fail-fast verification
    locks = manifest["sha256_locks"]
    def _strict_sha(path: Path, key: str) -> bool:
        expected = locks.get(key)
        return isinstance(expected, str) and len(expected) == 64 and sha256_file(path) == expected

    sha_checks = {
        "problems_json": _strict_sha(probs_path, "problems_json"),
        "preregistration_md": _strict_sha(PREREG_MD, "preregistration_md"),
        "collector_py": _strict_sha(COLLECTOR_PY, "collector_py"),
        "bench_py": _strict_sha(Path(__file__).resolve(), "bench_py"),
        "multimodel_geometric_harvesting_py": _strict_sha(HARV_MODULE_PY, "multimodel_geometric_harvesting_py"),
    }

    traces_by_donor: Dict[str, Dict[int, Dict[str, Any]]] = {}
    parser_mismatches = 0
    for dn in DONOR_NAMES:
        t_path = trace_dir / manifest["donors"][dn]["trace_file"]
        expected_tr_sha = manifest["donors"][dn].get("trace_sha256")
        sha_checks[f"trace_{dn}"] = isinstance(expected_tr_sha, str) and len(expected_tr_sha) == 64 and sha256_file(t_path) == expected_tr_sha
        recs_map: Dict[int, Dict[str, Any]] = {}
        with t_path.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                pid = r["problem_id"]
                st_re, fin_re = reparse_raw_trace(probs_by_id[pid], r["raw_response"])
                if st_re != r["parsed_step_states"] or fin_re != r["parsed_final_state"]:
                    parser_mismatches += 1
                recs_map[pid] = r
        assert len(recs_map) == len(problems)
        traces_by_donor[dn] = recs_map
    assert all(sha_checks.values()), f"SHA-256 lock chain verification FAILED upfront: {sha_checks}"
    assert parser_mismatches == 0, f"Cross-process parser mismatch count={parser_mismatches} != 0"

    # Disjointness audit across train/test
    tr_d1_cards = {c for p in train_probs if p["domain"] == "d1_s3_slots" for c in p["cards"]}
    te_d1_cards = {c for p in test_probs if p["domain"] == "d1_s3_slots" for c in p["cards"]}
    tr_d2_st = {p["start_val"] for p in train_probs if p["domain"] == "d2_aff_mod13"}
    te_d2_st = {p["start_val"] for p in test_probs if p["domain"] == "d2_aff_mod13"}
    tr_d3_st = {tuple(p["start_state"]) for p in train_probs if p["domain"] == "d3_dihedral_d4"}
    te_d3_st = {tuple(p["start_state"]) for p in test_probs if p["domain"] == "d3_dihedral_d4"}
    tr_seqs = {(p["domain"], tuple(p["ops"])) for p in train_probs}
    te_seqs = {(p["domain"], tuple(p["ops"])) for p in test_probs}
    disjoint_ok = (
        not (tr_d1_cards & te_d1_cards)
        and not (tr_d2_st & te_d2_st)
        and not (tr_d3_st & te_d3_st)
        and not (tr_seqs & te_seqs)
    )

    print(f"[Process 2] Loaded frozen CC_dirJW_p0.5 atlas + {len(problems)} problems x 3 donors (parser_mismatches={parser_mismatches})", flush=True)
    embed_cc = load_cc_embedder()
    routing = build_unsupervised_routing(train_probs, test_probs, embed_cc)
    print(f"[Process 2] Unsupervised routing audit: {routing['audit_diagnostics']}", flush=True)

    print("[Process 2] Running Family 1 (Zero-Backprop Raw-Prose Operator Discovery)...", flush=True)
    fam1 = run_family1_raw_prose_discovery(embed_cc)
    print(f"  Fam 1 done ({fam1['wall_s']}s): gated={fam1['means']['gated']:.4f} vs ungated={fam1['means']['ungated']:.4f}, min_F1={fam1['min_fold_op_f1']:.4f}", flush=True)

    print("[Process 2] Running Family 2 (Single-Pass Zero-Label Multi-Model Tomography & Loop Holonomy)...", flush=True)
    fam2 = run_family2_multimodel_tomography(train_probs, traces_by_donor, routing["pid_to_sec"], routing["pid_to_moves"])
    print(f"  Fam 2 done ({fam2['wall_s']}s): hol_top3={fam2['h2b_mean_loop_holonomy_err_top3']:.3f} vs bot3={fam2['h2b_mean_loop_holonomy_err_bot3']:.3f}", flush=True)

    print("[Process 2] Running Family 3 (Cross-Company Multi-Model Geometric Harvesting)...", flush=True)
    fam3 = run_family3_multimodel_harvesting(train_probs, test_probs, traces_by_donor, routing)
    single_evals = fam3.pop("_single_evals")
    print(
        f"  Fam 3 done ({fam3['wall_s']}s): mosaic={fam3['models']['harvested_winner_mosaic']['overall_acc']:.4f} "
        f"(winners={fam3['winner_per_sector']}, {fam3['winner_bundle_footprint_kb']} KB)",
        flush=True,
    )

    print("[Process 2] Running Family 4 (Strict Equal-Budget 270-Call Multi-Model Fisher Routing)...", flush=True)
    fam4 = run_family4_equal_budget_routing(train_probs, test_probs, traces_by_donor, routing, single_evals)
    print(
        f"  Fam 4 done ({fam4['wall_s']}s): routed270={fam4['models']['routed_multimodel_fisher_270']['overall_acc']:.4f} "
        f"vs pref_unw={fam4['models']['prefix_unweighted_multimodel_270']['overall_acc']:.4f} "
        f"vs rand20={fam4['models']['uniform_multimodel_270_rand20']['mean_overall_acc']:.4f}",
        flush=True,
    )

    assert_zero_ml_imports()
    audits = {
        "zero_ml_imports": True,
        "sha256_lock_chain_all_pass": bool(all(sha_checks.values())),
        "sha256_lock_details": sha_checks,
        "cross_process_parser_mismatches": int(parser_mismatches),
        "cross_process_parser_parity": bool(parser_mismatches == 0),
        "entity_and_sequence_disjointness": bool(disjoint_ok),
        "zero_extra_draws": bool(all(manifest["donors"][dn]["n_draws_per_prompt"] == 1 for dn in DONOR_NAMES)),
        "family1_all_filler_zero_fp": bool(fam1["all_filler_fp"] == 0),
        "family1_exact_zero_base_drift": bool(fam1["invariants"]["max_base_drift_gated"] == 0.0),
        "family1_orth_and_assoc_lt_1e13": bool(fam1["invariants"]["max_orth_err"] < 1e-13 and fam1["invariants"]["max_assoc_err"] < 1e-13),
        "family1_abelian_comm_lt_1e13": bool(fam1["invariants"]["max_abelian_comm"] < 1e-13),
        "family2_constant_collapse_gated_zero": bool(fam2["constant_collapse_max_coherence"] == 0.0),
        "family2_valid_folds_coverage_ge_15": bool(fam2["min_valid_folds_across_fam2"] >= MIN_VALID_FOLDS_AUDIT),
        "family3_orth_and_assoc_lt_1e13": bool(fam3["invariants"]["max_orth_err"] < 1e-13 and fam3["invariants"]["max_assoc_err"] < 1e-13),
        "family3_abelian_comm_lt_1e13": bool(fam3["invariants"]["max_abelian_comm"] < 1e-13),
        "family3_all_monotone_legal": bool(fam3["invariants"]["all_monotone_legal"]),
        "family4_sm_telescoping_lt_1e12": bool(fam4["sm_telescoping_err_routed"] < 1e-12 and fam4["sm_telescoping_err_prefix_unw"] < 1e-12),
        "family4_fisher_logdet_strict_gain": bool(fam4["fisher_logdet_weighted"]["routed_270"] > fam4["fisher_logdet_weighted"]["prefix_unw_270"]),
    }
    mandatory_bool_keys = [k for k, v in audits.items() if isinstance(v, bool)]
    audits["all_mandatory_audits_passed"] = bool(all(audits[k] for k in mandatory_bool_keys))

    all_hyps = {}
    for fam_d in (fam1["holm3"], fam2["holm3"], fam3["holm3"], fam4["holm3"]):
        all_hyps.update(fam_d)
    n_pass = sum(1 for v in all_hyps.values() if v["passed"])

    result = {
        "experiment": "EXP-NEXT-15",
        "mode": "dry_run" if args.dry_run else "real_eval",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "zero_nn_version": ZERO_NN_VERSION,
        "seed": int(manifest["seed"]),
        "total_cpu_wall_s": round(time.time() - t_start, 2),
        "git_head_platonic_manifolds": git_rev_parse(PLATONIC_ROOT),
        "git_dirty_platonic_manifolds": git_is_dirty(PLATONIC_ROOT),
        "collector_manifest_summary": {
            "mode": manifest["mode"],
            "timestamp_utc": manifest["timestamp_utc"],
            "git_head_platonic_manifolds": manifest["git_head_platonic_manifolds"],
            "git_dirty_platonic_manifolds": manifest["git_dirty_platonic_manifolds"],
            "donors": manifest["donors"],
            "donor_accuracy_summaries": manifest["donor_accuracy_summaries"],
        },
        "unsupervised_routing_audit": routing["audit_diagnostics"],
        "family1_raw_prose_operator_discovery": fam1,
        "family2_multimodel_tomography_and_holonomy": fam2,
        "family3_multimodel_geometric_harvesting": fam3,
        "family4_equal_budget_multimodel_fisher": fam4,
        "audits": audits,
        "scorecard": {
            "hypotheses_passed": int(n_pass),
            "hypotheses_total": int(len(all_hyps)),
            "by_hypothesis": {
                k: {"passed": bool(v["passed"]), "p_holm": float(v["p_holm"]), "mean_diff": float(v["mean_diff"]), "W_T_L": f"{v['wins']}/{v['ties']}/{v['losses']}"}
                for k, v in all_hyps.items()
            },
        },
    }

    out_path = (CACHE_DIR / "dry_run" / "exp_next_15_dry_run_results.json") if args.dry_run else OUT_JSON_REAL
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\n[Process 2] COMPLETE in {result['total_cpu_wall_s']:.2f}s -> {out_path.name}", flush=True)
    print(f"[Process 2] Scorecard: {n_pass}/{len(all_hyps)} PASS | All Mandatory Audits PASS: {audits['all_mandatory_audits_passed']}", flush=True)
    for k, v in result["scorecard"]["by_hypothesis"].items():
        print(f"  {'PASS' if v['passed'] else 'FAIL'} {k:58s} diff={v['mean_diff']:+.4f} W/T/L={v['W_T_L']:8s} p_holm={v['p_holm']:.2e}", flush=True)
    if not audits["all_mandatory_audits_passed"]:
        failed = [k for k in mandatory_bool_keys if not audits[k]]
        raise SystemExit(f"AUDIT FAILURE: {failed}")


if __name__ == "__main__":
    main()
