#!/usr/bin/env python3
"""
EXP-NEXT-13 Process 2: Pure Zero-NN Unsupervised Coherence-Capital Fiber Discovery,
Verifier-Free Self-Consistency, and Precision-Weighted Heteroscedastic Fisher Suite.
=====================================================================================
HARD ZERO-NN & BLACK-BOX CONTRACT:
  - ZERO torch, ZERO mlx, ZERO transformers, ZERO neural networks, ZERO backprop, ZERO SGD.
  - ZERO white-box teacher weights/logits/hidden states.
  - ZERO symbolic rule/simulator execution inside the student.
  - ZERO hand-built state coordinate frames in the primary unsupervised fiber (`Z_CC`).
  - ZERO ground-truth `train` step labels ever used for fitting, filtering, or hyperparameter
    selection (post-hoc single-step grading is computed strictly for `H2b` error-enrichment
    evaluation only).
  - Consumes ONLY plain UTF-8 text traces written by Process 1 (`collect_exp_next_13_traces.py`),
    plus the frozen Zero-NN `CC_dirJW_p0.5` 50K English coherence atlas and neutral GPT-2 BPE
    `tokenizer.json` via `tokenizers.Tokenizer`.

Operationalizes and tests all 12 pre-registered confirmatory hypotheses across 4 Holm-corrected
families (`PREREGISTRATION_EXP_NEXT_13_EXEC.md`), directly testing all 4 machine-checked
Wave 17-B Lean 4 theorems (`Foundation/Rung0_Substrate/HeteroscedasticFisherAndUnsupervisedFiber.lean`).
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata
import tokenizers

ROOT = Path(__file__).resolve().parent
WAYFARING_ROOT = ROOT.parents[3]
PLATONIC_ROOT = ROOT.parents[4] / "coherence-lattice" / "platonic-manifolds"
FOUNDATION_ROOT = ROOT.parents[4] / "coherence-lattice" / "foundation"
if str(PLATONIC_ROOT) not in sys.path:
    sys.path.insert(0, str(PLATONIC_ROOT))

from zero_nn.nematic_lohe import row_l2_normalize
from zero_nn.trace_manifold_transfer import (
    _deterministic_kmeans_sphere,
    build_trace_coherence_capital_manifold,
    competing_basin_contrastive_relax,
    fit_abelian_step_bank,
    fit_ridge_step_bank,
    fit_sector_step_procrustes_bank,
    o_d_invariant_gram_distance,
    rollout_associative_step_chain,
    select_d_optimal_prompt_subset,
)
from zero_nn.unsupervised_fiber_transfer import (
    discover_unsupervised_transition_fiber,
    filter_transitions_by_self_consistency,
    fit_self_consistent_precision_weights,
    select_precision_weighted_fisher_subset,
)

CACHE_DIR = ROOT / "cache"
PREREG_MD = ROOT / "PREREGISTRATION_EXP_NEXT_13_EXEC.md"
CC_ATLAS_PATH = ROOT.parent / "zero_nn_e7_frontier" / "cache" / "cc_dirjw_p05_80st_s911.npz"
GPT2_TOK_JSON = (
    Path.home()
    / ".cache/huggingface/hub/models--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json"
)
OUT_JSON = ROOT / "exp_next_13_unsupervised_fisher_results.json"

CYCLOTOMIC_H = np.array([1.0, 2.0, 4.0, 8.0, 15.0], dtype=np.float64)
FIBER_DIM = 24
FISHER_EPS_REG = 1.0
FISHER_MIN_TAU = 0.01
D3_DIRS = ["North", "East", "South", "West"]
D3_SIDES = ["up", "down"]
ALL_D3_STATES = [(d, s) for d in D3_DIRS for s in D3_SIDES]
STEP_LINE_RE = re.compile(r"^\s*(?:[-*•#]+\s*)?(?:\*\*)?\s*step\s*(\d+)\b", flags=re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_rev_parse(repo_dir: Path, ref: str = "HEAD") -> str:
    return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", ref], text=True).strip()


# ---------------------------------------------------------------------------
# Exact 2^N Paired Wilcoxon Signed-Rank + Holm-Bonferroni Statistics
# ---------------------------------------------------------------------------
def exact_paired_wilcoxon(x: Sequence[float], y: Sequence[float], seed: int = 13901) -> Dict[str, Any]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    diffs = xa - ya
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    wins = int(np.sum(diffs > 1e-12))
    losses = int(np.sum(diffs < -1e-12))
    ties = int(len(diffs) - wins - losses)

    nz_mask = np.abs(diffs) > 1e-12
    nz = diffs[nz_mask]
    m = len(nz)
    if m == 0:
        p_two = 1.0
        w_plus = 0.0
        sum_ranks = 0.0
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
        "w_plus": w_plus,
        "sum_ranks": sum_ranks,
        "m_nonzero": m,
        "p_exact_two_sided": p_two,
    }


def _is_positive_wilcoxon(w: Dict[str, Any]) -> bool:
    """Require BOTH positive mean difference AND positive signed-rank balance W^+ > (1/2) sum(ranks)."""
    return bool(float(w["mean_diff"]) > 0.0 and float(w["w_plus"]) > 0.5 * float(w.get("sum_ranks", 0.0)))


def apply_holm_bonferroni(family_tests: Dict[str, Dict[str, Any]], alpha: float = 0.05) -> Dict[str, Dict[str, Any]]:
    keys = list(family_tests.keys())
    m = len(keys)
    order = sorted(keys, key=lambda k: family_tests[k]["p_exact_two_sided"])
    running_max = 0.0
    out: Dict[str, Dict[str, Any]] = {}
    for rank_idx, k in enumerate(order):
        p_raw = float(family_tests[k]["p_exact_two_sided"])
        p_adj = min(1.0, max(running_max, p_raw * float(m - rank_idx)))
        running_max = p_adj
        rec = dict(family_tests[k])
        rec["p_holm"] = p_adj
        rec["holm_reject_05"] = bool(p_adj < alpha)
        out[k] = rec
    return {k: out[k] for k in keys}


# ---------------------------------------------------------------------------
# Pure Regex Text Parser (Identical to Process 1 Step Parsing, Zero MLX Imports)
# ---------------------------------------------------------------------------
def parse_d1_state_from_line(line: str, names: Sequence[str], objs: Sequence[str]) -> Optional[List[int]]:
    low = re.sub(r"[*`]+", "", line).lower()
    obj_pat = "|".join(re.escape(ob.lower()) for ob in objs)
    obj_lut = {ob.lower(): oi for oi, ob in enumerate(objs)}
    assigned: List[Optional[int]] = [None, None, None]
    for ni, nm in enumerate(names):
        pat = (
            rf"\b{re.escape(nm.lower())}\b\s*"
            rf"(?:=|:|->|→|(?:now\s+)?(?:holds|has|gets|receives|keeps)|is\s+holding)?\s*"
            rf"(?:the\s+)?\b({obj_pat})\b"
        )
        matches = list(re.finditer(pat, low))
        if matches:
            assigned[ni] = obj_lut[matches[-1].group(1)]
    if all(x is not None for x in assigned) and len(set(assigned)) == 3:
        return [int(x) for x in assigned]  # type: ignore[arg-type]
    return None


def parse_d2_int_from_line(line: str) -> Optional[int]:
    clean = re.sub(r"[*`]+", "", line)
    clean = clean.replace("−", "-").replace("–", "-")
    clean = re.sub(r"^\s*(?:[-*•#]+\s*)?(?:step\s*\d+|final(?:\s*value)?)\s*[:\-]\s*", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"(^|[=→>:(,\s])-\s+(\d+)", r"\1-\2", clean)
    best_pos, best_sep_len = -1, 0
    for sep in ("=", "→", "->"):
        pos = clean.rfind(sep)
        if pos > best_pos:
            best_pos, best_sep_len = pos, len(sep)
    if best_pos >= 0:
        rhs = clean[best_pos + best_sep_len :]
        nums = re.findall(r"(?<![a-zA-Z0-9_])-?\d+", rhs)
        if nums:
            return int(nums[0])
    nums = re.findall(r"(?<![a-zA-Z0-9_])-?\d+", clean)
    if nums:
        return int(nums[-1])
    return None


D3_ECHO_PAREN_RE = re.compile(
    r"\([^)]*(?:up\s*/\s*down|down\s*/\s*up|north\s*/\s*south|east\s*/\s*west|"
    r"east\s+and\s+west|north\s+and\s+south|clockwise|counterclockwise)[^)]*\)",
    flags=re.IGNORECASE,
)
D3_SLASH_SIDE_RE = re.compile(r"\b(?:up|down)\s*/\s*(?:up|down)\b", flags=re.IGNORECASE)
D3_SLASH_DIR_RE = re.compile(r"\b(?:north|east|south|west)\s*/\s*(?:north|east|south|west)\b", flags=re.IGNORECASE)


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
    """Extract [North|East|South|West, up|down] from a Step k / Final line, immune to echoed rule parentheticals."""
    low = re.sub(r"[*`]+", "", line).lower()
    low = D3_ECHO_PAREN_RE.sub(" ", low)
    # Prefer substring after rightmost arrow ('->' or '→') when present, falling back to full cleaned line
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


def parse_trace_states_only(prob: Dict[str, Any], raw_text: str) -> List[Optional[Any]]:
    L = len(prob["step_norm_texts"])
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    step_states: List[Optional[Any]] = [None] * L
    explicit_final_state: Optional[Any] = None
    dom = prob["domain"]

    def _parse_ln(ln: str) -> Optional[Any]:
        if dom == "d1_s3_swap":
            return parse_d1_state_from_line(ln, prob["names"], prob["objects"])
        if dom == "d2_affine_neg":
            iv = parse_d2_int_from_line(ln)
            return iv if (iv is not None and -15 <= iv <= 15) else None
        return parse_d3_state_from_line(ln)

    for ln in lines:
        m_step = STEP_LINE_RE.match(ln)
        if m_step:
            k = int(m_step.group(1))
            st = _parse_ln(ln)
            if 1 <= k <= L and st is not None:
                step_states[k - 1] = st
        elif re.search(r"\bfinal\b", ln, flags=re.IGNORECASE):
            st = _parse_ln(ln)
            if st is not None:
                explicit_final_state = st
    if step_states[-1] is None and explicit_final_state is not None:
        step_states[-1] = explicit_final_state
    return step_states


def state_to_opaque_symbol(domain: str, state: Any) -> str:
    """Convert any parsed state into a strictly opaque discrete symbol string (zero geometric info)."""
    if domain == "d1_s3_swap":
        return f"d1:{int(state[0])},{int(state[1])},{int(state[2])}"
    if domain == "d2_affine_neg":
        return f"d2:{int(state)}"
    return f"d3:{str(state[0])},{str(state[1])}"


def init_opaque_symbol(prob: Dict[str, Any]) -> str:
    dom = prob["domain"]
    if dom == "d1_s3_swap":
        return state_to_opaque_symbol(dom, [0, 1, 2])
    if dom == "d2_affine_neg":
        return state_to_opaque_symbol(dom, int(prob["start_val"]))
    return state_to_opaque_symbol(dom, prob["start_state"])


# ---------------------------------------------------------------------------
# Strict 10/10 Automated Split Disjointness Audit (Prereg §5.1)
# ---------------------------------------------------------------------------
def audit_split_disjointness(problems: List[Dict[str, Any]]) -> Dict[str, bool]:
    d1_names = {sp: set() for sp in ("train", "val", "test")}
    d1_objs = {sp: set() for sp in ("train", "val", "test")}
    d1_ops = {sp: set() for sp in ("train", "val", "test")}
    d1_phr = {sp: set() for sp in ("train", "val", "test")}
    d2_starts = {sp: set() for sp in ("train", "val", "test")}
    d2_ops = {sp: set() for sp in ("train", "val", "test")}
    d2_phr = {sp: set() for sp in ("train", "val", "test")}
    d3_starts = {sp: set() for sp in ("train", "val", "test")}
    d3_ops = {sp: set() for sp in ("train", "val", "test")}
    d3_phr = {sp: set() for sp in ("train", "val", "test")}

    for p in problems:
        sp = p["split"]
        dom = p["domain"]
        if dom == "d1_s3_swap":
            d1_names[sp].update(p["names"])
            d1_objs[sp].update(p["objects"])
            d1_ops[sp].add(tuple(p["ops"]))
            d1_phr[sp].update(p["step_norm_texts"])
        elif dom == "d2_affine_neg":
            d2_starts[sp].add(int(p["start_val"]))
            d2_ops[sp].add(tuple(p["ops"]))
            d2_phr[sp].update(p["step_norm_texts"])
        else:
            d3_starts[sp].add(tuple(p["start_state"]))
            d3_ops[sp].add(tuple(p["ops"]))
            d3_phr[sp].update(p["step_norm_texts"])

    def _3disj(d: Dict[str, set]) -> bool:
        return not (d["train"] & d["val"]) and not (d["train"] & d["test"]) and not (d["val"] & d["test"])

    checks = {
        "d1_names_disjoint": _3disj(d1_names),
        "d1_objects_disjoint": _3disj(d1_objs),
        "d1_op_tuples_disjoint": _3disj(d1_ops),
        "d1_test_phrasing_disjoint": len((d1_phr["train"] | d1_phr["val"]) & d1_phr["test"]) == 0,
        "d2_starts_disjoint": _3disj(d2_starts),
        "d2_op_tuples_disjoint": _3disj(d2_ops),
        "d2_test_phrasing_disjoint": len((d2_phr["train"] | d2_phr["val"]) & d2_phr["test"]) == 0,
        "d3_starts_disjoint": _3disj(d3_starts),
        "d3_op_tuples_disjoint": _3disj(d3_ops),
        "d3_test_phrasing_disjoint": len((d3_phr["train"] | d3_phr["val"]) & d3_phr["test"]) == 0,
    }
    assert all(checks.values()), f"Disjointness audit FAILED: {checks}"
    return checks


# ---------------------------------------------------------------------------
# Pure Zero-NN Base Manifold & Unsupervised/Hand-Built Fiber Encoders
# ---------------------------------------------------------------------------
class BaseTextEncoder:
    """Pure Zero-NN centered CC_dirJW_p0.5 encoder + train-only PCA for B^{32} and prompt features."""

    def __init__(self, tok: tokenizers.Tokenizer, Z_concat: np.ndarray) -> None:
        self.tok = tok
        Z64 = np.asarray(Z_concat, dtype=np.float64)
        self.Z_c = row_l2_normalize(Z64 - np.mean(Z64, axis=0, keepdims=True))
        self.pca_mean: Optional[np.ndarray] = None
        self.pca_proj: Optional[np.ndarray] = None
        self.step_pca_mean: Optional[np.ndarray] = None
        self.step_pca_proj: Optional[np.ndarray] = None

    def embed_text_256(self, text: str) -> np.ndarray:
        ids = self.tok.encode(" " + text).ids
        if not ids:
            v = np.zeros(self.Z_c.shape[1], dtype=np.float64)
            v[0] = 1.0
            return v
        v = np.mean(self.Z_c[ids], axis=0)
        nrm = float(np.linalg.norm(v))
        return v / nrm if nrm > 1e-12 else v

    def fit_train_only_pcas(self, train_problems: Sequence[Dict[str, Any]], dim: int = 32) -> None:
        E_pr = np.stack([self.embed_text_256(p["prompt"]) for p in train_problems], axis=0)
        self.pca_mean = np.mean(E_pr, axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(E_pr - self.pca_mean, full_matrices=False)
        self.pca_proj = Vt[:dim].T

        E_st = np.stack(
            [np.mean([self.embed_text_256(st) for st in p["step_norm_texts"]], axis=0) for p in train_problems],
            axis=0,
        )
        self.step_pca_mean = np.mean(E_st, axis=0, keepdims=True)
        _, _, Vt_s = np.linalg.svd(E_st - self.step_pca_mean, full_matrices=False)
        self.step_pca_proj = Vt_s[:dim].T

    def encode_base_b32(self, prompt_text: str) -> np.ndarray:
        assert self.pca_mean is not None and self.pca_proj is not None
        e = self.embed_text_256(prompt_text)[None, :]
        b = ((e - self.pca_mean) @ self.pca_proj)[0]
        nrm = float(np.linalg.norm(b))
        return b / nrm if nrm > 1e-12 else b

    def encode_step_bag_32(self, step_norm_texts: Sequence[str]) -> np.ndarray:
        assert self.step_pca_mean is not None and self.step_pca_proj is not None
        e = np.mean([self.embed_text_256(st) for st in step_norm_texts], axis=0, keepdims=True)
        v = ((e - self.step_pca_mean) @ self.step_pca_proj)[0]
        nrm = float(np.linalg.norm(v))
        return v / nrm if nrm > 1e-12 else v


class UnsupervisedCCFiberEncoder:
    """
    100% UNSUPERVISED Transition-Graph Coherence Capital Fiber Encoder (Wave 17-B Thm 3):
    Zero hand-built state coordinate frames, zero SVD, zero neural networks.
    Each unsupervised base sector s in {0..K-1} discovers its own FIBER_DIM (24D) unit-sphere
    coordinates strictly from the black-box donor's observed opaque-symbol transitions in train!
    """

    def __init__(self, sector_fibers: Dict[int, Dict[str, Any]], dim: int = FIBER_DIM) -> None:
        self.sector_fibers = sector_fibers
        self.dim = int(dim)
        self.fallback_vec = np.zeros(self.dim, dtype=np.float64)
        self.fallback_vec[-1] = 1.0

    def encode_symbol(self, sector_id: int, sym: str) -> np.ndarray:
        sf = self.sector_fibers[int(sector_id)]
        idx = sf["state_to_idx"].get(sym)
        if idx is None:
            return self.fallback_vec.copy()
        return sf["Z_fiber"][idx].copy()


class HandBuiltDiagnosticFiberEncoder:
    """Diagnostic-only hand-built analytical fiber (S_3 9D + Aff(Z/31Z) 11D cyclotomic + D_4 8D in R^{24}) for comparison."""

    def __init__(self, seed_fiber: int = 13005, dim: int = FIBER_DIM) -> None:
        self.dim = int(dim)
        rng = np.random.default_rng(seed_fiber)
        Q_f, _ = np.linalg.qr(rng.standard_normal((self.dim, self.dim)))
        self.Q_fiber = Q_f
        self.d3_lut = {f"d3:{d},{s}": i for i, (d, s) in enumerate(ALL_D3_STATES)}

    def encode_symbol(self, _sector_id: int, sym: str) -> np.ndarray:
        raw = np.zeros(self.dim, dtype=np.float64)
        if sym.startswith("d1:"):
            parts = [int(x) for x in sym[3:].split(",")]
            inv_s3 = 1.0 / math.sqrt(3.0)
            for slot, obj in enumerate(parts):
                raw[3 * slot + obj] = inv_s3
        elif sym.startswith("d2:"):
            idx = int(sym[3:]) % 31
            raw[0] = 1.0 / math.sqrt(11.0)
            ang = 2.0 * math.pi * CYCLOTOMIC_H * float(idx) / 31.0
            sc = math.sqrt(2.0 / 11.0)
            raw[1:6] = sc * np.cos(ang)
            raw[6:11] = sc * np.sin(ang)
        else:
            raw[self.d3_lut[sym]] = 1.0
        return self.Q_fiber @ raw


def fit_unsupervised_clusters_multistart(
    X: np.ndarray,
    n_clusters: int,
    n_restarts: int = 20,
    base_seed: int = 13010,
) -> Tuple[np.ndarray, np.ndarray]:
    X_u = row_l2_normalize(X)
    best_obj = -1e18
    best_res: Optional[Tuple[np.ndarray, np.ndarray]] = None
    for r in range(n_restarts):
        cents, labels = _deterministic_kmeans_sphere(X_u, n_clusters=n_clusters, n_iter=40, seed=base_seed + r)
        n_nonempty = len(set(labels.tolist()))
        obj = float(np.sum(np.max(X_u @ cents.T, axis=1))) + 1000.0 * float(n_nonempty)
        if obj > best_obj:
            best_obj = obj
            best_res = (cents, labels)
    assert best_res is not None
    return best_res


# ---------------------------------------------------------------------------
# Transition & Bank Helpers
# ---------------------------------------------------------------------------
def extract_opaque_transitions_from_states(
    problems_sub: List[Dict[str, Any]],
    states_by_pid: Dict[int, List[Optional[Any]]],
    sec_by_pid: Dict[int, int],
    b32_by_pid: Dict[int, np.ndarray],
    move_ids_by_pid: Dict[int, List[int]],
) -> List[Tuple[int, int, np.ndarray, int, str, str]]:
    """Return list of (problem_id, sector_id, b_vec, move_id, src_sym, dst_sym) strictly from raw donor states."""
    out: List[Tuple[int, int, np.ndarray, int, str, str]] = []
    for p in problems_sub:
        pid = p["problem_id"]
        emitted = states_by_pid.get(pid)
        if not emitted:
            continue
        dom = p["domain"]
        sec = sec_by_pid[pid]
        b_vec = b32_by_pid[pid]
        mids = move_ids_by_pid[pid]
        prev_sym: Optional[str] = init_opaque_symbol(p)
        for k, st_k in enumerate(emitted):
            if st_k is None:
                prev_sym = None
                continue
            next_sym = state_to_opaque_symbol(dom, st_k)
            if prev_sym is not None:
                out.append((pid, sec, b_vec, int(mids[k]), prev_sym, next_sym))
            prev_sym = next_sym
    return out


def filter_in_vocab_transitions(
    trans_records: Sequence[Tuple[int, int, np.ndarray, int, str, str]],
    fiber_enc: Any,
) -> Tuple[List[Tuple[int, int, np.ndarray, int, str, str]], int]:
    """Drop any transition whose source or destination symbol is out-of-vocabulary in fiber_enc."""
    if not isinstance(fiber_enc, UnsupervisedCCFiberEncoder):
        return list(trans_records), 0
    kept: List[Tuple[int, int, np.ndarray, int, str, str]] = []
    n_dropped = 0
    for rec in trans_records:
        sec, src_sym, dst_sym = rec[1], rec[4], rec[5]
        lut = fiber_enc.sector_fibers[int(sec)]["state_to_idx"]
        if src_sym in lut and dst_sym in lut:
            kept.append(rec)
        else:
            n_dropped += 1
    return kept, n_dropped


def encode_transitions_on_fiber(
    trans_records: Sequence[Tuple[int, int, np.ndarray, int, str, str]],
    fiber_enc: Any,
    fiber_dim: int = FIBER_DIM,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    D_f = int(getattr(fiber_enc, "dim", fiber_dim))
    kept, _ = filter_in_vocab_transitions(trans_records, fiber_enc)
    if not kept:
        return np.zeros((0, 32)), np.zeros((0, D_f)), np.zeros((0, D_f)), np.zeros((0,), dtype=np.int64)
    B_l, Zp_l, Zn_l, M_l = [], [], [], []
    for _pid, sec, b_vec, mid, src_sym, dst_sym in kept:
        B_l.append(b_vec)
        Zp_l.append(fiber_enc.encode_symbol(sec, src_sym))
        Zn_l.append(fiber_enc.encode_symbol(sec, dst_sym))
        M_l.append(int(mid))
    return np.stack(B_l), np.stack(Zp_l), np.stack(Zn_l), np.asarray(M_l, dtype=np.int64)


def build_unsupervised_cc_encoder_from_transitions(
    train_problems: List[Dict[str, Any]],
    trans_records: Sequence[Tuple[int, int, np.ndarray, int, str, str]],
    sec_by_pid: Dict[int, int],
    n_sectors: int = 3,
    dim: int = FIBER_DIM,
) -> Tuple[UnsupervisedCCFiberEncoder, Dict[int, Dict[str, Any]]]:
    """
    Build UnsupervisedCCFiberEncoder strictly from train-only candidate/observed opaque symbols
    and raw black-box donor transitions (ZERO test peeking, ZERO hand-built frames!).
    """
    sector_fibers: Dict[int, Dict[str, Any]] = {}
    sector_diag: Dict[int, Dict[str, Any]] = {}
    for s in range(n_sectors):
        # Collect opaque symbol alphabet strictly from train problems in sector s + observed train transitions
        syms_s: List[str] = []
        for p in train_problems:
            if sec_by_pid[p["problem_id"]] != s:
                continue
            dom = p["domain"]
            syms_s.append(init_opaque_symbol(p))
            for c in p["candidates"]:
                syms_s.append(state_to_opaque_symbol(dom, c))
        obs_pairs_s: List[Tuple[str, str]] = []
        for _pid, sec, _b, _m, src, dst in trans_records:
            if sec == s:
                obs_pairs_s.append((src, dst))
                syms_s.append(src)
                syms_s.append(dst)
        vocab_s = sorted(set(syms_s))
        disc = discover_unsupervised_transition_fiber(
            obs_pairs_s, vocab_s, dim=dim, p=1.0, n_steps=80, self_loop=0.5, seed=13001 + s
        )
        sector_fibers[s] = disc
        sector_diag[s] = {
            "n_states_vocab": int(disc["n_states"]),
            "n_observed_states": int(disc["n_observed_states"]),
            "n_transitions_used": int(disc["n_transitions_used"]),
            "d_eff_pr": float(disc["d_eff_pr"]),
            "max_off_diag_cos": float(disc["max_off_diag_cos"]),
            "monotone_legal": bool(disc["monotone_legal"]),
        }
    return UnsupervisedCCFiberEncoder(sector_fibers, dim=dim), sector_diag


def fit_bank(
    B_ctx: np.ndarray,
    Zp: np.ndarray,
    Zn: np.ndarray,
    mids: np.ndarray,
    n_moves: int,
    n_sectors: int,
    mode: str,
    shrink_lambda: float = 0.0,
    ridge_lambda: float = 1e-2,
    centroids_override: Optional[np.ndarray] = None,
    seed: int = 13002,
    fiber_dim: int = FIBER_DIM,
) -> Dict[str, Any]:
    D_f = int(Zp.shape[1]) if len(Zp) > 0 else int(fiber_dim)
    if len(Zp) == 0:
        K = centroids_override.shape[0] if centroids_override is not None else max(1, n_sectors)
        cents = centroids_override.copy() if centroids_override is not None else np.eye(K, 32, dtype=np.float64)
        return {
            "mode": f"{mode}_empty_fallback",
            "n_sectors": K,
            "n_moves": n_moves,
            "dim": D_f,
            "centroids": cents,
            "R_sectors": np.broadcast_to(np.eye(D_f, dtype=np.float64), (K, n_moves, D_f, D_f)).copy(),
            "max_orth_err": 0.0,
            "mean_commutator_frob": 0.0,
            "max_commutator_frob": 0.0,
            "n_transitions": 0,
        }
    sec_ov = None
    if centroids_override is not None:
        sec_ov = np.argmax(row_l2_normalize(B_ctx) @ centroids_override.T, axis=1).astype(np.int64)
    if mode == "procrustes":
        bank = fit_sector_step_procrustes_bank(
            Zp, Zn, mids, n_moves=n_moves, n_sectors=n_sectors, shrink_lambda=shrink_lambda,
            seed=seed, B_ctx=B_ctx, centroids_override=centroids_override, sector_labels_override=sec_ov,
        )
    elif mode == "abelian":
        bank = fit_abelian_step_bank(
            Zp, Zn, mids, n_moves=n_moves, n_sectors=n_sectors,
            seed=seed, B_ctx=B_ctx, centroids_override=centroids_override, sector_labels_override=sec_ov,
        )
    elif mode == "ridge":
        bank = fit_ridge_step_bank(
            Zp, Zn, mids, n_moves=n_moves, n_sectors=n_sectors, ridge_lambda=ridge_lambda,
            seed=seed, B_ctx=B_ctx, centroids_override=centroids_override, sector_labels_override=sec_ov,
        )
    elif mode == "identity":
        K = centroids_override.shape[0] if centroids_override is not None else 1
        cents = centroids_override.copy() if centroids_override is not None else np.eye(1, 32, dtype=np.float64)
        bank = {
            "mode": "identity_fiber",
            "n_sectors": K,
            "n_moves": n_moves,
            "dim": D_f,
            "centroids": cents,
            "R_sectors": np.broadcast_to(np.eye(D_f, dtype=np.float64), (K, n_moves, D_f, D_f)).copy(),
            "max_orth_err": 0.0,
            "mean_commutator_frob": 0.0,
            "max_commutator_frob": 0.0,
        }
    else:
        raise ValueError(mode)
    bank["n_transitions"] = int(len(Zp))
    return bank


def evaluate_bank_on_split(
    problems_sub: List[Dict[str, Any]],
    bank: Dict[str, Any],
    fiber_enc: Any,
    sec_by_pid: Dict[int, int],
    b32_by_pid: Dict[int, np.ndarray],
    move_ids_by_pid: Dict[int, List[int]],
) -> Dict[str, Any]:
    hits: List[float] = []
    dom_buckets: Dict[str, List[float]] = {"d1_s3_swap": [], "d2_affine_neg": [], "d3_dihedral_d4": []}
    fold_all: Dict[int, List[float]] = {f: [] for f in range(20)}
    fold_d3: Dict[int, List[float]] = {f: [] for f in range(20)}
    max_assoc_err = 0.0

    for p in problems_sub:
        pid = p["problem_id"]
        dom = p["domain"]
        sec = sec_by_pid[pid]
        f0 = fiber_enc.encode_symbol(sec, init_opaque_symbol(p))
        ro = rollout_associative_step_chain(
            f0, move_ids_by_pid[pid], bank, base_vec=b32_by_pid[pid], renorm_each_step=True
        )
        zf = ro["z_final"]
        max_assoc_err = max(max_assoc_err, float(ro["associativity_err"]))
        cvecs = np.stack([fiber_enc.encode_symbol(sec, state_to_opaque_symbol(dom, c)) for c in p["candidates"]], axis=0)
        scores = cvecs @ zf
        max_s = float(np.max(scores))
        tied = np.where(scores >= max_s - 1e-12)[0]
        hit = (1.0 / float(len(tied))) if int(p["gt_cand_idx"]) in tied else 0.0
        hits.append(hit)
        dom_buckets[dom].append(hit)
        fid = int(p["fold_id"])
        if fid >= 0:
            fold_all[fid].append(hit)
            if dom == "d3_dihedral_d4":
                fold_d3[fid].append(hit)

    return {
        "acc": float(np.mean(hits)) if hits else 0.0,
        "d1_acc": float(np.mean(dom_buckets["d1_s3_swap"])) if dom_buckets["d1_s3_swap"] else 0.0,
        "d2_acc": float(np.mean(dom_buckets["d2_affine_neg"])) if dom_buckets["d2_affine_neg"] else 0.0,
        "d3_acc": float(np.mean(dom_buckets["d3_dihedral_d4"])) if dom_buckets["d3_dihedral_d4"] else 0.0,
        "fold_accs": [float(np.mean(fold_all[f])) for f in range(20)] if any(fold_all.values()) else [],
        "d3_fold_accs": [float(np.mean(fold_d3[f])) for f in range(20)] if any(fold_d3.values()) else [],
        "max_associativity_err": float(max_assoc_err),
    }


def build_step_shuffled_states(
    train_problems: List[Dict[str, Any]],
    orig_states_by_pid: Dict[int, List[Optional[Any]]],
) -> Dict[int, List[Optional[Any]]]:
    rng = np.random.default_rng(13032)
    out: Dict[int, List[Optional[Any]]] = {}
    for p in train_problems:
        pid = p["problem_id"]
        st = orig_states_by_pid[pid]
        L = len(st)
        perm = np.arange(L)
        if L >= 2:
            for _ in range(16):
                cand = rng.permutation(L)
                if not np.array_equal(cand, np.arange(L)):
                    perm = cand
                    break
        out[pid] = [st[int(i)] for i in perm]
    return out


# ---------------------------------------------------------------------------
# Family 4 H4c — Equal-Token 3-Domain-Stratified Black-Box Fingerprinting
# ---------------------------------------------------------------------------
def truncate_seqs_to_budget(seqs: Sequence[Sequence[int]], budget: int) -> List[List[int]]:
    out: List[List[int]] = []
    rem = int(budget)
    for s in seqs:
        if rem <= 0:
            break
        if len(s) <= rem:
            out.append(list(s))
            rem -= len(s)
        else:
            out.append(list(s[:rem]))
            rem = 0
    return out


def run_h4c_equal_token_fingerprint(
    tok: tokenizers.Tokenizer,
    train_problems: List[Dict[str, Any]],
    q4_traces: Dict[int, Dict[str, Any]],
    q06_traces: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    print("\n[H4c] Running 3-Domain-Stratified Equal-Token O(d) Gram Fingerprinting (Qwen3-4B vs Qwen3-0.6B)...", flush=True)
    tok_q4 = {p["problem_id"]: tok.encode(q4_traces[p["problem_id"]]["raw_text"]).ids for p in train_problems}
    tok_q06 = {p["problem_id"]: tok.encode(q06_traces[p["problem_id"]]["raw_text"]).ids for p in train_problems}

    # Build 20 strictly disjoint, identically 3-domain-stratified halves: 2 D1 + 2 D2 + 2 D3 = 6 prompts per half!
    rng = np.random.default_rng(13041)
    by_dom: Dict[str, List[int]] = {"d1_s3_swap": [], "d2_affine_neg": [], "d3_dihedral_d4": []}
    for p in train_problems:
        by_dom[p["domain"]].append(p["problem_id"])
    for d in by_dom:
        rng.shuffle(by_dom[d])

    cross_d, within_d, common_ns = [], [], []
    thm5a_all_hold = True
    for f in range(20):
        h1 = [by_dom[d][4 * f + j] for d in ("d1_s3_swap", "d2_affine_neg", "d3_dihedral_d4") for j in (0, 1)]
        h2 = [by_dom[d][4 * f + j] for d in ("d1_s3_swap", "d2_affine_neg", "d3_dihedral_d4") for j in (2, 3)]
        assert len(h1) == 6 and len(h2) == 6 and not (set(h1) & set(h2))
        budget = min(
            sum(len(tmap[pid]) for pid in half)
            for tmap in (tok_q4, tok_q06)
            for half in (h1, h2)
        )
        mans = {}
        for dname, tmap in (("q4", tok_q4), ("q06", tok_q06)):
            for hi, hpids in enumerate((h1, h2)):
                seqs = truncate_seqs_to_budget([tmap[pid] for pid in hpids], budget)
                mans[(dname, hi)] = build_trace_coherence_capital_manifold(
                    seqs, dim=32, window=4, p=1.0, n_steps=60, seed=13001, min_count=1, max_vocab=512
                )
        vsets = [set(mans[k]["active_token_ids"].tolist()) for k in (("q4", 0), ("q4", 1), ("q06", 0), ("q06", 1))]
        common = sorted(set.intersection(*vsets))
        assert len(common) >= 4, f"Fold {f}: insufficient common vocab ({len(common)})"
        common_ns.append(len(common))

        def _sub(dn: str, hi: int) -> np.ndarray:
            m = mans[(dn, hi)]
            lut = {int(tid): i for i, tid in enumerate(m["active_token_ids"].tolist())}
            return m["Z"][[lut[tid] for tid in common]]

        Za0, Za1, Zb0, Zb1 = _sub("q4", 0), _sub("q4", 1), _sub("q06", 0), _sub("q06", 1)
        rc1 = o_d_invariant_gram_distance(Za0, Zb1)
        rc2 = o_d_invariant_gram_distance(Za1, Zb0)
        rwa = o_d_invariant_gram_distance(Za0, Za1)
        rwb = o_d_invariant_gram_distance(Zb0, Zb1)
        thm5a_all_hold = thm5a_all_hold and all(r["thm5a_bound_holds"] for r in (rc1, rc2, rwa, rwb))
        cross_d.append(0.5 * (rc1["gram_dist_per_node"] + rc2["gram_dist_per_node"]))
        within_d.append(0.5 * (rwa["gram_dist_per_node"] + rwb["gram_dist_per_node"]))

    stat = exact_paired_wilcoxon(cross_d, within_d, seed=13943)
    print(
        f"  [H4c DONE] cross={np.mean(cross_d):.4f} vs within={np.mean(within_d):.4f} "
        f"(d={stat['mean_diff']:+.4f}, w/t/l={stat['wins']}/{stat['ties']}/{stat['losses']}, "
        f"p={stat['p_exact_two_sided']:.2e}, mean_common_vocab={np.mean(common_ns):.1f})",
        flush=True,
    )
    return {
        "wilcoxon": stat,
        "thm5a_bound_all_hold": bool(thm5a_all_hold),
        "mean_common_vocab": float(np.mean(common_ns)),
        "fold_cross": cross_d,
        "fold_within": within_d,
    }


def score_teacher_mc6(prob: Dict[str, Any], rec: Dict[str, Any]) -> Tuple[float, str]:
    """
    Fair 6-candidate multiple-choice parity scorer for black-box neural teacher (Opus P1-2):
      - parsed_final == gt_final -> 1.0 ('correct')
      - parsed_final in candidates (wrong choice) -> 0.0 ('wrong_candidate')
      - parse failure or parsed value outside the 6 candidates -> 1/6 ('parse_fail' / 'out_of_candidates')
    Matches the Zero-NN student's 6-candidate choice floor cleanly.
    """
    pf = rec.get("parsed_final")
    if pf == prob["gt_final"]:
        return 1.0, "correct"
    if pf is not None and pf in prob["candidates"]:
        return 0.0, "wrong_candidate"
    floor = 1.0 / float(len(prob["candidates"]))
    if pf is None:
        return floor, "parse_fail"
    return floor, "out_of_candidates"


def eval_candidate_structure_baseline(test_problems: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Diagnostic-only baseline scoring candidate lists purely from candidate geometry (zero prompt/trace input)."""
    dom_hits: Dict[str, List[float]] = {"d1_s3_swap": [], "d2_affine_neg": [], "d3_dihedral_d4": []}
    for p in test_problems:
        dom, cands, gti = p["domain"], p["candidates"], int(p["gt_cand_idx"])
        if dom == "d1_s3_swap":
            h = 1.0 / float(len(cands))
        elif dom == "d2_affine_neg":
            cset = set(cands)
            sc = [int((c - 1) in cset) + int((c + 1) in cset) for c in cands]
            mx = max(sc)
            tied = [i for i, v in enumerate(sc) if v == mx]
            h = (1.0 / float(len(tied))) if gti in tied else 0.0
        else:
            cset = set((d, s) for d, s in cands)
            sc = [int((d, "down" if s == "up" else "up") in cset) for d, s in cands]
            mx = max(sc)
            tied = [i for i, v in enumerate(sc) if v == mx]
            h = (1.0 / float(len(tied))) if gti in tied else 0.0
        dom_hits[dom].append(h)
    all_h = dom_hits["d1_s3_swap"] + dom_hits["d2_affine_neg"] + dom_hits["d3_dihedral_d4"]
    return {
        "acc": float(np.mean(all_h)) if all_h else 0.0,
        "d1_acc": float(np.mean(dom_hits["d1_s3_swap"])) if dom_hits["d1_s3_swap"] else 0.0,
        "d2_acc": float(np.mean(dom_hits["d2_affine_neg"])) if dom_hits["d2_affine_neg"] else 0.0,
        "d3_acc": float(np.mean(dom_hits["d3_dihedral_d4"])) if dom_hits["d3_dihedral_d4"] else 0.0,
    }


def load_jsonl_by_pid(path: Path) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        out[int(rec["problem_id"])] = rec
    return out


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    print(f"[EXP-NEXT-13 Pure Zero-NN Unsupervised Fiber & Fisher Suite] Starting (UTC {datetime.now(timezone.utc).isoformat()})", flush=True)

    probs_path = CACHE_DIR / "exp_next_13_problems.json"
    man_path = CACHE_DIR / "exp_next_13_traces_manifest.json"
    problems: List[Dict[str, Any]] = json.loads(probs_path.read_text(encoding="utf-8"))
    collector_manifest = json.loads(man_path.read_text(encoding="utf-8"))

    disjoint_audit = audit_split_disjointness(problems)
    print(f"  [Audit] Split disjointness 10/10 PASS: {disjoint_audit}", flush=True)

    train_problems = [p for p in problems if p["split"] == "train"]
    val_problems = [p for p in problems if p["split"] == "val"]
    test_problems = [p for p in problems if p["split"] == "test"]
    assert len(train_problems) == 270 and len(val_problems) == 90 and len(test_problems) == 180

    q4_traces = load_jsonl_by_pid(CACHE_DIR / "exp_next_13_traces_qwen3_4b.jsonl")
    q06_traces = load_jsonl_by_pid(CACHE_DIR / "exp_next_13_traces_qwen3_06b.jsonl")
    q4_s1 = load_jsonl_by_pid(CACHE_DIR / "exp_next_13_traces_qwen3_4b_train_s1.jsonl")
    q4_s2 = load_jsonl_by_pid(CACHE_DIR / "exp_next_13_traces_qwen3_4b_train_s2.jsonl")

    # Teacher A test fold accuracies: confirmatory fair 6-candidate parity (MC6) + raw open-ended EM diagnostics
    q4_test_folds_mc6: Dict[int, List[float]] = {f: [] for f in range(20)}
    q4_test_folds_raw: Dict[int, List[float]] = {f: [] for f in range(20)}
    q4_outcome_counts: Counter = Counter()
    q4_no_final_line = 0
    for p in test_problems:
        rec_p = q4_traces[p["problem_id"]]
        sc_mc6, tag = score_teacher_mc6(p, rec_p)
        q4_test_folds_mc6[int(p["fold_id"])].append(sc_mc6)
        q4_test_folds_raw[int(p["fold_id"])].append(1.0 if rec_p["final_correct"] else 0.0)
        q4_outcome_counts[tag] += 1
        if not re.search(r"\bfinal\b", rec_p.get("raw_text", ""), flags=re.IGNORECASE):
            q4_no_final_line += 1
    q4_teacher_fold_accs = [float(np.mean(q4_test_folds_mc6[f])) for f in range(20)]
    q4_teacher_test_acc = float(np.mean(q4_teacher_fold_accs))
    q4_teacher_raw_em_fold_accs = [float(np.mean(q4_test_folds_raw[f])) for f in range(20)]
    q4_teacher_raw_em_test_acc = float(np.mean(q4_teacher_raw_em_fold_accs))
    q4_teacher_diagnostics = {
        "mc6_test_acc": q4_teacher_test_acc,
        "raw_em_test_acc": q4_teacher_raw_em_test_acc,
        "outcome_counts": dict(q4_outcome_counts),
        "parse_fail_rate": float(q4_outcome_counts["parse_fail"] / float(len(test_problems))),
        "out_of_candidates_rate": float(q4_outcome_counts["out_of_candidates"] / float(len(test_problems))),
        "no_final_line_rate": float(q4_no_final_line / float(len(test_problems))),
    }
    cand_struct_diag = eval_candidate_structure_baseline(test_problems)
    print(
        f"  [Teacher & Baselines] Qwen3-4B test: MC6={q4_teacher_test_acc:.4f} (raw_EM={q4_teacher_raw_em_test_acc:.4f}, "
        f"outcomes={dict(q4_outcome_counts)}); cand_struct_only={cand_struct_diag['acc']:.4f}",
        flush=True,
    )

    # 1. Load neutral GPT-2 BPE tokenizer & frozen CC_dirJW_p0.5 atlas
    gpt2_tok = tokenizers.Tokenizer.from_file(str(GPT2_TOK_JSON))
    Z_concat = np.load(CC_ATLAS_PATH, allow_pickle=False)["Z_concat"]
    base_enc = BaseTextEncoder(gpt2_tok, Z_concat)
    base_enc.fit_train_only_pcas(train_problems, dim=32)

    b32_by_pid: Dict[int, np.ndarray] = {p["problem_id"]: base_enc.encode_base_b32(p["prompt"]) for p in problems}
    B_tr_mat = np.stack([b32_by_pid[p["problem_id"]] for p in train_problems], axis=0)

    # Unsupervised K=3 base sectors strictly on train B^{32} (zero domain labels!)
    centroids_k3, train_sec3 = fit_unsupervised_clusters_multistart(B_tr_mat, n_clusters=3, n_restarts=25, base_seed=13002)
    centroids_k1, _ = _deterministic_kmeans_sphere(B_tr_mat, n_clusters=1, n_iter=35, seed=13002)
    sec_by_pid: Dict[int, int] = {
        p["problem_id"]: int(np.argmax(b32_by_pid[p["problem_id"]] @ centroids_k3.T)) for p in problems
    }
    sec_k1_by_pid: Dict[int, int] = {p["problem_id"]: 0 for p in problems}

    # Diagnostic check: unsupervised K=3 sector-to-domain purity (majority vote on train, applied to val/test)
    sec_to_dom_train: Dict[int, str] = {}
    for s in range(3):
        doms_s = [p["domain"] for p in train_problems if sec_by_pid[p["problem_id"]] == s]
        sec_to_dom_train[s] = Counter(doms_s).most_common(1)[0][0]
    sec_purity: Dict[str, float] = {}
    for sp_name, sp_probs in [("train", train_problems), ("val", val_problems), ("test", test_problems)]:
        sec_purity[sp_name] = float(np.mean([sec_to_dom_train[sec_by_pid[p["problem_id"]]] == p["domain"] for p in sp_probs]))

    # Unsupervised M_ops=4 move centroids strictly inside each train base sector
    move_cents_by_sec: Dict[int, np.ndarray] = {}
    for s in range(3):
        embs_s = [
            base_enc.embed_text_256(stxt)
            for p in train_problems
            if sec_by_pid[p["problem_id"]] == s
            for stxt in p["step_norm_texts"]
        ]
        mc_s, _ = fit_unsupervised_clusters_multistart(np.stack(embs_s, axis=0), n_clusters=4, n_restarts=20, base_seed=13010 + 100 * s)
        move_cents_by_sec[s] = mc_s

    move_ids_by_pid: Dict[int, List[int]] = {}
    for p in problems:
        pid = p["problem_id"]
        mc_s = move_cents_by_sec[sec_by_pid[pid]]
        move_ids_by_pid[pid] = [int(np.argmax(base_enc.embed_text_256(stxt) @ mc_s.T)) for stxt in p["step_norm_texts"]]

    # Standalone fair K=1 global unsupervised move clustering (M=12 matching 3x4 ops, plus M=4 diag)
    embs_all_tr = np.stack([base_enc.embed_text_256(stxt) for p in train_problems for stxt in p["step_norm_texts"]], axis=0)
    move_cents_k1_m12, _ = fit_unsupervised_clusters_multistart(embs_all_tr, n_clusters=12, n_restarts=30, base_seed=13099)
    move_cents_k1_m4, _ = fit_unsupervised_clusters_multistart(embs_all_tr, n_clusters=4, n_restarts=25, base_seed=13098)
    move_ids_k1_m12: Dict[int, List[int]] = {
        p["problem_id"]: [int(np.argmax(base_enc.embed_text_256(stxt) @ move_cents_k1_m12.T)) for stxt in p["step_norm_texts"]]
        for p in problems
    }
    move_ids_k1_m4: Dict[int, List[int]] = {
        p["problem_id"]: [int(np.argmax(base_enc.embed_text_256(stxt) @ move_cents_k1_m4.T)) for stxt in p["step_norm_texts"]]
        for p in problems
    }

    # Diagnostic check: zero-shot M=4 unseen-phrasing routing consistency across all 3 domains!
    op_votes: Dict[Tuple[str, str], Counter] = {}
    for p in train_problems:
        for op, mid in zip(p["ops"], move_ids_by_pid[p["problem_id"]]):
            op_votes.setdefault((p["domain"], op), Counter())[mid] += 1
    op_to_cluster = {k: cnt.most_common(1)[0][0] for k, cnt in op_votes.items()}
    move_consistency = {
        sp_name: float(
            np.mean([mid == op_to_cluster[(p["domain"], op)] for p in sp_probs for op, mid in zip(p["ops"], move_ids_by_pid[p["problem_id"]])])
        )
        for sp_name, sp_probs in [("train", train_problems), ("val", val_problems), ("test", test_problems)]
    }
    op_votes_k1: Dict[Tuple[str, str], Counter] = {}
    for p in train_problems:
        for op, mid in zip(p["ops"], move_ids_k1_m12[p["problem_id"]]):
            op_votes_k1.setdefault((p["domain"], op), Counter())[mid] += 1
    op_to_cluster_k1 = {k: cnt.most_common(1)[0][0] for k, cnt in op_votes_k1.items()}
    move_consistency_k1_m12 = {
        "n_distinct_clusters": int(len(set(op_to_cluster_k1.values()))),
        **{
            sp_name: float(
                np.mean([mid == op_to_cluster_k1[(p["domain"], op)] for p in sp_probs for op, mid in zip(p["ops"], move_ids_k1_m12[p["problem_id"]])])
            )
            for sp_name, sp_probs in [("train", train_problems), ("val", val_problems), ("test", test_problems)]
        },
    }
    print(
        f"  [Bundle] Unsupervised K=3 purity={sec_purity}; Zero-shot M=4 consistency={move_consistency}; "
        f"Fair K=1 global M=12 consistency={move_consistency_k1_m12}",
        flush=True,
    )

    # 2. Parse Raw Donor Traces & Discover 100% UNSUPERVISED Transition-Graph Coherence Capital Fibers (Z_CC & pooled Z_CC_K1)
    q4_tr_states = {p["problem_id"]: parse_trace_states_only(p, q4_traces[p["problem_id"]]["raw_text"]) for p in train_problems}
    q4_s1_states = {p["problem_id"]: parse_trace_states_only(p, q4_s1[p["problem_id"]]["raw_text"]) for p in train_problems}
    q4_s2_states = {p["problem_id"]: parse_trace_states_only(p, q4_s2[p["problem_id"]]["raw_text"]) for p in train_problems}
    q06_tr_states = {p["problem_id"]: parse_trace_states_only(p, q06_traces[p["problem_id"]]["raw_text"]) for p in train_problems}
    step_shuf_states = build_step_shuffled_states(train_problems, q4_tr_states)

    q4_trans = extract_opaque_transitions_from_states(train_problems, q4_tr_states, sec_by_pid, b32_by_pid, move_ids_by_pid)
    q4_trans_k1_m12 = extract_opaque_transitions_from_states(train_problems, q4_tr_states, sec_k1_by_pid, b32_by_pid, move_ids_k1_m12)
    q06_trans = extract_opaque_transitions_from_states(train_problems, q06_tr_states, sec_by_pid, b32_by_pid, move_ids_by_pid)
    shuf_trans = extract_opaque_transitions_from_states(train_problems, step_shuf_states, sec_by_pid, b32_by_pid, move_ids_by_pid)

    print(f"\n[Fiber Discovery] Solving 100% unsupervised transition-graph Coherence Capital fiber Z_CC (dim={FIBER_DIM}, {len(q4_trans)} Qwen3-4B train transitions)...", flush=True)
    cc_fiber_enc, cc_fiber_diag = build_unsupervised_cc_encoder_from_transitions(
        train_problems, q4_trans, sec_by_pid, n_sectors=3, dim=FIBER_DIM
    )
    cc_fiber_k1, cc_fiber_k1_diag = build_unsupervised_cc_encoder_from_transitions(
        train_problems, q4_trans_k1_m12, sec_k1_by_pid, n_sectors=1, dim=FIBER_DIM
    )
    cc_monotone_all = all(v["monotone_legal"] for v in cc_fiber_diag.values()) and all(
        v["monotone_legal"] for v in cc_fiber_k1_diag.values()
    )
    print(f"  [Z_CC Diagnostics] monotone_all={cc_monotone_all}, K=3 sectors={json.dumps(cc_fiber_diag)}, K=1 pooled={json.dumps(cc_fiber_k1_diag)}", flush=True)

    # Diagnostic hand-built fiber comparator (same FIBER_DIM=24)
    hand_fiber_enc = HandBuiltDiagnosticFiberEncoder(seed_fiber=13005, dim=FIBER_DIM)

    # 3. Family 1 (H1a, H1b, H1c) — Unsupervised Fiber Discovery on Uncurated Single-Draw Qwen3-4B (Zero Verifier!)
    print("\n[Family 1] Tuning shrink_lambda on val (90 problems) & evaluating unsupervised Z_CC on test (20 folds)...", flush=True)
    oov_counts: Dict[str, int] = {}
    _, oov_counts["q4_trans_k3"] = filter_in_vocab_transitions(q4_trans, cc_fiber_enc)
    _, oov_counts["q4_trans_k1"] = filter_in_vocab_transitions(q4_trans_k1_m12, cc_fiber_k1)
    _, oov_counts["shuf_trans"] = filter_in_vocab_transitions(shuf_trans, cc_fiber_enc)
    _, oov_counts["q06_trans"] = filter_in_vocab_transitions(q06_trans, cc_fiber_enc)

    Bq4, Zpq4, Znq4, Mq4 = encode_transitions_on_fiber(q4_trans, cc_fiber_enc)
    val_grid_f1: Dict[str, float] = {}
    best_val_f1, locked_lam = -1.0, 0.0
    for lam_c in (0.0, 0.1, 1.0, 5.0):
        bc = fit_bank(Bq4, Zpq4, Znq4, Mq4, 4, 3, "procrustes", shrink_lambda=lam_c, centroids_override=centroids_k3)
        ev_v = evaluate_bank_on_split(val_problems, bc, cc_fiber_enc, sec_by_pid, b32_by_pid, move_ids_by_pid)
        val_grid_f1[f"lam{lam_c}"] = float(ev_v["acc"])
        if ev_v["acc"] > best_val_f1 + 1e-12:
            best_val_f1, locked_lam = float(ev_v["acc"]), lam_c

    # Fair K=1 M=12 single-draw baseline with its own val-locked shrink_lambda
    Bq4_k1, Zpq4_k1, Znq4_k1, Mq4_k1 = encode_transitions_on_fiber(q4_trans_k1_m12, cc_fiber_k1)
    best_val_f1_k1, locked_lam_f1_k1 = -1.0, 0.0
    for lam_c in (0.0, 0.1, 1.0, 5.0):
        bc1 = fit_bank(Bq4_k1, Zpq4_k1, Znq4_k1, Mq4_k1, 12, 1, "procrustes", shrink_lambda=lam_c, centroids_override=centroids_k1)
        ev_v1 = evaluate_bank_on_split(val_problems, bc1, cc_fiber_k1, sec_k1_by_pid, b32_by_pid, move_ids_k1_m12)
        if ev_v1["acc"] > best_val_f1_k1 + 1e-12:
            best_val_f1_k1, locked_lam_f1_k1 = float(ev_v1["acc"]), lam_c

    bank_zcc_o24 = fit_bank(Bq4, Zpq4, Znq4, Mq4, 4, 3, "procrustes", shrink_lambda=locked_lam, centroids_override=centroids_k3)
    bank_zcc_k1 = fit_bank(Bq4_k1, Zpq4_k1, Znq4_k1, Mq4_k1, 12, 1, "procrustes", shrink_lambda=locked_lam_f1_k1, centroids_override=centroids_k1)
    bank_zcc_ab = fit_bank(Bq4, Zpq4, Znq4, Mq4, 4, 3, "abelian", centroids_override=centroids_k3)
    bank_zcc_id = fit_bank(Bq4, Zpq4, Znq4, Mq4, 4, 1, "identity", centroids_override=centroids_k1)

    Bsh, Zpsh, Znsh, Msh = encode_transitions_on_fiber(shuf_trans, cc_fiber_enc)
    bank_zcc_shuf = fit_bank(Bsh, Zpsh, Znsh, Msh, 4, 3, "procrustes", shrink_lambda=locked_lam, centroids_override=centroids_k3)

    Bq06, Zpq06, Znq06, Mq06 = encode_transitions_on_fiber(q06_trans, cc_fiber_enc)
    bank_zcc_q06 = fit_bank(Bq06, Zpq06, Znq06, Mq06, 4, 3, "procrustes", shrink_lambda=locked_lam, centroids_override=centroids_k3)

    # Hand-built diagnostic comparator on exact same Qwen3-4B transitions
    B_hb, Zp_hb, Zn_hb, M_hb = encode_transitions_on_fiber(q4_trans, hand_fiber_enc)
    bank_hb_o24 = fit_bank(B_hb, Zp_hb, Zn_hb, M_hb, 4, 3, "procrustes", shrink_lambda=locked_lam, centroids_override=centroids_k3)

    ev_zcc_o24 = evaluate_bank_on_split(test_problems, bank_zcc_o24, cc_fiber_enc, sec_by_pid, b32_by_pid, move_ids_by_pid)
    ev_zcc_k1 = evaluate_bank_on_split(test_problems, bank_zcc_k1, cc_fiber_k1, sec_k1_by_pid, b32_by_pid, move_ids_k1_m12)
    ev_zcc_ab = evaluate_bank_on_split(test_problems, bank_zcc_ab, cc_fiber_enc, sec_by_pid, b32_by_pid, move_ids_by_pid)
    ev_zcc_id = evaluate_bank_on_split(test_problems, bank_zcc_id, cc_fiber_enc, sec_by_pid, b32_by_pid, move_ids_by_pid)
    ev_zcc_shuf = evaluate_bank_on_split(test_problems, bank_zcc_shuf, cc_fiber_enc, sec_by_pid, b32_by_pid, move_ids_by_pid)
    ev_zcc_q06 = evaluate_bank_on_split(test_problems, bank_zcc_q06, cc_fiber_enc, sec_by_pid, b32_by_pid, move_ids_by_pid)
    ev_hb_o24 = evaluate_bank_on_split(test_problems, bank_hb_o24, hand_fiber_enc, sec_by_pid, b32_by_pid, move_ids_by_pid)

    for nm, ev_r, bk in [
        ("Z_CC O24 sector (Qwen3-4B)", ev_zcc_o24, bank_zcc_o24),
        ("Hand-Built Diag O24 (Qwen3-4B)", ev_hb_o24, bank_hb_o24),
        ("Z_CC O24 fair K=1 M=12", ev_zcc_k1, bank_zcc_k1),
        ("Z_CC Abelian SO2x12", ev_zcc_ab, bank_zcc_ab),
        ("Z_CC step_shuffled", ev_zcc_shuf, bank_zcc_shuf),
        ("Z_CC identity R=I", ev_zcc_id, bank_zcc_id),
        ("Z_CC O24 (Qwen3-0.6B)", ev_zcc_q06, bank_zcc_q06),
    ]:
        print(
            f"  {nm:32s}: test={ev_r['acc']:.4f} (D1={ev_r['d1_acc']:.4f}, D2={ev_r['d2_acc']:.4f}, D3={ev_r['d3_acc']:.4f}), "
            f"comm={bk.get('mean_commutator_frob', 0.0):.3f}, orth={bk.get('max_orth_err', 0.0):.1e}",
            flush=True,
        )
    print(f"  {'Qwen3-4B teacher (MC6 parity)':32s}: test={q4_teacher_test_acc:.4f} (raw_EM={q4_teacher_raw_em_test_acc:.4f})", flush=True)

    w_h1a_id = exact_paired_wilcoxon(ev_zcc_o24["fold_accs"], ev_zcc_id["fold_accs"], seed=13911)
    w_h1a_sh = exact_paired_wilcoxon(ev_zcc_o24["fold_accs"], ev_zcc_shuf["fold_accs"], seed=13912)
    h1a_iut = dict(w_h1a_id if w_h1a_id["p_exact_two_sided"] >= w_h1a_sh["p_exact_two_sided"] else w_h1a_sh)
    h1a_iut["binding_subtest"] = "vs_identity" if w_h1a_id["p_exact_two_sided"] >= w_h1a_sh["p_exact_two_sided"] else "vs_step_shuffled"
    h1a_iut["subtest_vs_identity"] = w_h1a_id
    h1a_iut["subtest_vs_step_shuffled"] = w_h1a_sh

    w_h1b = exact_paired_wilcoxon(ev_zcc_o24["fold_accs"], ev_zcc_ab["fold_accs"], seed=13913)
    w_h1b["mean_commutator_frob"] = float(bank_zcc_o24["mean_commutator_frob"])
    w_h1c = exact_paired_wilcoxon(ev_zcc_o24["fold_accs"], q4_teacher_fold_accs, seed=13914)
    w_h1c["diag_vs_teacher_raw_em"] = exact_paired_wilcoxon(ev_zcc_o24["fold_accs"], q4_teacher_raw_em_fold_accs, seed=13915)

    fam1 = apply_holm_bonferroni({
        "H1a_unsupervised_Zcc_vs_id_and_shuf": h1a_iut,
        "H1b_unsupervised_Zcc_vs_abelian": w_h1b,
        "H1c_unsupervised_Zcc_vs_qwen4b_teacher": w_h1c,
    })

    # 4. Family 2 (H2a, H2b, H2c) — 100% VERIFIER-FREE Self-Consistency Denoising & Contrastive Escape!
    print("\n[Family 2] Running Verifier-Free Multi-Draw Self-Consistency (H2a, H2b, H2c)...", flush=True)
    # Build per-step multi-draw records across (temp=0.0, s1, s2) strictly on train (ZERO ground-truth labels!)
    step_meta: List[Tuple[int, int, str, int, np.ndarray, int]] = []
    draw_step_records: List[List[Optional[Tuple[str, str]]]] = []
    prompt_agree_rates: Dict[int, float] = {}

    for p in train_problems:
        pid = p["problem_id"]
        dom = p["domain"]
        sec = sec_by_pid[pid]
        b_vec = b32_by_pid[pid]
        mids = move_ids_by_pid[pid]
        L = len(mids)
        init_sym = init_opaque_symbol(p)
        p_rates: List[float] = []
        for k in range(L):
            draws_k: List[Optional[Tuple[str, str]]] = []
            for st_map in (q4_tr_states, q4_s1_states, q4_s2_states):
                st_l = st_map[pid]
                pv_sym = init_sym if k == 0 else (state_to_opaque_symbol(dom, st_l[k - 1]) if st_l[k - 1] is not None else None)
                nv_sym = state_to_opaque_symbol(dom, st_l[k]) if st_l[k] is not None else None
                draws_k.append((pv_sym, nv_sym) if (pv_sym is not None and nv_sym is not None) else None)
            # Compute local pairwise agreement for prompt-level verifier-free precision!
            valid_k = [x for x in draws_k if x is not None]
            if len(valid_k) >= 2:
                cnt_k = Counter(valid_k)
                pm = sum(c * (c - 1) for c in cnt_k.values())
                p_rates.append(float(pm) / float(len(valid_k) * (len(valid_k) - 1)))
            step_meta.append((pid, sec, dom, k, b_vec, int(mids[k])))
            draw_step_records.append(draws_k)
        prompt_agree_rates[pid] = float(np.mean(p_rates)) if p_rates else 0.0

    # Lock min_agree in {2, 3} strictly on val (ZERO ground-truth train step labels!)
    sc_val_grid: Dict[str, float] = {}
    best_sc_val, locked_min_ag = -1.0, 2
    sc_cache: Dict[int, Dict[str, Any]] = {}
    for mag in (2, 3):
        sc_m = filter_transitions_by_self_consistency(draw_step_records, min_agree=mag)
        ag_recs = [
            (step_meta[t][0], step_meta[t][1], step_meta[t][4], step_meta[t][5], tr[0], tr[1])
            for t, tr in zip(sc_m["agree_step_indices"], sc_m["agree_transitions"])
        ]
        Ba, Zpa, Zna, Ma = encode_transitions_on_fiber(ag_recs, cc_fiber_enc)
        bk_a = fit_bank(Ba, Zpa, Zna, Ma, 4, 3, "procrustes", shrink_lambda=locked_lam, centroids_override=centroids_k3)
        ev_va = evaluate_bank_on_split(val_problems, bk_a, cc_fiber_enc, sec_by_pid, b32_by_pid, move_ids_by_pid)
        sc_val_grid[f"min_agree_{mag}"] = float(ev_va["acc"])
        sc_cache[mag] = {"sc": sc_m, "ag_recs": ag_recs, "bank": bk_a}
        if ev_va["acc"] > best_sc_val + 1e-12:
            best_sc_val, locked_min_ag = float(ev_va["acc"]), mag

    sc_locked = sc_cache[locked_min_ag]["sc"]
    ag_recs_locked = sc_cache[locked_min_ag]["ag_recs"]
    dis_recs_locked = [
        (step_meta[t][0], step_meta[t][1], step_meta[t][4], step_meta[t][5], tr[0], tr[1])
        for t, tr in zip(sc_locked["disagree_step_indices"], sc_locked["disagree_transitions"])
    ]
    all3_recs = (
        q4_trans
        + extract_opaque_transitions_from_states(train_problems, q4_s1_states, sec_by_pid, b32_by_pid, move_ids_by_pid)
        + extract_opaque_transitions_from_states(train_problems, q4_s2_states, sec_by_pid, b32_by_pid, move_ids_by_pid)
    )

    bank_sc_pos = sc_cache[locked_min_ag]["bank"]
    _, oov_counts["sc_agree"] = filter_in_vocab_transitions(ag_recs_locked, cc_fiber_enc)
    _, oov_counts["sc_disagree"] = filter_in_vocab_transitions(dis_recs_locked, cc_fiber_enc)
    _, oov_counts["sc_all3"] = filter_in_vocab_transitions(all3_recs, cc_fiber_enc)
    Bd, Zpd, Znd, Md = encode_transitions_on_fiber(dis_recs_locked, cc_fiber_enc)
    bank_sc_err = fit_bank(Bd, Zpd, Znd, Md, 4, 3, "procrustes", shrink_lambda=locked_lam, centroids_override=centroids_k3)
    Bm3, Zpm3, Znm3, Mm3 = encode_transitions_on_fiber(all3_recs, cc_fiber_enc)
    bank_sc_mix = fit_bank(Bm3, Zpm3, Znm3, Mm3, 4, 3, "procrustes", shrink_lambda=locked_lam, centroids_override=centroids_k3)

    # Fair standalone K=1 global pipeline on T_agree (pooled Z_CC_K1 + global M=12 + own val-locked shrink_lambda!)
    ag_recs_k1_m12 = [
        (step_meta[t][0], 0, step_meta[t][4], int(move_ids_k1_m12[step_meta[t][0]][step_meta[t][3]]), tr[0], tr[1])
        for t, tr in zip(sc_locked["agree_step_indices"], sc_locked["agree_transitions"])
    ]
    ag_recs_k1_m4 = [
        (step_meta[t][0], 0, step_meta[t][4], int(move_ids_k1_m4[step_meta[t][0]][step_meta[t][3]]), tr[0], tr[1])
        for t, tr in zip(sc_locked["agree_step_indices"], sc_locked["agree_transitions"])
    ]
    _, oov_counts["sc_agree_k1_m12"] = filter_in_vocab_transitions(ag_recs_k1_m12, cc_fiber_k1)
    Ba_k1, Zpa_k1, Zna_k1, Ma_k1 = encode_transitions_on_fiber(ag_recs_k1_m12, cc_fiber_k1)
    val_grid_k1_m12: Dict[str, float] = {}
    best_v_k1, locked_lam_k1 = -1.0, 0.0
    for lam_c in (0.0, 0.1, 1.0, 5.0):
        bk_c1 = fit_bank(Ba_k1, Zpa_k1, Zna_k1, Ma_k1, 12, 1, "procrustes", shrink_lambda=lam_c, centroids_override=centroids_k1)
        ev_c1 = evaluate_bank_on_split(val_problems, bk_c1, cc_fiber_k1, sec_k1_by_pid, b32_by_pid, move_ids_k1_m12)
        val_grid_k1_m12[f"lam{lam_c}"] = float(ev_c1["acc"])
        if ev_c1["acc"] > best_v_k1 + 1e-12:
            best_v_k1, locked_lam_k1 = float(ev_c1["acc"]), lam_c
    bank_sc_pos_k1 = fit_bank(Ba_k1, Zpa_k1, Zna_k1, Ma_k1, 12, 1, "procrustes", shrink_lambda=locked_lam_k1, centroids_override=centroids_k1)

    Ba_k1m4, Zpa_k1m4, Zna_k1m4, Ma_k1m4 = encode_transitions_on_fiber(ag_recs_k1_m4, cc_fiber_k1)
    best_v_k1m4, locked_lam_k1m4 = -1.0, 0.0
    for lam_c in (0.0, 0.1, 1.0, 5.0):
        bk_c4 = fit_bank(Ba_k1m4, Zpa_k1m4, Zna_k1m4, Ma_k1m4, 4, 1, "procrustes", shrink_lambda=lam_c, centroids_override=centroids_k1)
        ev_c4 = evaluate_bank_on_split(val_problems, bk_c4, cc_fiber_k1, sec_k1_by_pid, b32_by_pid, move_ids_k1_m4)
        if ev_c4["acc"] > best_v_k1m4 + 1e-12:
            best_v_k1m4, locked_lam_k1m4 = float(ev_c4["acc"]), lam_c
    bank_sc_pos_k1_m4 = fit_bank(Ba_k1m4, Zpa_k1m4, Zna_k1m4, Ma_k1m4, 4, 1, "procrustes", shrink_lambda=locked_lam_k1m4, centroids_override=centroids_k1)

    ev_sc_pos = evaluate_bank_on_split(test_problems, bank_sc_pos, cc_fiber_enc, sec_by_pid, b32_by_pid, move_ids_by_pid)
    ev_sc_err = evaluate_bank_on_split(test_problems, bank_sc_err, cc_fiber_enc, sec_by_pid, b32_by_pid, move_ids_by_pid)
    ev_sc_mix = evaluate_bank_on_split(test_problems, bank_sc_mix, cc_fiber_enc, sec_by_pid, b32_by_pid, move_ids_by_pid)
    ev_sc_pos_k1 = evaluate_bank_on_split(test_problems, bank_sc_pos_k1, cc_fiber_k1, sec_k1_by_pid, b32_by_pid, move_ids_k1_m12)
    ev_sc_pos_k1_m4 = evaluate_bank_on_split(test_problems, bank_sc_pos_k1_m4, cc_fiber_k1, sec_k1_by_pid, b32_by_pid, move_ids_k1_m4)

    # Size-matched H2a diagnostic: subsample T_agree to min(|T_agree|, |T_disagree|) across 10 draws
    n_sm = min(len(ag_recs_locked), len(dis_recs_locked))
    sm_accs, sm_folds = [], []
    if n_sm > 0:
        for sm_i in range(10):
            rng_sm = np.random.default_rng(13500 + sm_i)
            idx_sm = rng_sm.choice(len(ag_recs_locked), size=n_sm, replace=False)
            sub_ag = [ag_recs_locked[int(j)] for j in idx_sm]
            Bsm, Zpsm, Znsm, Msm = encode_transitions_on_fiber(sub_ag, cc_fiber_enc)
            bk_sm = fit_bank(Bsm, Zpsm, Znsm, Msm, 4, 3, "procrustes", shrink_lambda=locked_lam, centroids_override=centroids_k3)
            ev_sm = evaluate_bank_on_split(test_problems, bk_sm, cc_fiber_enc, sec_by_pid, b32_by_pid, move_ids_by_pid)
            sm_accs.append(ev_sm["acc"])
            sm_folds.append(ev_sm["fold_accs"])
    sm_fold_mean = np.mean(np.asarray(sm_folds, dtype=np.float64), axis=0).tolist() if sm_folds else [0.0] * 20
    h2a_size_matched_diag = {
        "n_transitions_matched": int(n_sm),
        "n_draws": len(sm_accs),
        "agree_subsampled_mean_acc": float(np.mean(sm_accs)) if sm_accs else 0.0,
        "agree_subsampled_std_acc": float(np.std(sm_accs, ddof=1)) if len(sm_accs) > 1 else 0.0,
        "disagree_acc": float(ev_sc_err["acc"]),
        "wilcoxon_size_matched_vs_disagree": exact_paired_wilcoxon(sm_fold_mean, ev_sc_err["fold_accs"], seed=13591),
    }

    # H2b: Strictly post-partition evaluation of true transition error rate on 20 disjoint, domain-stratified train folds!
    # Check exact single-step transition correctness via ground truth (evaluation ONLY — never used to fit any bank!)
    def _is_true_step_trans(pid: int, k: int, src_sym: str, dst_sym: str, p_lut: Dict[int, Dict[str, Any]]) -> bool:
        p = p_lut[pid]
        dom = p["domain"]
        op = p["ops"][k]
        if dom == "d1_s3_swap":
            a, b, c = [int(x) for x in src_sym[3:].split(",")]
            exp = {"swap_01": [b, a, c], "swap_12": [a, c, b], "swap_02": [c, b, a], "rotate_fwd": [c, a, b]}[op]
            return dst_sym == state_to_opaque_symbol(dom, exp)
        if dom == "d2_affine_neg":
            v = int(src_sym[3:])
            exp_v = {"double": 2 * v, "negate": -v, "add3": v + 3, "sub1": v - 1}[op]
            return dst_sym == state_to_opaque_symbol(dom, exp_v)
        d_str, s_str = src_sym[3:].split(",")
        di = D3_DIRS.index(d_str)
        oth = "down" if s_str == "up" else "up"
        if op == "turn_cw":
            exp_s = [D3_DIRS[(di + 1) % 4], s_str]
        elif op == "turn_ccw":
            exp_s = [D3_DIRS[(di - 1) % 4], s_str]
        elif op == "flip_h":
            exp_s = [{"North": "North", "South": "South", "East": "West", "West": "East"}[d_str], oth]
        else:
            exp_s = [{"North": "South", "South": "North", "East": "East", "West": "West"}[d_str], oth]
        return dst_sym == state_to_opaque_symbol(dom, exp_s)

    p_lut = {p["problem_id"]: p for p in problems}
    # Assign 20 disjoint, 3-domain-stratified train fold IDs
    rng_f2 = np.random.default_rng(13055)
    tr_fold_of_pid: Dict[int, int] = {}
    for dom_k in ("d1_s3_swap", "d2_affine_neg", "d3_dihedral_d4"):
        pids_d = [p["problem_id"] for p in train_problems if p["domain"] == dom_k]
        rng_f2.shuffle(pids_d)
        for i_d, pid in enumerate(pids_d):
            tr_fold_of_pid[pid] = i_d % 20

    ag_err_by_fold: Dict[int, List[float]] = {f: [] for f in range(20)}
    dis_err_by_fold: Dict[int, List[float]] = {f: [] for f in range(20)}
    dom_purity: Dict[str, Dict[str, Any]] = {d: {"ag_ok": 0, "ag_n": 0, "dis_err": 0, "dis_n": 0, "raw_ok": 0, "raw_n": 0} for d in ("d1_s3_swap", "d2_affine_neg", "d3_dihedral_d4")}

    for t, tr in zip(sc_locked["agree_step_indices"], sc_locked["agree_transitions"]):
        pid, _, dom, k, _, _ = step_meta[t]
        ok = _is_true_step_trans(pid, k, tr[0], tr[1], p_lut)
        ag_err_by_fold[tr_fold_of_pid[pid]].append(0.0 if ok else 1.0)
        dom_purity[dom]["ag_n"] += 1
        dom_purity[dom]["ag_ok"] += int(ok)
    for t, tr in zip(sc_locked["disagree_step_indices"], sc_locked["disagree_transitions"]):
        pid, _, dom, k, _, _ = step_meta[t]
        ok = _is_true_step_trans(pid, k, tr[0], tr[1], p_lut)
        dis_err_by_fold[tr_fold_of_pid[pid]].append(0.0 if ok else 1.0)
        dom_purity[dom]["dis_n"] += 1
        dom_purity[dom]["dis_err"] += int(not ok)
    for t, draws_k in enumerate(draw_step_records):
        if draws_k[0] is not None:
            pid, _, dom, k, _, _ = step_meta[t]
            ok = _is_true_step_trans(pid, k, draws_k[0][0], draws_k[0][1], p_lut)
            dom_purity[dom]["raw_n"] += 1
            dom_purity[dom]["raw_ok"] += int(ok)

    fold_dis_err_all: List[Optional[float]] = [float(np.mean(dis_err_by_fold[f])) if dis_err_by_fold[f] else None for f in range(20)]
    fold_ag_err_all: List[Optional[float]] = [float(np.mean(ag_err_by_fold[f])) if ag_err_by_fold[f] else None for f in range(20)]
    paired_h2b_folds = [f for f in range(20) if dis_err_by_fold[f] and ag_err_by_fold[f]]
    fold_dis_err_paired = [float(np.mean(dis_err_by_fold[f])) for f in paired_h2b_folds]
    fold_ag_err_paired = [float(np.mean(ag_err_by_fold[f])) for f in paired_h2b_folds]
    h2b_n_empty_dis = sum(1 for f in range(20) if not dis_err_by_fold[f])
    h2b_n_empty_ag = sum(1 for f in range(20) if not ag_err_by_fold[f])
    assert len(paired_h2b_folds) >= 1, "H2b has zero non-empty paired folds!"
    w_h2b = exact_paired_wilcoxon(fold_dis_err_paired, fold_ag_err_paired, seed=13922)
    w_h2b["n_nonempty_paired_folds"] = int(len(paired_h2b_folds))
    w_h2b["n_empty_dis_folds"] = int(h2b_n_empty_dis)
    w_h2b["n_empty_ag_folds"] = int(h2b_n_empty_ag)

    # H2c: Zero-Verifier Shifted-Goldilocks Contrastive Relaxation (bank_sc_pos vs bank_sc_err, w_err_floor=1.500)
    w_nat_sc = float(len(dis_recs_locked) / max(len(ag_recs_locked), 1))

    def _run_sc_competing_relax(w_floor: float) -> Dict[str, Any]:
        w_use = float(max(w_nat_sc, w_floor))

        def _eval_gf(probs_sub: List[Dict[str, Any]], gf: Optional[float]) -> Dict[str, Any]:
            hits_r: List[float] = []
            fb: Dict[int, List[float]] = {f: [] for f in range(20)}
            for p in probs_sub:
                pid = p["problem_id"]
                dom = p["domain"]
                sec = sec_by_pid[pid]
                f0 = cc_fiber_enc.encode_symbol(sec, init_opaque_symbol(p))
                b_v = b32_by_pid[pid]
                mseq = move_ids_by_pid[pid]
                zp = rollout_associative_step_chain(f0, mseq, bank_sc_pos, base_vec=b_v)["z_final"]
                ze = rollout_associative_step_chain(f0, mseq, bank_sc_err, base_vec=b_v)["z_final"]
                zm = rollout_associative_step_chain(f0, mseq, bank_sc_mix, base_vec=b_v)["z_final"]
                z_init = 0.7 * zm + 0.15 * zp + 0.15 * ze
                z_init /= max(float(np.linalg.norm(z_init)), 1e-12)
                c = float(np.clip(abs(np.dot(zp, ze)), 1e-4, 1.0 - 1e-4))
                if gf is None:
                    alpha_ctrl = 0.0
                else:
                    lo = w_use + c * c
                    hi_eff = min(w_use + 1.0 / (c * c), lo + 4.0)
                    alpha_ctrl = lo + float(gf) * (hi_eff - lo)
                lr = 0.12 / max(1.0, abs(alpha_ctrl - w_use))
                rel = competing_basin_contrastive_relax(z_init, zp, ze, w_err=w_use, alpha_ctrl=alpha_ctrl, step_size=lr, n_steps=90)
                zf = rel["z_final"]
                sp_d, se_d = float(np.dot(zf, zp)), float(np.dot(zf, ze))
                if abs(sp_d) >= abs(se_d):
                    if sp_d < 0.0:
                        zf = -zf
                else:
                    if se_d < 0.0:
                        zf = -zf
                cvecs = np.stack([cc_fiber_enc.encode_symbol(sec, state_to_opaque_symbol(dom, cc)) for cc in p["candidates"]], axis=0)
                scores_r = cvecs @ zf
                max_sr = float(np.max(scores_r))
                tied_r = np.where(scores_r >= max_sr - 1e-12)[0]
                hit = (1.0 / float(len(tied_r))) if int(p["gt_cand_idx"]) in tied_r else 0.0
                hits_r.append(hit)
                if int(p["fold_id"]) >= 0:
                    fb[int(p["fold_id"])].append(hit)
            return {
                "acc": float(np.mean(hits_r)) if hits_r else 0.0,
                "fold_accs": [float(np.mean(fb[f])) for f in range(20)] if any(fb.values()) else [],
            }

        best_v, best_gf = -1.0, 0.25
        vgrid = {}
        for gf in (0.10, 0.25, 0.50, 0.75):
            va = _eval_gf(val_problems, gf)["acc"]
            vgrid[str(gf)] = va
            if va > best_v + 1e-12:
                best_v, best_gf = va, gf
        t_pos = _eval_gf(test_problems, None)
        t_gold = _eval_gf(test_problems, best_gf)
        return {
            "w_err_natural": w_nat_sc,
            "w_err_used": w_use,
            "locked_gold_frac": best_gf,
            "val_grid": vgrid,
            "test_pos_only_acc": t_pos["acc"],
            "test_gold_acc": t_gold["acc"],
            "wilcoxon": exact_paired_wilcoxon(t_gold["fold_accs"], t_pos["fold_accs"], seed=13923),
            "fold_accs_pos_only": t_pos["fold_accs"],
            "fold_accs_gold": t_gold["fold_accs"],
        }

    h2c_comp = _run_sc_competing_relax(w_floor=1.5)
    h2c_nat = _run_sc_competing_relax(w_floor=0.0)

    w_h2a_dis = exact_paired_wilcoxon(ev_sc_pos["fold_accs"], ev_sc_err["fold_accs"], seed=13921)
    w_h2a_tea = exact_paired_wilcoxon(ev_sc_pos["fold_accs"], q4_teacher_fold_accs, seed=13924)
    w_h2a_tea_raw = exact_paired_wilcoxon(ev_sc_pos["fold_accs"], q4_teacher_raw_em_fold_accs, seed=13926)
    w_h2a_vs_s0 = exact_paired_wilcoxon(ev_sc_pos["fold_accs"], ev_zcc_o24["fold_accs"], seed=13925)
    h2a_iut = dict(w_h2a_dis if w_h2a_dis["p_exact_two_sided"] >= w_h2a_tea["p_exact_two_sided"] else w_h2a_tea)
    h2a_iut["binding_subtest"] = "vs_disagree" if w_h2a_dis["p_exact_two_sided"] >= w_h2a_tea["p_exact_two_sided"] else "vs_qwen4b_teacher_mc6"
    h2a_iut["subtest_vs_disagree"] = w_h2a_dis
    h2a_iut["subtest_vs_qwen4b_teacher"] = w_h2a_tea
    h2a_iut["diag_vs_qwen4b_teacher_raw_em"] = w_h2a_tea_raw
    h2a_iut["diag_vs_single_draw_temp0"] = w_h2a_vs_s0

    fam2 = apply_holm_bonferroni({
        "H2a_sc_agree_vs_disagree_and_teacher": h2a_iut,
        "H2b_sc_disagree_err_gt_agree_err": w_h2b,
        "H2c_sc_zero_verifier_shifted_goldilocks": h2c_comp["wilcoxon"],
    })
    print(
        f"  [Family 2 DONE] locked min_agree={locked_min_ag} (n_ag={len(ag_recs_locked)}, n_dis={len(dis_recs_locked)}): "
        f"T_agree={ev_sc_pos['acc']:.4f} (D1={ev_sc_pos['d1_acc']:.3f}, D2={ev_sc_pos['d2_acc']:.3f}, D3={ev_sc_pos['d3_acc']:.3f}) "
        f"vs T_dis={ev_sc_err['acc']:.4f}, teacher={q4_teacher_test_acc:.4f}; "
        f"H2b ({len(paired_h2b_folds)}/20 folds) dis_err={np.mean(fold_dis_err_paired):.3f} vs ag_err={np.mean(fold_ag_err_paired):.3f} (p={w_h2b['p_exact_two_sided']:.2e}); "
        f"H2c comp {h2c_comp['test_pos_only_acc']:.3f} -> {h2c_comp['test_gold_acc']:.3f} (p={h2c_comp['wilcoxon']['p_exact_two_sided']:.2e})",
        flush=True,
    )

    # 5. Family 3 (H3a, H3b, H3c) — Precision-Weighted Heteroscedastic Fisher D-Optimal Querying!
    print("\n[Family 3] Running Precision-Weighted Heteroscedastic Fisher D-Optimal Querying (H3a 25%, H3b/H3c 50%)...", flush=True)
    # 100% PURE PROMPT-ONLY feature matrix X_prompts (270 x 68), ZERO teacher trace features!
    X_rows = []
    for p in train_problems:
        pid = p["problem_id"]
        b_v = b32_by_pid[pid]
        s_v = base_enc.encode_step_bag_32(p["step_norm_texts"])
        mh = np.zeros(4, dtype=np.float64)
        for m in move_ids_by_pid[pid]:
            mh[int(m)] += 1.0
        mh /= max(float(np.linalg.norm(mh)), 1e-12)
        feat = np.concatenate([b_v, s_v, mh])
        feat /= max(float(np.linalg.norm(feat)), 1e-12)
        X_rows.append(feat)
    X_prompts = np.stack(X_rows, axis=0)

    # Deterministic balanced 10% warm-start probe (27 prompts: 9 per unsupervised K=3 base sector!)
    rng_ws = np.random.default_rng(13201)
    warm_idx: List[int] = []
    for s in range(3):
        cands_s = [i for i, p in enumerate(train_problems) if sec_by_pid[p["problem_id"]] == s]
        chosen_s = rng_ws.choice(cands_s, size=9, replace=False)
        warm_idx.extend([int(x) for x in sorted(chosen_s)])
    warm_idx = sorted(warm_idx)
    assert len(warm_idx) == 27

    warm_secs = [sec_by_pid[train_problems[i]["problem_id"]] for i in warm_idx]
    warm_agrs = [prompt_agree_rates[train_problems[i]["problem_id"]] for i in warm_idx]
    train_secs_all = np.array([sec_by_pid[p["problem_id"]] for p in train_problems], dtype=np.int64)

    def _eval_query_subset(indices: np.ndarray, split_probs: List[Dict[str, Any]], tau_vec: np.ndarray) -> Tuple[Dict[str, Any], float, float]:
        sub_probs = [train_problems[int(i)] for i in indices]
        sub_trans = extract_opaque_transitions_from_states(sub_probs, q4_tr_states, sec_by_pid, b32_by_pid, move_ids_by_pid)
        # End-to-end leak-free: discover unsupervised fiber Z_CC strictly from the queried subset's transitions ONLY!
        sub_fiber_enc, _ = build_unsupervised_cc_encoder_from_transitions(
            train_problems, sub_trans, sec_by_pid, n_sectors=3, dim=FIBER_DIM
        )
        Bs, Zps, Zns, Ms = encode_transitions_on_fiber(sub_trans, sub_fiber_enc)
        bk_s = fit_bank(Bs, Zps, Zns, Ms, 4, 3, "procrustes", shrink_lambda=locked_lam, centroids_override=centroids_k3)
        ev_s = evaluate_bank_on_split(split_probs, bk_s, sub_fiber_enc, sec_by_pid, b32_by_pid, move_ids_by_pid)
        Xs = X_prompts[indices]
        ts = tau_vec[indices]
        inv_eps = 1.0 / FISHER_EPS_REG
        _, f_ld = np.linalg.slogdet(np.eye(X_prompts.shape[1]) + inv_eps * (Xs.T * ts[None, :]) @ Xs)
        _, h_ld = np.linalg.slogdet(np.eye(X_prompts.shape[1]) + inv_eps * (Xs.T @ Xs))
        return ev_s, float(f_ld), float(h_ld)

    # Lock verifier-free precision weighting (power, baseline_floor) strictly on val at 25% budget (k=68)!
    val_grid_tau: Dict[str, float] = {}
    best_tau_val = -1.0
    locked_pow, locked_floor = 2.0, 0.25
    max_mdl_err = 0.0
    for pw_c in (1.0, 2.0, 4.0):
        for fl_c in (0.0, 0.25, 0.50):
            pe = fit_self_consistent_precision_weights(
                warm_secs, warm_agrs, n_sectors=3, prior_strength=2.0, power=pw_c, baseline_floor=fl_c, min_tau=FISHER_MIN_TAU
            )
            tau_v = pe["sector_taus"][train_secs_all]
            sel_v = select_precision_weighted_fisher_subset(
                X_prompts, tau_v, budget_k=68, eps_reg=FISHER_EPS_REG, fixed_prefix_indices=warm_idx
            )
            max_mdl_err = max(max_mdl_err, float(sel_v["mdl_telescoping_err"]))
            ev_v, _, _ = _eval_query_subset(sel_v["selected_indices"], val_problems, tau_v)
            val_grid_tau[f"p{pw_c}_f{fl_c}"] = float(ev_v["acc"])
            if ev_v["acc"] > best_tau_val + 1e-12:
                best_tau_val, locked_pow, locked_floor = float(ev_v["acc"]), pw_c, fl_c

    prec_est = fit_self_consistent_precision_weights(
        warm_secs, warm_agrs, n_sectors=3, prior_strength=2.0, power=locked_pow, baseline_floor=locked_floor, min_tau=FISHER_MIN_TAU
    )
    tau_locked = prec_est["sector_taus"][train_secs_all]
    print(
        f"  [Precision Lock] power={locked_pow}, floor={locked_floor} (val={best_tau_val:.4f}, eps_reg={FISHER_EPS_REG}, min_tau={FISHER_MIN_TAU}); "
        f"sector_agreements={np.round(prec_est['sector_agreements'], 3).tolist()}, "
        f"sector_taus={np.round(prec_est['sector_taus'], 3).tolist()} (sector->dom={sec_to_dom_train})",
        flush=True,
    )

    def _dom_counts(idxs: np.ndarray) -> Dict[str, int]:
        c = Counter(train_problems[int(i)]["domain"] for i in idxs)
        return {"d1_s3_swap": int(c["d1_s3_swap"]), "d2_affine_neg": int(c["d2_affine_neg"]), "d3_dihedral_d4": int(c["d3_dihedral_d4"])}

    warm_extra_draws = 2 * len(warm_idx)  # 27 * 2 = 54 temp=0.8 probe draws
    ones_tau = np.ones(len(train_problems), dtype=np.float64)
    fam3_details: Dict[str, Any] = {}
    fam3_raw: Dict[str, Dict[str, Any]] = {}
    for frac_key, budget_k, seed_base in [("25pct", 68, 13300), ("50pct", 135, 13400)]:
        sel_prec = select_precision_weighted_fisher_subset(
            X_prompts, tau_locked, budget_k=budget_k, eps_reg=FISHER_EPS_REG, fixed_prefix_indices=warm_idx
        )
        # Confirmatory unweighted comparator: exact SAME 27-prompt warm-start prefix (isolates tau_s with zero prefix confound!)
        sel_unw = select_precision_weighted_fisher_subset(
            X_prompts, ones_tau, budget_k=budget_k, eps_reg=FISHER_EPS_REG, fixed_prefix_indices=warm_idx
        )
        # Secondary diagnostic: no-prefix unweighted homoscedastic D-Opt
        sel_unw_nopref = select_d_optimal_prompt_subset(X_prompts, budget_k=budget_k, eps_reg=FISHER_EPS_REG)
        max_mdl_err = max(max_mdl_err, float(sel_prec["mdl_telescoping_err"]), float(sel_unw["mdl_telescoping_err"]))

        ev_prec, f_ld_prec, h_ld_prec = _eval_query_subset(sel_prec["selected_indices"], test_problems, tau_locked)
        ev_unw, f_ld_unw, h_ld_unw = _eval_query_subset(sel_unw["selected_indices"], test_problems, tau_locked)
        ev_unw_np, f_ld_unw_np, h_ld_unw_np = _eval_query_subset(sel_unw_nopref["selected_indices"], test_problems, tau_locked)

        rand_accs, rand_folds, rand_f_lds = [], [], []
        for r_i in range(20):
            rng_r = np.random.default_rng(seed_base + r_i)
            r_idx = rng_r.choice(len(train_problems), size=budget_k, replace=False)
            ev_r, f_ld_r, _ = _eval_query_subset(r_idx, test_problems, tau_locked)
            rand_accs.append(ev_r["acc"])
            rand_folds.append(ev_r["fold_accs"])
            rand_f_lds.append(f_ld_r)
        rand_fold_mean = np.mean(np.asarray(rand_folds, dtype=np.float64), axis=0).tolist()

        w_prec_vs_unw = exact_paired_wilcoxon(ev_prec["fold_accs"], ev_unw["fold_accs"], seed=seed_base + 91)
        w_prec_vs_unw_np = exact_paired_wilcoxon(ev_prec["fold_accs"], ev_unw_np["fold_accs"], seed=seed_base + 93)
        w_prec_vs_rand = exact_paired_wilcoxon(ev_prec["fold_accs"], rand_fold_mean, seed=seed_base + 92)

        fam3_details[frac_key] = {
            "budget_k_unique_prompts": budget_k,
            "prec_total_llm_draws": int(budget_k + warm_extra_draws),
            "unw_prefix_matched_total_llm_draws": int(budget_k),
            "unw_noprefix_total_llm_draws": int(budget_k),
            "rand20_total_llm_draws": int(budget_k),
            "prec_test_acc": ev_prec["acc"],
            "prec_per_domain": {"d1": ev_prec["d1_acc"], "d2": ev_prec["d2_acc"], "d3": ev_prec["d3_acc"]},
            "prec_selected_domains": _dom_counts(sel_prec["selected_indices"]),
            "prec_fisher_logdet": f_ld_prec,
            "prec_homo_logdet": h_ld_prec,
            "unw_test_acc": ev_unw["acc"],
            "unw_per_domain": {"d1": ev_unw["d1_acc"], "d2": ev_unw["d2_acc"], "d3": ev_unw["d3_acc"]},
            "unw_selected_domains": _dom_counts(sel_unw["selected_indices"]),
            "unw_fisher_logdet": f_ld_unw,
            "unw_homo_logdet": h_ld_unw,
            "unw_noprefix_test_acc": ev_unw_np["acc"],
            "unw_noprefix_selected_domains": _dom_counts(sel_unw_nopref["selected_indices"]),
            "unw_noprefix_fisher_logdet": f_ld_unw_np,
            "fisher_logdet_gain_vs_unw": float(f_ld_prec - f_ld_unw),
            "fisher_logdet_gain_vs_unw_noprefix": float(f_ld_prec - f_ld_unw_np),
            "rand20_mean_test_acc": float(np.mean(rand_accs)),
            "rand20_std_test_acc": float(np.std(rand_accs, ddof=1)),
            "rand20_mean_fisher_logdet": float(np.mean(rand_f_lds)),
            "fisher_logdet_gain_vs_rand20": float(f_ld_prec - float(np.mean(rand_f_lds))),
            "wilcoxon_prec_vs_unw": w_prec_vs_unw,
            "wilcoxon_prec_vs_unw_noprefix": w_prec_vs_unw_np,
            "wilcoxon_prec_vs_rand20": w_prec_vs_rand,
            "prec_fold_accs": ev_prec["fold_accs"],
            "unw_fold_accs": ev_unw["fold_accs"],
            "unw_noprefix_fold_accs": ev_unw_np["fold_accs"],
            "rand20_mean_fold_accs": rand_fold_mean,
        }
        print(
            f"  [Fisher {frac_key} k={budget_k} (prec_draws={budget_k+warm_extra_draws})] prec={ev_prec['acc']:.4f} (F_ld={f_ld_prec:.2f}, doms={_dom_counts(sel_prec['selected_indices'])}) "
            f"vs unw_pref={ev_unw['acc']:.4f} (F_ld={f_ld_unw:.2f}, doms={_dom_counts(sel_unw['selected_indices'])}, p={w_prec_vs_unw['p_exact_two_sided']:.2e}) "
            f"vs unw_nopref={ev_unw_np['acc']:.4f} (p={w_prec_vs_unw_np['p_exact_two_sided']:.2e}) "
            f"vs rand20={np.mean(rand_accs):.4f} (F_ld={np.mean(rand_f_lds):.2f}, p={w_prec_vs_rand['p_exact_two_sided']:.2e})",
            flush=True,
        )

    # Strict equal-total-draw-budget diagnostic: k=81 unique prompts + 54 probe draws = 135 total LLM calls
    # compared directly against Prefix-Matched Unweighted D-Opt (135), No-Prefix D-Opt (135), and Uniform Random (135)!
    k_eq_draw = 135 - warm_extra_draws  # 81 unique prompts
    sel_prec_eq = select_precision_weighted_fisher_subset(
        X_prompts, tau_locked, budget_k=k_eq_draw, eps_reg=FISHER_EPS_REG, fixed_prefix_indices=warm_idx
    )
    max_mdl_err = max(max_mdl_err, float(sel_prec_eq["mdl_telescoping_err"]))
    ev_prec_eq, f_ld_prec_eq, h_ld_prec_eq = _eval_query_subset(sel_prec_eq["selected_indices"], test_problems, tau_locked)
    w_eq_vs_unw = exact_paired_wilcoxon(ev_prec_eq["fold_accs"], fam3_details["50pct"]["unw_fold_accs"], seed=13495)
    w_eq_vs_unw_np = exact_paired_wilcoxon(ev_prec_eq["fold_accs"], fam3_details["50pct"]["unw_noprefix_fold_accs"], seed=13497)
    w_eq_vs_rand = exact_paired_wilcoxon(ev_prec_eq["fold_accs"], fam3_details["50pct"]["rand20_mean_fold_accs"], seed=13496)
    equal_total_draw_diag_135 = {
        "total_llm_draws": 135,
        "prec_unique_prompts": int(k_eq_draw),
        "prec_warm_probe_extra_draws": int(warm_extra_draws),
        "prec_test_acc": ev_prec_eq["acc"],
        "prec_per_domain": {"d1": ev_prec_eq["d1_acc"], "d2": ev_prec_eq["d2_acc"], "d3": ev_prec_eq["d3_acc"]},
        "prec_selected_domains": _dom_counts(sel_prec_eq["selected_indices"]),
        "prec_fisher_logdet": f_ld_prec_eq,
        "prec_homo_logdet": h_ld_prec_eq,
        "unw_pref_135_test_acc": fam3_details["50pct"]["unw_test_acc"],
        "unw_nopref_135_test_acc": fam3_details["50pct"]["unw_noprefix_test_acc"],
        "rand20_135_mean_test_acc": fam3_details["50pct"]["rand20_mean_test_acc"],
        "wilcoxon_prec_eq135_vs_unw_pref_135": w_eq_vs_unw,
        "wilcoxon_prec_eq135_vs_unw_nopref_135": w_eq_vs_unw_np,
        "wilcoxon_prec_eq135_vs_rand20_135": w_eq_vs_rand,
    }
    print(
        f"  [Equal-Draw Diag 135 calls] prec(k={k_eq_draw}+54)={ev_prec_eq['acc']:.4f} (doms={_dom_counts(sel_prec_eq['selected_indices'])}) "
        f"vs unw_pref(135)={fam3_details['50pct']['unw_test_acc']:.4f} (p={w_eq_vs_unw['p_exact_two_sided']:.2e}) "
        f"vs unw_nopref(135)={fam3_details['50pct']['unw_noprefix_test_acc']:.4f} (p={w_eq_vs_unw_np['p_exact_two_sided']:.2e}) "
        f"vs rand20(135)={fam3_details['50pct']['rand20_mean_test_acc']:.4f} (p={w_eq_vs_rand['p_exact_two_sided']:.2e})",
        flush=True,
    )

    fam3_raw["H3a_fisher_25pct_vs_unw_dopt"] = fam3_details["25pct"]["wilcoxon_prec_vs_unw"]
    fam3_raw["H3b_fisher_50pct_vs_unw_dopt"] = fam3_details["50pct"]["wilcoxon_prec_vs_unw"]
    fam3_raw["H3c_fisher_50pct_vs_rand20"] = fam3_details["50pct"]["wilcoxon_prec_vs_rand20"]
    fam3 = apply_holm_bonferroni(fam3_raw)

    # 6. Family 4 (H4a, H4b, H4c) — 3-Domain K=3 vs K=1, Brand-New D4 Transfer, & 3-Domain Fingerprinting!
    w_h4a = exact_paired_wilcoxon(ev_sc_pos["fold_accs"], ev_sc_pos_k1["fold_accs"], seed=13941)
    w_h4b_ab = exact_paired_wilcoxon(ev_zcc_o24["d3_fold_accs"], ev_zcc_ab["d3_fold_accs"], seed=13942)
    w_h4b_sh = exact_paired_wilcoxon(ev_zcc_o24["d3_fold_accs"], ev_zcc_shuf["d3_fold_accs"], seed=13944)
    h4b_iut = dict(w_h4b_ab if w_h4b_ab["p_exact_two_sided"] >= w_h4b_sh["p_exact_two_sided"] else w_h4b_sh)
    h4b_iut["binding_subtest"] = "vs_abelian" if w_h4b_ab["p_exact_two_sided"] >= w_h4b_sh["p_exact_two_sided"] else "vs_step_shuffled"
    h4b_iut["subtest_d3_vs_abelian"] = w_h4b_ab
    h4b_iut["subtest_d3_vs_step_shuffled"] = w_h4b_sh

    h4c_res = run_h4c_equal_token_fingerprint(gpt2_tok, train_problems, q4_traces, q06_traces)

    fam4 = apply_holm_bonferroni({
        "H4a_3domain_K3_vs_K1_sc_agree": w_h4a,
        "H4b_d3_dihedral_d4_Zcc_vs_ab_and_shuf": h4b_iut,
        "H4c_3domain_gram_qwen4b_vs_qwen06b": h4c_res["wilcoxon"],
    })

    # 7. Hard Verification Audits (Prereg §5)
    zero_nn_guard = {
        "torch_loaded": "torch" in sys.modules,
        "mlx_loaded": "mlx" in sys.modules,
        "transformers_loaded": "transformers" in sys.modules,
    }
    max_orth_err = max(
        float(bk.get("max_orth_err", 0.0))
        for bk in (bank_zcc_o24, bank_zcc_k1, bank_zcc_ab, bank_zcc_shuf, bank_zcc_q06, bank_sc_pos, bank_sc_err, bank_sc_pos_k1)
    )
    max_assoc_err = max(
        float(ev.get("max_associativity_err", 0.0))
        for ev in (ev_zcc_o24, ev_zcc_k1, ev_zcc_ab, ev_zcc_shuf, ev_zcc_q06, ev_sc_pos, ev_sc_err, ev_sc_pos_k1)
    )
    assert not any(zero_nn_guard.values()), f"Zero-NN violation: {zero_nn_guard}"
    assert max_orth_err < 1e-13, f"Orthogonality error too high: {max_orth_err}"
    assert max_assoc_err < 1e-13, f"Associativity error too high: {max_assoc_err}"
    assert max_mdl_err < 1e-12, f"MDL telescoping error too high: {max_mdl_err}"
    assert h4c_res["thm5a_bound_all_hold"], "Thm 5a bound failed!"
    assert cc_monotone_all, "Coherence Capital monotone_legal failed!"

    verification_audits = {
        "split_disjointness_10_of_10": disjoint_audit,
        "zero_nn_process_separation": zero_nn_guard,
        "max_orthogonality_err": max_orth_err,
        "max_associativity_err": max_assoc_err,
        "max_mdl_telescoping_err": float(max_mdl_err),
        "thm5a_lower_bound_all_hold": bool(h4c_res["thm5a_bound_all_hold"]),
        "cc_monotone_legal_all": bool(cc_monotone_all),
        "all_audits_pass": True,
    }

    # Summarize all 12 pre-registered hypotheses cleanly (requiring BOTH mean_diff > 0 AND W^+ > sum_ranks/2)
    all_hypotheses: Dict[str, Any] = {}
    for fam_name, fdict in [
        ("Family1_Holm3", fam1),
        ("Family2_Holm3", fam2),
        ("Family3_Holm3", fam3),
        ("Family4_Holm3", fam4),
    ]:
        for hk, hv in fdict.items():
            sub: Optional[Dict[str, Any]] = None
            if hk == "H1a_unsupervised_Zcc_vs_id_and_shuf":
                passed = bool(hv["holm_reject_05"] and _is_positive_wilcoxon(hv["subtest_vs_identity"]) and _is_positive_wilcoxon(hv["subtest_vs_step_shuffled"]))
                sub = {
                    "vs_identity_diff": float(hv["subtest_vs_identity"]["mean_diff"]),
                    "vs_identity_p": float(hv["subtest_vs_identity"]["p_exact_two_sided"]),
                    "vs_step_shuffled_diff": float(hv["subtest_vs_step_shuffled"]["mean_diff"]),
                    "vs_step_shuffled_p": float(hv["subtest_vs_step_shuffled"]["p_exact_two_sided"]),
                }
            elif hk == "H1b_unsupervised_Zcc_vs_abelian":
                passed = bool(hv["holm_reject_05"] and _is_positive_wilcoxon(hv) and hv["mean_commutator_frob"] > 1e-6)
                sub = {"mean_commutator_frob": float(hv["mean_commutator_frob"])}
            elif hk == "H2a_sc_agree_vs_disagree_and_teacher":
                passed = bool(hv["holm_reject_05"] and _is_positive_wilcoxon(hv["subtest_vs_disagree"]) and _is_positive_wilcoxon(hv["subtest_vs_qwen4b_teacher"]))
                sub = {
                    "vs_disagree_diff": float(hv["subtest_vs_disagree"]["mean_diff"]),
                    "vs_disagree_p": float(hv["subtest_vs_disagree"]["p_exact_two_sided"]),
                    "vs_teacher_mc6_diff": float(hv["subtest_vs_qwen4b_teacher"]["mean_diff"]),
                    "vs_teacher_mc6_p": float(hv["subtest_vs_qwen4b_teacher"]["p_exact_two_sided"]),
                    "diag_vs_teacher_raw_em_diff": float(hv["diag_vs_qwen4b_teacher_raw_em"]["mean_diff"]),
                    "diag_vs_single_draw_diff": float(hv["diag_vs_single_draw_temp0"]["mean_diff"]),
                }
            elif hk == "H3a_fisher_25pct_vs_unw_dopt":
                fg = float(fam3_details["25pct"]["fisher_logdet_gain_vs_unw"])
                passed = bool(hv["holm_reject_05"] and _is_positive_wilcoxon(hv) and fg > 0.0)
                sub = {"fisher_logdet_gain": fg}
            elif hk == "H3b_fisher_50pct_vs_unw_dopt":
                fg = float(fam3_details["50pct"]["fisher_logdet_gain_vs_unw"])
                passed = bool(hv["holm_reject_05"] and _is_positive_wilcoxon(hv) and fg > 0.0)
                sub = {"fisher_logdet_gain": fg}
            elif hk == "H3c_fisher_50pct_vs_rand20":
                fg = float(fam3_details["50pct"]["fisher_logdet_gain_vs_rand20"])
                passed = bool(hv["holm_reject_05"] and _is_positive_wilcoxon(hv) and fg > 0.0)
                sub = {"fisher_logdet_gain": fg}
            elif hk == "H4b_d3_dihedral_d4_Zcc_vs_ab_and_shuf":
                passed = bool(hv["holm_reject_05"] and _is_positive_wilcoxon(hv["subtest_d3_vs_abelian"]) and _is_positive_wilcoxon(hv["subtest_d3_vs_step_shuffled"]))
                sub = {
                    "vs_abelian_diff": float(hv["subtest_d3_vs_abelian"]["mean_diff"]),
                    "vs_abelian_p": float(hv["subtest_d3_vs_abelian"]["p_exact_two_sided"]),
                    "vs_step_shuffled_diff": float(hv["subtest_d3_vs_step_shuffled"]["mean_diff"]),
                    "vs_step_shuffled_p": float(hv["subtest_d3_vs_step_shuffled"]["p_exact_two_sided"]),
                }
            else:
                passed = bool(hv["holm_reject_05"] and _is_positive_wilcoxon(hv))

            rec_h: Dict[str, Any] = {
                "family": fam_name,
                "mean_diff": float(hv["mean_diff"]),
                "p_exact_two_sided": float(hv["p_exact_two_sided"]),
                "p_holm": float(hv["p_holm"]),
                "wins_ties_losses": f"{hv['wins']}/{hv['ties']}/{hv['losses']}",
                "confirmed": passed,
            }
            if sub is not None:
                rec_h["subtests"] = sub
            all_hypotheses[hk] = rec_h

    n_confirmed = sum(1 for v in all_hypotheses.values() if v["confirmed"])

    payload = {
        "experiment_id": "EXP-NEXT-13",
        "candidate_id": "CONV-019",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": float(time.perf_counter() - t0),
        "provenance": {
            "preregistration_exec_sha256": sha256_file(PREREG_MD),
            "bench_script_sha256": sha256_file(Path(__file__)),
            "collector_manifest_sha256": sha256_file(man_path),
            "cc_atlas_sha256": sha256_file(CC_ATLAS_PATH),
            "git_commit_wayfaring": git_rev_parse(WAYFARING_ROOT, "HEAD"),
            "git_commit_platonic_manifolds": git_rev_parse(PLATONIC_ROOT, "HEAD"),
            "git_commit_foundation": git_rev_parse(FOUNDATION_ROOT, "HEAD"),
        },
        "collector_teacher_accuracy": {
            k: v.get("stats_by_split") for k, v in collector_manifest["donors"].items() if "stats_by_split" in v
        },
        "bundle_and_fiber_diagnostics": {
            "fiber_dim": int(FIBER_DIM),
            "unsupervised_K3_sector_purity": sec_purity,
            "sector_to_domain_train_map": {str(k): v for k, v in sec_to_dom_train.items()},
            "zero_shot_M4_move_routing_consistency": move_consistency,
            "fair_K1_global_M12_move_routing_consistency": move_consistency_k1_m12,
            "unsupervised_Z_CC_sector_diagnostics": {str(k): v for k, v in cc_fiber_diag.items()},
            "unsupervised_Z_CC_K1_pooled_diagnostics": {str(k): v for k, v in cc_fiber_k1_diag.items()},
            "oov_transitions_dropped": oov_counts,
            "candidate_structure_only_baseline_test": cand_struct_diag,
            "qwen3_4b_teacher_parity_diagnostics": q4_teacher_diagnostics,
            "locked_shrink_lambda": float(locked_lam),
            "val_grid_shrink_lambda": val_grid_f1,
            "locked_shrink_lambda_K1_M12_T_agree": float(locked_lam_k1),
            "val_grid_shrink_lambda_K1_M12_T_agree": val_grid_k1_m12,
        },
        "summary_12_hypotheses": {
            "n_confirmed": int(n_confirmed),
            "n_total": int(len(all_hypotheses)),
            "table": all_hypotheses,
        },
        "family1_unsupervised_fiber": {
            "holm3": fam1,
            "models": {
                "qwen3_4b_teacher_mc6_parity": {"test_acc": q4_teacher_test_acc, "fold_accs": q4_teacher_fold_accs},
                "qwen3_4b_teacher_raw_em": {"test_acc": q4_teacher_raw_em_test_acc, "fold_accs": q4_teacher_raw_em_fold_accs},
                "Z_CC_O24_sector": ev_zcc_o24,
                "hand_built_diag_O24_sector": ev_hb_o24,
                "Z_CC_O24_fair_K1_M12": ev_zcc_k1,
                "Z_CC_abelian_SO2x12": ev_zcc_ab,
                "Z_CC_step_shuffled": ev_zcc_shuf,
                "Z_CC_identity": ev_zcc_id,
                "Z_CC_O24_qwen3_06b": ev_zcc_q06,
            },
            "commutators": {
                "Z_CC_O24_sector": float(bank_zcc_o24["mean_commutator_frob"]),
                "Z_CC_abelian_SO2x12": float(bank_zcc_ab["max_commutator_frob"]),
            },
        },
        "family2_self_consistency": {
            "holm3": fam2,
            "locked_min_agree": int(locked_min_ag),
            "val_grid_min_agree": sc_val_grid,
            "n_agree_transitions": int(len(ag_recs_locked)),
            "n_disagree_transitions": int(len(dis_recs_locked)),
            "mean_pairwise_agreement_train": float(sc_locked["mean_pairwise_agreement"]),
            "per_domain_train_purity": {
                d: {
                    "raw_acc": float(v["raw_ok"] / max(v["raw_n"], 1)),
                    "agree_acc": float(v["ag_ok"] / max(v["ag_n"], 1)),
                    "disagree_err_rate": float(v["dis_err"] / max(v["dis_n"], 1)),
                    **v,
                }
                for d, v in dom_purity.items()
            },
            "eval_T_agree": ev_sc_pos,
            "eval_T_disagree": ev_sc_err,
            "eval_T_all3_mix": ev_sc_mix,
            "eval_T_agree_K1_M12_fair": ev_sc_pos_k1,
            "eval_T_agree_K1_M4_diag": ev_sc_pos_k1_m4,
            "h2a_size_matched_diag": h2a_size_matched_diag,
            "h2c_competing_w1.5": h2c_comp,
            "h2c_natural_ratio": h2c_nat,
            "h2b_n_nonempty_folds": int(len(paired_h2b_folds)),
            "h2b_n_empty_dis_folds": int(h2b_n_empty_dis),
            "h2b_n_empty_ag_folds": int(h2b_n_empty_ag),
            "h2b_fold_disagree_err_all": fold_dis_err_all,
            "h2b_fold_agree_err_all": fold_ag_err_all,
        },
        "family3_precision_weighted_fisher": {
            "holm3": fam3,
            "fisher_eps_reg": float(FISHER_EPS_REG),
            "fisher_min_tau": float(FISHER_MIN_TAU),
            "warm_start_n": len(warm_idx),
            "warm_probe_extra_draws": int(warm_extra_draws),
            "locked_power": float(locked_pow),
            "locked_baseline_floor": float(locked_floor),
            "val_grid_tau": val_grid_tau,
            "sector_agreements_warm": prec_est["sector_agreements"].tolist(),
            "sector_taus_locked": prec_est["sector_taus"].tolist(),
            "details": fam3_details,
            "equal_total_draw_diag_135": equal_total_draw_diag_135,
        },
        "family4_3domain_and_d4": {
            "holm3": fam4,
            "h4c_fingerprint": h4c_res,
        },
        "verification_audits": verification_audits,
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== EXP-NEXT-13 COMPLETE ({n_confirmed}/{len(all_hypotheses)} hypotheses confirmed) in {time.perf_counter()-t0:.1f}s ===", flush=True)
    for hk, hv in all_hypotheses.items():
        status = "CONFIRMED" if hv["confirmed"] else "NULL/REFUTED"
        print(
            f"  [{status:12s}] {hk:42s} | diff={hv['mean_diff']:+.4f} | w/t/l={hv['wins_ties_losses']:7s} | "
            f"p_raw={hv['p_exact_two_sided']:.2e} | p_holm={hv['p_holm']:.2e}",
            flush=True,
        )
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
