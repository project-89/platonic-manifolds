#!/usr/bin/env python3
"""
EXP-NEXT-12 Process 2: Pure Zero-NN Analytical Geometric Intelligence Transfer Suite.
=====================================================================================
HARD ZERO-NN & BLACK-BOX CONTRACT:
  - ZERO torch, ZERO mlx, ZERO transformers, ZERO neural networks, ZERO backprop, ZERO SGD.
  - ZERO white-box teacher weights/logits/hidden states.
  - ZERO symbolic rule/simulator execution inside the student.
  - Consumes ONLY plain UTF-8 text traces written by Process 1 (`collect_exp_next_12_traces.py`),
    plus the frozen Zero-NN `CC_dirJW_p0.5` 50K English coherence atlas and neutral GPT-2 BPE
    `tokenizer.json` via `tokenizers.Tokenizer`.

Operationalizes and tests all 13 pre-registered confirmatory hypotheses across 4 Holm-corrected
families (`PREREGISTRATION_EXP_NEXT_12_EXEC.md`), directly testing all 5 machine-checked
Wave 16-C Lean 4 theorems (`Foundation/Rung0_Substrate/TraceManifoldTransferAndAnchorGeometry.lean`).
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
    eval_context_anchored_negation_reflection,
    fit_abelian_step_bank,
    fit_ridge_step_bank,
    fit_sector_step_procrustes_bank,
    o_d_invariant_gram_distance,
    rollout_associative_step_chain,
    select_d_optimal_prompt_subset,
)
from zero_nn.wave14_continuous_fiber import apply_affine_reflection

CACHE_DIR = ROOT / "cache"
PREREG_MD = ROOT / "PREREGISTRATION_EXP_NEXT_12_EXEC.md"
CC_ATLAS_PATH = ROOT.parent / "zero_nn_e7_frontier" / "cache" / "cc_dirjw_p05_80st_s911.npz"
GPT2_TOK_JSON = (
    Path.home()
    / ".cache/huggingface/hub/models--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json"
)
OUT_JSON = ROOT / "exp_next_12_trace_transfer_results.json"

# Cyclotomic orbit of 2 mod 31: {1, 2, 4, 8, 15} (since 2^5 = 32 == 1 mod 31 and 16 == -15 mod 31)
CYCLOTOMIC_H = np.array([1.0, 2.0, 4.0, 8.0, 15.0], dtype=np.float64)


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
def exact_paired_wilcoxon(x: Sequence[float], y: Sequence[float], seed: int = 12901) -> Dict[str, Any]:
    """
    Exact two-sided paired Wilcoxon signed-rank test by exhaustive 2^m sign enumeration (m <= 20),
    paired with 10,000-draw bootstrap 95% CI and wins/ties/losses counts.
    """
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
    else:
        assert m <= 24, f"Exact 2^m enumeration too large for m={m}"
        ranks = rankdata(np.round(np.abs(nz), 12), method="average").astype(np.float64)
        w_plus = float(np.sum(ranks[nz > 0]))
        mean_w = 0.5 * float(np.sum(ranks))
        dev_obs = abs(w_plus - mean_w)
        # Exact 2^m enumeration in vectorized chunks (2^20 = 1,048,576 takes ~0.03s)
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
        "m_nonzero": m,
        "p_exact_two_sided": p_two,
    }


def apply_holm_bonferroni(family_tests: Dict[str, Dict[str, Any]], alpha: float = 0.05) -> Dict[str, Dict[str, Any]]:
    """Apply Holm-Bonferroni step-down familywise correction across a dictionary of tests."""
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
# Pure Regex Text Parser (Zero Symbolic Simulation, Zero MLX Imports)
# ---------------------------------------------------------------------------
STEP_LINE_RE = re.compile(r"^\s*(?:[-*•#]+\s*)?(?:\*\*)?\s*step\s*(\d+)\b", flags=re.IGNORECASE)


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
    best_pos = -1
    best_sep_len = 0
    for sep in ("=", "→", "->"):
        pos = clean.rfind(sep)
        if pos > best_pos:
            best_pos = pos
            best_sep_len = len(sep)
    if best_pos >= 0:
        rhs = clean[best_pos + best_sep_len :]
        nums = re.findall(r"(?<![a-zA-Z0-9_])-?\d+", rhs)
        if nums:
            return int(nums[0])
    nums = re.findall(r"(?<![a-zA-Z0-9_])-?\d+", clean)
    if nums:
        return int(nums[-1])
    return None


def parse_trace_states_only(prob: Dict[str, Any], raw_text: str) -> List[Optional[Any]]:
    """Extract only the donor's emitted step states from raw UTF-8 text (identical to Process 1 step parsing)."""
    L = len(prob["step_norm_texts"])
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    step_states: List[Optional[Any]] = [None] * L
    explicit_final_state: Optional[Any] = None

    if prob["domain"] == "d1_s3_swap":
        names, objs = prob["names"], prob["objects"]
        for ln in lines:
            m_step = STEP_LINE_RE.match(ln)
            if m_step:
                k = int(m_step.group(1))
                st = parse_d1_state_from_line(ln, names, objs)
                if 1 <= k <= L and st is not None:
                    step_states[k - 1] = st
            elif re.search(r"\bfinal\b", ln, flags=re.IGNORECASE):
                st = parse_d1_state_from_line(ln, names, objs)
                if st is not None:
                    explicit_final_state = st
        if step_states[-1] is None and explicit_final_state is not None:
            step_states[-1] = explicit_final_state
    else:
        for ln in lines:
            m_step = STEP_LINE_RE.match(ln)
            if m_step:
                k = int(m_step.group(1))
                iv = parse_d2_int_from_line(ln)
                if 1 <= k <= L and iv is not None and -15 <= iv <= 15:
                    step_states[k - 1] = iv
            elif re.search(r"\bfinal\b", ln, flags=re.IGNORECASE):
                iv = parse_d2_int_from_line(ln)
                if iv is not None and -15 <= iv <= 15:
                    explicit_final_state = iv
        if step_states[-1] is None and explicit_final_state is not None:
            step_states[-1] = explicit_final_state
    return step_states


# ---------------------------------------------------------------------------
# Strict Automated Split Disjointness Audit (Prereg §5.1)
# ---------------------------------------------------------------------------
def audit_split_disjointness(problems: List[Dict[str, Any]]) -> Dict[str, Any]:
    d1_names = {sp: set() for sp in ("train", "val", "test")}
    d1_objs = {sp: set() for sp in ("train", "val", "test")}
    d1_ops = {sp: set() for sp in ("train", "val", "test")}
    d1_phr = {sp: set() for sp in ("train", "val", "test")}
    d2_starts = {sp: set() for sp in ("train", "val", "test")}
    d2_ops = {sp: set() for sp in ("train", "val", "test")}
    d2_phr = {sp: set() for sp in ("train", "val", "test")}

    for p in problems:
        sp = p["split"]
        if p["domain"] == "d1_s3_swap":
            d1_names[sp].update(p["names"])
            d1_objs[sp].update(p["objects"])
            d1_ops[sp].add(tuple(p["ops"]))
            d1_phr[sp].update(p["step_norm_texts"])
        else:
            d2_starts[sp].add(int(p["start_val"]))
            d2_ops[sp].add(tuple(p["ops"]))
            d2_phr[sp].update(p["step_norm_texts"])

    checks = {
        "d1_names_disjoint": len(d1_names["train"] & d1_names["val"]) == 0
        and len(d1_names["train"] & d1_names["test"]) == 0
        and len(d1_names["val"] & d1_names["test"]) == 0,
        "d1_objects_disjoint": len(d1_objs["train"] & d1_objs["val"]) == 0
        and len(d1_objs["train"] & d1_objs["test"]) == 0
        and len(d1_objs["val"] & d1_objs["test"]) == 0,
        "d1_op_tuples_disjoint": len(d1_ops["train"] & d1_ops["val"]) == 0
        and len(d1_ops["train"] & d1_ops["test"]) == 0
        and len(d1_ops["val"] & d1_ops["test"]) == 0,
        "d1_test_phrasing_disjoint_from_train_val": len((d1_phr["train"] | d1_phr["val"]) & d1_phr["test"]) == 0,
        "d2_starts_disjoint": len(d2_starts["train"] & d2_starts["val"]) == 0
        and len(d2_starts["train"] & d2_starts["test"]) == 0
        and len(d2_starts["val"] & d2_starts["test"]) == 0,
        "d2_op_tuples_disjoint": len(d2_ops["train"] & d2_ops["val"]) == 0
        and len(d2_ops["train"] & d2_ops["test"]) == 0
        and len(d2_ops["val"] & d2_ops["test"]) == 0,
        "d2_test_phrasing_disjoint_from_train_val": len((d2_phr["train"] | d2_phr["val"]) & d2_phr["test"]) == 0,
    }
    assert all(checks.values()), f"Disjointness audit FAILED: {checks}"
    return checks


# ---------------------------------------------------------------------------
# Principal Fiber Bundle E = B^{32} ⊕ F^{32} Pure Analytical Encoders
# ---------------------------------------------------------------------------
class AnalyticalFiberBundleEncoder:
    """
    Pure Zero-NN Principal Fiber Bundle encoder E = B^{32} ⊕ F^{32}:
      - B^{32}: train-only 32D PCA of mean-centered frozen CC_dirJW_p0.5 prompt embeddings.
      - F^{32}: shared 11D active fiber subspace rotated by fixed Q_fiber in O(32) (`seed=12005`):
          * Domain 1 (S_3): 3-slot x 3-item analytical frame (9D) inside coords 0..8.
          * Domain 2 (Z/31Z): exact closed cyclotomic real-DFT basis on H={1,2,4,8,15} (11D) inside coords 0..10.
    """

    def __init__(self, tok: tokenizers.Tokenizer, Z_concat: np.ndarray, seed_fiber: int = 12005) -> None:
        self.tok = tok
        Z64 = np.asarray(Z_concat, dtype=np.float64)
        Z_c = Z64 - np.mean(Z64, axis=0, keepdims=True)
        self.Z_c = row_l2_normalize(Z_c)
        rng = np.random.default_rng(seed_fiber)
        Q_f, _ = np.linalg.qr(rng.standard_normal((32, 32)))
        self.Q_fiber = Q_f  # exact O(32) shared working-memory frame
        self.pca_mean: Optional[np.ndarray] = None
        self.pca_proj: Optional[np.ndarray] = None

    def embed_text_256(self, text: str) -> np.ndarray:
        ids = self.tok.encode(" " + text).ids
        if not ids:
            v = np.zeros(self.Z_c.shape[1], dtype=np.float64)
            v[0] = 1.0
            return v
        v = np.mean(self.Z_c[ids], axis=0)
        nrm = float(np.linalg.norm(v))
        return v / nrm if nrm > 1e-12 else v

    def fit_base_pca_train_only(self, train_prompts: Sequence[str], dim: int = 32) -> None:
        E_tr = np.stack([self.embed_text_256(p) for p in train_prompts], axis=0)
        self.pca_mean = np.mean(E_tr, axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(E_tr - self.pca_mean, full_matrices=False)
        self.pca_proj = Vt[:dim].T  # (256, 32)

    def encode_base_b32(self, prompt_text: str) -> np.ndarray:
        assert self.pca_mean is not None and self.pca_proj is not None
        e = self.embed_text_256(prompt_text)[None, :]
        b = ((e - self.pca_mean) @ self.pca_proj)[0]
        nrm = float(np.linalg.norm(b))
        return b / nrm if nrm > 1e-12 else b

    def encode_d1_fiber(self, perm: Sequence[int]) -> np.ndarray:
        raw = np.zeros(32, dtype=np.float64)
        inv_s3 = 1.0 / math.sqrt(3.0)
        for slot, obj in enumerate(perm):
            raw[3 * slot + int(obj)] = inv_s3
        return self.Q_fiber @ raw

    def encode_d2_fiber(self, val: int) -> np.ndarray:
        idx = int(val) % 31
        raw = np.zeros(32, dtype=np.float64)
        raw[0] = 1.0 / math.sqrt(11.0)
        ang = 2.0 * math.pi * CYCLOTOMIC_H * float(idx) / 31.0
        scale = math.sqrt(2.0 / 11.0)
        raw[1:6] = scale * np.cos(ang)
        raw[6:11] = scale * np.sin(ang)
        return self.Q_fiber @ raw

    def encode_state(self, domain: str, state: Any) -> np.ndarray:
        if domain == "d1_s3_swap":
            return self.encode_d1_fiber(state)
        return self.encode_d2_fiber(int(state))

    def encode_init_state(self, prob: Dict[str, Any]) -> np.ndarray:
        if prob["domain"] == "d1_s3_swap":
            return self.encode_d1_fiber((0, 1, 2))
        return self.encode_d2_fiber(int(prob["start_val"]))


def fit_unsupervised_move_centroids(
    E_steps: np.ndarray,
    n_clusters: int,
    n_restarts: int = 12,
    base_seed: int = 12010,
) -> np.ndarray:
    """
    Deterministic multi-start spherical k-means maximizing unsupervised intra-cluster cosine
    strictly on train step instruction embeddings.
    """
    best_obj = -1e18
    best_centroids = None
    X_u = row_l2_normalize(E_steps)
    for r in range(n_restarts):
        cents, labels = _deterministic_kmeans_sphere(X_u, n_clusters=n_clusters, n_iter=35, seed=base_seed + r)
        # Penalize empty clusters heavily so all M distinct clusters are discovered cleanly
        n_nonempty = len(set(labels.tolist()))
        obj = float(np.sum(np.max(X_u @ cents.T, axis=1))) + 1000.0 * float(n_nonempty)
        if obj > best_obj:
            best_obj = obj
            best_centroids = cents
    assert best_centroids is not None
    return best_centroids


# ---------------------------------------------------------------------------
# Part 1 — Black-Box Manifold Fingerprint (Family 1: H1a, H1b, H1c)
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


def run_part1_manifold_fingerprints(
    tok: tokenizers.Tokenizer,
    train_problems: List[Dict[str, Any]],
    traces_by_donor: Dict[str, Dict[int, Dict[str, Any]]],
) -> Dict[str, Any]:
    print("\n[Part 1] Running Equal-Token Black-Box Manifold Fingerprints (H1a, H1b, H1c)...", flush=True)
    donors = ["qwen3_4b", "qwen3_06b", "llama32_1b", "wikitext_null"]
    tok_by_donor_pid: Dict[str, Dict[int, List[int]]] = {d: {} for d in donors}
    for d in donors:
        for p in train_problems:
            pid = p["problem_id"]
            txt = traces_by_donor[d][pid]["raw_text"]
            tok_by_donor_pid[d][pid] = tok.encode(txt).ids

    # Deterministic balanced 20 strictly disjoint train folds of 15 prompts each (7 D1 + 8 D2 or 8 D1 + 7 D2)
    d1_pids = [p["problem_id"] for p in train_problems if p["domain"] == "d1_s3_swap"]
    d2_pids = [p["problem_id"] for p in train_problems if p["domain"] == "d2_affine_neg"]
    rng = np.random.default_rng(12001)
    rng.shuffle(d1_pids)
    rng.shuffle(d2_pids)

    folds: List[List[int]] = [[] for _ in range(20)]
    for idx, pid in enumerate(d1_pids):
        folds[idx % 20].append(pid)
    for idx, pid in enumerate(d2_pids):
        folds[(19 - idx) % 20].append(pid)
    assert all(len(f) == 15 for f in folds)
    assert len({pid for f in folds for pid in f}) == 300

    h1a_cross, h1a_within = [], []
    h1b_cross, h1b_within = [], []
    h1c_asym_q4, h1c_asym_wt = [], []
    h1c_pr_q4, h1c_pr_wt = [], []
    thm5a_all_hold = True
    n_shared_h1a, n_shared_h1b = [], []

    pid_to_dom = {p["problem_id"]: p["domain"] for p in train_problems}
    for f_idx, f_pids in enumerate(folds):
        # Strictly disjoint AND identically domain-stratified equal-size halves H1 (7 prompts) and H2 (7 prompts)
        d1_f = [pid for pid in f_pids if pid_to_dom[pid] == "d1_s3_swap"]
        d2_f = [pid for pid in f_pids if pid_to_dom[pid] == "d2_affine_neg"]
        n1_h = len(d1_f) // 2
        n2_h = len(d2_f) // 2
        h1_pids = d1_f[:n1_h] + d2_f[:n2_h]
        h2_pids = d1_f[n1_h : 2 * n1_h] + d2_f[n2_h : 2 * n2_h]
        assert len(h1_pids) == 7 and len(h2_pids) == 7 and not (set(h1_pids) & set(h2_pids))

        # Exact equal token budget across all 3 LLM donors & both halves!
        half_budget = min(
            sum(len(tok_by_donor_pid[d][pid]) for pid in half)
            for d in ("qwen3_4b", "qwen3_06b", "llama32_1b")
            for half in (h1_pids, h2_pids)
        )
        man_half: Dict[Tuple[str, int], Dict[str, Any]] = {}
        for d in ("qwen3_4b", "qwen3_06b", "llama32_1b"):
            for hi, hpids in enumerate((h1_pids, h2_pids)):
                seqs = truncate_seqs_to_budget([tok_by_donor_pid[d][pid] for pid in hpids], half_budget)
                man_half[(d, hi)] = build_trace_coherence_capital_manifold(
                    seqs, dim=32, window=4, p=1.0, n_steps=60, seed=12001, min_count=1, max_vocab=512
                )

        def _compare_pair_common(da: str, db: str) -> Tuple[float, float, int, bool]:
            vsets = [
                set(man_half[(da, 0)]["active_token_ids"].tolist()),
                set(man_half[(da, 1)]["active_token_ids"].tolist()),
                set(man_half[(db, 0)]["active_token_ids"].tolist()),
                set(man_half[(db, 1)]["active_token_ids"].tolist()),
            ]
            common = sorted(set.intersection(*vsets))
            assert len(common) >= 4, f"Fold {f_idx}: insufficient common vocab ({len(common)}) for {da} vs {db}"

            def _sub(d_k: str, hi: int) -> np.ndarray:
                m = man_half[(d_k, hi)]
                lut = {int(tid): i for i, tid in enumerate(m["active_token_ids"].tolist())}
                return m["Z"][[lut[tid] for tid in common]]

            Za0, Za1 = _sub(da, 0), _sub(da, 1)
            Zb0, Zb1 = _sub(db, 0), _sub(db, 1)
            r_c1 = o_d_invariant_gram_distance(Za0, Zb1)
            r_c2 = o_d_invariant_gram_distance(Za1, Zb0)
            r_wa = o_d_invariant_gram_distance(Za0, Za1)
            r_wb = o_d_invariant_gram_distance(Zb0, Zb1)
            ok = bool(
                r_c1["thm5a_bound_holds"]
                and r_c2["thm5a_bound_holds"]
                and r_wa["thm5a_bound_holds"]
                and r_wb["thm5a_bound_holds"]
            )
            d_cross = 0.5 * (r_c1["gram_dist_per_node"] + r_c2["gram_dist_per_node"])
            d_within = 0.5 * (r_wa["gram_dist_per_node"] + r_wb["gram_dist_per_node"])
            return d_cross, d_within, len(common), ok

        c_a, w_a, ns_a, ok_a = _compare_pair_common("qwen3_4b", "llama32_1b")
        c_b, w_b, ns_b, ok_b = _compare_pair_common("qwen3_4b", "qwen3_06b")
        h1a_cross.append(c_a)
        h1a_within.append(w_a)
        n_shared_h1a.append(ns_a)
        h1b_cross.append(c_b)
        h1b_within.append(w_b)
        n_shared_h1b.append(ns_b)
        thm5a_all_hold = thm5a_all_hold and ok_a and ok_b

        # H1c: full 15-prompt fold equal-token Qwen3-4B vs WikiText-103
        full_budget = min(
            sum(len(tok_by_donor_pid["qwen3_4b"][pid]) for pid in f_pids),
            sum(len(tok_by_donor_pid["wikitext_null"][pid]) for pid in f_pids),
        )
        m_q4 = build_trace_coherence_capital_manifold(
            truncate_seqs_to_budget([tok_by_donor_pid["qwen3_4b"][pid] for pid in f_pids], full_budget),
            dim=32, window=4, p=1.0, n_steps=60, seed=12001, min_count=2, max_vocab=512,
        )
        m_wt = build_trace_coherence_capital_manifold(
            truncate_seqs_to_budget([tok_by_donor_pid["wikitext_null"][pid] for pid in f_pids], full_budget),
            dim=32, window=4, p=1.0, n_steps=60, seed=12001, min_count=2, max_vocab=512,
        )
        h1c_asym_q4.append(m_q4["directed_asymmetry"])
        h1c_asym_wt.append(m_wt["directed_asymmetry"])
        h1c_pr_q4.append(m_q4["d_eff_U"])
        h1c_pr_wt.append(m_wt["d_eff_U"])

    # Full-train (300-prompt, equal total token budget, dim=64) global diagnostic fingerprints
    all_pids = [p["problem_id"] for p in train_problems]
    global_budget = min(sum(len(tok_by_donor_pid[d][pid]) for pid in all_pids) for d in donors)
    global_fingerprints: Dict[str, Any] = {}
    global_mans: Dict[str, Dict[str, Any]] = {}
    for d in donors:
        seqs = truncate_seqs_to_budget([tok_by_donor_pid[d][pid] for pid in all_pids], global_budget)
        m = build_trace_coherence_capital_manifold(
            seqs, dim=64, window=4, p=1.0, n_steps=60, seed=12001, min_count=2, max_vocab=512
        )
        global_mans[d] = m
        global_fingerprints[d] = {
            "total_token_budget": int(global_budget),
            "n_active_vocab": int(m["n_active_vocab"]),
            "n_edges": int(m["n_edges"]),
            "d_eff_U": float(m["d_eff_U"]),
            "d_total_U": float(m["d_total_U"]),
            "d_eff_V": float(m["d_eff_V"]),
            "spectral_decay_exp": float(m["spectral_decay_exp"]),
            "directed_asymmetry": float(m["directed_asymmetry"]),
        }

    # Global pairwise O(d)-invariant Gram distances
    global_pairwise: Dict[str, Any] = {}
    for i in range(len(donors)):
        for j in range(i + 1, len(donors)):
            da, db = donors[i], donors[j]
            va = {int(t): idx for idx, t in enumerate(global_mans[da]["active_token_ids"].tolist())}
            vb = {int(t): idx for idx, t in enumerate(global_mans[db]["active_token_ids"].tolist())}
            shared = sorted(set(va.keys()) & set(vb.keys()))
            res = o_d_invariant_gram_distance(
                global_mans[da]["Z"][[va[t] for t in shared]],
                global_mans[db]["Z"][[vb[t] for t in shared]],
            )
            thm5a_all_hold = thm5a_all_hold and bool(res["thm5a_bound_holds"])
            global_pairwise[f"{da}__vs__{db}"] = res

    # H1c tests divergence on BOTH directed asymmetry AND spectral PR via valid Intersection-Union Test (max p)
    w_h1c_asym = exact_paired_wilcoxon(h1c_asym_q4, h1c_asym_wt, seed=12903)
    w_h1c_pr = exact_paired_wilcoxon(h1c_pr_q4, h1c_pr_wt, seed=12904)
    h1c_iut = dict(w_h1c_asym)
    h1c_iut["p_exact_two_sided"] = max(w_h1c_asym["p_exact_two_sided"], w_h1c_pr["p_exact_two_sided"])
    h1c_iut["subtest_directed_asym"] = w_h1c_asym
    h1c_iut["subtest_spectral_pr"] = w_h1c_pr

    fam1_raw = {
        "H1a_cross_family_gram_vs_within": exact_paired_wilcoxon(h1a_cross, h1a_within, seed=12901),
        "H1b_same_family_scale_gram_vs_within": exact_paired_wilcoxon(h1b_cross, h1b_within, seed=12902),
        "H1c_qwen4b_vs_wikitext_asym_and_pr": h1c_iut,
    }
    fam1 = apply_holm_bonferroni(fam1_raw)
    print(
        f"  [Part 1 DONE] H1a d={fam1['H1a_cross_family_gram_vs_within']['mean_diff']:+.4f} "
        f"(p_holm={fam1['H1a_cross_family_gram_vs_within']['p_holm']:.2e}), "
        f"H1b d={fam1['H1b_same_family_scale_gram_vs_within']['mean_diff']:+.4f} "
        f"(p_holm={fam1['H1b_same_family_scale_gram_vs_within']['p_holm']:.2e}), "
        f"H1c asym d={w_h1c_asym['mean_diff']:+.4f} (p={w_h1c_asym['p_exact_two_sided']:.2e}), "
        f"PR d={w_h1c_pr['mean_diff']:+.2f} (p={w_h1c_pr['p_exact_two_sided']:.2e}), "
        f"IUT p_holm={fam1['H1c_qwen4b_vs_wikitext_asym_and_pr']['p_holm']:.2e}",
        flush=True,
    )
    return {
        "family1_holm3": fam1,
        "h1c_spectral_pr_diagnostic": w_h1c_pr,
        "thm5a_bound_all_hold": bool(thm5a_all_hold),
        "mean_common_vocab_h1a": float(np.mean(n_shared_h1a)),
        "mean_common_vocab_h1b": float(np.mean(n_shared_h1b)),
        "global_dim64_fingerprints": global_fingerprints,
        "global_pairwise_gram": global_pairwise,
        "fold_vectors": {
            "h1a_cross": h1a_cross,
            "h1a_within": h1a_within,
            "h1b_cross": h1b_cross,
            "h1b_within": h1b_within,
            "h1c_asym_q4": h1c_asym_q4,
            "h1c_asym_wt": h1c_asym_wt,
            "h1c_pr_q4": h1c_pr_q4,
            "h1c_pr_wt": h1c_pr_wt,
        },
    }


# ---------------------------------------------------------------------------
# Transition Extraction & Multi-Step Rollout Evaluation Helpers
# ---------------------------------------------------------------------------
def build_shuffled_control_traces(
    train_problems: List[Dict[str, Any]],
    q4_train_traces: Dict[int, Dict[str, Any]],
) -> Tuple[Dict[int, List[Optional[Any]]], Dict[int, List[Optional[Any]]]]:
    """
    Create two strict negative controls from Teacher A (`qwen3_4b`) train raw_text ONLY:
      1. token_shuffled: random permutation of whitespace tokens inside raw_text, then re-parsed.
      2. step_shuffled: random non-identity permutation of parsed Step 1..L state payloads.
    """
    rng_tok = np.random.default_rng(12031)
    rng_step = np.random.default_rng(12032)
    tok_shuf_states: Dict[int, List[Optional[Any]]] = {}
    step_shuf_states: Dict[int, List[Optional[Any]]] = {}

    for p in train_problems:
        pid = p["problem_id"]
        raw = q4_train_traces[pid]["raw_text"]

        # 1. Token-shuffled raw_text (preserves exact unigram tokens, destroys sequential syntax)
        words = raw.split()
        if words:
            perm_w = rng_tok.permutation(len(words))
            shuf_raw = " ".join(words[int(i)] for i in perm_w)
        else:
            shuf_raw = raw
        tok_shuf_states[pid] = parse_trace_states_only(p, shuf_raw)

        # 2. Step-shuffled raw_text (preserves intra-step syntax & vocab, destroys non-Abelian step order!)
        # Extract parsed step states and apply a guaranteed non-identity permutation across step indices 0..L-1
        orig_states = parse_trace_states_only(p, raw)
        L = len(orig_states)
        perm_idx = np.arange(L)
        if L >= 2:
            for _ in range(16):
                cand = rng_step.permutation(L)
                if not np.array_equal(cand, np.arange(L)):
                    perm_idx = cand
                    break
        step_shuf_states[pid] = [orig_states[int(i)] for i in perm_idx]

    return tok_shuf_states, step_shuf_states


def extract_donor_transitions(
    problems_sub: List[Dict[str, Any]],
    states_by_pid: Dict[int, List[Optional[Any]]],
    encoder: AnalyticalFiberBundleEncoder,
    b32_by_pid: Dict[int, np.ndarray],
    move_ids_by_pid: Dict[int, List[int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract (B_ctx, Z_prev, Z_next, move_ids) strictly from donor's own emitted step states.
    """
    B_list: List[np.ndarray] = []
    Zp_list: List[np.ndarray] = []
    Zn_list: List[np.ndarray] = []
    M_list: List[int] = []

    for p in problems_sub:
        pid = p["problem_id"]
        emitted = states_by_pid.get(pid)
        if not emitted:
            continue
        mids = move_ids_by_pid[pid]
        b_vec = b32_by_pid[pid]
        dom = p["domain"]
        f_prev: Optional[np.ndarray] = encoder.encode_init_state(p)
        for k, st_k in enumerate(emitted):
            if st_k is None:
                f_prev = None
                continue
            f_next = encoder.encode_state(dom, st_k)
            if f_prev is not None:
                B_list.append(b_vec)
                Zp_list.append(f_prev)
                Zn_list.append(f_next)
                M_list.append(int(mids[k]))
            f_prev = f_next

    if not Zp_list:
        return (
            np.zeros((0, 32), dtype=np.float64),
            np.zeros((0, 32), dtype=np.float64),
            np.zeros((0, 32), dtype=np.float64),
            np.zeros((0,), dtype=np.int64),
        )
    return (
        np.stack(B_list, axis=0),
        np.stack(Zp_list, axis=0),
        np.stack(Zn_list, axis=0),
        np.asarray(M_list, dtype=np.int64),
    )


def fit_bank_from_transitions(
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
    seed: int = 12002,
) -> Dict[str, Any]:
    if len(Zp) == 0:
        K = centroids_override.shape[0] if centroids_override is not None else max(1, n_sectors)
        cents = (
            centroids_override.copy()
            if centroids_override is not None
            else np.eye(K, 32, dtype=np.float64)
        )
        return {
            "mode": f"{mode}_empty_fallback_identity",
            "n_sectors": K,
            "n_moves": n_moves,
            "dim": 32,
            "centroids": cents,
            "R_sectors": np.broadcast_to(np.eye(32, dtype=np.float64), (K, n_moves, 32, 32)).copy(),
            "max_orth_err": 0.0,
            "mean_commutator_frob": 0.0,
            "max_commutator_frob": 0.0,
            "n_transitions": 0,
        }

    sec_labels_ov = None
    if centroids_override is not None:
        B_u = row_l2_normalize(B_ctx)
        sec_labels_ov = np.argmax(B_u @ centroids_override.T, axis=1).astype(np.int64)

    if mode == "procrustes":
        bank = fit_sector_step_procrustes_bank(
            Zp,
            Zn,
            mids,
            n_moves=n_moves,
            n_sectors=n_sectors,
            shrink_lambda=shrink_lambda,
            seed=seed,
            B_ctx=B_ctx,
            centroids_override=centroids_override,
            sector_labels_override=sec_labels_ov,
        )
    elif mode == "abelian":
        bank = fit_abelian_step_bank(
            Zp,
            Zn,
            mids,
            n_moves=n_moves,
            n_sectors=n_sectors,
            seed=seed,
            B_ctx=B_ctx,
            centroids_override=centroids_override,
            sector_labels_override=sec_labels_ov,
        )
    elif mode == "ridge":
        bank = fit_ridge_step_bank(
            Zp,
            Zn,
            mids,
            n_moves=n_moves,
            n_sectors=n_sectors,
            ridge_lambda=ridge_lambda,
            seed=seed,
            B_ctx=B_ctx,
            centroids_override=centroids_override,
            sector_labels_override=sec_labels_ov,
        )
    elif mode == "identity":
        K = centroids_override.shape[0] if centroids_override is not None else 1
        cents = centroids_override.copy() if centroids_override is not None else np.eye(1, 32, dtype=np.float64)
        bank = {
            "mode": "identity_fiber",
            "n_sectors": K,
            "n_moves": n_moves,
            "dim": 32,
            "centroids": cents,
            "R_sectors": np.broadcast_to(np.eye(32, dtype=np.float64), (K, n_moves, 32, 32)).copy(),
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
    encoder: AnalyticalFiberBundleEncoder,
    b32_by_pid: Dict[int, np.ndarray],
    move_ids_by_pid: Dict[int, List[int]],
    cand_vecs_by_pid: Dict[int, np.ndarray],
) -> Dict[str, Any]:
    """
    Pure analytical multi-step rollout evaluation on 6-way near-miss candidates.
    Returns overall accuracy, per-domain accuracy, 20-fold accuracy array (if fold_id >= 0),
    per-problem predicted vectors, and max associativity error.
    """
    correct_flags: List[float] = []
    d1_flags: List[float] = []
    d2_flags: List[float] = []
    fold_buckets: Dict[int, List[float]] = {f: [] for f in range(20)}
    max_assoc_err = 0.0
    z_finals: Dict[int, np.ndarray] = {}

    for p in problems_sub:
        pid = p["problem_id"]
        f0 = encoder.encode_init_state(p)
        b_vec = b32_by_pid[pid]
        ro = rollout_associative_step_chain(
            f0,
            move_ids_by_pid[pid],
            bank,
            base_vec=b_vec,
            renorm_each_step=True,
        )
        zf = ro["z_final"]
        z_finals[pid] = zf
        max_assoc_err = max(max_assoc_err, float(ro["associativity_err"]))
        cvecs = cand_vecs_by_pid[pid]  # (6, 32)
        scores = cvecs @ zf
        pred_idx = int(np.argmax(scores))
        hit = 1.0 if pred_idx == int(p["gt_cand_idx"]) else 0.0
        correct_flags.append(hit)
        if p["domain"] == "d1_s3_swap":
            d1_flags.append(hit)
        else:
            d2_flags.append(hit)
        fid = int(p["fold_id"])
        if fid >= 0:
            fold_buckets[fid].append(hit)

    fold_accs = [float(np.mean(fold_buckets[f])) for f in range(20)] if any(fold_buckets.values()) else []
    return {
        "acc": float(np.mean(correct_flags)) if correct_flags else 0.0,
        "d1_acc": float(np.mean(d1_flags)) if d1_flags else 0.0,
        "d2_acc": float(np.mean(d2_flags)) if d2_flags else 0.0,
        "fold_accs": fold_accs,
        "max_associativity_err": float(max_assoc_err),
        "z_finals": z_finals,
    }


# ---------------------------------------------------------------------------
# Family 3 H4a — Competing-Basin Shifted-Goldilocks Contrastive Relaxation
# ---------------------------------------------------------------------------
def run_h4a_competing_basin(
    label: str,
    train_problems: List[Dict[str, Any]],
    val_problems: List[Dict[str, Any]],
    test_problems: List[Dict[str, Any]],
    donor_trace_runs: List[Dict[int, Dict[str, Any]]],
    encoder: AnalyticalFiberBundleEncoder,
    b32_by_pid: Dict[int, np.ndarray],
    move_ids_by_pid: Dict[int, List[int]],
    cand_vecs_by_pid: Dict[int, np.ndarray],
    centroids_locked: np.ndarray,
    shrink_locked: float,
    w_err_floor: float = 0.0,
) -> Dict[str, Any]:
    """
    Extract verified-correct (T_pos) and organic verified-wrong (T_err) train transitions from
    real black-box donor runs, fit R^+, R^-, and uncurated R^mix, and evaluate Wave 16-C Theorem 4:
      E_comp(z; w_err, alpha_ctrl) = -1/2 <z, z_pos>^2 - 1/2 (w_err - alpha_ctrl) <z, z_err>^2
    initialized at uncurated z_mix, calibrating gold_frac strictly on val.
    """
    Bp, Zpp, Znp, Mp = [], [], [], []
    Be, Zpe, Zne, Me = [], [], [], []
    Bm, Zpm, Znm, Mm = [], [], [], []

    for run_dict in donor_trace_runs:
        for p in train_problems:
            pid = p["problem_id"]
            rec = run_dict.get(pid)
            if rec is None:
                continue
            emitted = rec["parsed_step_states"]
            step_ok = rec["step_correct"]
            mids = move_ids_by_pid[pid]
            b_vec = b32_by_pid[pid]
            dom = p["domain"]
            f_prev: Optional[np.ndarray] = encoder.encode_init_state(p)
            prev_ok = True
            for k, st_k in enumerate(emitted):
                if st_k is None:
                    f_prev = None
                    prev_ok = False
                    continue
                f_next = encoder.encode_state(dom, st_k)
                if f_prev is not None:
                    # Uncurated mixed stream retains ALL parsed consecutive transitions
                    Bm.append(b_vec)
                    Zpm.append(f_prev)
                    Znm.append(f_next)
                    Mm.append(int(mids[k]))
                    if bool(step_ok[k]) and prev_ok:
                        Bp.append(b_vec)
                        Zpp.append(f_prev)
                        Znp.append(f_next)
                        Mp.append(int(mids[k]))
                    elif prev_ok and not bool(step_ok[k]):
                        # Strictly genuine first-error transitions (avoid downstream cascading-error contamination)
                        Be.append(b_vec)
                        Zpe.append(f_prev)
                        Zne.append(f_next)
                        Me.append(int(mids[k]))
                f_prev = f_next
                prev_ok = bool(step_ok[k])

    n_pos = len(Zpp)
    n_err = len(Zpe)
    w_err_nat = float(n_err / max(n_pos, 1))
    w_err_use = float(max(w_err_nat, w_err_floor))

    def _pack(bl, pl, nl, ml):
        if not pl:
            return (
                np.zeros((0, 32)), np.zeros((0, 32)), np.zeros((0, 32)), np.zeros((0,), dtype=np.int64)
            )
        return np.stack(bl), np.stack(pl), np.stack(nl), np.asarray(ml, dtype=np.int64)

    Bp_a, Zpp_a, Znp_a, Mp_a = _pack(Bp, Zpp, Znp, Mp)
    Be_a, Zpe_a, Zne_a, Me_a = _pack(Be, Zpe, Zne, Me)
    Bm_a, Zpm_a, Znm_a, Mm_a = _pack(Bm, Zpm, Znm, Mm)

    K_use = centroids_locked.shape[0]
    bank_pos = fit_bank_from_transitions(
        Bp_a, Zpp_a, Znp_a, Mp_a, 4, K_use, "procrustes", shrink_locked, centroids_override=centroids_locked
    )
    bank_err = fit_bank_from_transitions(
        Be_a, Zpe_a, Zne_a, Me_a, 4, K_use, "procrustes", shrink_locked, centroids_override=centroids_locked
    )
    bank_mix = fit_bank_from_transitions(
        Bm_a, Zpm_a, Znm_a, Mm_a, 4, K_use, "procrustes", shrink_locked, centroids_override=centroids_locked
    )

    def _eval_relax(probs_sub: List[Dict[str, Any]], gold_frac: Optional[float]) -> Dict[str, Any]:
        """gold_frac=None => positive-only / uncurated (alpha_ctrl = 0.0)."""
        hits: List[float] = []
        fold_b: Dict[int, List[float]] = {f: [] for f in range(20)}
        energy_drops: List[float] = []
        c_vals: List[float] = []

        for p in probs_sub:
            pid = p["problem_id"]
            f0 = encoder.encode_init_state(p)
            b_vec = b32_by_pid[pid]
            mseq = move_ids_by_pid[pid]
            zp = rollout_associative_step_chain(f0, mseq, bank_pos, base_vec=b_vec)["z_final"]
            ze = rollout_associative_step_chain(f0, mseq, bank_err, base_vec=b_vec)["z_final"]
            z_mix = rollout_associative_step_chain(f0, mseq, bank_mix, base_vec=b_vec)["z_final"]

            # Initialize slightly nudged toward z_mix (projected into span{zp, ze} + z_mix) so no saddle stagnation
            z_init = 0.7 * z_mix + 0.15 * zp + 0.15 * ze
            z_init = z_init / max(float(np.linalg.norm(z_init)), 1e-12)

            c = float(np.clip(abs(np.dot(zp, ze)), 1e-4, 1.0 - 1e-4))
            c_vals.append(c)
            if gold_frac is None:
                alpha_ctrl = 0.0
            else:
                lo = w_err_use + c * c
                hi_raw = w_err_use + 1.0 / (c * c)
                # Keep step size numerically well-conditioned strictly inside (lo, hi_raw)
                hi_eff = min(hi_raw, lo + 4.0)
                alpha_ctrl = lo + float(gold_frac) * (hi_eff - lo)

            alpha_eff = abs(alpha_ctrl - w_err_use)
            lr = 0.12 / max(1.0, alpha_eff)
            rel = competing_basin_contrastive_relax(
                z_init, zp, ze, w_err=w_err_use, alpha_ctrl=alpha_ctrl, step_size=lr, n_steps=90
            )
            zf = rel["z_final"]
            # Basin-symmetric, leak-free nematic hemisphere orientation (treats zp and ze symmetrically!)
            sp_dot = float(np.dot(zf, zp))
            se_dot = float(np.dot(zf, ze))
            if abs(sp_dot) >= abs(se_dot):
                if sp_dot < 0.0:
                    zf = -zf
            else:
                if se_dot < 0.0:
                    zf = -zf
            energy_drops.append(float(rel["energy_init"] - rel["energy_final"]))
            scores = cand_vecs_by_pid[pid] @ zf
            hit = 1.0 if int(np.argmax(scores)) == int(p["gt_cand_idx"]) else 0.0
            hits.append(hit)
            if int(p["fold_id"]) >= 0:
                fold_b[int(p["fold_id"])].append(hit)

        return {
            "acc": float(np.mean(hits)) if hits else 0.0,
            "fold_accs": [float(np.mean(fold_b[f])) for f in range(20)] if any(fold_b.values()) else [],
            "mean_overlap_c": float(np.mean(c_vals)) if c_vals else 0.0,
            "mean_energy_drop": float(np.mean(energy_drops)) if energy_drops else 0.0,
        }

    # Lock gold_frac strictly on val!
    val_grid = {}
    best_gf = 0.25
    best_val_acc = -1.0
    for gf in (0.10, 0.25, 0.50, 0.75):
        vr = _eval_relax(val_problems, gf)
        val_grid[str(gf)] = vr["acc"]
        if vr["acc"] > best_val_acc + 1e-12:
            best_val_acc = vr["acc"]
            best_gf = gf

    val_pos_only = _eval_relax(val_problems, None)
    test_pos_only = _eval_relax(test_problems, None)
    test_gold = _eval_relax(test_problems, best_gf)
    test_mix_direct = evaluate_bank_on_split(
        test_problems, bank_mix, encoder, b32_by_pid, move_ids_by_pid, cand_vecs_by_pid
    )
    test_pos_direct = evaluate_bank_on_split(
        test_problems, bank_pos, encoder, b32_by_pid, move_ids_by_pid, cand_vecs_by_pid
    )
    test_err_direct = evaluate_bank_on_split(
        test_problems, bank_err, encoder, b32_by_pid, move_ids_by_pid, cand_vecs_by_pid
    )
    stat = exact_paired_wilcoxon(test_gold["fold_accs"], test_pos_only["fold_accs"], seed=12931)
    print(
        f"  [H4a {label}] n_pos={n_pos}, n_err={n_err}, w_nat={w_err_nat:.3f}, w_use={w_err_use:.3f}, "
        f"val_gf={best_gf}: pos_only={test_pos_only['acc']:.3f} -> gold={test_gold['acc']:.3f} "
        f"(d={stat['mean_diff']:+.3f}, p={stat['p_exact_two_sided']:.2e}); "
        f"direct mix={test_mix_direct['acc']:.3f}, pos={test_pos_direct['acc']:.3f}, err={test_err_direct['acc']:.3f}",
        flush=True,
    )
    return {
        "label": label,
        "n_pos_transitions": n_pos,
        "n_err_transitions": n_err,
        "w_err_natural": w_err_nat,
        "w_err_used": w_err_use,
        "locked_gold_frac": float(best_gf),
        "val_grid": val_grid,
        "val_pos_only_acc": float(val_pos_only["acc"]),
        "test_pos_only_acc": float(test_pos_only["acc"]),
        "test_goldilocks_acc": float(test_gold["acc"]),
        "test_direct_mix_acc": float(test_mix_direct["acc"]),
        "test_direct_pos_acc": float(test_pos_direct["acc"]),
        "test_direct_err_acc": float(test_err_direct["acc"]),
        "mean_overlap_c": float(test_gold["mean_overlap_c"]),
        "mean_energy_drop_gold": float(test_gold["mean_energy_drop"]),
        "wilcoxon_gold_vs_pos_only": stat,
        "fold_accs_pos_only": test_pos_only["fold_accs"],
        "fold_accs_gold": test_gold["fold_accs"],
    }


# ---------------------------------------------------------------------------
# Family 3 H4b — Context-Anchored Local Negation Reflection (Wave 16-C Thm 2)
# ---------------------------------------------------------------------------
def run_h4b_context_anchored_negation(
    train_problems: List[Dict[str, Any]],
    val_problems: List[Dict[str, Any]],
    test_problems: List[Dict[str, Any]],
    q4_traces: Dict[int, Dict[str, Any]],
    encoder: AnalyticalFiberBundleEncoder,
    move_ids_by_pid: Dict[int, List[int]],
    negate_cluster_id: int,
    d2_sector_id: int,
    b32_by_pid: Dict[int, np.ndarray],
    centroids_2: np.ndarray,
) -> Dict[str, Any]:
    """
    Test Wave 16-C Theorem 2 on Domain 2 non-zero negate transitions in the frozen Zero-NN
    CC_dirJW_p0.5 semantic manifold (`emb("value = v") -> emb("value = -v")`):
      - Train P_learned and causal ridge anchor W_mid strictly on Teacher A's emitted train
        transitions routed to (d2_sector_id, negate_cluster_id) (zero GT op labels, zero peeking!).
      - Tune rank r in {1,2,4,8} and ridge_lam in {0.05, 0.2, 0.5, 2.0} strictly on val.
      - Evaluate on unseen test non-zero negate steps across the 20 disjoint test folds.
    """
    def _extract_donor_neg_pairs(probs_sub: List[Dict[str, Any]], use_donor: bool) -> Tuple[np.ndarray, np.ndarray, List[int], List[int]]:
        A_l, B_l, f_l, v_l = [], [], [], []
        for p in probs_sub:
            pid = p["problem_id"]
            b_u = b32_by_pid[pid]
            sec = int(np.argmax(b_u @ centroids_2.T))
            if sec != d2_sector_id:
                continue
            mids = move_ids_by_pid[pid]
            if use_donor:
                rec = q4_traces[pid]
                emitted = rec["parsed_step_states"]
                prev_v: Optional[int] = int(p["start_val"])
                for k, st_k in enumerate(emitted):
                    if st_k is None:
                        prev_v = None
                        continue
                    cur_v = int(st_k)
                    if prev_v is not None and mids[k] == negate_cluster_id and prev_v != 0 and cur_v != prev_v:
                        A_l.append(encoder.embed_text_256(f"value = {prev_v}"))
                        B_l.append(encoder.embed_text_256(f"value = {cur_v}"))
                        f_l.append(int(p["fold_id"]))
                        v_l.append(int(prev_v))
                    prev_v = cur_v
            else:
                # Ground-truth evaluation targets on val/test negate steps (non-zero sign flips)
                gt_s = p["gt_states"]
                for k, m_id in enumerate(mids):
                    if m_id == negate_cluster_id and int(gt_s[k]) != 0:
                        A_l.append(encoder.embed_text_256(f"value = {int(gt_s[k])}"))
                        B_l.append(encoder.embed_text_256(f"value = {int(gt_s[k + 1])}"))
                        f_l.append(int(p["fold_id"]))
                        v_l.append(int(gt_s[k]))
        return np.stack(A_l, axis=0), np.stack(B_l, axis=0), f_l, v_l

    A_tr, B_tr, _, v_tr = _extract_donor_neg_pairs(train_problems, use_donor=True)
    A_va, B_va, _, _ = _extract_donor_neg_pairs(val_problems, use_donor=False)
    A_te, B_te, f_te, v_te = _extract_donor_neg_pairs(test_problems, use_donor=False)
    assert len(A_tr) >= 4, f"Insufficient train donor negate pairs ({len(A_tr)}) for H4b!"
    uniq_tr_vals = set(v_tr)
    uniq_te_vals = set(v_te)

    # Fit SVD polarity basis & static centroid strictly on Teacher A's train negate transitions
    D_tr = A_tr - B_tr
    _, _, Vt = np.linalg.svd(D_tr, full_matrices=False)
    M_tr = 0.5 * (A_tr + B_tr)
    m_static = np.mean(M_tr, axis=0)
    X_tr_aug = np.hstack([A_tr, np.ones((len(A_tr), 1), dtype=np.float64)])

    def _fit_W_mid(lam: float) -> np.ndarray:
        reg = float(lam) * np.eye(X_tr_aug.shape[1], dtype=np.float64)
        reg[-1, -1] = 0.0
        return np.linalg.solve(X_tr_aug.T @ X_tr_aug + reg, X_tr_aug.T @ M_tr)

    # Tune (rank, ridge_lam) strictly on val using causal one-way forward cosine gain!
    best_val = -1e18
    best_cfg = (min(2, Vt.shape[0]), 0.5)
    val_grid: Dict[str, float] = {}
    X_va_aug = np.hstack([A_va, np.ones((len(A_va), 1), dtype=np.float64)])
    for r in (1, 2, 4, 8):
        if r > Vt.shape[0]:
            continue
        Q_r = Vt[:r].T
        P_r = Q_r @ Q_r.T
        for lam in (0.05, 0.2, 0.5, 2.0):
            W_m = _fit_W_mid(lam)
            M_hat_va = X_va_aug @ W_m
            res_va = eval_context_anchored_negation_reflection(
                A_va, B_va, M_hat_va, P_r, m_static, n_rand_draws=10, seed=12009
            )
            val_grid[f"r{r}_lam{lam}"] = float(res_va["ctx_anchored_dcos"])
            if res_va["ctx_anchored_dcos"] > best_val:
                best_val = float(res_va["ctx_anchored_dcos"])
                best_cfg = (r, lam)

    r_star, lam_star = best_cfg
    Q_star = Vt[:r_star].T
    P_star = Q_star @ Q_star.T
    W_star = _fit_W_mid(lam_star)
    X_te_aug = np.hstack([A_te, np.ones((len(A_te), 1), dtype=np.float64)])
    M_hat_te = X_te_aug @ W_star

    res_te = eval_context_anchored_negation_reflection(
        A_te, B_te, M_hat_te, P_star, m_static, n_rand_draws=100, seed=12009
    )

    # Strictly one-way forward cosine gain diagnostic: cos(T(a; m_hat(a)), b) - cos(a, b)
    fwd_ctx = np.empty(len(A_te), dtype=np.float64)
    fwd_stat = np.empty(len(A_te), dtype=np.float64)
    for i in range(len(A_te)):
        a_i, b_i = A_te[i], B_te[i]
        base_c = float(np.dot(a_i, b_i))
        tc = apply_affine_reflection(a_i, M_hat_te[i], P_star)
        tc /= max(float(np.linalg.norm(tc)), 1e-12)
        ts = apply_affine_reflection(a_i, m_static, P_star)
        ts /= max(float(np.linalg.norm(ts)), 1e-12)
        fwd_ctx[i] = float(np.dot(tc, b_i)) - base_c
        fwd_stat[i] = float(np.dot(ts, b_i)) - base_c

    # Aggregate across the 20 strictly disjoint test folds!
    fold_ctx, fold_stat, fold_rand, fold_own = [], [], [], []
    fold_fwd_ctx, fold_fwd_stat = [], []
    f_arr = np.asarray(f_te, dtype=np.int64)
    for fid in range(20):
        mask = f_arr == fid
        assert np.any(mask), f"No Domain 2 negate steps in test fold {fid}!"
        fold_ctx.append(float(np.mean(res_te["per_pair_dcos_ctx"][mask])))
        fold_stat.append(float(np.mean(res_te["per_pair_dcos_static"][mask])))
        fold_rand.append(float(np.mean(res_te["per_pair_dcos_rand_ctx"][mask])))
        fold_own.append(float(np.mean(res_te["per_pair_dcos_own"][mask])))
        fold_fwd_ctx.append(float(np.mean(fwd_ctx[mask])))
        fold_fwd_stat.append(float(np.mean(fwd_stat[mask])))

    w_ctx_vs_stat = exact_paired_wilcoxon(fold_ctx, fold_stat, seed=12941)
    w_ctx_vs_rand = exact_paired_wilcoxon(fold_ctx, fold_rand, seed=12942)
    w_fwd_vs_stat = exact_paired_wilcoxon(fold_fwd_ctx, fold_fwd_stat, seed=12943)

    print(
        f"  [H4b DONE] n_tr={len(A_tr)}, n_te={len(A_te)}, locked=(r={r_star}, lam={lam_star}): "
        f"rand={res_te['rand_P_ctx_dcos_floor']:.4f}, static={res_te['static_mean_dcos']:.4f}, "
        f"ctx={res_te['ctx_anchored_dcos']:.4f}, own={res_te['own_midpoint_dcos']:.4f}, "
        f"frac_in_radius={res_te['frac_ctx_inside_anchor_radius']:.3f}, "
        f"p(ctx>stat)={w_ctx_vs_stat['p_exact_two_sided']:.2e}, p(ctx>rand)={w_ctx_vs_rand['p_exact_two_sided']:.2e}",
        flush=True,
    )
    return {
        "n_train_donor_pairs": int(len(A_tr)),
        "n_val_pairs": int(len(A_va)),
        "n_test_pairs": int(len(A_te)),
        "n_unique_train_input_vals": int(len(uniq_tr_vals)),
        "n_unique_test_input_vals": int(len(uniq_te_vals)),
        "n_overlap_input_vals": int(len(uniq_tr_vals & uniq_te_vals)),
        "locked_rank": int(r_star),
        "locked_ridge_lam": float(lam_star),
        "val_grid": val_grid,
        "thm2_identity_max_err": float(res_te["thm2_identity_max_err"]),
        "involution_max_err": float(res_te["involution_max_err"]),
        "frac_ctx_inside_anchor_radius": float(res_te["frac_ctx_inside_anchor_radius"]),
        "static_mean_dcos": float(res_te["static_mean_dcos"]),
        "ctx_anchored_dcos": float(res_te["ctx_anchored_dcos"]),
        "own_midpoint_dcos": float(res_te["own_midpoint_dcos"]),
        "rand_P_ctx_dcos_floor": float(res_te["rand_P_ctx_dcos_floor"]),
        "rand_P_own_dcos_floor": float(res_te["rand_P_own_dcos_floor"]),
        "analytic_own_sq_floor_4r_over_D": float(res_te["analytic_own_sq_floor_4r_over_D"]),
        "empirical_rand_own_sq_floor": float(res_te["empirical_rand_own_sq_floor"]),
        "fwd_only_ctx_dcos": float(np.mean(fwd_ctx)),
        "fwd_only_static_dcos": float(np.mean(fwd_stat)),
        "wilcoxon_ctx_vs_static": w_ctx_vs_stat,
        "wilcoxon_ctx_vs_rand_P": w_ctx_vs_rand,
        "wilcoxon_fwd_only_ctx_vs_static": w_fwd_vs_stat,
        "fold_vectors": {
            "fold_ctx": fold_ctx,
            "fold_stat": fold_stat,
            "fold_rand": fold_rand,
            "fold_own": fold_own,
            "fold_fwd_ctx": fold_fwd_ctx,
            "fold_fwd_stat": fold_fwd_stat,
        },
    }


# ---------------------------------------------------------------------------
# Family 4 H6a, H6b — D-Optimal Active Teacher Querying (Wave 16-C Thm 5c)
# ---------------------------------------------------------------------------
def run_family4_d_optimal_querying(
    train_problems: List[Dict[str, Any]],
    test_problems: List[Dict[str, Any]],
    q4_train_states: Dict[int, List[Optional[Any]]],
    encoder: AnalyticalFiberBundleEncoder,
    b32_by_pid: Dict[int, np.ndarray],
    move_ids_by_pid: Dict[int, List[int]],
    cand_vecs_by_pid: Dict[int, np.ndarray],
    centroids_locked: np.ndarray,
    shrink_locked: float,
) -> Dict[str, Any]:
    """
    Build prompt-only Zero-NN feature matrix X_prompts (BEFORE seeing any teacher trace!):
      x_p = norm([B^{32}(prompt), f_0(prompt), move_histogram_4(prompt)]) in R^{68}.
    Select 25% (75) and 50% (150) prompts via greedy Sherman-Morrison D-optimal selection
    (`select_d_optimal_prompt_subset`) and compare Teacher A transfer accuracy & logdet
    volume against 20 uniform random subsets of identical size across the 20 test folds.
    """
    print("\n[Family 4] Running D-Optimal Active Teacher Querying (H6a 25%, H6b 50%)...", flush=True)
    X_rows = []
    for p in train_problems:
        pid = p["problem_id"]
        b = b32_by_pid[pid]
        f0 = encoder.encode_init_state(p)
        m_hist = np.zeros(4, dtype=np.float64)
        for m in move_ids_by_pid[pid]:
            m_hist[int(m)] += 1.0
        m_hist /= max(float(np.linalg.norm(m_hist)), 1e-12)
        feat = np.concatenate([b, f0, m_hist])
        feat /= max(float(np.linalg.norm(feat)), 1e-12)
        X_rows.append(feat)
    X_prompts = np.stack(X_rows, axis=0)  # (300, 68)

    def _eval_subset(indices: np.ndarray) -> Tuple[Dict[str, Any], float]:
        sub_probs = [train_problems[int(i)] for i in indices]
        B_s, Zp_s, Zn_s, M_s = extract_donor_transitions(
            sub_probs, q4_train_states, encoder, b32_by_pid, move_ids_by_pid
        )
        bank_s = fit_bank_from_transitions(
            B_s, Zp_s, Zn_s, M_s, 4, centroids_locked.shape[0], "procrustes", shrink_locked,
            centroids_override=centroids_locked,
        )
        ev = evaluate_bank_on_split(test_problems, bank_s, encoder, b32_by_pid, move_ids_by_pid, cand_vecs_by_pid)
        Xs = X_prompts[indices]
        _, logdet_v = np.linalg.slogdet(np.eye(X_prompts.shape[1], dtype=np.float64) + (Xs.T @ Xs) / 0.1)
        return ev, float(logdet_v)

    results_by_frac: Dict[str, Any] = {}
    fam4_raw: Dict[str, Dict[str, Any]] = {}
    for hkey, frac, budget_k, seed_base in [
        ("H6a_dopt_25pct_vs_rand20", 0.25, 75, 12200),
        ("H6b_dopt_50pct_vs_rand20", 0.50, 150, 12300),
    ]:
        sel = select_d_optimal_prompt_subset(X_prompts, budget_k=budget_k, eps_reg=0.1)
        dopt_ev, dopt_ld = _eval_subset(sel["selected_indices"])

        rand_accs = []
        rand_fold_mat = []
        rand_lds = []
        for r_i in range(20):
            rng_r = np.random.default_rng(seed_base + r_i)
            r_idx = rng_r.choice(len(train_problems), size=budget_k, replace=False)
            rev, rld = _eval_subset(r_idx)
            rand_accs.append(rev["acc"])
            rand_fold_mat.append(rev["fold_accs"])
            rand_lds.append(rld)

        rand_fold_mean = np.mean(np.asarray(rand_fold_mat, dtype=np.float64), axis=0).tolist()
        stat = exact_paired_wilcoxon(dopt_ev["fold_accs"], rand_fold_mean, seed=seed_base + 99)
        fam4_raw[hkey] = stat
        results_by_frac[hkey] = {
            "budget_frac": frac,
            "budget_k": budget_k,
            "dopt_test_acc": float(dopt_ev["acc"]),
            "dopt_d1_acc": float(dopt_ev["d1_acc"]),
            "dopt_d2_acc": float(dopt_ev["d2_acc"]),
            "rand20_mean_test_acc": float(np.mean(rand_accs)),
            "rand20_std_test_acc": float(np.std(rand_accs, ddof=1)),
            "rand20_min_test_acc": float(np.min(rand_accs)),
            "rand20_max_test_acc": float(np.max(rand_accs)),
            "dopt_logdet": float(dopt_ld),
            "rand20_mean_logdet": float(np.mean(rand_lds)),
            "rand20_std_logdet": float(np.std(rand_lds, ddof=1)),
            "logdet_gain": float(dopt_ld - np.mean(rand_lds)),
            "dopt_fold_accs": dopt_ev["fold_accs"],
            "rand20_mean_fold_accs": rand_fold_mean,
            "dopt_selected_d1_count": int(
                sum(train_problems[int(i)]["domain"] == "d1_s3_swap" for i in sel["selected_indices"])
            ),
            "dopt_selected_d2_count": int(
                sum(train_problems[int(i)]["domain"] == "d2_affine_neg" for i in sel["selected_indices"])
            ),
        }
        print(
            f"  [{hkey}] k={budget_k}: dopt={dopt_ev['acc']:.4f} vs rand20={np.mean(rand_accs):.4f} "
            f"(d={stat['mean_diff']:+.4f}, p={stat['p_exact_two_sided']:.2e}); "
            f"logdet {dopt_ld:.2f} vs {np.mean(rand_lds):.2f}",
            flush=True,
        )

    fam4 = apply_holm_bonferroni(fam4_raw)
    return {"family4_holm2": fam4, "details": results_by_frac}


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def load_jsonl_by_pid(path: Path) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        out[int(rec["problem_id"])] = rec
    return out


def main() -> None:
    t0 = time.perf_counter()
    print(f"[EXP-NEXT-12 Pure Zero-NN Transfer Suite] Starting (UTC {datetime.now(timezone.utc).isoformat()})", flush=True)

    # 1. Load problems, manifest, and donor traces (strictly UTF-8 JSON/JSONL)
    probs_path = CACHE_DIR / "exp_next_12_problems.json"
    man_path = CACHE_DIR / "exp_next_12_traces_manifest.json"
    problems: List[Dict[str, Any]] = json.loads(probs_path.read_text(encoding="utf-8"))
    collector_manifest = json.loads(man_path.read_text(encoding="utf-8"))

    disjoint_audit = audit_split_disjointness(problems)
    print(f"  [Audit] Split disjointness 7/7 PASS: {disjoint_audit}", flush=True)

    train_problems = [p for p in problems if p["split"] == "train"]
    val_problems = [p for p in problems if p["split"] == "val"]
    test_problems = [p for p in problems if p["split"] == "test"]
    assert len(train_problems) == 300 and len(val_problems) == 100 and len(test_problems) == 200

    traces_by_donor: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for dkey in ("qwen3_4b", "qwen3_06b", "llama32_1b", "wikitext_null"):
        traces_by_donor[dkey] = load_jsonl_by_pid(CACHE_DIR / f"exp_next_12_traces_{dkey}.jsonl")
    q4_s1 = load_jsonl_by_pid(CACHE_DIR / "exp_next_12_traces_qwen3_4b_train_s1.jsonl")
    q4_s2 = load_jsonl_by_pid(CACHE_DIR / "exp_next_12_traces_qwen3_4b_train_s2.jsonl")

    # 2. Load neutral GPT-2 BPE tokenizer (pure tokenizers, zero torch/mlx) & frozen CC_dirJW_p0.5 atlas
    gpt2_tok = tokenizers.Tokenizer.from_file(str(GPT2_TOK_JSON))
    cc_bundle = np.load(CC_ATLAS_PATH, allow_pickle=False)
    Z_concat = cc_bundle["Z_concat"]

    # 3. Part 1 — Black-Box Manifold Fingerprints (Family 1: H1a, H1b, H1c)
    part1_res = run_part1_manifold_fingerprints(gpt2_tok, train_problems, traces_by_donor)

    # 4. Build Principal Fiber Bundle E = B^{32} ⊕ F^{32} & Unsupervised Sector / Move Routing
    print("\n[Bundle] Fitting train-only B^{32} PCA, K=2 unsupervised base sectors & M=4 move centroids...", flush=True)
    encoder = AnalyticalFiberBundleEncoder(gpt2_tok, Z_concat, seed_fiber=12005)
    encoder.fit_base_pca_train_only([p["prompt"] for p in train_problems], dim=32)

    b32_by_pid: Dict[int, np.ndarray] = {p["problem_id"]: encoder.encode_base_b32(p["prompt"]) for p in problems}
    cand_vecs_by_pid: Dict[int, np.ndarray] = {
        p["problem_id"]: np.stack([encoder.encode_state(p["domain"], c) for c in p["candidates"]], axis=0)
        for p in problems
    }

    # Unsupervised K=2 base sectors strictly on train B^{32}
    B_tr_mat = np.stack([b32_by_pid[p["problem_id"]] for p in train_problems], axis=0)
    centroids_k2, train_sec2 = _deterministic_kmeans_sphere(B_tr_mat, n_clusters=2, n_iter=35, seed=12002)

    # Verify unsupervised sector purity purely as a diagnostic!
    sec_purity: Dict[str, float] = {}
    for sp_name, sp_probs in [("train", train_problems), ("val", val_problems), ("test", test_problems)]:
        B_sp = np.stack([b32_by_pid[p["problem_id"]] for p in sp_probs], axis=0)
        sec_sp = np.argmax(B_sp @ centroids_k2.T, axis=1)
        dom_sp = np.array([0 if p["domain"] == "d1_s3_swap" else 1 for p in sp_probs])
        acc_direct = float(np.mean(sec_sp == dom_sp))
        sec_purity[sp_name] = max(acc_direct, 1.0 - acc_direct)

    # Determine which unsupervised sector corresponds to D2 purely by counting which sector contains D2 prompts on train (only for H4b diagnostic index lookup!)
    d2_mask_tr = np.array([p["domain"] == "d2_affine_neg" for p in train_problems])
    d2_sector_id = int(np.bincount(train_sec2[d2_mask_tr], minlength=2).argmax())
    d1_sector_id = 1 - d2_sector_id

    # Fit M_ops = 4 unsupervised move centroids within EACH unsupervised train sector (strictly train!)
    move_centroids_by_sec: Dict[int, np.ndarray] = {}
    all_tr_step_embs = []
    for s in (0, 1):
        step_embs_s = []
        for idx_p, p in enumerate(train_problems):
            if int(train_sec2[idx_p]) == s:
                for stxt in p["step_norm_texts"]:
                    e_st = encoder.embed_text_256(stxt)
                    step_embs_s.append(e_st)
                    all_tr_step_embs.append(e_st)
        move_centroids_by_sec[s] = fit_unsupervised_move_centroids(
            np.stack(step_embs_s, axis=0), n_clusters=4, n_restarts=15, base_seed=12010 + 100 * s
        )

    # Also fit M = 8 global move centroids on train for diagnostic K=1 (M=8 global moves) comparator
    global_m8_centroids = fit_unsupervised_move_centroids(
        np.stack(all_tr_step_embs, axis=0), n_clusters=8, n_restarts=20, base_seed=12050
    )

    # Assign unsupervised move IDs (M=4 shared + M=8 global diagnostic) for every train/val/test problem
    move_ids_by_pid: Dict[int, List[int]] = {}
    move_ids_m8_by_pid: Dict[int, List[int]] = {}
    for p in problems:
        pid = p["problem_id"]
        sec = int(np.argmax(b32_by_pid[pid] @ centroids_k2.T))
        mc_s = move_centroids_by_sec[sec]
        mids_4, mids_8 = [], []
        for stxt in p["step_norm_texts"]:
            e_st = encoder.embed_text_256(stxt)
            mids_4.append(int(np.argmax(e_st @ mc_s.T)))
            mids_8.append(int(np.argmax(e_st @ global_m8_centroids.T)))
        move_ids_by_pid[pid] = mids_4
        move_ids_m8_by_pid[pid] = mids_8

    # Diagnostic check: how consistently do unsupervised train move clusters map onto unseen val & test ops?
    op_cluster_votes: Dict[Tuple[str, str], Counter] = {}
    for p in train_problems:
        for op, mid in zip(p["ops"], move_ids_by_pid[p["problem_id"]]):
            key = (p["domain"], op)
            if key not in op_cluster_votes:
                op_cluster_votes[key] = Counter()
            op_cluster_votes[key][int(mid)] += 1
    op_to_cluster_train: Dict[Tuple[str, str], int] = {
        k: int(cnt.most_common(1)[0][0]) for k, cnt in op_cluster_votes.items()
    }
    negate_cluster_id = int(op_to_cluster_train[("d2_affine_neg", "negate")])

    move_routing_consistency: Dict[str, float] = {}
    for sp_name, sp_probs in [("train", train_problems), ("val", val_problems), ("test", test_problems)]:
        hits_m = []
        for p in sp_probs:
            for op, mid in zip(p["ops"], move_ids_by_pid[p["problem_id"]]):
                hits_m.append(1.0 if mid == op_to_cluster_train[(p["domain"], op)] else 0.0)
        move_routing_consistency[sp_name] = float(np.mean(hits_m))
    print(
        f"  [Bundle] Unsupervised K=2 sector purity={sec_purity}; "
        f"Zero-shot M=4 move consistency={move_routing_consistency}",
        flush=True,
    )

    # 5. Extract Black-Box Donor Transitions (Strictly From Emitted Raw Text!)
    donor_train_states: Dict[str, Dict[int, List[Optional[Any]]]] = {}
    for dkey in ("qwen3_4b", "qwen3_06b", "llama32_1b", "wikitext_null"):
        donor_train_states[dkey] = {
            p["problem_id"]: parse_trace_states_only(p, traces_by_donor[dkey][p["problem_id"]]["raw_text"])
            for p in train_problems
        }
    tok_shuf_st, step_shuf_st = build_shuffled_control_traces(train_problems, traces_by_donor["qwen3_4b"])
    donor_train_states["token_shuffled"] = tok_shuf_st
    donor_train_states["step_shuffled"] = step_shuf_st

    trans_by_source: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for skey, st_dict in donor_train_states.items():
        trans_by_source[skey] = extract_donor_transitions(
            train_problems, st_dict, encoder, b32_by_pid, move_ids_by_pid
        )
        print(f"  [Transitions] {skey:15s}: {len(trans_by_source[skey][1]):4d} parsed train step transitions", flush=True)

    # 6. Lock Hyperparameters Strictly on val (100 problems, ZERO test peeking!)
    print("\n[Validation Lock] Tuning (K, shrink_lambda) for Qwen3-4B strictly on val (100 problems)...", flush=True)
    # Precompute identical deterministic problem-level base centroids for K in {1, 2, 4} so val and test use identical partitions!
    centroids_by_K: Dict[int, np.ndarray] = {
        1: _deterministic_kmeans_sphere(B_tr_mat, n_clusters=1, n_iter=35, seed=12002)[0],
        2: centroids_k2,
        4: _deterministic_kmeans_sphere(B_tr_mat, n_clusters=4, n_iter=35, seed=12002)[0],
    }
    B_q4, Zp_q4, Zn_q4, M_q4 = trans_by_source["qwen3_4b"]
    val_grid_q4: Dict[str, float] = {}
    best_val_acc = -1.0
    locked_K = 2
    locked_lam = 0.0
    for K_cand in (1, 2, 4):
        c_ov = centroids_by_K[K_cand]
        for lam_cand in (0.0, 0.1, 1.0, 5.0):
            if K_cand == 1 and lam_cand > 0.0:
                continue
            b_cand = fit_bank_from_transitions(
                B_q4, Zp_q4, Zn_q4, M_q4, 4, K_cand, "procrustes", lam_cand, centroids_override=c_ov
            )
            ev_v = evaluate_bank_on_split(val_problems, b_cand, encoder, b32_by_pid, move_ids_by_pid, cand_vecs_by_pid)
            val_grid_q4[f"K{K_cand}_lam{lam_cand}"] = float(ev_v["acc"])
            if ev_v["acc"] > best_val_acc + 1e-12:
                best_val_acc = float(ev_v["acc"])
                locked_K = K_cand
                locked_lam = lam_cand

    # Lock Ridge lambda strictly on val at locked_K using exact same centroids_by_K[locked_K]
    c_ov_locked = centroids_by_K[locked_K]

    best_ridge_val = -1.0
    locked_ridge_lam = 1e-2
    for rlam in (1e-3, 1e-2, 1e-1, 1.0):
        b_r = fit_bank_from_transitions(
            B_q4, Zp_q4, Zn_q4, M_q4, 4, locked_K, "ridge", ridge_lambda=rlam, centroids_override=c_ov_locked
        )
        ev_rv = evaluate_bank_on_split(val_problems, b_r, encoder, b32_by_pid, move_ids_by_pid, cand_vecs_by_pid)
        if ev_rv["acc"] > best_ridge_val + 1e-12:
            best_ridge_val = float(ev_rv["acc"])
            locked_ridge_lam = rlam

    print(
        f"  [Validation Lock] Locked Procrustes: K={locked_K}, shrink_lambda={locked_lam} (val_acc={best_val_acc:.4f}); "
        f"Locked Ridge: lambda={locked_ridge_lam} (val_acc={best_ridge_val:.4f})",
        flush=True,
    )

    # 7. Fit All Locked Models & Evaluate on Unseen Test Split (200 problems / 20 Disjoint Folds)
    print("\n[Part 2] Evaluating All Locked Donors & Comparators on Unseen Test Split (20 folds)...", flush=True)
    eval_summary: Dict[str, Any] = {}
    fold_accs_by_model: Dict[str, List[float]] = {}
    max_orth_err_all = 0.0
    max_assoc_err_all = 0.0

    def _fit_and_eval(
        model_key: str,
        source_key: str,
        mode: str,
        K_use: int,
        lam_use: float,
        c_ov: Optional[np.ndarray],
        mids_override: Optional[Dict[int, List[int]]] = None,
        n_moves_use: int = 4,
    ) -> Dict[str, Any]:
        nonlocal max_orth_err_all, max_assoc_err_all
        if mids_override is not None:
            B_s, Zp_s, Zn_s, M_s = extract_donor_transitions(
                train_problems, donor_train_states[source_key], encoder, b32_by_pid, mids_override
            )
            mids_eval = mids_override
        else:
            B_s, Zp_s, Zn_s, M_s = trans_by_source[source_key]
            mids_eval = move_ids_by_pid
        bank = fit_bank_from_transitions(
            B_s, Zp_s, Zn_s, M_s, n_moves_use, K_use, mode,
            shrink_lambda=lam_use, ridge_lambda=locked_ridge_lam, centroids_override=c_ov,
        )
        ev = evaluate_bank_on_split(test_problems, bank, encoder, b32_by_pid, mids_eval, cand_vecs_by_pid)
        if mode in ("procrustes", "abelian", "identity"):
            max_orth_err_all = max(max_orth_err_all, float(bank.get("max_orth_err", 0.0)))
            max_assoc_err_all = max(max_assoc_err_all, float(ev["max_associativity_err"]))
        rec = {
            "source": source_key,
            "mode": bank["mode"],
            "n_sectors": int(bank["n_sectors"]),
            "n_moves": int(bank["n_moves"]),
            "n_train_transitions": int(bank["n_transitions"]),
            "test_acc": float(ev["acc"]),
            "test_d1_acc": float(ev["d1_acc"]),
            "test_d2_acc": float(ev["d2_acc"]),
            "max_orth_err": float(bank.get("max_orth_err", 0.0)),
            "mean_commutator_frob": float(bank.get("mean_commutator_frob", 0.0)),
            "max_commutator_frob": float(bank.get("max_commutator_frob", 0.0)),
            "max_associativity_err": float(ev["max_associativity_err"]),
            "fold_accs": ev["fold_accs"],
        }
        eval_summary[model_key] = rec
        fold_accs_by_model[model_key] = ev["fold_accs"]
        print(
            f"  {model_key:32s}: test={ev['acc']:.4f} (D1={ev['d1_acc']:.4f}, D2={ev['d2_acc']:.4f}), "
            f"n_tr={bank['n_transitions']:4d}, comm_mean={rec['mean_commutator_frob']:.3f}, "
            f"orth_err={rec['max_orth_err']:.1e}",
            flush=True,
        )
        return rec

    # Primary & Comparator Models on Teacher A (Qwen3-4B)
    _fit_and_eval("qwen3_4b_O32_sector", "qwen3_4b", "procrustes", locked_K, locked_lam, c_ov_locked)
    _fit_and_eval("qwen3_4b_O32_global_K1", "qwen3_4b", "procrustes", 1, 0.0, None)
    _fit_and_eval("qwen3_4b_abelian_SO2x16", "qwen3_4b", "abelian", locked_K, 0.0, c_ov_locked)
    _fit_and_eval("qwen3_4b_ridge_linear", "qwen3_4b", "ridge", locked_K, 0.0, c_ov_locked)
    _fit_and_eval("identity_fiber_R_eq_I", "qwen3_4b", "identity", 1, 0.0, None)
    _fit_and_eval(
        "qwen3_4b_diag_global_K1_M8", "qwen3_4b", "procrustes", 1, 0.0, None,
        mids_override=move_ids_m8_by_pid, n_moves_use=8,
    )

    # Donor Ladder & Shuffled Controls at Identical Locked (K, shrink_lambda)
    _fit_and_eval("qwen3_06b_O32_sector", "qwen3_06b", "procrustes", locked_K, locked_lam, c_ov_locked)
    _fit_and_eval("llama32_1b_O32_sector", "llama32_1b", "procrustes", locked_K, locked_lam, c_ov_locked)
    _fit_and_eval("wikitext_null_O32_sector", "wikitext_null", "procrustes", locked_K, locked_lam, c_ov_locked)
    _fit_and_eval("token_shuffled_O32_sector", "token_shuffled", "procrustes", locked_K, locked_lam, c_ov_locked)
    _fit_and_eval("step_shuffled_O32_sector", "step_shuffled", "procrustes", locked_K, locked_lam, c_ov_locked)

    # Compute fractional fiber share above 1/6 chance (H5b)
    acc_q4 = eval_summary["qwen3_4b_O32_sector"]["test_acc"]
    acc_id = eval_summary["identity_fiber_R_eq_I"]["test_acc"]
    chance = 1.0 / 6.0
    fiber_share_above_chance = float((acc_q4 - acc_id) / max(acc_q4 - chance, 1e-12))

    # Family 2 — Non-Abelian Step Holonomy & Base-Sector Fiber Escape (Holm-4)
    fam2_raw = {
        "H2a_qwen4b_O32_vs_step_shuffled": exact_paired_wilcoxon(
            fold_accs_by_model["qwen3_4b_O32_sector"], fold_accs_by_model["step_shuffled_O32_sector"], seed=12911
        ),
        "H2b_qwen4b_O32_vs_abelian_SO2x16": exact_paired_wilcoxon(
            fold_accs_by_model["qwen3_4b_O32_sector"], fold_accs_by_model["qwen3_4b_abelian_SO2x16"], seed=12912
        ),
        "H5a_qwen4b_sector_vs_global_K1": exact_paired_wilcoxon(
            fold_accs_by_model["qwen3_4b_O32_sector"], fold_accs_by_model["qwen3_4b_O32_global_K1"], seed=12913
        ),
        "H5b_qwen4b_O32_vs_identity_fiber": exact_paired_wilcoxon(
            fold_accs_by_model["qwen3_4b_O32_sector"], fold_accs_by_model["identity_fiber_R_eq_I"], seed=12914
        ),
    }
    fam2 = apply_holm_bonferroni(fam2_raw)
    fam2["H5b_qwen4b_O32_vs_identity_fiber"]["fractional_fiber_share_above_chance"] = fiber_share_above_chance
    fam2["H5b_qwen4b_O32_vs_identity_fiber"]["meets_15pct_threshold"] = bool(fiber_share_above_chance >= 0.15)
    fam2["H2b_qwen4b_O32_vs_abelian_SO2x16"]["mean_commutator_frob"] = eval_summary["qwen3_4b_O32_sector"]["mean_commutator_frob"]

    # 8. Family 3 H4a (Competing-Basin Shifted-Goldilocks) & H4b (Context-Anchored Negation)
    print("\n[Family 3] Running H4a Competing-Basin Contrastive Escape & H4b Context-Anchored Negation...", flush=True)
    h4a_primary = run_h4a_competing_basin(
        "qwen3_4b_competing_w1.5",
        train_problems, val_problems, test_problems,
        [traces_by_donor["qwen3_4b"], q4_s1, q4_s2],
        encoder, b32_by_pid, move_ids_by_pid, cand_vecs_by_pid,
        c_ov_locked, locked_lam, w_err_floor=1.5,
    )
    h4a_q4_nat = run_h4a_competing_basin(
        "qwen3_4b_natural_ratio",
        train_problems, val_problems, test_problems,
        [traces_by_donor["qwen3_4b"], q4_s1, q4_s2],
        encoder, b32_by_pid, move_ids_by_pid, cand_vecs_by_pid,
        c_ov_locked, locked_lam, w_err_floor=0.0,
    )
    h4a_q06_nat = run_h4a_competing_basin(
        "qwen3_06b_natural_ratio",
        train_problems, val_problems, test_problems,
        [traces_by_donor["qwen3_06b"]],
        encoder, b32_by_pid, move_ids_by_pid, cand_vecs_by_pid,
        c_ov_locked, locked_lam, w_err_floor=0.0,
    )
    h4a_ll1b_nat = run_h4a_competing_basin(
        "llama32_1b_natural_ratio",
        train_problems, val_problems, test_problems,
        [traces_by_donor["llama32_1b"]],
        encoder, b32_by_pid, move_ids_by_pid, cand_vecs_by_pid,
        c_ov_locked, locked_lam, w_err_floor=0.0,
    )

    h4b_res = run_h4b_context_anchored_negation(
        train_problems, val_problems, test_problems,
        traces_by_donor["qwen3_4b"],
        encoder, move_ids_by_pid, negate_cluster_id, d2_sector_id, b32_by_pid, centroids_k2,
    )

    # Family 3 Holm-4: H3a, H3b, H4a, H4b
    # For H3b, test BOTH vs Llama-3.2-1B AND vs max(WikiText-Null, token_shuffled) fold-wise,
    # using the conservative max p-value of the two required inequalities!
    w_h3b_llama = exact_paired_wilcoxon(
        fold_accs_by_model["qwen3_4b_O32_sector"], fold_accs_by_model["llama32_1b_O32_sector"], seed=12922
    )
    max_null_folds = [
        max(a, b)
        for a, b in zip(fold_accs_by_model["wikitext_null_O32_sector"], fold_accs_by_model["token_shuffled_O32_sector"])
    ]
    w_h3b_null = exact_paired_wilcoxon(fold_accs_by_model["qwen3_4b_O32_sector"], max_null_folds, seed=12923)
    h3b_combined = dict(w_h3b_llama)
    h3b_combined["p_exact_two_sided"] = max(w_h3b_llama["p_exact_two_sided"], w_h3b_null["p_exact_two_sided"])
    h3b_combined["subtest_vs_llama32_1b"] = w_h3b_llama
    h3b_combined["subtest_vs_max_null"] = w_h3b_null

    h4b_combined = dict(h4b_res["wilcoxon_ctx_vs_static"])
    h4b_combined["p_exact_two_sided"] = max(
        h4b_res["wilcoxon_ctx_vs_static"]["p_exact_two_sided"],
        h4b_res["wilcoxon_ctx_vs_rand_P"]["p_exact_two_sided"],
    )
    h4b_combined["subtest_vs_static"] = h4b_res["wilcoxon_ctx_vs_static"]
    h4b_combined["subtest_vs_rand_P"] = h4b_res["wilcoxon_ctx_vs_rand_P"]

    fam3_raw = {
        "H3a_qwen4b_vs_qwen06b_same_family": exact_paired_wilcoxon(
            fold_accs_by_model["qwen3_4b_O32_sector"], fold_accs_by_model["qwen3_06b_O32_sector"], seed=12921
        ),
        "H3b_qwen4b_vs_llama1b_and_nulls": h3b_combined,
        "H4a_shifted_goldilocks_vs_pos_only": h4a_primary["wilcoxon_gold_vs_pos_only"],
        "H4b_ctx_anchor_vs_static_and_randP": h4b_combined,
    }
    fam3 = apply_holm_bonferroni(fam3_raw)

    # 9. Family 4 — D-Optimal Active Teacher Querying (Holm-2: H6a, H6b)
    fam4_res = run_family4_d_optimal_querying(
        train_problems, test_problems, donor_train_states["qwen3_4b"],
        encoder, b32_by_pid, move_ids_by_pid, cand_vecs_by_pid, c_ov_locked, locked_lam,
    )

    # 10. Hard Verification Audits (Prereg §5)
    zero_nn_modules_audit = {
        "torch_loaded": "torch" in sys.modules,
        "mlx_loaded": "mlx" in sys.modules,
        "transformers_loaded": "transformers" in sys.modules,
    }
    assert not any(zero_nn_modules_audit.values()), f"Zero-NN process separation VIOLATED: {zero_nn_modules_audit}"
    assert max_orth_err_all < 1e-13, f"Orthogonality error too high: {max_orth_err_all}"
    assert max_assoc_err_all < 1e-13, f"Associativity error too high: {max_assoc_err_all}"
    assert h4b_res["involution_max_err"] < 1e-13, f"Involution error too high: {h4b_res['involution_max_err']}"
    assert h4b_res["thm2_identity_max_err"] < 1e-13, f"Thm 2 identity error too high: {h4b_res['thm2_identity_max_err']}"
    assert part1_res["thm5a_bound_all_hold"], "Thm 5a lower bound failed!"

    verification_audits = {
        "split_disjointness": disjoint_audit,
        "zero_nn_process_separation": zero_nn_modules_audit,
        "max_orthogonality_err": float(max_orth_err_all),
        "max_associativity_err": float(max_assoc_err_all),
        "max_involution_err": float(h4b_res["involution_max_err"]),
        "max_thm2_identity_err": float(h4b_res["thm2_identity_max_err"]),
        "thm5a_lower_bound_all_hold": bool(part1_res["thm5a_bound_all_hold"]),
        "all_audits_pass": True,
    }

    # Summarize all 13 pre-registered hypotheses cleanly (including all preregistered conjunctions & IUT subtests)
    all_hypotheses = {}
    for fam_name, fdict in [
        ("Family1_Holm3", part1_res["family1_holm3"]),
        ("Family2_Holm4", fam2),
        ("Family3_Holm4", fam3),
        ("Family4_Holm2", fam4_res["family4_holm2"]),
    ]:
        for hk, hv in fdict.items():
            subtest_summary: Optional[Dict[str, Any]] = None
            if hk == "H1c_qwen4b_vs_wikitext_asym_and_pr":
                passed = bool(hv["holm_reject_05"])
                subtest_summary = {
                    "directed_asym_diff": float(hv["subtest_directed_asym"]["mean_diff"]),
                    "directed_asym_p": float(hv["subtest_directed_asym"]["p_exact_two_sided"]),
                    "spectral_pr_diff": float(hv["subtest_spectral_pr"]["mean_diff"]),
                    "spectral_pr_p": float(hv["subtest_spectral_pr"]["p_exact_two_sided"]),
                }
            elif hk == "H2b_qwen4b_O32_vs_abelian_SO2x16":
                passed = bool(hv["holm_reject_05"] and hv["mean_diff"] > 0.0 and hv["mean_commutator_frob"] > 1e-6)
            elif hk == "H5b_qwen4b_O32_vs_identity_fiber":
                passed = bool(hv["holm_reject_05"] and hv["mean_diff"] > 0.0 and hv["meets_15pct_threshold"])
            elif hk == "H3b_qwen4b_vs_llama1b_and_nulls":
                passed = bool(
                    hv["holm_reject_05"]
                    and hv["subtest_vs_llama32_1b"]["mean_diff"] > 0.0
                    and hv["subtest_vs_max_null"]["mean_diff"] > 0.0
                )
                subtest_summary = {
                    "vs_llama32_1b_diff": float(hv["subtest_vs_llama32_1b"]["mean_diff"]),
                    "vs_llama32_1b_p": float(hv["subtest_vs_llama32_1b"]["p_exact_two_sided"]),
                    "vs_max_null_diff": float(hv["subtest_vs_max_null"]["mean_diff"]),
                    "vs_max_null_p": float(hv["subtest_vs_max_null"]["p_exact_two_sided"]),
                }
            elif hk == "H4b_ctx_anchor_vs_static_and_randP":
                passed = bool(
                    hv["holm_reject_05"]
                    and hv["subtest_vs_static"]["mean_diff"] > 0.0
                    and hv["subtest_vs_rand_P"]["mean_diff"] > 0.0
                )
                subtest_summary = {
                    "vs_static_diff": float(hv["subtest_vs_static"]["mean_diff"]),
                    "vs_static_p": float(hv["subtest_vs_static"]["p_exact_two_sided"]),
                    "vs_rand_P_diff": float(hv["subtest_vs_rand_P"]["mean_diff"]),
                    "vs_rand_P_p": float(hv["subtest_vs_rand_P"]["p_exact_two_sided"]),
                }
            elif hk in ("H6a_dopt_25pct_vs_rand20", "H6b_dopt_50pct_vs_rand20"):
                ld_gain = float(fam4_res["details"][hk]["logdet_gain"])
                passed = bool(hv["holm_reject_05"] and hv["mean_diff"] > 0.0 and ld_gain > 0.0)
                subtest_summary = {"logdet_gain": ld_gain}
            else:
                passed = bool(hv["holm_reject_05"] and hv["mean_diff"] > 0.0)
            rec_h: Dict[str, Any] = {
                "family": fam_name,
                "mean_diff": float(hv["mean_diff"]),
                "p_exact_two_sided": float(hv["p_exact_two_sided"]),
                "p_holm": float(hv["p_holm"]),
                "wins_ties_losses": f"{hv['wins']}/{hv['ties']}/{hv['losses']}",
                "confirmed": passed,
            }
            if subtest_summary is not None:
                rec_h["subtests"] = subtest_summary
            all_hypotheses[hk] = rec_h

    n_confirmed = sum(1 for v in all_hypotheses.values() if v["confirmed"])

    payload = {
        "experiment_id": "EXP-NEXT-12",
        "candidate_id": "CONV-018",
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
            k: v.get("stats_by_split")
            for k, v in collector_manifest["donors"].items()
            if "stats_by_split" in v
        },
        "bundle_routing_diagnostics": {
            "unsupervised_K2_sector_purity": sec_purity,
            "zero_shot_M4_move_routing_consistency": move_routing_consistency,
            "locked_K": int(locked_K),
            "locked_shrink_lambda": float(locked_lam),
            "locked_ridge_lambda": float(locked_ridge_lam),
            "val_grid_qwen3_4b": val_grid_q4,
            "fractional_fiber_share_above_chance": fiber_share_above_chance,
        },
        "summary_13_hypotheses": {
            "n_confirmed": int(n_confirmed),
            "n_total": int(len(all_hypotheses)),
            "table": all_hypotheses,
        },
        "part1_manifold_fingerprints": part1_res,
        "part2_transfer_evaluations": eval_summary,
        "family2_holm4": fam2,
        "family3_holm4": fam3,
        "h4a_competing_basin_details": {
            "primary_qwen4b_competing": h4a_primary,
            "diag_qwen4b_natural": h4a_q4_nat,
            "diag_qwen06b_natural": h4a_q06_nat,
            "diag_llama1b_natural": h4a_ll1b_nat,
        },
        "h4b_context_anchored_negation_details": h4b_res,
        "family4_d_optimal_querying": fam4_res,
        "verification_audits": verification_audits,
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== EXP-NEXT-12 COMPLETE ({n_confirmed}/{len(all_hypotheses)} hypotheses confirmed) in {time.perf_counter()-t0:.1f}s ===", flush=True)
    for hk, hv in all_hypotheses.items():
        status = "CONFIRMED" if hv["confirmed"] else "NULL/REFUTED"
        print(
            f"  [{status:12s}] {hk:38s} | diff={hv['mean_diff']:+.4f} | w/t/l={hv['wins_ties_losses']:7s} | "
            f"p_raw={hv['p_exact_two_sided']:.2e} | p_holm={hv['p_holm']:.2e}",
            flush=True,
        )
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
