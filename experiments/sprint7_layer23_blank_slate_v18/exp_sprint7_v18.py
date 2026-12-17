#!/usr/bin/env python3
"""
Sprint 7 Lane 1B (`v18`) — Preregistered Prospective Benchmark & Minimal Receipt Verifier.

Post-R1 remediated benchmark (100% aligned with PREREGISTRATION_SPRINT7_LAYER23_BLANK_SLATE_V18.md):
  - Family A (20 confirmatory worlds `981000..981019`):
      Layer-3 Shared-Tangent Betti-Onsager SVO Mirror Order, `R-H3` Language Bond Transplant
      (direct reversal + unseen synonym continuation transfer vs `A = 0`, explicit `ExactKeyEventCache`,
      and transparent `PivotGeometricEventCache` comparator), empirical 70-step single-kick post-reset
      decoder, frozen static control, finite-`dt` `A = 0` convergence diagnostic, Coherence Capital,
      and honest spacing/noise decay curves.
  - Family B (20 confirmatory worlds `982000..982019`):
      `R-U4` Multi-History Trade-Off & First-Writer Intrusion Cure (4-episode slow-backbone capacity +
      oldest-episode slow vs single-fast margin, entrenched `3x Ep0 -> 1x Reversed Ep3` comparing
      fast+novelty working channel against slow single-scale flat, decay-matched fast flat,
      decay+exposure-matched fast flat, fresh & exact dose-matched age-matched solitary-response sums,
      explicit `ExactKeyEventCache`, and transparent `PivotGeometricEventCache`).
  - Family C (20 confirmatory worlds `983000..983019`):
      `H5` Blank-Slate Co-Evolving Manifold From Tick 0 (`0` pre-settled anchors, randomized opaque
      token IDs, 100% strictly unseen test bigrams) vs `one_hop_adjacency` collapse, matched-head batch
      2-hop `[R, L]` SVD & 1-hop `W`-SVD, online Markov, direct exact-key cache, frozen manifold,
      combined frozen plasticity (`freeze_bonds=True`), scaffold-preserving diagnostic, wake-only,
      equal-settling zero-replay consolidation (`settling_only`), and full sleep (`replay + settling`),
      plus explicit Coherence Capital diagnostics.
  - Family D (16 confirmatory worlds `984000..984015`):
      Universal Invariants & Unbiased Haar Improper-Reflection (`det(Q) = ±1`) Covariance Audit with
      independent RNG namespaces, gating Layer-2 anchor inverse (`<= 1e-11`), actual Layer-2 directed
      scar contrasts & decisions (`<= 1e-12`), Layer-3 handedness & single-kick, `ElasticMultiHistoryOrderOrgan`,
      and `H5 BlankSlateCoEvolvingManifold` BEFORE tick-0 birth AND BETWEEN mid-stream token births!

Runtime Purity:
  - Python stdlib + NumPy ONLY (ZERO `scipy`, ZERO ML/DL libraries, ZERO `pickle`, ZERO bare `assert`).
  - Identical behavior under `python3` and `python3 -O`.
  - Zero workstation path leaks in generated receipts.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Optional, Sequence

import numpy as np

_SCRIPT_PATH = Path(__file__).resolve()
_EXP_DIR = _SCRIPT_PATH.parent
_REPO_ROOT = _EXP_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from zero_nn.blank_slate_manifold import (
    BlankSlateCoEvolvingManifold,
    BlankSlateManifoldConfig,
)
from zero_nn.layer23_order_adapter import (
    ElasticMultiHistoryConfig,
    ElasticMultiHistoryOrderOrgan,
    Layer23LivingMindAdapter,
    probe_perpendicular_handedness,
    probe_single_kick_matched_control,
    transplant_coupling_state,
)
from zero_nn.living_perturbation_sensor import (
    LivingSensorConfig,
    LivingZeroNNPerturbationSensor,
)

# ---------------------------------------------------------------------------
# Constants, Seed Bands & Provenance Bundle
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "sprint7_layer23_blank_slate_v18.receipt.v2"
ALPHA_HOLM = 0.01

PRIOR_RESERVED_RANGES: tuple[tuple[int, int], ...] = (
    (1000, 2201),
    (73100, 74315),
    (860100, 863015),
    (970100, 973015),
)

DRY_SEEDS: dict[str, list[int]] = {
    "A": [980100, 980101],
    "B": [980200, 980201],
    "C": [980300, 980301],
    "D": [980400, 980401],
}

CONFIRMATORY_SEEDS: dict[str, list[int]] = {
    "A": list(range(981000, 981020)),
    "B": list(range(982000, 982020)),
    "C": list(range(983000, 983020)),
    "D": list(range(984000, 984016)),
}

BUNDLE_REL_PATHS: tuple[str, ...] = (
    "zero_nn/living_perturbation_sensor.py",
    "zero_nn/active_geometric_reader.py",
    "zero_nn/hypothesis_directed_sensor.py",
    "zero_nn/layer23_order_adapter.py",
    "zero_nn/blank_slate_manifold.py",
    "tests/test_layer23_order_adapter.py",
    "tests/test_blank_slate_manifold.py",
    "experiments/sprint7_layer23_blank_slate_v18/PREREGISTRATION_SPRINT7_LAYER23_BLANK_SLATE_V18.md",
    "experiments/sprint7_layer23_blank_slate_v18/exp_sprint7_v18.py",
)


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise ValueError(msg)


def _check_all_finite_json(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_all_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _check_all_finite_json(v, f"{path}[{idx}]")
    elif isinstance(obj, (float, np.floating)):
        _require(math.isfinite(float(obj)), f"Non-finite float at {path}: {obj}")


def _check_no_path_leaks(text: str) -> None:
    for forbidden in ("/Users/", "/home/", "C:\\Users\\"):
        _require(forbidden not in text, f"Local workstation path leak detected: {forbidden}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_pre_run_bundle_manifest() -> tuple[dict[str, str], str]:
    manifest: dict[str, str] = {}
    h = hashlib.sha256()
    for rel in BUNDLE_REL_PATHS:
        p = _REPO_ROOT / rel
        _require(p.is_file(), f"Missing bundle file: {rel}")
        dig = _sha256_file(p)
        manifest[rel] = dig
        h.update(f"{rel}:{dig}\n".encode("ascii"))
    return manifest, h.hexdigest()


def get_git_status_info() -> dict[str, Any]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=_REPO_ROOT, text=True).strip()
    porcelain = subprocess.check_output(["git", "status", "--porcelain"], cwd=_REPO_ROOT, text=True).strip()
    return {
        "git_head": head,
        "git_branch": branch,
        "git_clean": (len(porcelain) == 0),
    }


def validate_seed_disjointness() -> None:
    all_v18: set[int] = set()
    for split_name, table in (("dry", DRY_SEEDS), ("confirmatory", CONFIRMATORY_SEEDS)):
        for fam, seeds in table.items():
            for s in seeds:
                _require(s not in all_v18, f"Duplicate v18 seed {s} in {split_name}:{fam}")
                for lo, hi in PRIOR_RESERVED_RANGES:
                    _require(not (lo <= s <= hi), f"Seed {s} overlaps reserved prior range [{lo}, {hi}]")
                all_v18.add(s)


# ---------------------------------------------------------------------------
# Explicit Event Cache Baselines (Zero Hardcoded Accuracies!)
# ---------------------------------------------------------------------------


class ExactKeyEventCache:
    """
    Strict exact-key event record cache storing seen 3-token episode vector tuples `(a, v, b)`.
    On query `(qa, qv, qb)`, returns the latest exact matching orientation if all 3 rounded vector
    keys match within `tol`; otherwise abstains (returning unbiased chance accuracy `0.5`).
    """

    def __init__(self, tol: float = 1e-6) -> None:
        self.tol = float(tol)
        self.records: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def record(self, ep: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        self.records.append((ep[0].copy(), ep[1].copy(), ep[2].copy()))

    def query_order(
        self,
        qa: np.ndarray,
        qv: np.ndarray,
        qb: np.ndarray,
    ) -> tuple[Optional[str], bool]:
        for ra, rv, rb in reversed(self.records):
            if float(np.linalg.norm(rv - qv)) <= self.tol:
                if float(np.linalg.norm(ra - qa)) <= self.tol and float(np.linalg.norm(rb - qb)) <= self.tol:
                    return "A_before_B", False
                if float(np.linalg.norm(ra - qb)) <= self.tol and float(np.linalg.norm(rb - qa)) <= self.tol:
                    return "B_before_A", False
        return None, True  # Genuine cache miss -> abstained

    def score_accuracy(self, qa: np.ndarray, qv: np.ndarray, qb: np.ndarray, expected: str) -> float:
        pred, abstained = self.query_order(qa, qv, qb)
        if abstained or pred is None:
            return 0.5  # Unbiased chance expectation on abstention
        return 1.0 if pred == expected else 0.0


class PivotGeometricEventCache:
    """
    Transparent strong raw-archive geometric cache comparator (`O(M)` external vector memory):
    retrieves the latest recorded episode matching the pivot cue by cosine similarity and orients
    endpoints `(qa, qb)` via cosine alignment `(cos(ra, qa) + cos(rb, qb)) - (cos(ra, qb) + cos(rb, qa))`.
    Logged side-by-side so claims of superiority over event memory stay strictly scoped.
    """

    def __init__(self, pivot_cos_min: float = 0.5) -> None:
        self.pivot_cos_min = float(pivot_cos_min)
        self.records: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def record(self, ep: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        self.records.append((ep[0].copy(), ep[1].copy(), ep[2].copy()))

    def query_order(
        self,
        qa: np.ndarray,
        qv: np.ndarray,
        qb: np.ndarray,
    ) -> tuple[Optional[str], bool]:
        for ra, rv, rb in reversed(self.records):
            if float(np.dot(rv, qv)) >= self.pivot_cos_min:
                s_ab = float(np.dot(ra, qa) + np.dot(rb, qb))
                s_ba = float(np.dot(ra, qb) + np.dot(rb, qa))
                if abs(s_ab - s_ba) <= 1e-12:
                    return None, True
                return ("A_before_B" if s_ab > s_ba else "B_before_A"), False
        return None, True

    def score_accuracy(self, qa: np.ndarray, qv: np.ndarray, qb: np.ndarray, expected: str) -> float:
        pred, abstained = self.query_order(qa, qv, qb)
        if abstained or pred is None:
            return 0.5
        return 1.0 if pred == expected else 0.0


# ---------------------------------------------------------------------------
# Exact Pure-Python Paired Wilcoxon Signed-Rank & Holm-Bonferroni Statistics
# ---------------------------------------------------------------------------


def exact_wilcoxon_two_sided_pvalue(deltas: Sequence[float], zero_tol: float = 1e-15) -> dict[str, Any]:
    """Exact two-sided paired Wilcoxon signed-rank p-value via integer-doubled rank-sum DP."""
    vals = [float(d) for d in deltas if abs(float(d)) > zero_tol]
    n = len(vals)
    if n == 0:
        return {"n_nonzero": 0, "w_pos": 0.0, "w_neg": 0.0, "p_value": 1.0}

    abs_indexed = sorted(((abs(v), 1 if v > 0.0 else -1) for v in vals), key=lambda x: x[0])
    two_ranks: list[int] = []
    signs: list[int] = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_indexed[j + 1][0] - abs_indexed[i][0]) <= zero_tol:
            j += 1
        two_r = i + j + 2
        for k in range(i, j + 1):
            two_ranks.append(two_r)
            signs.append(abs_indexed[k][1])
        i = j + 1

    total_two = sum(two_ranks)
    w_pos_two = sum(r for r, s in zip(two_ranks, signs) if s > 0)
    w_neg_two = total_two - w_pos_two
    w_min_two = min(w_pos_two, w_neg_two)

    dp = [0] * (w_min_two + 1)
    dp[0] = 1
    for r in two_ranks:
        for s_val in range(w_min_two, r - 1, -1):
            dp[s_val] += dp[s_val - r]
    tail_count = sum(dp)
    p_two = min(1.0, (2.0 * float(tail_count)) / float(1 << n))
    return {
        "n_nonzero": n,
        "w_pos": 0.5 * float(w_pos_two),
        "w_neg": 0.5 * float(w_neg_two),
        "p_value": float(p_two),
    }


def apply_holm_bonferroni(
    contrasts: list[dict[str, Any]],
    *,
    alpha: float = ALPHA_HOLM,
) -> list[dict[str, Any]]:
    """Step-down Holm-Bonferroni correction across all confirmatory contrasts."""
    m = len(contrasts)
    order = sorted(range(m), key=lambda idx: (float(contrasts[idx]["raw_p"]), contrasts[idx]["id"]))
    running_max = 0.0
    out = [dict(c) for c in contrasts]
    for rank, idx in enumerate(order):
        adj = min(1.0, float(contrasts[idx]["raw_p"]) * float(m - rank))
        running_max = max(running_max, adj)
        out[idx]["holm_p"] = float(running_max)
        out[idx]["holm_alpha"] = float(alpha)
        out[idx]["holm_significant"] = bool(running_max < alpha)
    return out


# ---------------------------------------------------------------------------
# Shared Geometric Primitives (Mezzadri Unbiased Haar O(D) Sampling!)
# ---------------------------------------------------------------------------


def _make_haar_orth(dim: int, rng: np.random.Generator, *, det_sign: int) -> np.ndarray:
    """Unbiased Haar orthogonal matrix with Mezzadri QR diagonal-sign correction and exact det sign."""
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    diag_s = np.sign(np.diag(r))
    diag_s[diag_s == 0.0] = 1.0
    q = q * diag_s[None, :]
    if (np.linalg.det(q) > 0.0) != (det_sign > 0):
        q[:, 0] *= -1.0
    return np.ascontiguousarray(q, dtype=np.float64)


def _make_living_lattice(seed: int, *, n_sites: int = 36, dim: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_sites, dim))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    k = 0.08 * np.maximum(z @ z.T, 0.0)
    np.fill_diagonal(k, 0.0)
    basis = _make_haar_orth(dim, rng, det_sign=1)
    return (
        np.ascontiguousarray(z, dtype=np.float64),
        np.ascontiguousarray(k, dtype=np.float64),
        np.ascontiguousarray(basis, dtype=np.float64),
    )


def _stream_svo_episode(
    sensor: LivingZeroNNPerturbationSensor,
    episode: Sequence[np.ndarray],
    *,
    dt: float = 0.1,
    steps_per_token: int = 6,
    settle_steps: int = 4,
    update_p_hist: bool = True,
    update_couplings: bool = True,
) -> None:
    for vec in episode:
        for _ in range(steps_per_token):
            sensor.stream_step(vec, dt=dt, update_p_hist=update_p_hist, update_couplings=update_couplings)
    for _ in range(settle_steps):
        sensor.stream_step(None, dt=dt, update_p_hist=False, update_couplings=update_couplings)


def _make_synonym_cue(base_vec: np.ndarray, orth_dir: np.ndarray, cos_target: float = 0.85) -> np.ndarray:
    sin_target = math.sqrt(max(0.0, 1.0 - cos_target * cos_target))
    v = cos_target * base_vec + sin_target * orth_dir
    return np.ascontiguousarray(v / float(np.linalg.norm(v)), dtype=np.float64)


# ---------------------------------------------------------------------------
# Family A: Layer-3 Shared-Tangent SVO Order, R-H3 Transplant & Decay Curves
# ---------------------------------------------------------------------------


def run_family_a_world(seed: int) -> dict[str, Any]:
    n_sites, dim = 36, 12
    Z0, K0, B = _make_living_lattice(seed, n_sites=n_sites, dim=dim)
    qa, qv, qb = B[:, 0], B[:, 1], B[:, 2]
    syn_a = _make_synonym_cue(qa, B[:, 3], cos_target=0.85)
    syn_b = _make_synonym_cue(qb, B[:, 4], cos_target=0.85)
    neutral_eps = [
        (B[:, 5], B[:, 6], B[:, 7]),
        (B[:, 8], B[:, 9], B[:, 10]),
        (B[:, 6], B[:, 8], B[:, 11]),
        (B[:, 7], B[:, 10], B[:, 5]),
    ]

    is_forward = (seed % 2 == 0)
    true_sign = +1.0 if is_forward else -1.0
    expected_label = "A_before_B" if is_forward else "B_before_A"
    ep_main = (qa, qv, qb) if is_forward else (qb, qv, qa)

    # 1. Living (K + A), A=0 symmetrized falsifier, Frozen static (dK=0, dA=0)
    s_live = LivingZeroNNPerturbationSensor(Z0, K0, config=LivingSensorConfig(living_k=True, living_a=True, gamma_a=0.05))
    s_a0 = LivingZeroNNPerturbationSensor(Z0, K0, config=LivingSensorConfig(living_k=True, living_a=False, gamma_a=0.05))
    s_stat = LivingZeroNNPerturbationSensor(Z0, K0, config=LivingSensorConfig(living_k=False, living_a=False, gamma_a=0.05))

    _stream_svo_episode(s_live, ep_main, update_couplings=True)
    _stream_svo_episode(s_a0, ep_main, update_couplings=True)
    _stream_svo_episode(s_stat, ep_main, update_couplings=False)

    cap_live = s_live.coherence_capital()
    cap_stat = s_stat.coherence_capital()

    r_live = probe_perpendicular_handedness(s_live, qa, qb, pivot_cue=qv, dt=0.1, n_free_steps=4)
    r_a0 = probe_perpendicular_handedness(s_a0, qa, qb, pivot_cue=qv, dt=0.1, n_free_steps=4)
    r_a0_half_dt = probe_perpendicular_handedness(s_a0, qa, qb, pivot_cue=qv, dt=0.05, n_free_steps=4)
    r_stat = probe_perpendicular_handedness(s_stat, qa, qb, pivot_cue=qv, dt=0.1, n_free_steps=4)

    # Algebraic query-swap symmetry diagnostic on equally funded 70-step single-kick control
    sk_ab = probe_single_kick_matched_control(
        s_live, qa, qb, pivot_cue=qv, dt=0.1, total_clone_steps=r_live.simulated_steps
    )
    sk_ba = probe_single_kick_matched_control(
        s_live, qb, qa, pivot_cue=qv, dt=0.1, total_clone_steps=r_live.simulated_steps
    )
    single_kick_mirror_diff = abs(sk_ab.symmetric_projection - sk_ba.symmetric_projection)
    _require(sk_ab.simulated_steps == r_live.simulated_steps, "Single-kick step budget mismatch")

    # 2. R-H3 Language Bond Transplant (neutral resting recipient receives forward vs reversed vs A=0 donor)
    recipient = LivingZeroNNPerturbationSensor(Z0, K0, config=LivingSensorConfig(living_k=True, living_a=True, gamma_a=0.05))
    don_fwd = recipient.clone()
    don_rev = recipient.clone()
    _stream_svo_episode(don_fwd, (qa, qv, qb), update_couplings=True)
    _stream_svo_episode(don_rev, (qb, qv, qa), update_couplings=True)

    d_rec_before = recipient.state_digest()
    tx_fwd = transplant_coupling_state(recipient, don_fwd, transfer_k=True, transfer_a=True, symmetrize_a=False)
    tx_rev = transplant_coupling_state(recipient, don_rev, transfer_k=True, transfer_a=True, symmetrize_a=False)
    tx_fwd_a0 = transplant_coupling_state(recipient, don_fwd, transfer_k=True, transfer_a=True, symmetrize_a=True)
    tx_rev_a0 = transplant_coupling_state(recipient, don_rev, transfer_k=True, transfer_a=True, symmetrize_a=True)
    _require(recipient.state_digest() == d_rec_before, "Transplant mutated neutral recipient")

    # Empirical precommitted 70-step single-kick history decoder on BOTH post-reset recipients & un-reset donors!
    sk_tx_f = probe_single_kick_matched_control(
        tx_fwd, qa, qb, pivot_cue=qv, dt=0.1, total_clone_steps=r_live.simulated_steps
    )
    sk_tx_r = probe_single_kick_matched_control(
        tx_rev, qa, qb, pivot_cue=qv, dt=0.1, total_clone_steps=r_live.simulated_steps
    )
    sk_tx_pair_acc = 0.5 * (
        (1.0 if sk_tx_f.symmetric_projection > 0.0 else 0.0)
        + (1.0 if sk_tx_r.symmetric_projection < 0.0 else 0.0)
    )
    sk_don_f = probe_single_kick_matched_control(
        don_fwd, qa, qb, pivot_cue=qv, dt=0.1, total_clone_steps=r_live.simulated_steps
    )
    sk_don_r = probe_single_kick_matched_control(
        don_rev, qa, qb, pivot_cue=qv, dt=0.1, total_clone_steps=r_live.simulated_steps
    )
    sk_donor_pair_acc = 0.5 * (
        (1.0 if sk_don_f.symmetric_projection > 0.0 else 0.0)
        + (1.0 if sk_don_r.symmetric_projection < 0.0 else 0.0)
    )

    # Direct transplant reversal on (qa, qv, qb)
    r_tx_fwd = probe_perpendicular_handedness(tx_fwd, qa, qb, pivot_cue=qv, dt=0.1, n_free_steps=4)
    r_tx_rev = probe_perpendicular_handedness(tx_rev, qa, qb, pivot_cue=qv, dt=0.1, n_free_steps=4)
    r_tx_fwd_a0 = probe_perpendicular_handedness(tx_fwd_a0, qa, qb, pivot_cue=qv, dt=0.1, n_free_steps=4)
    r_tx_rev_a0 = probe_perpendicular_handedness(tx_rev_a0, qa, qb, pivot_cue=qv, dt=0.1, n_free_steps=4)

    tx_direct_sep = 0.5 * (r_tx_fwd.handedness_score - r_tx_rev.handedness_score)
    tx_direct_sep_a0 = 0.5 * (r_tx_fwd_a0.handedness_score - r_tx_rev_a0.handedness_score)
    tx_direct_acc = 0.5 * (
        (1.0 if r_tx_fwd.predicted_order == "A_before_B" else 0.0)
        + (1.0 if r_tx_rev.predicted_order == "B_before_A" else 0.0)
    )

    # Unseen synonym continuation transfer + explicit ExactKeyEventCache & PivotGeometricEventCache!
    r_tx_syn_fwd = probe_perpendicular_handedness(tx_fwd, syn_a, syn_b, pivot_cue=qv, dt=0.1, n_free_steps=4)
    r_tx_syn_rev = probe_perpendicular_handedness(tx_rev, syn_a, syn_b, pivot_cue=qv, dt=0.1, n_free_steps=4)
    r_tx_syn_fwd_a0 = probe_perpendicular_handedness(tx_fwd_a0, syn_a, syn_b, pivot_cue=qv, dt=0.1, n_free_steps=4)
    r_tx_syn_rev_a0 = probe_perpendicular_handedness(tx_rev_a0, syn_a, syn_b, pivot_cue=qv, dt=0.1, n_free_steps=4)

    tx_syn_sep = 0.5 * (r_tx_syn_fwd.handedness_score - r_tx_syn_rev.handedness_score)
    tx_syn_sep_a0 = 0.5 * (r_tx_syn_fwd_a0.handedness_score - r_tx_syn_rev_a0.handedness_score)
    tx_syn_acc = 0.5 * (
        (1.0 if r_tx_syn_fwd.predicted_order == "A_before_B" else 0.0)
        + (1.0 if r_tx_syn_rev.predicted_order == "B_before_A" else 0.0)
    )

    # Explicit cache evaluation on forward & reversed donors
    ex_f, ex_r = ExactKeyEventCache(), ExactKeyEventCache()
    ex_f.record((qa, qv, qb))
    ex_r.record((qb, qv, qa))
    exact_cache_syn_acc = 0.5 * (
        ex_f.score_accuracy(syn_a, qv, syn_b, "A_before_B")
        + ex_r.score_accuracy(syn_a, qv, syn_b, "B_before_A")
    )
    pg_f, pg_r = PivotGeometricEventCache(), PivotGeometricEventCache()
    pg_f.record((qa, qv, qb))
    pg_r.record((qb, qv, qa))
    pivot_geo_cache_syn_acc = 0.5 * (
        pg_f.score_accuracy(syn_a, qv, syn_b, "A_before_B")
        + pg_r.score_accuracy(syn_a, qv, syn_b, "B_before_A")
    )

    # 3. Diagnostic A3: Honest Spacing & Noise Decay Curves
    spacing_curve: dict[str, dict[str, float]] = {}
    s_sp = s_live.clone()
    for n_gap in (0, 1, 2, 4):
        if n_gap > 0:
            prev_gap = {1: 0, 2: 1, 4: 2}[n_gap]
            for idx_g in range(prev_gap, n_gap):
                _stream_svo_episode(s_sp, neutral_eps[idx_g], update_couplings=True)
        rg = probe_perpendicular_handedness(s_sp, qa, qb, pivot_cue=qv, dt=0.1, n_free_steps=4)
        spacing_curve[str(n_gap)] = {
            "signed_score": float(true_sign * rg.handedness_score),
            "correct": 1.0 if rg.predicted_order == expected_label else 0.0,
        }

    noise_curve: dict[str, dict[str, float]] = {}
    noise_rng = np.random.default_rng(seed + 50000)
    for sigma in (0.0, 1e-4, 5e-4, 1e-3, 3e-3):
        rn = probe_perpendicular_handedness(
            s_live,
            qa,
            qb,
            pivot_cue=qv,
            dt=0.1,
            n_free_steps=4,
            measurement_noise_std=sigma,
            noise_rng=noise_rng if sigma > 0.0 else None,
        )
        noise_curve[f"{sigma:.4g}"] = {
            "signed_score": float(true_sign * rn.handedness_score),
            "correct": 1.0 if rn.predicted_order == expected_label else 0.0,
        }

    return {
        "seed": int(seed),
        "true_direction": expected_label,
        "live_signed_score": float(true_sign * r_live.handedness_score),
        "live_correct": 1.0 if r_live.predicted_order == expected_label else 0.0,
        "a0_signed_score": float(true_sign * r_a0.handedness_score),
        "a0_abs_dt01": float(abs(r_a0.handedness_score)),
        "a0_abs_dt005": float(abs(r_a0_half_dt.handedness_score)),
        "a0_correct": 1.0 if r_a0.predicted_order == expected_label else 0.0,
        "static_signed_score": float(true_sign * r_stat.handedness_score),
        "static_correct": 1.0 if r_stat.predicted_order == expected_label else 0.0,
        "single_kick_mirror_diff": float(single_kick_mirror_diff),
        "sk_tx_pair_acc": float(sk_tx_pair_acc),
        "sk_donor_pair_acc": float(sk_donor_pair_acc),
        "tx_direct_sep": float(tx_direct_sep),
        "tx_direct_sep_a0": float(tx_direct_sep_a0),
        "tx_direct_acc": float(tx_direct_acc),
        "tx_syn_sep": float(tx_syn_sep),
        "tx_syn_sep_a0": float(tx_syn_sep_a0),
        "tx_syn_acc": float(tx_syn_acc),
        "exact_cache_syn_acc": float(exact_cache_syn_acc),
        "pivot_geo_cache_syn_acc": float(pivot_geo_cache_syn_acc),
        "live_coherence_capital_p05": float(cap_live["coherence_capital_p05"]),
        "live_i_phi": float(cap_live["i_phi"]),
        "live_participation_ratio": float(cap_live["participation_ratio"]),
        "static_coherence_capital_p05": float(cap_stat["coherence_capital_p05"]),
        "static_i_phi": float(cap_stat["i_phi"]),
        "static_participation_ratio": float(cap_stat["participation_ratio"]),
        "spacing_curve": spacing_curve,
        "noise_curve": noise_curve,
        "probe_steps": int(r_live.simulated_steps),
    }


# ---------------------------------------------------------------------------
# Family B: R-U4 Multi-History Trade-Off & Entrenched First-Writer Cure
# ---------------------------------------------------------------------------


def run_family_b_world(seed: int) -> dict[str, Any]:
    n_sites, dim = 36, 12
    Z0, K0, B = _make_living_lattice(seed, n_sites=n_sites, dim=dim)
    rng_dir = np.random.default_rng(seed + 777)

    orth_triples = [(B[:, 3 * k], B[:, 3 * k + 1], B[:, 3 * k + 2]) for k in range(4)]
    orth_signs = [1.0 if bool(rng_dir.integers(0, 2) == 0) else -1.0 for _ in range(4)]
    orth_eps = [
        (qa, qv, qb) if sgn > 0 else (qb, qv, qa)
        for (qa, qv, qb), sgn in zip(orth_triples, orth_signs)
    ]

    cfg_dual = ElasticMultiHistoryConfig(
        dt=0.1,
        steps_per_token=6,
        inter_episode_settle=4,
        fast_gamma_a=0.45,
        slow_gamma_a=0.012,
        elastic_k_pull=0.15,
        elastic_a_pull=0.15,
        novelty_weight_floor=0.25,
        novelty_boost_scale=1.6,
        use_novelty_damping=True,
        use_elastic_two_scale=True,
        use_living_a=True,
    )
    cfg_a0 = ElasticMultiHistoryConfig(
        dt=0.1,
        steps_per_token=6,
        inter_episode_settle=4,
        fast_gamma_a=0.45,
        slow_gamma_a=0.012,
        elastic_k_pull=0.15,
        elastic_a_pull=0.15,
        novelty_weight_floor=0.25,
        novelty_boost_scale=1.6,
        use_novelty_damping=True,
        use_elastic_two_scale=True,
        use_living_a=False,
    )
    cfg_slow_flat = ElasticMultiHistoryConfig(
        dt=0.1,
        steps_per_token=6,
        inter_episode_settle=4,
        fast_gamma_a=0.012,
        slow_gamma_a=0.012,
        use_novelty_damping=False,
        use_elastic_two_scale=False,
        use_living_a=True,
    )
    cfg_fast_flat = ElasticMultiHistoryConfig(
        dt=0.1,
        steps_per_token=6,
        inter_episode_settle=4,
        fast_gamma_a=0.45,
        slow_gamma_a=0.45,
        use_novelty_damping=False,
        use_elastic_two_scale=False,
        use_living_a=True,
    )

    # 1. Task B1: 4 mutually orthogonal SVO episodes (slow backbone vs A=0 + diagnostic oldest-Ep0 vs single fast flat!)
    org_cap = ElasticMultiHistoryOrderOrgan(Z0, K0, config=cfg_dual)
    org_cap_a0 = ElasticMultiHistoryOrderOrgan(Z0, K0, config=cfg_a0)
    org_cap_fast = ElasticMultiHistoryOrderOrgan(Z0, K0, config=cfg_fast_flat)
    for ep in orth_eps:
        org_cap.write_episode(ep)
        org_cap_a0.write_episode(ep)
        org_cap_fast.write_episode(ep)

    cap_scores, cap_hits = [], []
    cap_a0_scores, cap_a0_hits = [], []
    cap_fast_scores, cap_fast_hits = [], []
    for (qa, qv, qb), sgn in zip(orth_triples, orth_signs):
        exp_lbl = "A_before_B" if sgn > 0 else "B_before_A"
        r_c = org_cap.query_order_in_plane(qa, qb, pivot_cue=qv, channel="slow")
        r_0 = org_cap_a0.query_order_in_plane(qa, qb, pivot_cue=qv, channel="slow")
        r_f = org_cap_fast.query_order_in_plane(qa, qb, pivot_cue=qv, channel="fast")
        cap_scores.append(float(sgn * r_c.handedness_score))
        cap_hits.append(1.0 if r_c.predicted_order == exp_lbl else 0.0)
        cap_a0_scores.append(float(sgn * r_0.handedness_score))
        cap_a0_hits.append(1.0 if r_0.predicted_order == exp_lbl else 0.0)
        cap_fast_scores.append(float(sgn * r_f.handedness_score))
        cap_fast_hits.append(1.0 if r_f.predicted_order == exp_lbl else 0.0)

    # 2. Task B2: Counterbalanced Entrenched Reversal (`3x Ep0 -> 1x Reversed Ep3`)
    qa, qv, qb = orth_triples[0]
    syn_a = _make_synonym_cue(qa, B[:, 3], cos_target=0.85)
    syn_b = _make_synonym_cue(qb, B[:, 4], cos_target=0.85)
    if seed % 2 == 0:
        ep0, ep3 = (qa, qv, qb), (qb, qv, qa)
        latest_sign = -1.0
        latest_lbl, first_lbl = "B_before_A", "A_before_B"
    else:
        ep0, ep3 = (qb, qv, qa), (qa, qv, qb)
        latest_sign = +1.0
        latest_lbl, first_lbl = "A_before_B", "B_before_A"
    seq_rev = [ep0, ep0, ep0, ep3]

    org_dual = ElasticMultiHistoryOrderOrgan(Z0, K0, config=cfg_dual)
    org_slow_flat = ElasticMultiHistoryOrderOrgan(Z0, K0, config=cfg_slow_flat)
    org_fast_flat = ElasticMultiHistoryOrderOrgan(Z0, K0, config=cfg_fast_flat)
    org_fast_exp_matched = ElasticMultiHistoryOrderOrgan(Z0, K0, config=cfg_fast_flat)

    ex_cache = ExactKeyEventCache()
    pg_cache = PivotGeometricEventCache()

    el_steps_sched: list[int] = []
    el_ticks: list[int] = []
    for ep in seq_rev:
        info = org_dual.write_episode(ep)
        eff_st = int(info["effective_steps_per_token"])
        el_steps_sched.append(eff_st)
        el_ticks.append(int(info["total_ticks"]))
        org_slow_flat.write_episode(ep)
        org_fast_flat.write_episode(ep)
        org_fast_exp_matched.write_episode(ep, override_steps_per_token=eff_st)
        ex_cache.record(ep)
        pg_cache.record(ep)

    r_fn = org_dual.query_order_in_plane(qa, qb, pivot_cue=qv, channel="fast")
    r_sf = org_slow_flat.query_order_in_plane(qa, qb, pivot_cue=qv, channel="fast")
    r_ff = org_fast_flat.query_order_in_plane(qa, qb, pivot_cue=qv, channel="fast")
    r_fe = org_fast_exp_matched.query_order_in_plane(qa, qb, pivot_cue=qv, channel="fast")
    r_fn_syn = org_dual.query_order_in_plane(syn_a, syn_b, pivot_cue=qv, channel="fast")

    # Age-matched linear solitary-response sums: BOTH fresh-organ AND exact dose-matched!
    sol_fresh_sum = 0.0
    sol_dose_sum = 0.0
    for idx_e, ep_i in enumerate(seq_rev):
        rem_ticks = sum(el_ticks[idx_e + 1 :])
        # (a) Fresh-organ solitary run
        os_fr = ElasticMultiHistoryOrderOrgan(Z0, K0, config=cfg_dual)
        os_fr.write_episode(ep_i)
        for _ in range(rem_ticks):
            os_fr.fast.stream_step(None, dt=cfg_dual.dt, update_p_hist=False, update_couplings=True)
            os_fr.slow.stream_step(None, dt=cfg_dual.dt, update_p_hist=False, update_couplings=True)
        sol_fresh_sum += float(os_fr.query_order_in_plane(qa, qb, pivot_cue=qv, channel="fast").handedness_score)

        # (b) Exact dose-matched solitary run (exact per-episode step count from el_steps_sched!)
        os_dm = ElasticMultiHistoryOrderOrgan(Z0, K0, config=cfg_dual)
        os_dm.write_episode(ep_i, override_steps_per_token=el_steps_sched[idx_e])
        for _ in range(rem_ticks):
            os_dm.fast.stream_step(None, dt=cfg_dual.dt, update_p_hist=False, update_couplings=True)
            os_dm.slow.stream_step(None, dt=cfg_dual.dt, update_p_hist=False, update_couplings=True)
        sol_dose_sum += float(os_dm.query_order_in_plane(qa, qb, pivot_cue=qv, channel="fast").handedness_score)

    fn_signed = float(latest_sign * r_fn.handedness_score)
    sf_signed = float(latest_sign * r_sf.handedness_score)
    ff_signed = float(latest_sign * r_ff.handedness_score)
    fe_signed = float(latest_sign * r_fe.handedness_score)
    sol_fr_signed = float(latest_sign * sol_fresh_sum)
    sol_dm_signed = float(latest_sign * sol_dose_sum)
    sol_fr_pred = "A_before_B" if sol_fresh_sum > 0.0 else ("B_before_A" if sol_fresh_sum < 0.0 else None)
    sol_dm_pred = "A_before_B" if sol_dose_sum > 0.0 else ("B_before_A" if sol_dose_sum < 0.0 else None)
    rel_diff_fr = abs(float(r_fn.handedness_score) - sol_fresh_sum) / max(abs(sol_fresh_sum), 1e-12)
    rel_diff_dm = abs(float(r_fn.handedness_score) - sol_dose_sum) / max(abs(sol_dose_sum), 1e-12)

    cap_fast_c = org_dual.fast.coherence_capital()
    cap_slow_c = org_dual.slow.coherence_capital()

    return {
        "seed": int(seed),
        "latest_expected": latest_lbl,
        "exposure_schedule": el_steps_sched,
        "cap4_mean_signed": float(np.mean(cap_scores)),
        "cap4_acc": float(np.mean(cap_hits)),
        "cap4_ep0_slow_signed": float(cap_scores[0]),
        "cap4_ep0_single_fast_signed": float(cap_fast_scores[0]),
        "cap4_single_fast_acc": float(np.mean(cap_fast_hits)),
        "cap4_a0_mean_signed": float(np.mean(cap_a0_scores)),
        "cap4_a0_acc": float(np.mean(cap_a0_hits)),
        "fast_nov_latest_signed": fn_signed,
        "fast_nov_latest_correct": 1.0 if r_fn.predicted_order == latest_lbl else 0.0,
        "fast_nov_first_intrusion": 1.0 if r_fn.predicted_order == first_lbl else 0.0,
        "slow_flat_latest_signed": sf_signed,
        "slow_flat_latest_correct": 1.0 if r_sf.predicted_order == latest_lbl else 0.0,
        "slow_flat_first_intrusion": 1.0 if r_sf.predicted_order == first_lbl else 0.0,
        "fast_flat_latest_signed": ff_signed,
        "fast_flat_latest_correct": 1.0 if r_ff.predicted_order == latest_lbl else 0.0,
        "fast_exp_matched_latest_signed": fe_signed,
        "fast_exp_matched_latest_correct": 1.0 if r_fe.predicted_order == latest_lbl else 0.0,
        "solitary_fresh_signed": sol_fr_signed,
        "solitary_fresh_correct": 1.0 if sol_fr_pred == latest_lbl else 0.0,
        "solitary_dose_matched_signed": sol_dm_signed,
        "solitary_dose_matched_correct": 1.0 if sol_dm_pred == latest_lbl else 0.0,
        "rel_diff_from_fresh_solitary": float(rel_diff_fr),
        "rel_diff_from_dose_matched_solitary": float(rel_diff_dm),
        "fast_nov_syn_latest_correct": 1.0 if r_fn_syn.predicted_order == latest_lbl else 0.0,
        "exact_cache_syn_acc": float(ex_cache.score_accuracy(syn_a, qv, syn_b, latest_lbl)),
        "pivot_geo_cache_syn_acc": float(pg_cache.score_accuracy(syn_a, qv, syn_b, latest_lbl)),
        "novelty_drop_ep0_to_ep2": float(org_dual.write_novelties[0] - org_dual.write_novelties[2]),
        "fast_coherence_capital_p05": float(cap_fast_c["coherence_capital_p05"]),
        "fast_i_phi": float(cap_fast_c["i_phi"]),
        "fast_participation_ratio": float(cap_fast_c["participation_ratio"]),
        "slow_coherence_capital_p05": float(cap_slow_c["coherence_capital_p05"]),
        "slow_i_phi": float(cap_slow_c["i_phi"]),
        "slow_participation_ratio": float(cap_slow_c["participation_ratio"]),
    }


# ---------------------------------------------------------------------------
# Family C: H5 Blank-Slate Co-Evolving Manifold From Tick 0 (Opaque Token IDs)
# ---------------------------------------------------------------------------


def _build_blank_slate_curriculum(seed: int, *, is_dry: bool) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 131071)
    if is_dry:
        role_sizes = [("DET", 2), ("SUBJ", 4), ("VERB", 4), ("OBJ", 3)]
        prefix = f"dry_w{seed}"
    else:
        role_sizes = [("DET", 2), ("SUBJ", 5), ("VERB", 5), ("OBJ", 5), ("END", 2)]
        prefix = f"conf_w{seed}"

    n_total = sum(sz for _, sz in role_sizes)
    perm = rng.permutation(n_total)
    opaque_pool = [f"{prefix}_t{int(p):02d}" for p in perm]

    role_groups: dict[str, list[str]] = {}
    role_by_tok: dict[str, str] = {}
    cursor = 0
    for rname, sz in role_sizes:
        toks = opaque_pool[cursor : cursor + sz]
        role_groups[rname] = toks
        for t in toks:
            role_by_tok[t] = rname
        cursor += sz

    train_eps: list[tuple[str, ...]] = []
    seen_bigrams: set[tuple[str, str]] = set()
    unseen_test: list[tuple[str, ...]] = []

    if is_dry:
        dets, subjs, verbs, objs = role_groups["DET"], role_groups["SUBJ"], role_groups["VERB"], role_groups["OBJ"]
        for i in range(4):
            for ov in (0, 1):
                v = (i + ov) % 4
                o = (v + ov) % 3
                d = (i + ov) % 2
                ep = (dets[d], subjs[i], verbs[v], objs[o])
                train_eps.append(ep)
                for a, b in zip(ep[:-1], ep[1:]):
                    seen_bigrams.add((a, b))
        for i in range(4):
            for ov in (2, 3):
                v = (i + ov) % 4
                for o in range(3):
                    if (subjs[i], verbs[v]) not in seen_bigrams and (verbs[v], objs[o]) not in seen_bigrams:
                        unseen_test.append((subjs[i], verbs[v], objs[o]))
    else:
        dets = role_groups["DET"]
        subjs = role_groups["SUBJ"]
        verbs = role_groups["VERB"]
        objs = role_groups["OBJ"]
        ends = role_groups["END"]
        for i in range(5):
            for ov in (0, 1):
                v = (i + ov) % 5
                for oo in (0, 1):
                    o = (v + oo) % 5
                    d = (i + ov + oo) % 2
                    e = (i + oo) % 2
                    ep = (dets[d], subjs[i], verbs[v], objs[o], ends[e])
                    train_eps.append(ep)
                    for a, b in zip(ep[:-1], ep[1:]):
                        seen_bigrams.add((a, b))
        for i in range(5):
            for ov in (2, 3):
                v = (i + ov) % 5
                for oo in (2, 3):
                    o = (v + oo) % 5
                    if (subjs[i], verbs[v]) not in seen_bigrams and (verbs[v], objs[o]) not in seen_bigrams:
                        unseen_test.append((subjs[i], verbs[v], objs[o]))

    order = rng.permutation(len(train_eps))
    train_eps_shuffled = [train_eps[int(k)] for k in order]

    for ep in train_eps_shuffled:
        for a, b in zip(ep[:-1], ep[1:]):
            _require(role_by_tok[a] != role_by_tok[b], f"Same-role adjacency leak: {(a, b)}")
    _require(len(unseen_test) >= 8, "Too few strictly unseen test clauses")
    for s in unseen_test:
        for a, b in zip(s[:-1], s[1:]):
            _require((a, b) not in seen_bigrams, f"Bigram leakage into unseen test set: {(a, b)}")

    return {
        "role_groups": role_groups,
        "role_by_tok": role_by_tok,
        "train_eps": train_eps_shuffled,
        "seen_bigrams": sorted(seen_bigrams),
        "unseen_test": unseen_test,
    }


def _compute_svd_coords_on_matrix(W: np.ndarray, *, mode: str, dim: int) -> np.ndarray:
    V = W.shape[0]
    if mode == "w_svd":
        M = 0.5 * (W + W.T)
        U, S, _ = np.linalg.svd(M, full_matrices=False)
    else:
        rn = np.linalg.norm(W, axis=1, keepdims=True)
        cn = np.linalg.norm(W, axis=0, keepdims=True)
        R = np.where(rn > 1e-12, W / np.maximum(rn, 1e-12), 0.0)
        L = np.where(cn > 1e-12, W / np.maximum(cn, 1e-12), 0.0).T
        U, S, _ = np.linalg.svd(np.hstack([R, L]), full_matrices=False)
    k = min(dim, len(S))
    Z = np.zeros((V, dim), dtype=np.float64)
    Z[:, :k] = U[:, :k] * np.sqrt(np.maximum(S[:k], 1e-12))[None, :]
    nrm = np.linalg.norm(Z, axis=1, keepdims=True)
    return np.ascontiguousarray(np.where(nrm > 1e-12, Z / np.maximum(nrm, 1e-12), 0.0), dtype=np.float64)


def run_family_c_world(seed: int, *, is_dry: bool) -> dict[str, Any]:
    cur = _build_blank_slate_curriculum(seed, is_dry=is_dry)
    train_eps = cur["train_eps"]
    unseen_test = cur["unseen_test"]
    role_by_tok = cur["role_by_tok"]
    adj_pairs = cur["seen_bigrams"]
    dim = 12
    sm = 0.02

    def eval_manifold(m: BlankSlateCoEvolvingManifold) -> dict[str, float]:
        g = m.measure_role_geometry(role_by_tok, adj_pairs)
        ev = m.evaluate_unseen_sentences(unseen_test)
        cc = m.coherence_capital()
        r_hits, r_tot = 0, 0
        for s in unseen_test:
            for a, b in zip(s[:-1], s[1:]):
                pr = m.predict_next_distribution(a, true_next_token=b)
                if pr.top_token is not None and role_by_tok[pr.top_token] == role_by_tok[b]:
                    r_hits += 1
                r_tot += 1
        return {
            "gap": float(g["role_separation_gap"]),
            "same_cos": float(g["mean_same_role_cos"]),
            "adj_cos": float(g["mean_adjacent_cross_role_cos"]),
            "nll": float(ev["mean_nll"]),
            "role_acc": float(r_hits) / float(max(r_tot, 1)),
            "k_max": float(np.max(m.K)) if m.vocab_size > 0 else 0.0,
            "a_frob": float(np.linalg.norm(m.A, ord="fro")) if m.vocab_size > 0 else 0.0,
            "coherence_capital_p05": float(cc["coherence_capital_p05"]),
            "i_phi": float(cc["i_phi"]),
            "participation_ratio": float(cc["participation_ratio"]),
        }

    def build_and_stream(
        context_mode: str,
        *,
        freeze_manifold: bool = False,
        freeze_bonds: bool = False,
        eta_k: float = 0.65,
        eta_a: float = 0.35,
        use_fiedler_scaffold: bool = True,
    ) -> BlankSlateCoEvolvingManifold:
        cfg = BlankSlateManifoldConfig(
            dim=dim,
            context_mode=context_mode,
            eta_k=eta_k,
            eta_a=eta_a,
            settle_steps_per_episode=1,
            sleep_settle_steps=18,
            smoothing_prior=sm,
            freeze_manifold=freeze_manifold,
            freeze_bonds=freeze_bonds,
            use_fiedler_scaffold=use_fiedler_scaffold,
        )
        m = BlankSlateCoEvolvingManifold(config=cfg, seed=seed)
        _require(m.vocab_size == 0, "BlankSlateCoEvolvingManifold must start strictly empty at tick 0")
        for ep in train_eps:
            m.observe_episode(ep)
        return m

    # 1. Living H5 variants: wake-only, equal-settling zero-replay (`settling_only`), full sleep (`replay + settling`)
    m_wake = build_and_stream("two_hop_resonance")
    h5_nosleep = eval_manifold(m_wake)

    m_settle_only = build_and_stream("two_hop_resonance")
    m_settle_only.sleep_consolidate(replay_weight=0.0)
    h5_settle_only = eval_manifold(m_settle_only)

    m_full_sleep = build_and_stream("two_hop_resonance")
    m_full_sleep.sleep_consolidate(replay_weight=0.35)
    h5_full_sleep = eval_manifold(m_full_sleep)

    # 2. Ablations: 1-hop collapse, frozen manifold, combined frozen plasticity, scaffold-preserving zero-CLR diagnostic
    m_1hop = build_and_stream("one_hop_adjacency")
    m_1hop.sleep_consolidate(replay_weight=0.0)
    h5_1hop = eval_manifold(m_1hop)

    m_fman = build_and_stream("two_hop_resonance", freeze_manifold=True)
    m_fman.sleep_consolidate(replay_weight=0.0)
    h5_fman = eval_manifold(m_fman)

    m_fbnd_tot = build_and_stream("two_hop_resonance", freeze_bonds=True)
    m_fbnd_tot.sleep_consolidate(replay_weight=0.0)
    h5_fbnd_tot = eval_manifold(m_fbnd_tot)
    _require(h5_fbnd_tot["k_max"] == 0.0 and h5_fbnd_tot["a_frob"] == 0.0, "freeze_bonds failed to keep K==0 and A==0")

    # Scaffold-preserving zero-CLR/zero-A diagnostic (`eta_k=0, eta_a=0`, Fiedler scaffold stays enabled!)
    m_scaf_only = build_and_stream("two_hop_resonance", eta_k=0.0, eta_a=0.0, use_fiedler_scaffold=True)
    m_scaf_only.sleep_consolidate(replay_weight=0.0)
    h5_scaf_only = eval_manifold(m_scaf_only)

    # 3. STRICTLY MATCHED-HEAD Spectral Baselines (100% identical prediction head, decayed W_dir, & living A!)
    z_svd_2hop = _compute_svd_coords_on_matrix(m_settle_only.W_dir, mode="rl_svd", dim=dim)
    z_svd_1hop = _compute_svd_coords_on_matrix(m_settle_only.W_dir, mode="w_svd", dim=dim)
    svd_2hop_res = eval_manifold(m_settle_only.clone_with_replaced_geometry(z_svd_2hop))
    svd_1hop_res = eval_manifold(m_settle_only.clone_with_replaced_geometry(z_svd_1hop))

    # 4. Online Markov & Direct Exact-Key Cache (matched smoothing prior `sm = 0.02`, same W_dir & exact transitions)
    V = m_settle_only.vocab_size
    out_m = np.sum(m_settle_only.W_dir, axis=1)
    P_dir = m_settle_only.W_dir / np.maximum(out_m, 1e-12)[:, None]
    exact_next: dict[str, str] = {}
    for ep in train_eps:
        for a, b in zip(ep[:-1], ep[1:]):
            exact_next[a] = b
    mk_nlls: list[float] = []
    cache_nlls: list[float] = []
    for s in unseen_test:
        for a, b in zip(s[:-1], s[1:]):
            u, v = m_settle_only.tok2idx[a], m_settle_only.tok2idx[b]
            p_mk = (1.0 - sm) * float(P_dir[u, v]) + sm / float(V)
            mk_nlls.append(-math.log(max(p_mk, 1e-12)))
            p_ca = (1.0 - sm) * (1.0 if exact_next.get(a) == b else 0.0) + sm / float(V)
            cache_nlls.append(-math.log(max(p_ca, 1e-12)))

    return {
        "seed": int(seed),
        "n_unseen_bigrams": int(sum(len(s) - 1 for s in unseen_test)),
        # Primary living H5 arm = `m_settle_only` (equal-settling zero-replay quiet consolidation, identical geometry to full sleep!)
        "h5_live_gap": h5_settle_only["gap"],
        "h5_live_same_cos": h5_settle_only["same_cos"],
        "h5_live_adj_cos": h5_settle_only["adj_cos"],
        "h5_live_nll": h5_settle_only["nll"],
        "h5_live_role_acc": h5_settle_only["role_acc"],
        "h5_live_coherence_capital_p05": h5_settle_only["coherence_capital_p05"],
        "h5_live_i_phi": h5_settle_only["i_phi"],
        "h5_live_participation_ratio": h5_settle_only["participation_ratio"],
        "h5_full_sleep_gap": h5_full_sleep["gap"],
        "h5_full_sleep_nll": h5_full_sleep["nll"],
        "h5_nosleep_gap": h5_nosleep["gap"],
        "h5_nosleep_nll": h5_nosleep["nll"],
        "h5_1hop_gap": h5_1hop["gap"],
        "h5_1hop_nll": h5_1hop["nll"],
        "h5_fman_gap": h5_fman["gap"],
        "h5_fman_nll": h5_fman["nll"],
        "h5_fbnd_total_gap": h5_fbnd_tot["gap"],
        "h5_fbnd_total_nll": h5_fbnd_tot["nll"],
        "h5_scaf_only_gap": h5_scaf_only["gap"],
        "h5_scaf_only_nll": h5_scaf_only["nll"],
        "svd_2hop_gap": svd_2hop_res["gap"],
        "svd_2hop_nll": svd_2hop_res["nll"],
        "svd_1hop_gap": svd_1hop_res["gap"],
        "svd_1hop_nll": svd_1hop_res["nll"],
        "markov_nll": float(np.mean(mk_nlls)),
        "cache_nll": float(np.mean(cache_nlls)),
    }


# ---------------------------------------------------------------------------
# Family D: Universal Geometric Invariants & Improper Reflection Audit
# ---------------------------------------------------------------------------


def run_family_d_world(seed: int) -> dict[str, Any]:
    # Independent per-component RNG namespaces (zero derived-seed collisions across 984000..984015!)
    rng_frame = np.random.default_rng(seed * 10 + 1)
    lat_seed = seed * 10 + 2
    h5_seed = seed * 10 + 3

    dim = 10
    det_sign = -1 if (seed % 2 == 0) else +1
    Q = _make_haar_orth(dim, rng_frame, det_sign=det_sign)
    det_q = float(np.linalg.det(Q))
    _require((det_q > 0.0) == (det_sign > 0), "Haar matrix determinant sign mismatch")

    # 1. Layer 2 (anchor inverse + actual directed scar contrasts & decisions!) + Layer 3 reflection audit
    Z0, K0, B = _make_living_lattice(lat_seed, n_sites=28, dim=dim)
    qa, qv, qb = B[:, 0], B[:, 1], B[:, 2]
    s_base = LivingZeroNNPerturbationSensor(Z0, K0, config=LivingSensorConfig(living_k=True, living_a=True, gamma_a=0.05))
    s1 = s_base.clone()
    s1_alt = s_base.clone()
    _stream_svo_episode(s1, (qa, qv, qb), steps_per_token=5, settle_steps=4)
    _stream_svo_episode(s1_alt, (qb, qv, qa), steps_per_token=5, settle_steps=4)

    s2 = s1.clone()
    s2.apply_orthogonal_frame(Q)
    s2_alt = s1_alt.clone()
    s2_alt.apply_orthogonal_frame(Q)

    adapter = Layer23LivingMindAdapter()
    d1_b, d2_b = s1.state_digest(), s2.state_digest()
    a1 = adapter.read_layer2_anchor_inverse(s1, probe_bank=B.T)
    a2 = adapter.read_layer2_anchor_inverse(s2, probe_bank=(Q @ B).T)
    l2_anchor_err = float(np.max(np.abs(a1.inversion.Z_hat @ Q.T - a2.inversion.Z_hat)))

    # Actual Layer-2 directed scar observables & discrimination decisions under Q!
    p1_f = adapter.capture_layer2_scar_profile(s1, "fwd", probe_bank=B.T, probe_bank_is_precommitted_fixed=True)
    p1_r = adapter.capture_layer2_scar_profile(s1_alt, "rev", probe_bank=B.T, probe_bank_is_precommitted_fixed=True)
    p2_f = adapter.capture_layer2_scar_profile(s2, "fwd", probe_bank=(Q @ B).T, probe_bank_is_precommitted_fixed=True)
    p2_r = adapter.capture_layer2_scar_profile(s2_alt, "rev", probe_bank=(Q @ B).T, probe_bank_is_precommitted_fixed=True)
    l2_scar_contrast_err = max(
        float(np.max(np.abs(p1_f.cached_contrasts @ Q.T - p2_f.cached_contrasts))),
        float(np.max(np.abs(p1_r.cached_contrasts @ Q.T - p2_r.cached_contrasts))),
    )
    dec1 = adapter.read_layer2_directed_scar(s1, p1_f, p1_r, n_probes=1)
    dec2 = adapter.read_layer2_directed_scar(s2, p2_f, p2_r, n_probes=1)
    l2_scar_decision_match = bool(
        (dec1.selected_hypothesis_id == dec2.selected_hypothesis_id == "fwd")
        and (dec1.used_probe_indices == dec2.used_probe_indices)
    )
    l2_scar_margin_err = abs(float(dec1.decision_margin) - float(dec2.decision_margin))

    h1 = adapter.read_layer3_handedness(s1, qa, qb, pivot_cue=qv)
    h1_rev = adapter.read_layer3_handedness(s1, qb, qa, pivot_cue=qv)
    h2 = adapter.read_layer3_handedness(s2, Q @ qa, Q @ qb, pivot_cue=Q @ qv)
    l3_refl_err = abs(h1.handedness_score - h2.handedness_score)
    l3_antisym_err = abs(h1.handedness_score + h1_rev.handedness_score)

    sk1 = probe_single_kick_matched_control(s1, qa, qb, pivot_cue=qv, total_clone_steps=h1.simulated_steps)
    sk1_rev = probe_single_kick_matched_control(s1, qb, qa, pivot_cue=qv, total_clone_steps=h1.simulated_steps)
    sk2 = probe_single_kick_matched_control(
        s2, Q @ qa, Q @ qb, pivot_cue=Q @ qv, total_clone_steps=h1.simulated_steps
    )
    sk_sym_err = abs(sk1.symmetric_projection - sk1_rev.symmetric_projection)
    sk_refl_err = abs(sk1.symmetric_projection - sk2.symmetric_projection)
    zero_mut_l23 = (s1.state_digest() == d1_b) and (s2.state_digest() == d2_b)

    # 2. ElasticMultiHistoryOrderOrgan reflection & 0-bit mutation audit
    org1 = ElasticMultiHistoryOrderOrgan(Z0, K0)
    org2 = org1.clone()
    org2.apply_orthogonal_frame(Q)
    for ep in [(qa, qv, qb), (qb, qv, qa)]:
        org1.write_episode(ep)
        org2.write_episode(tuple(Q @ tok for tok in ep))
    od1, od2 = org1.state_digest(), org2.state_digest()
    o1 = org1.query_order_in_plane(qa, qb, pivot_cue=qv, channel="fast")
    o2 = org2.query_order_in_plane(Q @ qa, Q @ qb, pivot_cue=Q @ qv, channel="fast")
    elastic_refl_err = abs(o1.handedness_score - o2.handedness_score)
    zero_mut_elastic = (org1.state_digest() == od1) and (org2.state_digest() == od2)

    # 3. H5 BlankSlateCoEvolvingManifold: BEFORE tick-0 birth AND BETWEEN mid-stream token arrivals!
    cfg_h5 = BlankSlateManifoldConfig(dim=dim, settle_steps_per_episode=1, sleep_settle_steps=10)
    mini_eps = [
        ("tk0", "tk1", "tk2", "tk3"),
        ("tk0", "tk4", "tk2", "tk5"),
        ("tk0", "tk1", "tk6", "tk5"),
        ("tk0", "tk4", "tk6", "tk3"),
    ]
    # (a) Reflection BEFORE episode 0 (tick 0, empty vocabulary)
    mp1 = BlankSlateCoEvolvingManifold(config=cfg_h5, seed=h5_seed)
    mp2 = BlankSlateCoEvolvingManifold(config=cfg_h5, seed=h5_seed)
    mp2.apply_orthogonal_frame(Q)
    for ep in mini_eps:
        mp1.observe_episode(ep)
        mp2.observe_episode(ep)
    mp1.sleep_consolidate(replay_weight=0.0)
    mp2.sleep_consolidate(replay_weight=0.0)
    h5_prebirth_z_err = float(np.max(np.abs(mp1.Z @ Q.T - mp2.Z)))

    # (b) Reflection BETWEEN episode 0 and episodes 1..3 (while new tokens tk4, tk5, tk6 are still arriving!)
    mm1 = BlankSlateCoEvolvingManifold(config=cfg_h5, seed=h5_seed + 1)
    mm2 = BlankSlateCoEvolvingManifold(config=cfg_h5, seed=h5_seed + 1)
    mm1.observe_episode(mini_eps[0])
    mm2.observe_episode(mini_eps[0])
    _require(mm1.vocab_size == 4, "Midstream reflection test requires new tokens remaining")
    mm2.apply_orthogonal_frame(Q)
    for ep in mini_eps[1:]:
        mm1.observe_episode(ep)
        mm2.observe_episode(ep)
    mm1.sleep_consolidate(replay_weight=0.0)
    mm2.sleep_consolidate(replay_weight=0.0)
    h5_midstream_z_err = float(np.max(np.abs(mm1.Z @ Q.T - mm2.Z)))
    md1, md2 = mm1.state_digest(), mm2.state_digest()
    pr1 = mm1.predict_next_distribution("tk1", true_next_token="tk6")
    pr2 = mm2.predict_next_distribution("tk1", true_next_token="tk6")
    h5_midstream_prob_err = max(abs(pr1.probs_by_token[k] - pr2.probs_by_token[k]) for k in pr1.probs_by_token)
    zero_mut_h5 = (mm1.state_digest() == md1) and (mm2.state_digest() == md2)

    all_ok = bool(
        (l2_anchor_err <= 1e-11)
        and (l2_scar_contrast_err <= 1e-12)
        and (l2_scar_margin_err <= 1e-12)
        and l2_scar_decision_match
        and (l3_refl_err <= 1e-12)
        and (l3_antisym_err <= 1e-13)
        and (sk_sym_err <= 1e-13)
        and (sk_refl_err <= 1e-12)
        and (elastic_refl_err <= 1e-12)
        and (h5_prebirth_z_err <= 1e-12)
        and (h5_midstream_z_err <= 1e-12)
        and (h5_midstream_prob_err <= 1e-12)
        and zero_mut_l23
        and zero_mut_elastic
        and zero_mut_h5
    )

    return {
        "seed": int(seed),
        "det_Q": det_q,
        "l2_anchor_err": l2_anchor_err,
        "l2_scar_contrast_err": l2_scar_contrast_err,
        "l2_scar_margin_err": l2_scar_margin_err,
        "l2_scar_decision_match": l2_scar_decision_match,
        "l3_refl_err": l3_refl_err,
        "l3_antisym_err": l3_antisym_err,
        "sk_sym_err": sk_sym_err,
        "sk_refl_err": sk_refl_err,
        "elastic_refl_err": elastic_refl_err,
        "h5_prebirth_z_err": h5_prebirth_z_err,
        "h5_midstream_z_err": h5_midstream_z_err,
        "h5_midstream_prob_err": h5_midstream_prob_err,
        "zero_mut_l23": zero_mut_l23,
        "zero_mut_elastic": zero_mut_elastic,
        "zero_mut_h5": zero_mut_h5,
        "world_invariants_ok": all_ok,
    }


# ---------------------------------------------------------------------------
# Summary & Primary Verdict Recomputation From Raw Per-World Rows
# ---------------------------------------------------------------------------


def summarize_and_evaluate(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    rows_c: list[dict[str, Any]],
    rows_d: list[dict[str, Any]],
    *,
    is_dry: bool,
) -> dict[str, Any]:
    def _mean(xs: Sequence[float]) -> float:
        return float(np.mean(xs)) if xs else 0.0

    def _med(xs: Sequence[float]) -> float:
        return float(np.median(xs)) if xs else 0.0

    spacing_summary = {
        gap: {
            "mean_signed_score": _mean([r["spacing_curve"][gap]["signed_score"] for r in rows_a]),
            "accuracy": _mean([r["spacing_curve"][gap]["correct"] for r in rows_a]),
        }
        for gap in ("0", "1", "2", "4")
    }
    noise_summary = {
        sig: {
            "mean_signed_score": _mean([r["noise_curve"][sig]["signed_score"] for r in rows_a]),
            "accuracy": _mean([r["noise_curve"][sig]["correct"] for r in rows_a]),
        }
        for sig in ("0", "0.0001", "0.0005", "0.001", "0.003")
    }
    mean_a0_01 = _mean([r["a0_abs_dt01"] for r in rows_a])
    mean_a0_005 = _mean([r["a0_abs_dt005"] for r in rows_a])
    summary_a = {
        "n_worlds": len(rows_a),
        "live_acc": _mean([r["live_correct"] for r in rows_a]),
        "live_mean_signed": _mean([r["live_signed_score"] for r in rows_a]),
        "a0_acc": _mean([r["a0_correct"] for r in rows_a]),
        "a0_mean_signed": _mean([r["a0_signed_score"] for r in rows_a]),
        "a0_mean_abs_dt01": mean_a0_01,
        "a0_mean_abs_dt005": mean_a0_005,
        "a0_dt_convergence_ratio": float(mean_a0_01 / max(mean_a0_005, 1e-18)),
        "static_acc": _mean([r["static_correct"] for r in rows_a]),
        "static_mean_signed": _mean([r["static_signed_score"] for r in rows_a]),
        "single_kick_max_mirror_diff": float(max(r["single_kick_mirror_diff"] for r in rows_a)),
        "sk_tx_pair_acc": _mean([r["sk_tx_pair_acc"] for r in rows_a]),
        "sk_donor_pair_acc": _mean([r["sk_donor_pair_acc"] for r in rows_a]),
        "tx_direct_acc": _mean([r["tx_direct_acc"] for r in rows_a]),
        "tx_direct_mean_sep": _mean([r["tx_direct_sep"] for r in rows_a]),
        "tx_direct_a0_mean_sep": _mean([r["tx_direct_sep_a0"] for r in rows_a]),
        "tx_syn_acc": _mean([r["tx_syn_acc"] for r in rows_a]),
        "tx_syn_mean_sep": _mean([r["tx_syn_sep"] for r in rows_a]),
        "tx_syn_a0_mean_sep": _mean([r["tx_syn_sep_a0"] for r in rows_a]),
        "exact_cache_syn_acc": _mean([r["exact_cache_syn_acc"] for r in rows_a]),
        "pivot_geo_cache_syn_acc": _mean([r["pivot_geo_cache_syn_acc"] for r in rows_a]),
        "live_coherence_capital_p05": _mean([r["live_coherence_capital_p05"] for r in rows_a]),
        "live_i_phi": _mean([r["live_i_phi"] for r in rows_a]),
        "live_participation_ratio": _mean([r["live_participation_ratio"] for r in rows_a]),
        "static_coherence_capital_p05": _mean([r["static_coherence_capital_p05"] for r in rows_a]),
        "static_i_phi": _mean([r["static_i_phi"] for r in rows_a]),
        "static_participation_ratio": _mean([r["static_participation_ratio"] for r in rows_a]),
        "spacing_curve": spacing_summary,
        "noise_curve": noise_summary,
    }

    summary_b = {
        "n_worlds": len(rows_b),
        "cap4_acc": _mean([r["cap4_acc"] for r in rows_b]),
        "cap4_mean_signed": _mean([r["cap4_mean_signed"] for r in rows_b]),
        "cap4_ep0_slow_mean_signed": _mean([r["cap4_ep0_slow_signed"] for r in rows_b]),
        "cap4_ep0_single_fast_mean_signed": _mean([r["cap4_ep0_single_fast_signed"] for r in rows_b]),
        "cap4_single_fast_acc": _mean([r["cap4_single_fast_acc"] for r in rows_b]),
        "cap4_a0_acc": _mean([r["cap4_a0_acc"] for r in rows_b]),
        "cap4_a0_mean_signed": _mean([r["cap4_a0_mean_signed"] for r in rows_b]),
        "fast_nov_latest_acc": _mean([r["fast_nov_latest_correct"] for r in rows_b]),
        "fast_nov_first_intrusion_rate": _mean([r["fast_nov_first_intrusion"] for r in rows_b]),
        "fast_nov_latest_mean_signed": _mean([r["fast_nov_latest_signed"] for r in rows_b]),
        "slow_flat_latest_acc": _mean([r["slow_flat_latest_correct"] for r in rows_b]),
        "slow_flat_first_intrusion_rate": _mean([r["slow_flat_first_intrusion"] for r in rows_b]),
        "slow_flat_latest_mean_signed": _mean([r["slow_flat_latest_signed"] for r in rows_b]),
        "fast_flat_latest_acc": _mean([r["fast_flat_latest_correct"] for r in rows_b]),
        "fast_flat_latest_mean_signed": _mean([r["fast_flat_latest_signed"] for r in rows_b]),
        "fast_exp_matched_latest_acc": _mean([r["fast_exp_matched_latest_correct"] for r in rows_b]),
        "fast_exp_matched_latest_mean_signed": _mean([r["fast_exp_matched_latest_signed"] for r in rows_b]),
        "solitary_fresh_latest_acc": _mean([r["solitary_fresh_correct"] for r in rows_b]),
        "solitary_fresh_mean_signed": _mean([r["solitary_fresh_signed"] for r in rows_b]),
        "solitary_dose_matched_latest_acc": _mean([r["solitary_dose_matched_correct"] for r in rows_b]),
        "solitary_dose_matched_mean_signed": _mean([r["solitary_dose_matched_signed"] for r in rows_b]),
        "median_rel_diff_from_fresh_solitary": _med([r["rel_diff_from_fresh_solitary"] for r in rows_b]),
        "median_rel_diff_from_dose_matched_solitary": _med([r["rel_diff_from_dose_matched_solitary"] for r in rows_b]),
        "fast_nov_syn_latest_acc": _mean([r["fast_nov_syn_latest_correct"] for r in rows_b]),
        "exact_cache_syn_acc": _mean([r["exact_cache_syn_acc"] for r in rows_b]),
        "pivot_geo_cache_syn_acc": _mean([r["pivot_geo_cache_syn_acc"] for r in rows_b]),
        "mean_novelty_drop_ep0_to_ep2": _mean([r["novelty_drop_ep0_to_ep2"] for r in rows_b]),
        "fast_coherence_capital_p05": _mean([r["fast_coherence_capital_p05"] for r in rows_b]),
        "fast_i_phi": _mean([r["fast_i_phi"] for r in rows_b]),
        "fast_participation_ratio": _mean([r["fast_participation_ratio"] for r in rows_b]),
        "slow_coherence_capital_p05": _mean([r["slow_coherence_capital_p05"] for r in rows_b]),
        "slow_i_phi": _mean([r["slow_i_phi"] for r in rows_b]),
        "slow_participation_ratio": _mean([r["slow_participation_ratio"] for r in rows_b]),
    }

    summary_c = {
        "n_worlds": len(rows_c),
        "h5_live_gap": _mean([r["h5_live_gap"] for r in rows_c]),
        "h5_live_same_cos": _mean([r["h5_live_same_cos"] for r in rows_c]),
        "h5_live_adj_cos": _mean([r["h5_live_adj_cos"] for r in rows_c]),
        "h5_live_nll": _mean([r["h5_live_nll"] for r in rows_c]),
        "h5_live_role_acc": _mean([r["h5_live_role_acc"] for r in rows_c]),
        "h5_live_coherence_capital_p05": _mean([r["h5_live_coherence_capital_p05"] for r in rows_c]),
        "h5_live_i_phi": _mean([r["h5_live_i_phi"] for r in rows_c]),
        "h5_live_participation_ratio": _mean([r["h5_live_participation_ratio"] for r in rows_c]),
        "h5_full_sleep_gap": _mean([r["h5_full_sleep_gap"] for r in rows_c]),
        "h5_full_sleep_nll": _mean([r["h5_full_sleep_nll"] for r in rows_c]),
        "h5_replay_minus_settling_nll": _mean([r["h5_full_sleep_nll"] - r["h5_live_nll"] for r in rows_c]),
        "h5_nosleep_gap": _mean([r["h5_nosleep_gap"] for r in rows_c]),
        "h5_nosleep_nll": _mean([r["h5_nosleep_nll"] for r in rows_c]),
        "h5_1hop_gap": _mean([r["h5_1hop_gap"] for r in rows_c]),
        "h5_1hop_nll": _mean([r["h5_1hop_nll"] for r in rows_c]),
        "h5_fman_gap": _mean([r["h5_fman_gap"] for r in rows_c]),
        "h5_fman_nll": _mean([r["h5_fman_nll"] for r in rows_c]),
        "h5_fbnd_total_gap": _mean([r["h5_fbnd_total_gap"] for r in rows_c]),
        "h5_fbnd_total_nll": _mean([r["h5_fbnd_total_nll"] for r in rows_c]),
        "h5_scaf_only_gap": _mean([r["h5_scaf_only_gap"] for r in rows_c]),
        "h5_scaf_only_nll": _mean([r["h5_scaf_only_nll"] for r in rows_c]),
        "svd_2hop_gap": _mean([r["svd_2hop_gap"] for r in rows_c]),
        "svd_2hop_nll": _mean([r["svd_2hop_nll"] for r in rows_c]),
        "svd_1hop_gap": _mean([r["svd_1hop_gap"] for r in rows_c]),
        "svd_1hop_nll": _mean([r["svd_1hop_nll"] for r in rows_c]),
        "markov_nll": _mean([r["markov_nll"] for r in rows_c]),
        "cache_nll": _mean([r["cache_nll"] for r in rows_c]),
    }

    summary_d = {
        "n_worlds": len(rows_d),
        "n_passed": int(sum(1 for r in rows_d if bool(r["world_invariants_ok"]))),
        "universal_invariants_ok": all(bool(r["world_invariants_ok"]) for r in rows_d),
        "max_l2_anchor_err": float(max(r["l2_anchor_err"] for r in rows_d)),
        "max_l2_scar_contrast_err": float(max(r["l2_scar_contrast_err"] for r in rows_d)),
        "max_l2_scar_margin_err": float(max(r["l2_scar_margin_err"] for r in rows_d)),
        "all_l2_scar_decisions_match": all(bool(r["l2_scar_decision_match"]) for r in rows_d),
        "max_l3_refl_err": float(max(r["l3_refl_err"] for r in rows_d)),
        "max_l3_antisym_err": float(max(r["l3_antisym_err"] for r in rows_d)),
        "max_sk_sym_err": float(max(r["sk_sym_err"] for r in rows_d)),
        "max_sk_refl_err": float(max(r["sk_refl_err"] for r in rows_d)),
        "max_elastic_refl_err": float(max(r["elastic_refl_err"] for r in rows_d)),
        "max_h5_prebirth_z_err": float(max(r["h5_prebirth_z_err"] for r in rows_d)),
        "max_h5_midstream_z_err": float(max(r["h5_midstream_z_err"] for r in rows_d)),
        "max_h5_midstream_prob_err": float(max(r["h5_midstream_prob_err"] for r in rows_d)),
    }

    # All 16 preregistered paired confirmatory contrasts (1-to-1 verbatim match with PREREGISTRATION!)
    contrast_specs: list[tuple[str, str, list[float], bool]] = [
        # Family A
        ("C01", "H1_svo_live_vs_a0", [r["live_signed_score"] - r["a0_signed_score"] for r in rows_a], summary_a["live_acc"] >= 0.90),
        ("C02", "H2a_post_reset_svo_vs_single_kick_decoder", [r["tx_direct_acc"] - r["sk_tx_pair_acc"] for r in rows_a], (summary_a["tx_direct_acc"] >= 0.90 and summary_a["single_kick_max_mirror_diff"] <= 1e-13)),
        ("C03", "H2b_svo_live_vs_frozen_static", [r["live_signed_score"] - r["static_signed_score"] for r in rows_a], summary_a["live_acc"] >= 0.90),
        ("C04", "H3_transplant_direct_vs_a0", [r["tx_direct_sep"] - r["tx_direct_sep_a0"] for r in rows_a], summary_a["tx_direct_acc"] >= 0.90),
        ("C05", "H4a_transplant_synonym_vs_a0", [r["tx_syn_sep"] - r["tx_syn_sep_a0"] for r in rows_a], summary_a["tx_syn_acc"] >= 0.85),
        ("C06", "H4b_transplant_synonym_vs_exact_cache", [r["tx_syn_acc"] - r["exact_cache_syn_acc"] for r in rows_a], summary_a["tx_syn_acc"] >= 0.85),
        # Family B
        ("C07", "H5_cap4_slow_backbone_vs_a0", [r["cap4_mean_signed"] - r["cap4_a0_mean_signed"] for r in rows_b], summary_b["cap4_acc"] >= 0.85),
        ("C08", "H6_entrenched_fast_nov_vs_slow_flat", [r["fast_nov_latest_signed"] - r["slow_flat_latest_signed"] for r in rows_b], summary_b["fast_nov_first_intrusion_rate"] < summary_b["slow_flat_first_intrusion_rate"]),
        ("C09", "H7_entrenched_fast_nov_vs_solitary_sums", [r["fast_nov_latest_signed"] - max(r["solitary_fresh_signed"], r["solitary_dose_matched_signed"]) for r in rows_b], summary_b["median_rel_diff_from_dose_matched_solitary"] > 0.50),
        ("C10", "H8_entrenched_synonym_vs_exact_cache", [r["fast_nov_syn_latest_correct"] - r["exact_cache_syn_acc"] for r in rows_b], summary_b["fast_nov_syn_latest_acc"] >= 0.80),
        # Family C
        ("C11", "H9a_h5_gap_vs_1hop", [r["h5_live_gap"] - r["h5_1hop_gap"] for r in rows_c], (summary_c["h5_live_gap"] > 0.35 and summary_c["h5_1hop_gap"] < 0.0)),
        ("C12", "H9b_h5_nll_vs_1hop", [r["h5_1hop_nll"] - r["h5_live_nll"] for r in rows_c], True),
        ("C13", "H10_h5_nll_vs_matched_head_2hop_svd", [r["svd_2hop_nll"] - r["h5_live_nll"] for r in rows_c], True),
        ("C14", "H11a_h5_nll_vs_markov_and_cache", [min(r["markov_nll"], r["cache_nll"]) - r["h5_live_nll"] for r in rows_c], True),
        ("C15", "H11b_h5_nll_vs_frozen_man_and_plasticity", [min(r["h5_fman_nll"], r["h5_fbnd_total_nll"]) - r["h5_live_nll"] for r in rows_c], True),
        ("C16", "H12_h5_quiet_settling_vs_wake_only", [r["h5_nosleep_nll"] - r["h5_live_nll"] for r in rows_c], summary_c["h5_live_gap"] > summary_c["h5_nosleep_gap"]),
    ]

    if is_dry:
        contrasts_out = [
            {
                "id": cid,
                "name": cname,
                "mean_delta": _mean(deltas),
                "median_delta": _med(deltas),
                "effect_gate_ok": bool(gate_ok),
                "status": "NOT_EVALUATED",
                "raw_p": "NOT_EVALUATED",
                "holm_p": "NOT_EVALUATED",
                "holm_significant": "NOT_EVALUATED",
            }
            for cid, cname, deltas, gate_ok in contrast_specs
        ]
        holm_passed: Any = "NOT_EVALUATED"
        overall_verdict = "DRY_RUN_SMOKE_OK" if summary_d["universal_invariants_ok"] else "DRY_RUN_INVARIANT_FAIL"
    else:
        raw_list: list[dict[str, Any]] = []
        for cid, cname, deltas, gate_ok in contrast_specs:
            w = exact_wilcoxon_two_sided_pvalue(deltas)
            med_d = _med(deltas)
            raw_list.append(
                {
                    "id": cid,
                    "name": cname,
                    "n_nonzero": w["n_nonzero"],
                    "mean_delta": _mean(deltas),
                    "median_delta": med_d,
                    "w_pos": w["w_pos"],
                    "w_neg": w["w_neg"],
                    "raw_p": w["p_value"],
                    "effect_gate_ok": bool(gate_ok and med_d > 0.0),
                }
            )
        adj_list = apply_holm_bonferroni(raw_list, alpha=ALPHA_HOLM)
        for item in adj_list:
            passed = bool(item["holm_significant"] and item["effect_gate_ok"])
            item["status"] = "PASS" if passed else "FAIL"
        contrasts_out = adj_list
        holm_passed = int(sum(1 for c in contrasts_out if c["status"] == "PASS"))
        overall_verdict = (
            "PASS_ALL_CONFIRMATORY"
            if (holm_passed == len(contrasts_out) and summary_d["universal_invariants_ok"])
            else "PARTIAL_OR_NULL_CONFIRMATORY"
        )

    return {
        "family_a": summary_a,
        "family_b": summary_b,
        "family_c": summary_c,
        "family_d": summary_d,
        "contrasts": contrasts_out,
        "holm_passed_count": holm_passed,
        "holm_total_count": len(contrast_specs),
        "universal_invariants_ok": summary_d["universal_invariants_ok"],
        "overall_verdict": overall_verdict,
    }


# ---------------------------------------------------------------------------
# Minimal Scientific Receipt Verification (`--verify-receipt`)
# ---------------------------------------------------------------------------


def _assert_json_close(a: Any, b: Any, path: str = "summary", tol: float = 1e-12) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        _require(set(a.keys()) == set(b.keys()), f"Key mismatch at {path}")
        for k in a:
            _assert_json_close(a[k], b[k], f"{path}.{k}", tol=tol)
    elif isinstance(a, list) and isinstance(b, list):
        _require(len(a) == len(b), f"Length mismatch at {path}")
        for idx, (va, vb) in enumerate(zip(a, b)):
            _assert_json_close(va, vb, f"{path}[{idx}]", tol=tol)
    elif isinstance(a, (float, int)) and isinstance(b, (float, int)) and not isinstance(a, bool) and not isinstance(b, bool):
        _require(abs(float(a) - float(b)) <= tol, f"Value mismatch at {path}: {a} vs {b}")
    else:
        _require(a == b, f"Exact mismatch at {path}: {a} vs {b}")


def verify_receipt_file(receipt_path: Path) -> None:
    _require(receipt_path.is_file(), f"Receipt file not found: {receipt_path}")
    raw_text = receipt_path.read_text(encoding="utf-8")
    _check_no_path_leaks(raw_text)

    # 1. Sidecar SHA-256 verification
    sidecar = Path(str(receipt_path) + ".sha256")
    _require(sidecar.is_file(), f"Missing .sha256 sidecar: {sidecar}")
    expected_sha = sidecar.read_text(encoding="utf-8").strip().split()[0]
    actual_sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    _require(actual_sha == expected_sha, f"Receipt SHA-256 mismatch: {actual_sha} != {expected_sha}")

    rec = json.loads(raw_text)
    _check_all_finite_json(rec)
    _require(rec.get("schema_version") == SCHEMA_VERSION, "Schema version mismatch")
    mode = rec.get("mode")
    _require(mode in ("dry_run", "confirmatory"), f"Invalid mode: {mode}")
    is_dry = (mode == "dry_run")

    # 2. Bundle SHA-256 verification against live tracked bundle files
    live_manifest, live_bundle_sha = compute_pre_run_bundle_manifest()
    _require(
        rec["provenance"].get("pre_run_bundle_sha256") == live_bundle_sha,
        "pre_run_bundle_sha256 mismatch against live source bundle",
    )
    _require(
        rec["provenance"].get("bundle_file_sha256") == live_manifest,
        "bundle_file_sha256 manifest mismatch against live source bundle",
    )

    # 3. Seed & Family C curriculum disjointness verification
    validate_seed_disjointness()
    expected_seeds = DRY_SEEDS if is_dry else CONFIRMATORY_SEEDS
    raw_rows = rec["raw_rows"]
    for fam in ("A", "B", "C", "D"):
        got_seeds = [int(r["seed"]) for r in raw_rows[f"family_{fam.lower()}"]]
        _require(got_seeds == expected_seeds[fam], f"Seed mismatch for Family {fam}")
    for s_c in expected_seeds["C"]:
        _build_blank_slate_curriculum(s_c, is_dry=is_dry)  # Re-verifies 0 same-role & 0 bigram leaks!

    # 4. Clean Git HEAD check for confirmatory receipts
    if not is_dry:
        _require(bool(rec["provenance"]["git_clean"]), "Confirmatory receipt was not generated from clean Git HEAD")
        _require(not bool(rec["provenance"]["allow_dirty"]), "Confirmatory receipt cannot use allow_dirty")

    # 5. Complete numerical recomputation of entire summary + all 16 contrasts from raw rows
    recomp = summarize_and_evaluate(
        raw_rows["family_a"],
        raw_rows["family_b"],
        raw_rows["family_c"],
        raw_rows["family_d"],
        is_dry=is_dry,
    )
    _assert_json_close(rec["summary"], recomp, path="summary", tol=1e-12)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Sprint 7 Lane 1B (v18) Benchmark & Receipt Verifier")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true", help="Run disjoint 2-world dry smoke benchmark")
    group.add_argument("--confirmatory", action="store_true", help="Run locked confirmatory benchmark from clean HEAD")
    group.add_argument("--verify-receipt", type=str, help="Verify a saved receipt JSON + .sha256 sidecar")
    parser.add_argument("--allow-dirty", action="store_true", help="Allowed ONLY for --dry-run, NEVER --confirmatory")
    args = parser.parse_args(argv)

    if args.verify_receipt:
        rp = Path(args.verify_receipt)
        if not rp.is_absolute():
            rp = (_REPO_ROOT / rp).resolve()
        verify_receipt_file(rp)
        print(f"RECEIPT_VERIFIED_OK: {rp.name}")
        return 0

    validate_seed_disjointness()
    git_info = get_git_status_info()
    if args.confirmatory:
        _require(not args.allow_dirty, "--allow-dirty is strictly forbidden in --confirmatory mode")
        _require(git_info["git_clean"], "Refusing --confirmatory on dirty Git working tree! Commit cleanly first.")
    elif not git_info["git_clean"] and not args.allow_dirty:
        raise ValueError("Working tree is dirty; pass --allow-dirty for --dry-run or commit cleanly.")

    bundle_manifest, bundle_sha = compute_pre_run_bundle_manifest()
    is_dry = bool(args.dry_run)
    seeds = DRY_SEEDS if is_dry else CONFIRMATORY_SEEDS

    rows_a = [run_family_a_world(s) for s in seeds["A"]]
    rows_b = [run_family_b_world(s) for s in seeds["B"]]
    rows_c = [run_family_c_world(s, is_dry=is_dry) for s in seeds["C"]]
    rows_d = [run_family_d_world(s) for s in seeds["D"]]

    summary = summarize_and_evaluate(rows_a, rows_b, rows_c, rows_d, is_dry=is_dry)

    receipt = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": "sprint7_layer23_blank_slate_v18",
        "mode": "dry_run" if is_dry else "confirmatory",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance": {
            "git_head": git_info["git_head"],
            "git_branch": git_info["git_branch"],
            "git_clean": bool(git_info["git_clean"]),
            "allow_dirty": bool(args.allow_dirty),
            "python_optimize": int(sys.flags.optimize),
            "pre_run_bundle_sha256": bundle_sha,
            "bundle_file_sha256": bundle_manifest,
        },
        "summary": summary,
        "raw_rows": {
            "family_a": rows_a,
            "family_b": rows_b,
            "family_c": rows_c,
            "family_d": rows_d,
        },
    }

    _check_all_finite_json(receipt)
    payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    _check_no_path_leaks(payload)

    receipts_dir = _EXP_DIR / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    out_name = "sprint7_v18_dry_receipt.json" if is_dry else "sprint7_v18_confirmatory_receipt.json"
    out_path = receipts_dir / out_name
    out_path.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    sidecar_path = Path(str(out_path) + ".sha256")
    sidecar_path.write_text(f"{digest}  {out_name}\n", encoding="utf-8")

    verify_receipt_file(out_path)

    print(f"MODE: {receipt['mode']} | VERDICT: {summary['overall_verdict']}")
    print(f"HOLM: {summary['holm_passed_count']}/{summary['holm_total_count']} | INVARIANTS_OK: {summary['universal_invariants_ok']}")
    print(f"FAMILY_A: live={summary['family_a']['live_acc']:.3f} a0={summary['family_a']['a0_acc']:.3f} "
          f"a0_dt_ratio={summary['family_a']['a0_dt_convergence_ratio']:.2f} "
          f"tx_dir={summary['family_a']['tx_direct_acc']:.3f} sk_tx={summary['family_a']['sk_tx_pair_acc']:.3f} "
          f"tx_syn={summary['family_a']['tx_syn_acc']:.3f} ex_cache={summary['family_a']['exact_cache_syn_acc']:.3f} "
          f"pg_cache={summary['family_a']['pivot_geo_cache_syn_acc']:.3f}")
    print(f"FAMILY_B: cap4={summary['family_b']['cap4_acc']:.3f} fn_lat={summary['family_b']['fast_nov_latest_acc']:.3f} "
          f"sf_lat={summary['family_b']['slow_flat_latest_acc']:.3f} ff_lat={summary['family_b']['fast_flat_latest_acc']:.3f} "
          f"fe_lat={summary['family_b']['fast_exp_matched_latest_acc']:.3f} "
          f"sol_fr={summary['family_b']['solitary_fresh_latest_acc']:.3f} sol_dm={summary['family_b']['solitary_dose_matched_latest_acc']:.3f}")
    print(f"FAMILY_C: h5_gap={summary['family_c']['h5_live_gap']:+.4f} h5_nll={summary['family_c']['h5_live_nll']:.4f} "
          f"full_sl={summary['family_c']['h5_full_sleep_nll']:.4f} nosl={summary['family_c']['h5_nosleep_nll']:.4f} "
          f"svd2={summary['family_c']['svd_2hop_nll']:.4f} 1hop={summary['family_c']['h5_1hop_nll']:.4f} "
          f"fbnd={summary['family_c']['h5_fbnd_total_nll']:.4f} scaf={summary['family_c']['h5_scaf_only_nll']:.4f} "
          f"mk={summary['family_c']['markov_nll']:.4f}")
    print(f"RECEIPT_SHA256: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
